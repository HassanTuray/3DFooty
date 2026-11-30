"""Make pitch-keypoint training data (our 32-keypoint YOLO pose format) from SoccerNet
Game State clips, using SoccerNet's ground truth to place the keypoints.

For each chosen frame:
  1. Fit an image -> pitch homography. A first guess comes from the players'
     image feet and their labelled pitch positions (bbox_pitch_raw); it is then
     refined so SoccerNet's labelled pitch lines (touchlines, goal line, boxes, arcs)
     land exactly on the real lines, measuring the error in image pixels.
     Goal posts and crossbars are not on the ground, so they're not used.
  2. Project our 32 keypoints (pitch_geometry.field_keypoints) into the image.
  3. Write the image (resized to 640x640 like the rest of dataset/images) and a
     label in the same format as the existing ones:
         0 cx cy w h  x0 y0 v0 ... x31 y31 v31     (all normalised 0-1)
     v = 2 when the keypoint is inside the frame, 0 when it isn't. Hidden keypoints
     keep their (clamped) projected position, as the existing labels keep a
     position for hidden points; YOLO ignores them for v = 0.
     The box spans the visible pitch: full width, from the top of the visible
     pitch to the bottom, matching the existing labels.

SoccerNet and our keypoints use the same pitch frame: x along the pitch with the
left goal line (seen from the main camera / benches) at -52.5, y across it with
the far ("top") touchline at -34. So SoccerNet's "left" is our L*, "top" is our T*.

Frames whose line fit is worse than MAX_LINE_ERROR_PX are skipped.

Usage:
    python scripts/soccernet_to_labels.py videos/soccernet/SNGS-021 --only-failing --step 10
    python scripts/soccernet_to_labels.py videos/soccernet/SNGS-021 --frames 400 450 500
    --preview DIR   also save each image with its keypoints drawn, to check by eye
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

import pitch_geometry as pg

OUT_SIZE = 640                   # dataset/images are 640x640 (stretched)
# RMS distance (full-res pixels) of SoccerNet's labelled line points from our fitted
# lines. ~3.5-4.5 px is typical (their lines are clicked with only 3-5 points each);
# that's ~1-3 px once resized to 640x640. Much higher means a bad frame/label.
MAX_LINE_ERROR_PX = 6.0
PITCH_BOX_MARGIN_M = 1.0         # the label box extends this far past the touchlines

HL, HW = pg.PITCH_LENGTH / 2, pg.PITCH_WIDTH / 2
PA, GA = pg.PENALTY_HALF_WIDTH, pg.GOAL_AREA_HALF_WIDTH

# SoccerNet line name -> ("x", value) / ("y", value) for straight lines on the ground,
# or ("circle", cx, cy) for arcs (radius 9.15). Our frame: y down = bottom touchline.
GROUND_LINES = {
    "Side line top": ("y", -HW), "Side line bottom": ("y", HW),
    "Side line left": ("x", -HL), "Side line right": ("x", HL), "Middle line": ("x", 0.0),
    "Big rect. left main": ("x", -HL + pg.PENALTY_DEPTH), "Big rect. right main": ("x", HL - pg.PENALTY_DEPTH),
    "Big rect. left top": ("y", -PA), "Big rect. left bottom": ("y", PA),
    "Big rect. right top": ("y", -PA), "Big rect. right bottom": ("y", PA),
    "Small rect. left main": ("x", -HL + pg.GOAL_AREA_DEPTH), "Small rect. right main": ("x", HL - pg.GOAL_AREA_DEPTH),
    "Small rect. left top": ("y", -GA), "Small rect. left bottom": ("y", GA),
    "Small rect. right top": ("y", -GA), "Small rect. right bottom": ("y", GA),
    "Circle left": ("circle", -HL + pg.PENALTY_SPOT, 0.0), "Circle right": ("circle", HL - pg.PENALTY_SPOT, 0.0),
    "Circle central": ("circle", 0.0, 0.0),
}


# ---------------------------------------------------------------------------
# Homography from SoccerNet ground truth
# ---------------------------------------------------------------------------

def _apply(h, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), h).reshape(-1, 2)


class FrameCamera:
    """Image <-> pitch mapping for one frame: a homography plus one radial lens
    distortion term (broadcast lenses bend straight lines slightly, which a plain
    homography can't follow). k1 > 0 = barrel distortion; centred on the image."""

    def __init__(self, h, k1, width, height):
        self.h, self.k1 = h, k1
        self.inv = np.linalg.inv(h)
        self.centre = np.array([width / 2, height / 2])
        self.norm = width / 2

    def _undistort(self, p):
        d = (p - self.centre) / self.norm
        return self.centre + (p - self.centre) * (1 + self.k1 * (d ** 2).sum(axis=1, keepdims=True))

    def _distort(self, q):
        p = q.copy()
        for _ in range(20):                      # invert _undistort by fixed-point iteration
            d = (p - self.centre) / self.norm
            p = self.centre + (q - self.centre) / (1 + self.k1 * (d ** 2).sum(axis=1, keepdims=True))
        return p

    # The one-term distortion model only holds near the frame: far outside it
    # (1 + k1 r^2) heads towards 0 and folds distant points back into the image.
    # Points further than this (in units of half the image width) are reported as off-screen.
    MAX_RADIUS = 1.3

    def to_pitch(self, image_pts):
        return _apply(self.h, self._undistort(np.asarray(image_pts, float).reshape(-1, 2)))

    def to_image(self, pitch_pts):
        """Pitch metres -> image pixels. Points behind the camera or far outside the
        frame come back as NaN (they can't be in view)."""
        pts = np.asarray(pitch_pts, float).reshape(-1, 2)
        hom = np.c_[pts, np.ones(len(pts))] @ self.inv.T
        # Which side of the camera: compare with the pitch point at the image centre
        centre_pitch = _apply(self.h, self.centre[None])[0]
        ref_w = (np.r_[centre_pitch, 1.0] @ self.inv.T)[2]
        q = hom[:, :2] / hom[:, 2:3]
        r = np.linalg.norm((q - self.centre) / self.norm, axis=1)
        near = (np.sign(hom[:, 2]) == np.sign(ref_w)) & (r <= self.MAX_RADIUS) & \
               (1 + self.k1 * self.MAX_RADIUS ** 2 > 0.5)
        out = np.full_like(q, np.nan)
        if near.any():
            out[near] = self._distort(q[near])
        return out


def _closest_on_line(p, spec):
    """Closest point on the (infinite) template line/circle to pitch points p."""
    q = p.copy()
    if spec[0] == "x":
        q[:, 0] = spec[1]
    elif spec[0] == "y":
        q[:, 1] = spec[1]
    else:
        c = np.array(spec[1:3])
        d = p - c
        n = np.linalg.norm(d, axis=1, keepdims=True)
        q = c + d / np.maximum(n, 1e-9) * pg.CIRCLE_R
    return q


def fit_frame(anns, width, height):
    """FrameCamera for one frame, and the RMS line error in pixels (None, None if it can't be fitted)."""
    src, dst = [], []
    for a in anns:
        r = a.get("bbox_pitch_raw")
        if a["category_id"] in (1, 2, 3) and r:
            b = a["bbox_image"]
            src.append([b["x_center"], b["y"] + b["h"]])
            dst.append([r["x_bottom_middle"], r["y_bottom_middle"]])
    pitch = [a for a in anns if "lines" in a]
    if len(src) < 4 or not pitch:
        return None, None

    h0, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 1.0)
    if h0 is None:
        return None, None

    groups = []
    for name, pts in pitch[0]["lines"].items():
        if name in GROUND_LINES and len(pts) >= 2:
            groups.append((GROUND_LINES[name], np.array([[p["x"] * width, p["y"] * height] for p in pts])))
    if not groups:
        return None, None
    image_pts = np.vstack([g[1] for g in groups])
    if len(groups) < 2 or len({g[0][0] + str(g[0][1]) for g in groups}) < 3:
        return None, None                      # too few distinct lines to pin the fit down

    def camera(params):
        return FrameCamera(np.append(params[:8], 1.0).reshape(3, 3), params[8], width, height)

    def residuals(params):
        try:
            cam = camera(params)
        except np.linalg.LinAlgError:
            return np.full(image_pts.size, 1e3)
        out = []
        for spec, pts in groups:
            back = cam.to_image(_closest_on_line(cam.to_pitch(pts), spec))   # nearest line point, in the image
            out.append(np.nan_to_num((back - pts).ravel(), nan=1e3))
        return np.concatenate(out)

    p0 = np.append((h0 / h0[2, 2]).ravel()[:8], 0.0)
    # Undistorting the image points changes them, so the homography part is refit too
    fit = least_squares(residuals, p0, loss="soft_l1", f_scale=3.0, x_scale="jac",
                        bounds=([-np.inf] * 8 + [-0.3], [np.inf] * 8 + [0.3]))
    err = residuals(fit.x).reshape(-1, 2)
    rms = float(np.sqrt((err ** 2).sum(axis=1).mean()))
    return camera(fit.x), rms


# ---------------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------------

def pitch_box(cam, width, height):
    """Bounding box (pixels) of the visible pitch, slightly past the lines."""
    m = PITCH_BOX_MARGIN_M
    corners = np.array([[-HL - m, -HW - m], [HL + m, -HW - m], [HL + m, HW + m], [-HL - m, HW + m]])
    edges = np.vstack([np.linspace(corners[i], corners[(i + 1) % 4], 400) for i in range(4)])
    img_pts = cam.to_image(edges)
    inside = (img_pts[:, 0] >= 0) & (img_pts[:, 0] <= width) & (img_pts[:, 1] >= 0) & (img_pts[:, 1] <= height)
    pts = [img_pts[inside]]
    # Image corners that lie on the pitch also bound the box
    img_corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    on = cam.to_pitch(img_corners)
    pts.append(img_corners[(np.abs(on[:, 0]) <= HL + m) & (np.abs(on[:, 1]) <= HW + m)])
    pts = np.vstack(pts)
    if len(pts) == 0:
        return None
    x1, y1 = np.clip(pts.min(axis=0), 0, [width, height])
    x2, y2 = np.clip(pts.max(axis=0), 0, [width, height])
    return x1, y1, x2, y2


def make_label(cam, width, height):
    """Label line in our format, plus the keypoints (pixels) and visibility for previews."""
    kps = cam.to_image(pg.field_keypoints)
    visible = (kps[:, 0] >= 0) & (kps[:, 0] < width) & (kps[:, 1] >= 0) & (kps[:, 1] < height)
    box = pitch_box(cam, width, height)
    if box is None or visible.sum() == 0:
        return None, kps, visible
    x1, y1, x2, y2 = box
    values = [0, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    for (x, y), v in zip(kps, visible):
        if not np.isfinite([x, y]).all():
            x = y = 0.0                     # off-screen far away / behind the camera: hidden, position unused
        values += [float(np.clip(x / width, 0, 1)), float(np.clip(y / height, 0, 1)), 2 if v else 0]
    text = " ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in values)
    return text, kps, visible


# ---------------------------------------------------------------------------
# Which frames
# ---------------------------------------------------------------------------

def failing_frames(clip_dir, frame_numbers):
    """Frames where our current pitch model gives no usable homography (process_video's test)."""
    from process_video import PitchCamera
    camera = PitchCamera()
    failing = []
    for n in frame_numbers:
        image = cv2.imread(os.path.join(clip_dir, "img1", f"{n:06d}.jpg"))
        if image is not None and camera._from_keypoints(image) is None:
            failing.append(n)
    return failing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", help="SoccerNet clip folder (with img1/ and Labels-GameState.json)")
    parser.add_argument("--frames", type=int, nargs="*", help="frame numbers to use")
    parser.add_argument("--step", type=int, default=10, help="use every Nth frame (default 10)")
    parser.add_argument("--only-failing", action="store_true",
                        help="keep only frames where the current pitch model fails")
    parser.add_argument("--dataset", default=os.path.join(pg.PROJECT_ROOT, "dataset"))
    parser.add_argument("--prefix", default=None, help="file name prefix (default: from the clip name)")
    parser.add_argument("--preview", default=None, help="folder for preview images with keypoints drawn")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    clip = os.path.basename(os.path.normpath(args.clip))
    prefix = args.prefix or clip.lower().replace("-", "")          # SNGS-021 -> sngs021
    with open(os.path.join(args.clip, "Labels-GameState.json")) as f:
        gt = json.load(f)
    images = {int(os.path.splitext(i["file_name"])[0]): i for i in gt["images"]}
    anns_by_image = {}
    for a in gt["annotations"]:
        anns_by_image.setdefault(a["image_id"], []).append(a)

    frames = args.frames or sorted(images)[::max(args.step, 1)]
    if args.only_failing:
        frames = failing_frames(args.clip, frames)
        print(f"{len(frames)} frames where the current pitch model fails")

    img_dir, lbl_dir = os.path.join(args.dataset, "images"), os.path.join(args.dataset, "labels")
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lbl_dir, exist_ok=True)
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)

    written, skipped = [], []
    for n in frames:
        info = images.get(n)
        image = cv2.imread(os.path.join(args.clip, "img1", f"{n:06d}.jpg"))
        if info is None or image is None:
            skipped.append((n, "missing")); continue
        height, width = image.shape[:2]
        h, rms = fit_frame(anns_by_image.get(info["image_id"], []), width, height)
        if h is None:
            skipped.append((n, "not enough labelled lines/players")); continue
        if rms > MAX_LINE_ERROR_PX:
            skipped.append((n, f"line fit {rms:.1f}px")); continue
        label, kps, visible = make_label(h, width, height)
        if label is None:
            skipped.append((n, "no keypoints in frame")); continue

        name = f"{prefix}_0_{n}"
        img_path, lbl_path = os.path.join(img_dir, name + ".jpg"), os.path.join(lbl_dir, name + ".txt")
        if not args.overwrite and (os.path.exists(img_path) or os.path.exists(lbl_path)):
            skipped.append((n, "already in dataset")); continue
        cv2.imwrite(img_path, cv2.resize(image, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA))
        with open(lbl_path, "w") as f:
            f.write(label)
        written.append((n, rms, int(visible.sum())))

        if args.preview:
            prev = image.copy()
            names = ["TLC", "L18BYTC", "L6BYTC", "L6BYBC", "L18BYBC", "BLC", "L6TRC", "L6BRC", "LPK", "L18TC",
                     "L18TPKA", "L18BPKA", "L18BC", "HTT", "HCT", "HCB", "HBT", "R18TC", "R18TPKA", "R18BPKA",
                     "R18BC", "RPK", "R6TRC", "R6BRC", "TRC", "R18BYTC", "R6BYTC", "R6BYBC", "R18BYBC", "BRC",
                     "HCL", "HCR"]
            vals = label.split()
            cx, cy, bw, bh = (float(v) for v in vals[1:5])
            cv2.rectangle(prev, (int((cx - bw / 2) * width), int((cy - bh / 2) * height)),
                          (int((cx + bw / 2) * width), int((cy + bh / 2) * height)), (255, 0, 0), 3)
            for i, ((x, y), v) in enumerate(zip(kps, visible)):
                if v:
                    cv2.circle(prev, (int(x), int(y)), 9, (0, 0, 255), -1)
                    cv2.putText(prev, f"{i}:{names[i]}", (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(prev, f"{name}  line fit {rms:.1f}px  {int(visible.sum())} keypoints", (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.imwrite(os.path.join(args.preview, name + ".jpg"), prev)

    print(f"Wrote {len(written)} images + labels to {args.dataset} as {prefix}_0_<frame>")
    if written:
        print(f"  line fit RMS: median {np.median([w[1] for w in written]):.2f}px, worst {max(w[1] for w in written):.2f}px; "
              f"keypoints per image: {min(w[2] for w in written)}-{max(w[2] for w in written)}")
    for n, why in skipped:
        print(f"  skipped frame {n}: {why}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
