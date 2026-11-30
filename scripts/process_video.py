"""Turn a broadcast clip into a tracks file for 3D playback (render_field.py --tracks).

Per frame:
  1. Pitch keypoints -> homography (image pixels -> pitch metres), the camera pans
     and zooms so this is redone every frame. When too few keypoints are found the
     previous homography is carried forward by following the camera's motion
     (optical flow on the background) for up to MAX_FLOW_FRAMES.
  2. Players, referees and the ball are detected; players are tracked across frames
     with ByteTrack so each keeps the same id (referees are left out for now, see
     TRACK_REFEREES).
  3. Each player's feet (bottom centre of the box) are mapped onto the pitch, and a
     shirt colour sample is taken for team assignment later.
  4. Camera cuts (replays, angle changes) are detected; tracking restarts after one.
Then track_cleaning.py removes glitches, smooths, rejoins broken tracks and assigns
teams, and the result is written as a tracks file (see tracks.py).

Usage:
    python scripts/process_video.py <video file | folder of frames | "glob/pattern_*.jpg"> [options]

    --fps N          frame rate (video files default to their own; frame folders to 25)
    --every N        process every Nth frame (faster, coarser)
    --start N        first frame number to process
    --max-frames N   stop after this many processed frames
    -o / --output    tracks file to write (default: tracks/<input name>.json)
    --preview FILE   also write an .mp4 with boxes, ids and the projected pitch lines,
                     to check the tracking and homography by eye
    --no-tracking    for spaced-out stills (e.g. one image a second) rather than real
                     video: the tracker can't follow players across big jumps and drops
                     most detections, so instead every detection is placed and
                     sightings are linked afterwards by team and running distance

Frames from a folder or glob are ordered by the number at the end of their file
name (e.g. frame_1_37.jpg -> 37), and gaps in that numbering are kept as gaps in time.
"""
import argparse
import glob
import os
import re
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

import pitch_geometry as pg
import track_cleaning
from tracks import Tracks, save_tracks

PLAYER, BALL, REFEREE = 0, 1, 2           # player_detector.pt classes

# Referees are left out of the tracks file for now. They're still masked out when
# measuring camera motion (they move, unlike the background). Set True to bring them back.
TRACK_REFEREES = False

MAX_FLOW_FRAMES = 50          # how long the homography may be carried by camera motion alone
CUT_CORRELATION = 0.5         # colour-histogram similarity below this between frames = camera cut
# A keypoint fit is only trusted when enough keypoints agree with it. With only a
# few agreeing (the rest contradicting them) the result jumps wildly from frame to
# frame, so it's rejected and the camera-motion fallback is used instead.
# 5 is the smallest count where a wrong point can still be caught (4 always fit exactly).
MIN_KEYPOINT_INLIERS = 5
MIN_INLIER_RATIO = 0.5

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".m4v", ".webm")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def _trailing_number(path, fallback):
    m = re.search(r"(\d+)$", os.path.splitext(os.path.basename(path))[0])
    return int(m.group(1)) if m else fallback


def open_source(source, fps):
    """Returns (frames iterator of (frame_number, image), fps, name)."""
    name = os.path.splitext(os.path.basename(source.rstrip("/\\")))[0] or "clip"
    if os.path.isfile(source) and source.lower().endswith(VIDEO_EXTENSIONS):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"Could not open video: {source}")
        video_fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25.0

        def frames():
            n = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                yield n, image
                n += 1
            cap.release()
        return frames(), video_fps, name

    if os.path.isdir(source):
        paths = [p for p in glob.glob(os.path.join(source, "*")) if p.lower().endswith(IMAGE_EXTENSIONS)]
    else:
        paths = [p for p in glob.glob(source) if p.lower().endswith(IMAGE_EXTENSIONS)]
        name = re.sub(r"[*?\[\]]", "", name).strip("_-") or "frames"
    if not paths:
        raise SystemExit(f"No video or images found for: {source}")
    numbered = sorted((_trailing_number(p, i), p) for i, p in enumerate(sorted(paths)))

    def frames():
        for number, path in numbered:
            image = cv2.imread(path)
            if image is not None:
                yield number, image
    return frames(), fps or 25.0, name


# ---------------------------------------------------------------------------
# Camera: homography per frame
# ---------------------------------------------------------------------------

class PitchCamera:
    """Keeps an image -> pitch homography up to date as the camera moves."""

    def __init__(self, model_path=pg.KEYPOINT_MODEL):
        self.model = YOLO(model_path)
        self.h = None
        self.flow_frames = 0
        self.prev_gray = None
        self.prev_boxes = np.zeros((0, 4))
        self.source = "none"           # where this frame's homography came from

    def reset(self):
        self.h, self.flow_frames, self.prev_gray = None, 0, None

    def update(self, image, gray, boxes):
        h = self._from_keypoints(image)
        if h is not None:
            self.h, self.flow_frames, self.source = h, 0, "keypoints"
        elif self.h is not None and self.prev_gray is not None and self.flow_frames < MAX_FLOW_FRAMES:
            motion = self._camera_motion(self.prev_gray, gray, self.prev_boxes)
            if motion is not None:
                # current image -> previous image -> pitch
                self.h = self.h @ np.linalg.inv(motion)
                self.flow_frames += 1
                self.source = "camera motion"
            else:
                self.h, self.source = None, "none"
        else:
            self.h, self.source = None, "none"
        self.prev_gray, self.prev_boxes = gray, boxes
        return self.h

    def _from_keypoints(self, image):
        result = self.model(image, verbose=False)[0].cpu()
        if result.keypoints is None or len(result.keypoints) == 0 or result.keypoints.conf is None:
            return None
        mask = result.keypoints.conf.numpy()[0] >= pg.KEYPOINT_CONF
        h, inliers = pg.fit_homography(result.keypoints.xy.numpy()[0][mask], mask)
        if h is None or inliers is None:
            return None
        n_in = int(inliers.sum())
        if n_in < MIN_KEYPOINT_INLIERS or n_in < MIN_INLIER_RATIO * int(mask.sum()):
            return None
        return h

    @staticmethod
    def _camera_motion(prev_gray, gray, prev_boxes):
        """Image homography previous -> current frame from background features (players masked out)."""
        mask = np.full(prev_gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in prev_boxes.astype(int):
            cv2.rectangle(mask, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), 0, -1)
        p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=mask)
        if p0 is None or len(p0) < 12:
            return None
        p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
        good = status.reshape(-1) == 1
        if good.sum() < 12:
            return None
        motion, _ = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 3.0)
        return motion


def is_cut(prev_hist, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_CORRELATION
    return cut, hist


# ---------------------------------------------------------------------------
# Per-player measurements
# ---------------------------------------------------------------------------

def feet_on_pitch(boxes, h):
    """Bottom centre of each box -> renderer (x, z) metres."""
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1).astype(np.float32)
    on_pitch = cv2.perspectiveTransform(feet.reshape(-1, 1, 2), h).reshape(-1, 2)
    return pg.pitch_to_scene(on_pitch)


def shirt_colour(image, box):
    """Median Lab colour of the shirt area (upper body, grass pixels removed), or None."""
    x1, y1, x2, y2 = box
    w, hgt = x2 - x1, y2 - y1
    crop = image[int(y1 + 0.15 * hgt):int(y1 + 0.5 * hgt), int(x1 + 0.25 * w):int(np.ceil(x2 - 0.25 * w))]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 40) & (hsv[:, 2] > 40)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)[~grass]
    return np.median(lab, axis=0) if len(lab) >= 5 else None


# ---------------------------------------------------------------------------
# Preview video
# ---------------------------------------------------------------------------

PITCH_LINES = [  # pairs of field_keypoints indices to draw
    (0, 24), (5, 29), (0, 5), (24, 29), (13, 16),
    (1, 9), (9, 12), (12, 4), (2, 6), (6, 7), (7, 3),
    (25, 17), (17, 20), (20, 28), (26, 22), (22, 23), (23, 27),
]


def draw_preview(image, h, ids, boxes, classes, ball_box, source):
    out = image.copy()
    if h is not None:
        try:
            inv = np.linalg.inv(h)
            pts = cv2.perspectiveTransform(pg.field_keypoints.reshape(-1, 1, 2), inv).reshape(-1, 2)
            for a, b in PITCH_LINES:
                pa, pb = pts[a], pts[b]
                if np.isfinite([*pa, *pb]).all() and max(abs(np.r_[pa, pb])) < 1e5:
                    cv2.line(out, tuple(int(v) for v in pa), tuple(int(v) for v in pb), (0, 255, 255), 1, cv2.LINE_AA)
        except np.linalg.LinAlgError:
            pass
    for tid, box, cls in zip(ids, boxes, classes):
        col = (0, 0, 0) if cls == REFEREE else (255, 255, 255)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        cv2.putText(out, str(tid), (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    if ball_box is not None:
        x1, y1, x2, y2 = ball_box.astype(int)
        cv2.circle(out, ((x1 + x2) // 2, (y1 + y2) // 2), 6, (0, 165, 255), 1)
    cv2.putText(out, f"homography: {source}", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def process(source, fps=None, every=1, start=0, max_frames=None, preview=None, no_tracking=False):
    frames, fps, name = open_source(source, fps)
    detector = YOLO(pg.PLAYER_DETECTOR_MODEL)
    camera = PitchCamera()

    raw = {}                 # (segment, tracker id) -> measurements
    ball = {"frames": [], "x": [], "z": []}
    stats = {"frames": 0, "keypoints": 0, "camera motion": 0, "none": 0, "cuts": 0}
    segment, prev_hist, writer = 0, None, None
    first_frame = last_frame = None
    t0 = time.time()

    for number, image in frames:
        if number < start or (number - start) % every:
            continue
        if max_frames is not None and stats["frames"] >= max_frames:
            break
        first_frame = number if first_frame is None else first_frame
        last_frame = number

        cut, prev_hist = is_cut(prev_hist, image)
        if cut:
            segment += 1
            stats["cuts"] += 1
            camera.reset()

        if no_tracking:
            # Spaced-out stills: every detection is kept as its own sighting; track_cleaning
            # links sightings across frames by team and plausible running distance.
            result = detector(image, verbose=False)[0].cpu()
        else:
            result = detector.track(image, persist=not cut and stats["frames"] > 0, tracker="bytetrack.yaml",
                                    verbose=False)[0].cpu()
        boxes = result.boxes.xyxy.numpy()
        classes = result.boxes.cls.numpy().astype(int)
        confs = result.boxes.conf.numpy()
        if no_tracking:
            ids = number * 1000 + np.arange(len(boxes))      # unique per detection
        else:
            ids = result.boxes.id.numpy().astype(int) if result.boxes.id is not None else np.full(len(boxes), -1)

        tracked = (PLAYER, REFEREE) if TRACK_REFEREES else (PLAYER,)
        people = np.isin(classes, tracked) & (ids >= 0)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h = camera.update(image, gray, boxes[classes != BALL])
        stats[camera.source] += 1
        stats["frames"] += 1

        positions = feet_on_pitch(boxes[people], h) if h is not None and people.any() else None
        for k, i in enumerate(np.where(people)[0]):
            entry = raw.setdefault((segment, int(ids[i])), {"frames": [], "x": [], "z": [], "classes": [], "colours": []})
            entry["classes"].append(int(classes[i]))
            colour = shirt_colour(image, boxes[i])
            if colour is not None:
                entry["colours"].append(colour)
            if positions is not None:
                entry["frames"].append(number)
                entry["x"].append(float(positions[k, 0]))
                entry["z"].append(float(positions[k, 1]))

        ball_idx = np.where(classes == BALL)[0]
        ball_box = None
        if len(ball_idx):
            ball_box = boxes[ball_idx[np.argmax(confs[ball_idx])]]
            if h is not None:
                bx, bz = feet_on_pitch(ball_box[None], h)[0]
                ball["frames"].append(number); ball["x"].append(float(bx)); ball["z"].append(float(bz))

        if preview:
            frame_out = draw_preview(image, h, ids[people], boxes[people], classes[people], ball_box, camera.source)
            if writer is None:
                writer = cv2.VideoWriter(preview, cv2.VideoWriter_fourcc(*"mp4v"), fps / every,
                                         (frame_out.shape[1], frame_out.shape[0]))
            writer.write(frame_out)

        if stats["frames"] % 25 == 0:
            rate = stats["frames"] / (time.time() - t0)
            print(f"  frame {number}: {stats['frames']} processed, {rate:.1f} frames/s, "
                  f"{len(raw)} tracks so far, homography from {camera.source}")

    if writer is not None:
        writer.release()
    if first_frame is None:
        raise SystemExit("No frames were processed")

    players, ball_track, report = track_cleaning.clean(list(raw.values()), ball, fps)
    for t in players + ([ball_track] if ball_track is not None else []):
        t.frames = t.frames - first_frame            # start the clip at frame 0
    tracks = Tracks(fps, last_frame - first_frame + 1, players, ball_track, source=f"{source}")
    return tracks, stats, report, name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--preview", default=None)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()

    tracks, stats, report, name = process(args.source, args.fps, max(args.every, 1), args.start,
                                          args.max_frames, args.preview, args.no_tracking)
    output = args.output or os.path.join(pg.PROJECT_ROOT, "tracks", f"{name}.json")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    save_tracks(tracks, output)

    n = stats["frames"]
    print(f"\nProcessed {n} frames ({tracks.duration:.1f} s at {tracks.fps:g} fps), {stats['cuts']} camera cuts")
    print(f"Homography: {stats['keypoints']} from pitch keypoints, {stats['camera motion']} carried by camera "
          f"motion, {stats['none']} frames with none (nobody placed)")
    print(track_cleaning.format_report(report))
    print(f"Wrote {output}")
    if args.preview:
        print(f"Preview video: {args.preview}")
    print(f'Play it with: python scripts/render_field.py --tracks "{output}"')


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
