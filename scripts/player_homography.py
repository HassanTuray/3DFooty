from ultralytics import YOLO
from ultralytics import SAM
import numpy as np 
import cv2
from sklearn.cluster import KMeans
import os

# Project root (the folder above scripts/), so paths work wherever the repo is cloned
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

keypoint_model = os.path.join(PROJECT_ROOT, "runs", "pose", "model3", "weights", "best.pt")
player_detector = os.path.join(PROJECT_ROOT, "player_detector.pt")

test_image = os.path.join(PROJECT_ROOT, "dataset", "images", "2e57b9_5_7.png")
field_map = os.path.join(PROJECT_ROOT, "birds_eye_view_field.png")

# Generic COCO person-pose model (17 keypoints: nose, eyes, ears, shoulders,
# elbows, wrists, hips, knees, ankles). Swap for yolo11s/m-pose.pt for more accuracy.
pose_model = os.path.join(PROJECT_ROOT, "yolo11n-pose.pt")

keypoint_detector = YOLO(keypoint_model)
player_detector = YOLO(player_detector)

# SAM (~375 MB) and the pose model are only needed for team colours and poses, so
# they're loaded the first time they're used rather than on import.
_player_segmentor = None
_pose_estimator = None


def get_player_segmentor():
    global _player_segmentor
    if _player_segmentor is None:
        sam_weights = os.path.join(PROJECT_ROOT, "sam_b.pt")
        # Downloads sam_b.pt into the current folder if it isn't in the project yet
        _player_segmentor = SAM(sam_weights if os.path.exists(sam_weights) else "sam_b.pt")
    return _player_segmentor


def get_pose_estimator():
    global _pose_estimator
    if _pose_estimator is None:
        _pose_estimator = YOLO(pose_model)
    return _pose_estimator

# Players are only ~20-50 px tall in the dataset images, so each one is cropped
# with some margin and enlarged before running the pose model on it.
POSE_CROP_PADDING = 0.3      # margin around the box, as a fraction of box height
POSE_CROP_HEIGHT = 256       # crop height (px) fed to the pose model
POSE_MIN_IOU = 0.2           # pose detection must overlap the player's box this much

from pitch_geometry import (  # noqa: F401  (re-exported for existing callers)
    PITCH_LENGTH, PITCH_WIDTH, RANSAC_THRESHOLD_M, field_keypoints, fit_homography, pitch_to_map_pixels,
)

def detect_keypoints(img):
    result = keypoint_detector(img)[0]

    result = result.cpu()
    result.show()

    confidences = result.keypoints.conf.numpy()
    kps = result.keypoints.xy.numpy()

    valid_confidences = confidences[0] >= 0.75

    kps = kps[0][valid_confidences]
    return kps, valid_confidences

def detect_players(img):
    result = player_detector(img)[0]

    result = result.cpu()
    # Most confident first, so ball_coords[0] is the best ball candidate
    order = np.argsort(-result.boxes.conf.numpy())
    boxes = result.boxes.xyxy.numpy()[order]
    classes = result.boxes.cls.numpy()[order]

    player_mask = classes == 0
    ball_mask = classes == 1
    referee_mask = classes == 2

    player_coords = boxes[player_mask]
    ball_coords = boxes[ball_mask]
    referee_coords = boxes[referee_mask]

    return player_coords, ball_coords, referee_coords

def segment_players(img, detected_players):
    result = get_player_segmentor()(img, bboxes=detected_players)
    return result[0].masks.data.cpu().numpy()

def detect_teams(img, masks):
    image = cv2.imread(img)

    player_colors = []
    for mask in masks:
        filtered_image = image[mask]
        r_channel = filtered_image[:,2]
        g_channel = filtered_image[:,1]
        b_channel = filtered_image[:,0]

        avg_red = r_channel.mean()
        avg_green = g_channel.mean()
        avg_blue = b_channel.mean()

        player_colors.append([avg_red, avg_green, avg_blue])
    
    player_colors = np.array(player_colors)
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = kmeans.fit_predict(player_colors)
    
    return labels


def _box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)

def estimate_poses(img, player_boxes, masks=None):
    '''Run the person-pose model on each player.

    Each player is cropped (with margin) and enlarged. When SAM masks are given,
    pixels belonging to *other* players are blanked out so their limbs aren't
    picked up. Returns one (17, 3) array of [x, y, confidence] in full-image
    pixels per player, or None where no pose was found.'''
    image = cv2.imread(img) if isinstance(img, str) else img
    height, width = image.shape[:2]
    use_masks = masks is not None and len(masks) == len(player_boxes) and masks.shape[1:] == (height, width)

    crops, crop_info = [], []
    for i, (x1, y1, x2, y2) in enumerate(player_boxes):
        pad = POSE_CROP_PADDING * (y2 - y1)
        cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        cx2, cy2 = min(width, int(np.ceil(x2 + pad))), min(height, int(np.ceil(y2 + pad)))
        crop = image[cy1:cy2, cx1:cx2].copy()

        if use_masks:
            own = masks[i, cy1:cy2, cx1:cx2].astype(bool)
            others = np.delete(masks, i, axis=0)[:, cy1:cy2, cx1:cx2].astype(bool).any(axis=0) & ~own
            if others.any() and (~others).any():
                crop[others] = crop[~others].mean(axis=0)

        scale = POSE_CROP_HEIGHT / crop.shape[0]
        crops.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        box_in_crop = (np.array([x1, y1, x2, y2]) - [cx1, cy1, cx1, cy1]) * scale
        crop_info.append((cx1, cy1, scale, box_in_crop))

    poses = []
    results = get_pose_estimator()(crops, verbose=False) if crops else []
    for result, (cx1, cy1, scale, box_in_crop) in zip(results, crop_info):
        result = result.cpu()
        if result.keypoints is None or len(result.boxes) == 0:
            poses.append(None)
            continue
        # The crop can contain several people; take the one matching this player's box
        ious = _box_iou(box_in_crop, result.boxes.xyxy.numpy())
        best = int(np.argmax(ious))
        if ious[best] < POSE_MIN_IOU:
            poses.append(None)
            continue
        kps = result.keypoints.data[best].numpy().copy()   # (17, 3): x, y, conf in crop pixels
        kps[:, 0] = kps[:, 0] / scale + cx1
        kps[:, 1] = kps[:, 1] / scale + cy1
        poses.append(kps)
    return poses

def get_player_coords(coords):
    return ((coords[0] + coords[2]) / 2, coords[3])

def get_player_upper_coords(coords):
    return (coords[0], coords[1], coords[2], (coords[1] + coords[3]) // 2)

def get_homography(detected_kps, valid_confidences):
    '''Image pixels -> pitch metres. RANSAC drops keypoints that disagree with the
    rest by more than RANSAC_THRESHOLD_M, so one bad detection can't skew the result.
    Returns (h, inlier_mask); h is None if fewer than 4 points or no fit was found.'''
    return fit_homography(detected_kps, valid_confidences)

def get_ball_position(ball_coords, h):
    '''Pitch position (metres) of the most confident ball detection, or None.
    Uses the bottom centre of the box, i.e. assumes the ball is on the ground.'''
    if len(ball_coords) == 0:
        return None
    contact = np.array([get_player_coords(ball_coords[0].tolist())], dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(contact, h).reshape(2)

def display_player_positions(player_positions, team_assignments, ball_position=None):
    field_image = cv2.imread(field_map)
    overlay = field_image.copy()

    height, width = overlay.shape[:2]

    if ball_position is not None:
        bx, by = pitch_to_map_pixels(np.asarray(ball_position, dtype=np.float32).reshape(1, 2))[0]
        if np.isfinite([bx, by]).all():
            cv2.circle(overlay, (int(round(bx)), int(round(by))), 4, (255, 255, 255), -1)
            cv2.circle(overlay, (int(round(bx)), int(round(by))), 4, (0, 0, 0), 1)

    map_positions = pitch_to_map_pixels(player_positions.reshape(-1, 2))
    for (x, y), team in zip(map_positions, team_assignments):
        if not np.isfinite([x, y]).all():
            continue

        point = (int(round(x)), int(round(y)))
        if 0 <= point[0] < width and 0 <= point[1] < height:

            if team == 0:
                color = (255, 0 , 0)
            else:
                color = (0, 0, 255)

            cv2.circle(overlay, point, 5, color, -1)
            cv2.circle(overlay, point, 5, (255, 255, 255), 1)

    cv2.imshow("Player positions", overlay)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def visualize_segments(masks, img):
    image = cv2.imread(img)
    fake_image = image.copy()

    colors = np.random.randint(0, 255, size=(len(masks), 3))

    for mask, color in zip(masks, colors):
        mask = mask.astype(bool)

        fake_image[mask] = (
            0.5 * fake_image[mask] + 0.5 * color
        ).astype(np.uint8)

    result = cv2.addWeighted(image, 0.4, fake_image, 0.6, 0)

    cv2.imshow("Player Segmentation", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detected_kps, valid_confidences = detect_keypoints(test_image)

    image = cv2.imread(test_image)
    fake_image = image.copy()

    for x, y in detected_kps:
        point = (int(round(x)), int(round(y)))
        cv2.circle(fake_image, point, 5, (0, 0, 255), -1)

    cv2.imshow("Detected Keypoints", fake_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    detected_players, detected_ball, detected_referees = detect_players(test_image)

    masks = segment_players(test_image, detected_players)
    team_assigments = detect_teams(test_image, masks)
    visualize_segments(masks, test_image)

    player_coords = []
    for player in detected_players:
        player_coords.append(get_player_coords(player.tolist()))

    player_coords = np.array(player_coords)

    h, status = get_homography(detected_kps, valid_confidences)
    if h is None:
        raise SystemExit("Homography failed: need at least 4 confident, consistent keypoints")
    print(f"Homography from {int(status.sum())}/{len(status)} keypoints (rest rejected by RANSAC)")

    # approximate_field_points = cv2.perspectiveTransform(detected_kps, h)

    player_coords = player_coords.reshape(-1, 1, 2)
    player_positions = cv2.perspectiveTransform(player_coords, h)
    ball_position = get_ball_position(detected_ball, h)
    print("Ball:", "not detected" if ball_position is None else f"at {ball_position.round(1)} m")

    display_player_positions(player_positions, team_assigments, ball_position)