"""Pitch geometry shared by the single-image and video pipelines.

Kept free of model loading so it can be imported cheaply (player_homography.py
loads the pitch and player detectors at import time).
"""
import os

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYPOINT_MODEL = os.path.join(PROJECT_ROOT, "runs", "pose", "model3", "weights", "best.pt")
PLAYER_DETECTOR_MODEL = os.path.join(PROJECT_ROOT, "player_detector.pt")

# Pitch keypoints below this confidence are not used for the homography
KEYPOINT_CONF = 0.75

# Pitch dimensions in metres (FIFA / IFAB).
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
PENALTY_DEPTH, PENALTY_HALF_WIDTH = 16.5, 40.32 / 2
GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH = 5.5, 18.32 / 2
PENALTY_SPOT = 11.0
CIRCLE_R = 9.15
# Where the penalty arc (radius 9.15 around the spot) crosses the 18-yard line
ARC_HALF_CHORD = float(np.sqrt(CIRCLE_R ** 2 - (PENALTY_DEPTH - PENALTY_SPOT) ** 2))

# Max distance (metres on the pitch) a keypoint may be off the fitted homography
# before RANSAC treats it as a wrong detection and ignores it.
RANSAC_THRESHOLD_M = 1.5


def _build_field_keypoints():
    '''The 32 keypoints in metres: origin at the centre spot, x along the pitch
    (left goal line = -52.5), y across it pointing down the bird's-eye image
    (top touchline = -34), the same orientation as birds_eye_view_field.png.'''
    hl, hw = PITCH_LENGTH / 2, PITCH_WIDTH / 2
    pa, ga, arc = PENALTY_HALF_WIDTH, GOAL_AREA_HALF_WIDTH, ARC_HALF_CHORD

    def half(s):
        # s = -1 for the left half, +1 for the right half
        gx = s * hl
        return {
            "corner_top": (gx, -hw),
            "18_byline_top": (gx, -pa),
            "6_byline_top": (gx, -ga),
            "6_byline_bottom": (gx, ga),
            "18_byline_bottom": (gx, pa),
            "corner_bottom": (gx, hw),
            "6_top": (gx - s * GOAL_AREA_DEPTH, -ga),
            "6_bottom": (gx - s * GOAL_AREA_DEPTH, ga),
            "spot": (gx - s * PENALTY_SPOT, 0),
            "18_top": (gx - s * PENALTY_DEPTH, -pa),
            "18_arc_top": (gx - s * PENALTY_DEPTH, -arc),
            "18_arc_bottom": (gx - s * PENALTY_DEPTH, arc),
            "18_bottom": (gx - s * PENALTY_DEPTH, pa),
        }

    left, right = half(-1), half(1)
    points = [
        left["corner_top"],         # 0: TLC
        left["18_byline_top"],      # 1: L18BYTC
        left["6_byline_top"],       # 2: L6BYTC
        left["6_byline_bottom"],    # 3: L6BYBC
        left["18_byline_bottom"],   # 4: L18BYBC
        left["corner_bottom"],      # 5: BLC
        left["6_top"],              # 6: L6TRC
        left["6_bottom"],           # 7: L6BRC
        left["spot"],               # 8: LPK
        left["18_top"],             # 9: L18TC
        left["18_arc_top"],         # 10: L18TPKA
        left["18_arc_bottom"],      # 11: L18BPKA
        left["18_bottom"],          # 12: L18BC
        (0, -hw),                   # 13: HTT
        (0, -CIRCLE_R),             # 14: HCT
        (0, CIRCLE_R),              # 15: HCB
        (0, hw),                    # 16: HBT
        right["18_top"],            # 17: R18TC
        right["18_arc_top"],        # 18: R18TPKA
        right["18_arc_bottom"],     # 19: R18BPKA
        right["18_bottom"],         # 20: R18BC
        right["spot"],              # 21: RPK
        right["6_top"],             # 22: R6TRC
        right["6_bottom"],          # 23: R6BRC
        right["corner_top"],        # 24: TRC
        right["18_byline_top"],     # 25: R18BYTC
        right["6_byline_top"],      # 26: R6BYTC
        right["6_byline_bottom"],   # 27: R6BYBC
        right["18_byline_bottom"],  # 28: R18BYBC
        right["corner_bottom"],     # 29: BRC
        (-CIRCLE_R, 0),             # 30: HCL
        (CIRCLE_R, 0),              # 31: HCR
    ]
    return np.array(points, dtype=np.float32)


field_keypoints = _build_field_keypoints()

# Pixel corners of the pitch in birds_eye_view_field.png, used only for drawing
MAP_TOP_LEFT_PX = np.array([47, 45], dtype=np.float32)
MAP_BOTTOM_RIGHT_PX = np.array([480, 333], dtype=np.float32)


def pitch_to_map_pixels(points):
    '''Metres (as in field_keypoints) -> pixels on birds_eye_view_field.png.'''
    size = np.array([PITCH_LENGTH, PITCH_WIDTH], dtype=np.float32)
    corner = -size / 2
    return MAP_TOP_LEFT_PX + (points - corner) / size * (MAP_BOTTOM_RIGHT_PX - MAP_TOP_LEFT_PX)

def fit_homography(image_points, keypoint_mask):
    """Homography from image pixels to pitch metres (field_keypoints frame).

    image_points: (K, 2) detected keypoints for the True entries of keypoint_mask (32 bools).
    RANSAC drops keypoints that disagree with the rest by more than RANSAC_THRESHOLD_M.
    Returns (h, inlier_mask); h is None if fewer than 4 points or no fit was found.
    """
    if len(image_points) < 4:
        return None, None
    return cv2.findHomography(np.asarray(image_points, dtype=np.float32),
                              field_keypoints[keypoint_mask], cv2.RANSAC, RANSAC_THRESHOLD_M)


def pitch_to_scene(points):
    """field_keypoints metres (y pointing down the bird's-eye map) -> renderer (x, z)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.stack([points[:, 0], -points[:, 1]], axis=1)
