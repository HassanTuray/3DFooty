"""Turn one player's 2D COCO keypoints into a 3D skeleton the renderer can pose.

A single image has no depth, so each bone is reconstructed from:
  * its direction in the image (the part we can see),
  * its known length: a bone that looks shorter than it is must point toward or
    away from the camera, by an amount that makes up the difference,
  * a "most natural" choice for which of those two it is (knees bend forward,
    elbows bend forward, the torso leans forward rather than back).

Facing direction comes from the shoulders (or hips): which side the player's left
shoulder appears on says whether they face toward or away from the camera, and the
nose says whether they're turned to the image's left or right.

Assumes a broadcast-style camera on the main-stand side: image right = scene +x,
image up = scene +y, and depth (scene +z) points away from the camera, matching how
render_field lays out the pitch.

Skeleton coordinates are body-local, in metres: +x = player's right, +y = up,
+z = forward. The origin is on the ground between the ankles. `Pose.yaw` turns that
frame on the pitch with the same convention as ursina's rotation_y.
"""
from dataclasses import dataclass, field
import math

import numpy as np

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
HEAD_POINTS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)

KEYPOINT_CONF = 0.3      # keypoints below this are treated as missing (players are tiny)
PLAYER_HEIGHT = 1.8      # used with the box height to estimate pixels per metre

# Bone lengths (metres) for a ~1.8 m player
SPINE, NECK = 0.52, 0.22
UPPER_ARM, FOREARM = 0.30, 0.28
THIGH, SHIN = 0.45, 0.44
SHOULDER_HALF_WIDTH, HIP_HALF_WIDTH = 0.20, 0.10
SHOULDER_DROP = 0.04     # shoulders sit a little below the base of the neck
ANKLE_HEIGHT = 0.08


def _unit(*v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


# bone name: (parent joint, child joint, length, parent keypoints, child keypoints,
#             direction used when the keypoints are missing, preferred direction for depth)
BONES = {
    "spine":       ("pelvis", "neck", SPINE, (L_HIP, R_HIP), (L_SHOULDER, R_SHOULDER),
                    _unit(0, 1, 0), _unit(0, 1, 0.15)),
    "head":        ("neck", "head", NECK, (L_SHOULDER, R_SHOULDER), HEAD_POINTS,
                    _unit(0, 1, 0), _unit(0, 1, 0.2)),
    "l_upper_arm": ("l_shoulder", "l_elbow", UPPER_ARM, (L_SHOULDER,), (L_ELBOW,),
                    _unit(-0.15, -1, 0), _unit(-0.1, -1, 0.3)),
    "l_forearm":   ("l_elbow", "l_wrist", FOREARM, (L_ELBOW,), (L_WRIST,),
                    _unit(-0.05, -1, 0.2), _unit(0, -0.3, 1)),
    "r_upper_arm": ("r_shoulder", "r_elbow", UPPER_ARM, (R_SHOULDER,), (R_ELBOW,),
                    _unit(0.15, -1, 0), _unit(0.1, -1, 0.3)),
    "r_forearm":   ("r_elbow", "r_wrist", FOREARM, (R_ELBOW,), (R_WRIST,),
                    _unit(0.05, -1, 0.2), _unit(0, -0.3, 1)),
    "l_thigh":     ("l_hip", "l_knee", THIGH, (L_HIP,), (L_KNEE,),
                    _unit(0, -1, 0), _unit(0, -1, 0.4)),
    "l_shin":      ("l_knee", "l_ankle", SHIN, (L_KNEE,), (L_ANKLE,),
                    _unit(0, -1, 0), _unit(0, -1, -0.4)),
    "r_thigh":     ("r_hip", "r_knee", THIGH, (R_HIP,), (R_KNEE,),
                    _unit(0, -1, 0), _unit(0, -1, 0.4)),
    "r_shin":      ("r_knee", "r_ankle", SHIN, (R_KNEE,), (R_ANKLE,),
                    _unit(0, -1, 0), _unit(0, -1, -0.4)),
}


@dataclass
class Pose:
    yaw: float                                   # degrees, ursina rotation_y convention
    joints: dict = field(default_factory=dict)   # joint name -> (3,) body-local metres
    from_image: bool = False                     # False when built from defaults/presets


# ---------------------------------------------------------------------------
# Frames: scene (x right, y up, z away from camera) <-> body-local
# ---------------------------------------------------------------------------

def to_scene(v, yaw):
    t = math.radians(yaw)
    c, s = math.cos(t), math.sin(t)
    return np.array([v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c])


def to_local(v, yaw):
    t = math.radians(yaw)
    c, s = math.cos(t), math.sin(t)
    return np.array([v[0] * c - v[2] * s, v[1], v[0] * s + v[2] * c])


# ---------------------------------------------------------------------------
# Building a skeleton from bone directions
# ---------------------------------------------------------------------------

def pose_from_directions(directions, yaw):
    """Skeleton from body-local unit directions per bone (missing bones use defaults)."""
    d = {name: np.asarray(directions.get(name, bone[5]), dtype=float) for name, bone in BONES.items()}
    j = {"pelvis": np.zeros(3)}
    j["neck"] = j["pelvis"] + d["spine"] * SPINE
    j["head"] = j["neck"] + d["head"] * NECK
    j["l_shoulder"] = j["neck"] + [-SHOULDER_HALF_WIDTH, -SHOULDER_DROP, 0]
    j["r_shoulder"] = j["neck"] + [SHOULDER_HALF_WIDTH, -SHOULDER_DROP, 0]
    j["l_hip"] = j["pelvis"] + [-HIP_HALF_WIDTH, 0, 0]
    j["r_hip"] = j["pelvis"] + [HIP_HALF_WIDTH, 0, 0]
    for name in ("l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm",
                 "l_thigh", "l_shin", "r_thigh", "r_shin"):
        parent, child, length = BONES[name][:3]
        j[child] = j[parent] + d[name] * length

    # Stand on the ground: lowest ankle at ankle height, ankles centred on the origin
    feet = (j["l_ankle"] + j["r_ankle"]) / 2
    shift = np.array([-feet[0], ANKLE_HEIGHT - min(j["l_ankle"][1], j["r_ankle"][1]), -feet[2]])
    return Pose(yaw=yaw, joints={k: v + shift for k, v in j.items()})


def default_pose(yaw):
    return pose_from_directions({}, yaw)


# ---------------------------------------------------------------------------
# Lifting 2D keypoints
# ---------------------------------------------------------------------------

def _point(kps, indices):
    """Mean image position of the confident keypoints among `indices`, or None."""
    pts = [kps[i, :2] for i in indices if kps[i, 2] >= KEYPOINT_CONF]
    return np.mean(pts, axis=0) if pts else None


def estimate_yaw(kps, px_per_m, fallback_yaw):
    # How wide the shoulders (or hips) look, and which way round they are
    for left, right, half in ((L_SHOULDER, R_SHOULDER, SHOULDER_HALF_WIDTH), (L_HIP, R_HIP, HIP_HALF_WIDTH)):
        if kps[left, 2] >= KEYPOINT_CONF and kps[right, 2] >= KEYPOINT_CONF:
            across = (kps[left, 0] - kps[right, 0]) / px_per_m
            break
    else:
        return fallback_yaw

    # Player's left axis in the scene is (-cos yaw, 0, sin yaw); its image-x part is what we see
    cos_yaw = float(np.clip(-across / (2 * half), -1, 1))
    sin_mag = math.sqrt(max(0.0, 1 - cos_yaw ** 2))

    # Turned toward the image's right or left? The nose sits ahead of the head's centre.
    side = 0
    nose = _point(kps, (NOSE,))
    centre = _point(kps, (L_EAR, R_EAR))
    if centre is None:
        centre = _point(kps, (L_SHOULDER, R_SHOULDER))
    if nose is not None and centre is not None and abs(nose[0] - centre[0]) > 0.03 * px_per_m:
        side = 1 if nose[0] > centre[0] else -1
    if side == 0:
        side = 1 if math.sin(math.radians(fallback_yaw)) >= 0 else -1

    return math.degrees(math.atan2(side * sin_mag, cos_yaw))


def _lift_bone(parent_px, child_px, length, px_per_m, yaw, preferred):
    """Body-local unit direction of one bone from its two image points."""
    v = np.array([child_px[0] - parent_px[0], -(child_px[1] - parent_px[1])]) / px_per_m
    seen = float(np.linalg.norm(v))
    if seen < 1e-6:
        depth = length
    elif seen >= length:
        v *= length / seen
        depth = 0.0
    else:
        depth = math.sqrt(length ** 2 - seen ** 2)
    # Toward or away from the camera: keep whichever looks more natural
    candidates = [to_local((v[0], v[1], dz), yaw) for dz in (depth, -depth)]
    best = max(candidates, key=lambda c: float(np.dot(c, preferred)))
    return best / np.linalg.norm(best)


def lift_pose(kps, box, fallback_yaw):
    """Pose for one player.

    kps: (17, 3) COCO keypoints [x, y, conf] in image pixels, or None.
    box: the player's detection box (x1, y1, x2, y2) in the same image.
    fallback_yaw: facing to use when it can't be read from the keypoints.
    """
    if kps is None:
        return default_pose(fallback_yaw)

    px_per_m = max(float(box[3] - box[1]), 1.0) / PLAYER_HEIGHT
    yaw = estimate_yaw(kps, px_per_m, fallback_yaw)

    directions = {}
    for name, (_, _, length, parent_idx, child_idx, _, preferred) in BONES.items():
        parent_px, child_px = _point(kps, parent_idx), _point(kps, child_idx)
        # Spine/neck need both ends; a single side is fine for limbs
        if parent_px is not None and child_px is not None:
            directions[name] = _lift_bone(parent_px, child_px, length, px_per_m, yaw, preferred)

    pose = pose_from_directions(directions, yaw)
    pose.from_image = bool(directions)
    return pose


# ---------------------------------------------------------------------------
# Presets for --demo
# ---------------------------------------------------------------------------

PRESETS = {
    "standing": {},
    "running": {
        "spine": _unit(0, 1, 0.25),
        "l_thigh": _unit(0, -0.8, 0.6), "l_shin": _unit(0, -1, -0.15),
        "r_thigh": _unit(0, -0.9, -0.4), "r_shin": _unit(0, -0.45, -0.9),
        "l_upper_arm": _unit(-0.1, -0.9, -0.45), "l_forearm": _unit(0, -0.2, 1),
        "r_upper_arm": _unit(0.1, -0.85, 0.5), "r_forearm": _unit(0, 0.4, 0.9),
    },
    "kicking": {
        "spine": _unit(0, 1, -0.2),
        "r_thigh": _unit(0, -0.35, 0.95), "r_shin": _unit(0, -0.5, 0.85),
        "l_thigh": _unit(0, -1, -0.05), "l_shin": _unit(0, -1, 0.05),
        "l_upper_arm": _unit(-0.95, -0.3, 0.1), "l_forearm": _unit(-0.8, -0.2, 0.5),
        "r_upper_arm": _unit(0.6, -0.7, -0.4), "r_forearm": _unit(0.3, -0.6, -0.7),
    },
}


def preset_pose(name, yaw):
    return pose_from_directions(PRESETS[name], yaw)
