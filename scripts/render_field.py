"""Interactive 3D reconstruction of a soccer frame.

Pipeline: image -> keypoints -> homography -> player positions on the bird's-eye
field (player_homography.py) -> humanoids spawned on a full-size 3D pitch.

Usage (from anywhere):
    python scripts/render_field.py [image_path]
    python scripts/render_field.py --demo        # random players, no models loaded
    python scripts/render_field.py --pose        # also estimate player poses (off by default)
    python scripts/render_field.py --tracks [tracks.json]   # play a tracks file (default: tracks/demo_tracks.json,
                                                            # made by scripts/make_demo_tracks.py)

Controls:
    Right mouse drag  orbit            Middle mouse drag  pan
    Mouse wheel       zoom             W/A/S/D  move      Q/E  down/up
    Shift             move faster      1-4  camera presets    R  reset    Esc  quit
    B                 follow the ball (any move key/pan stops following)
    Double-click a player   stand at their eyes (right drag looks all around, Esc or 1-4/R to leave)

Playback controls:
    Space  play/pause      Left/Right  step a frame (paused) or skip 5 s (playing)
    [ ]    slower/faster   Home  back to start      drag the bar to scrub
"""
import math
import os
import random
import sys

import numpy as np

# torch must be imported before ursina/panda3d: loading Panda3D's DLLs first makes
# torch's c10.dll fail to initialise (WinError 1114).
try:
    import torch  # noqa: F401
except (ImportError, OSError):
    pass  # only needed for the detection pipeline, not --demo

from panda3d.core import LPoint3f, LVector3f
from ursina import (
    AmbientLight, Button, Entity, DirectionalLight, Mesh, Sky, Slider, Text, Ursina, Vec3,
    application, camera, clamp, color, held_keys, lerp, mouse, time, window,
)

import pose_lift
import tracks as tracks_io

# Pose estimation (player_homography.estimate_poses + pose_lift) is off for now:
# players in the dataset images are only ~20-50 px tall, too small for reliable
# keypoints. When off, every player is drawn standing, facing their team's
# attacking direction. Turn it on here or with --pose.
ENABLE_POSE_ESTIMATION = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IMAGE = os.path.join(PROJECT_ROOT, "dataset", "images", "2e57b9_5_7.png")

# FIFA / IFAB dimensions in metres. x runs along the pitch, z across it.
L, W = 105.0, 68.0
LINE_W = 0.12
PENALTY_DEPTH, PENALTY_WIDTH = 16.5, 40.32
GOAL_AREA_DEPTH, GOAL_AREA_WIDTH = 5.5, 18.32
PENALTY_SPOT = 11.0
CIRCLE_R = 9.15
CORNER_R = 1.0
GOAL_WIDTH, GOAL_HEIGHT, GOAL_DEPTH = 7.32, 2.44, 2.0
BALL_DIAMETER = 0.22

GRASS_LIGHT = color.rgb32(52, 140, 52)
GRASS_DARK = color.rgb32(44, 124, 44)
TEAM_COLORS = {0: color.rgb32(30, 70, 220), 1: color.rgb32(220, 40, 40),   # matches player_homography overlay
               2: color.rgb32(25, 25, 25)}                                  # referee
DEFAULT_TRACKS = os.path.join(PROJECT_ROOT, "tracks", "demo_tracks.json")


# ---------------------------------------------------------------------------
# Player positions from player_homography.py
# ---------------------------------------------------------------------------

def image_to_pitch(points):
    """Map the homography's output (metres, y pointing down the bird's-eye map) to scene (x, z)."""
    return np.stack([points[:, 0], -points[:, 1]], axis=1)  # map y points down, scene z points up-field


def compute_player_positions(image_path, estimate_poses=None):
    """Run the player_homography pipeline.

    Returns (N, 2) player pitch coords in metres, (N,) team ids, the ball's
    (x, z) in metres (None when no ball was detected), and N pose_lift.Pose.
    """
    os.chdir(PROJECT_ROOT)  # SAM() looks for sam_b.pt relative to the cwd
    import cv2
    import player_homography as ph

    # Same steps as ph.detect_keypoints, minus its result.show() popup.
    result = ph.keypoint_detector(image_path)[0].cpu()
    if result.keypoints is None or len(result.keypoints) == 0:
        raise RuntimeError("No pitch detected in the image")
    valid = result.keypoints.conf.numpy()[0] >= 0.75
    if valid.sum() < 4:
        raise RuntimeError(f"Only {int(valid.sum())} confident keypoints; a homography needs at least 4")

    h, _ = ph.get_homography(result.keypoints.xy.numpy()[0][valid], valid)
    if h is None:
        raise RuntimeError("Homography estimation failed")

    players, balls, _ = ph.detect_players(image_path)
    if len(players) == 0:
        raise RuntimeError("No players detected in the image")

    masks = None
    if len(players) >= 2:
        masks = ph.segment_players(image_path, players)
        teams = ph.detect_teams(image_path, masks)
    else:
        teams = np.zeros(len(players), dtype=int)

    if estimate_poses is None:
        estimate_poses = ENABLE_POSE_ESTIMATION
    if estimate_poses:
        keypoints = ph.estimate_poses(image_path, players, masks)
        poses = [pose_lift.lift_pose(kps, box, team_facing(team)) for kps, box, team in zip(keypoints, players, teams)]
        print(f"Poses read from the image for {sum(p.from_image for p in poses)}/{len(poses)} players "
              f"(the rest use a standing pose)")
    else:
        poses = [pose_lift.default_pose(team_facing(team)) for team in teams]

    feet = np.array([ph.get_player_coords(p.tolist()) for p in players], dtype=np.float32).reshape(-1, 1, 2)
    on_field = cv2.perspectiveTransform(feet, h).reshape(-1, 2)

    ball = ph.get_ball_position(balls, h)
    if ball is not None:
        ball = image_to_pitch(ball.reshape(1, 2))[0]
        print(f"Ball at x={ball[0]:.1f} m, z={ball[1]:.1f} m")
    else:
        print("No ball detected in the image")
    return image_to_pitch(on_field), np.asarray(teams), ball, poses


def demo_positions(n=22, posed=None):
    """Random players; with poses on they cycle through pose_lift's presets, otherwise they stand."""
    posed = ENABLE_POSE_ESTIMATION if posed is None else posed
    rng = np.random.default_rng(0)
    pos = np.stack([rng.uniform(-L / 2 + 3, L / 2 - 3, n), rng.uniform(-W / 2 + 3, W / 2 - 3, n)], axis=1)
    ball = np.array([rng.uniform(-L / 4, L / 4), rng.uniform(-W / 4, W / 4)])
    teams = np.arange(n) % 2
    presets = list(pose_lift.PRESETS) if posed else ["standing"]
    poses = [pose_lift.preset_pose(presets[i % len(presets)], team_facing(t) + (rng.uniform(-40, 40) if posed else 0))
             for i, t in enumerate(teams)]
    return pos, teams, ball, poses


# ---------------------------------------------------------------------------
# Pitch
# ---------------------------------------------------------------------------

def _rect(x0, z0, x1, z1):
    """Line segment as a LINE_W-wide rectangle, extended half a width at both ends so corners close."""
    d = np.array([x1 - x0, z1 - z0], dtype=float)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]]) * LINE_W / 2
    a = np.array([x0, z0]) - d * LINE_W / 2
    b = np.array([x1, z1]) + d * LINE_W / 2
    return [a + n, a - n, b - n, b + n]


def _arc(cx, cz, r, a0, a1, steps=48):
    """Arc ribbon from angle a0 to a1 (degrees); returns quads."""
    angles = np.radians(np.linspace(a0, a1, steps + 1))
    inner, outer = r - LINE_W / 2, r + LINE_W / 2
    pts = [(np.array([cx + np.cos(t) * inner, cz + np.sin(t) * inner]),
            np.array([cx + np.cos(t) * outer, cz + np.sin(t) * outer])) for t in angles]
    return [[i0, o0, o1, i1] for (i0, o0), (i1, o1) in zip(pts[:-1], pts[1:])]


def _quads_to_mesh(quads, y):
    verts, tris = [], []
    for q in quads:
        base = len(verts)
        verts += [Vec3(p[0], y, p[1]) for p in q]
        tris.append((base, base + 1, base + 2, base + 3))
    return Mesh(vertices=verts, triangles=tris, mode='triangle')


def pitch_markings():
    quads = []
    hl, hw = L / 2, W / 2

    # Touchlines, goal lines, halfway line
    quads += [_rect(-hl, -hw, hl, -hw), _rect(-hl, hw, hl, hw),
              _rect(-hl, -hw, -hl, hw), _rect(hl, -hw, hl, hw),
              _rect(0, -hw, 0, hw)]

    # Centre circle and centre mark
    quads += _arc(0, 0, CIRCLE_R, 0, 360, steps=96)
    quads += _arc(0, 0, 0.1, 0, 360, steps=16) + _arc(0, 0, 0.2, 0, 360, steps=16)

    for s in (-1, 1):
        gx = s * hl
        # Penalty area and goal area
        for depth, width in ((PENALTY_DEPTH, PENALTY_WIDTH), (GOAL_AREA_DEPTH, GOAL_AREA_WIDTH)):
            fx, half = gx - s * depth, width / 2
            quads += [_rect(fx, -half, fx, half), _rect(gx, -half, fx, -half), _rect(gx, half, fx, half)]

        # Penalty mark and the part of the penalty arc outside the box
        px = gx - s * PENALTY_SPOT
        quads += _arc(px, 0, 0.1, 0, 360, steps=16) + _arc(px, 0, 0.2, 0, 360, steps=16)
        theta = math.degrees(math.acos((PENALTY_DEPTH - PENALTY_SPOT) / CIRCLE_R))
        centre = 180 if s > 0 else 0  # arc bulges towards the middle of the pitch
        quads += _arc(px, 0, CIRCLE_R, centre - theta, centre + theta, steps=32)

        # Corner arcs
        for sz in (-1, 1):
            start = {(1, 1): 180, (1, -1): 90, (-1, 1): 270, (-1, -1): 0}[(s, sz)]
            quads += _arc(gx, sz * hw, CORNER_R, start, start + 90, steps=12)

    return Entity(model=_quads_to_mesh(quads, 0.03), color=color.white,
                  unlit=True, double_sided=True)


def build_goal(side):
    gx = side * L / 2
    hw = GOAL_WIDTH / 2
    back = gx + side * GOAL_DEPTH
    post = color.white
    for z in (-hw, hw):
        Entity(model='cube', position=(gx, GOAL_HEIGHT / 2, z), scale=(0.12, GOAL_HEIGHT, 0.12), color=post)
        Entity(model='cube', position=((gx + back) / 2, 0.01 + 0.0, z), scale=(GOAL_DEPTH, 0.02, 0.05), color=post)
    Entity(model='cube', position=(gx, GOAL_HEIGHT, 0), scale=(0.12, 0.12, GOAL_WIDTH + 0.12), color=post)

    verts = [
        Vec3(back, 0, -hw), Vec3(back, 0, hw), Vec3(back, GOAL_HEIGHT, hw), Vec3(back, GOAL_HEIGHT, -hw),      # back
        Vec3(gx, 0, -hw), Vec3(back, 0, -hw), Vec3(back, GOAL_HEIGHT, -hw), Vec3(gx, GOAL_HEIGHT, -hw),        # side
        Vec3(gx, 0, hw), Vec3(back, 0, hw), Vec3(back, GOAL_HEIGHT, hw), Vec3(gx, GOAL_HEIGHT, hw),            # side
        Vec3(gx, GOAL_HEIGHT, -hw), Vec3(back, GOAL_HEIGHT, -hw), Vec3(back, GOAL_HEIGHT, hw), Vec3(gx, GOAL_HEIGHT, hw),  # roof
    ]
    tris = [(i, i + 1, i + 2, i + 3) for i in range(0, len(verts), 4)]
    Entity(model=Mesh(vertices=verts, triangles=tris, mode='triangle'), color=color.rgba32(255, 255, 255, 60),
           double_sided=True, unlit=True)


def build_pitch():
    # Mowing stripes across the playing surface, plus a darker run-off area around it
    Entity(model='plane', position=(0, -0.02, 0), scale=(L + 24, 1, W + 24), color=color.rgb32(34, 100, 34),
           unlit=True)
    n_stripes = 21
    stripe = L / n_stripes
    for i in range(n_stripes):
        Entity(model='plane', position=(-L / 2 + stripe * (i + 0.5), 0, 0), scale=(stripe, 1, W),
               color=GRASS_LIGHT if i % 2 == 0 else GRASS_DARK, unlit=True)

    pitch_markings()
    build_goal(-1)
    build_goal(1)

    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = sx * L / 2, sz * W / 2
            Entity(model='cube', position=(x, 0.75, z), scale=(0.05, 1.5, 0.05), color=color.white)
            Entity(model='cube', position=(x - sx * 0.15, 1.35, z), scale=(0.3, 0.25, 0.02), color=color.yellow)


# ---------------------------------------------------------------------------
# Humanoids
# ---------------------------------------------------------------------------

def team_facing(team):
    """Default facing when a pose can't tell us: team 0 attacks +x, team 1 attacks -x."""
    return 90 if int(team) == 0 else -90


class Humanoid(Entity):
    """Blocky ~1.8 m player built as a skeleton, so every limb can be posed.

    The root sits on the ground at the player's feet and turns with the pose's yaw.
    Each body part hangs off a pivot placed at its parent joint and aimed at its
    child joint, so calling set_pose() with new joint positions moves everything.
    Joint positions are body-local metres: +x = player's right, +y up, +z forward.
    """

    def __init__(self, x, z, kit, pose, skin=None, height=1.0):
        super().__init__(position=(x, 0, z), rotation_y=pose.yaw, scale=height)
        skin = skin or color.rgb32(224, 180, 146)
        self.segments = []   # (pivot, [(piece, start, end)], parent joint, child joint)

        # (parent joint, child joint, [(colour, thickness x, thickness y, start, end)])
        # start/end are fractions along the bone, so one bone can carry e.g. shorts + bare leg.
        layout = [
            ("pelvis", "neck", [(kit, 0.44, 0.23, -0.08, 1.04)]),                          # torso
            ("neck", "head", [(skin, 0.1, 0.1, 0.0, 0.45)]),                                # neck
        ]
        for side in ("l", "r"):
            layout += [
                (f"{side}_shoulder", f"{side}_elbow", [(kit, 0.12, 0.12, -0.15, 0.45),     # sleeve
                                                      (skin, 0.085, 0.085, 0.45, 1.0)]),
                (f"{side}_elbow", f"{side}_wrist", [(skin, 0.08, 0.08, 0.0, 1.05)]),       # forearm
                (f"{side}_hip", f"{side}_knee", [(color.white, 0.18, 0.18, -0.1, 0.5),     # shorts
                                                (skin, 0.12, 0.12, 0.5, 1.0)]),
                (f"{side}_knee", f"{side}_ankle", [(kit, 0.11, 0.11, 0.0, 1.0)]),          # sock
            ]

        for parent, child, pieces in layout:
            pivot = Entity(parent=self)
            parts = []
            for col, tx, ty, start, end in pieces:
                parts.append((Entity(parent=pivot, model='cube', color=col, scale=(tx, ty, 1)), start, end))
            self.segments.append((pivot, parts, parent, child))

        # Hips (keeps the shorts joined up), head and boots are placed rather than aimed
        self.hips = Entity(parent=self, model='cube', color=color.white, scale=(0.38, 0.2, 0.2))
        self.head = Entity(parent=self)
        Entity(parent=self.head, model='sphere', scale=(0.24, 0.26, 0.24), color=skin)
        Entity(parent=self.head, model='sphere', position=(0, 0.07, -0.02), scale=(0.26, 0.17, 0.26),
               color=color.rgb32(50, 35, 25))                                                   # hair
        Entity(parent=self.head, model='cube', position=(0, -0.02, 0.12), scale=(0.04, 0.05, 0.04),
               color=skin)                                                                      # nose, shows facing
        self.boots = {side: Entity(parent=self, model='cube', color=color.black, scale=(0.12, 0.08, 0.28))
                      for side in ("l", "r")}

        # Invisible click target, a bit larger than the body so distant players are easy to hit.
        # Its on_double_click is set by build_scene once the camera exists.
        self.hitbox = Entity(parent=self, model='cube', collider='box', visible=False,
                             position=(0, 1.0, 0), scale=(1.0, 2.1, 1.0))

        self.set_pose(pose)

    def eye_position(self):
        """World position of the player's eyes: front of the head, slightly above its centre."""
        return self.head.world_position + self.forward * 0.11 * self.scale_y + Vec3(0, 0.03, 0) * self.scale_y

    def set_pose(self, pose):
        self.rotation_y = pose.yaw
        j = {name: Vec3(*map(float, p)) for name, p in pose.joints.items()}

        for pivot, parts, parent, child in self.segments:
            start, end = j[parent], j[child]
            bone = end - start
            length = bone.length()
            pivot.position = start
            if length < 1e-6:
                continue
            # Aim the pivot's +z down the bone. Keeping its +y towards the player's front
            # stops the torso and limbs from rolling (falls back to "up" for bones pointing forward).
            up = Vec3(0, 0, 1) if abs(bone.normalized().z) < 0.95 else Vec3(0, 1, 0)
            pivot.lookAt(self, LPoint3f(*end), LVector3f(*up))
            for piece, a, b in parts:
                piece.z = length * (a + b) / 2
                piece.scale_z = length * (b - a)

        self.hips.position = j["pelvis"] + Vec3(0, -0.02, 0)
        self.head.position = j["head"]
        for side, boot in self.boots.items():
            boot.position = j[f"{side}_ankle"] + Vec3(0, -0.04, 0.05)


def spawn_players(positions, teams, poses=None):
    skins = [color.rgb32(224, 180, 146), color.rgb32(198, 134, 96), color.rgb32(141, 85, 54), color.rgb32(240, 200, 170)]
    rng = random.Random(1)
    players = []
    for i, ((x, z), team) in enumerate(zip(positions, teams)):
        pose = poses[i] if poses is not None else pose_lift.default_pose(team_facing(team))
        players.append(Humanoid(float(x), float(z), TEAM_COLORS.get(int(team), color.gray), pose,
                                skin=rng.choice(skins), height=rng.uniform(0.95, 1.06)))
    return players


class Ball(Entity):
    """Regulation-size ball with a soft shadow on the grass so it reads from a distance.

    The root sits on the ground under the ball; place() moves it and sets its height.
    """

    def __init__(self, x=0.0, z=0.0, height=0.0):
        super().__init__()
        self.shadow = Entity(parent=self, model='circle', position=(0.05, 0.035, -0.04), rotation_x=90,
                             color=color.rgba32(0, 0, 0, 90), unlit=True, double_sided=True)
        self.sphere = Entity(parent=self, model='sphere', scale=BALL_DIAMETER, color=color.white)
        # A few dark panels so the ball looks like a football rather than a white dot
        for direction in ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0.6, 0.6, 0.6)):
            d = Vec3(*direction).normalized() * 0.47
            Entity(parent=self.sphere, model='sphere', position=d, scale=0.28, color=color.rgb32(25, 25, 25))
        self.place(x, z, height)

    def place(self, x, z, height=0.0):
        self.position = (x, 0, z)
        self.sphere.y = BALL_DIAMETER / 2 + height
        # The shadow shrinks as the ball rises, so lofted balls are easy to read
        self.shadow.scale = BALL_DIAMETER * 1.2 / (1 + 0.3 * height)


def create_ball(x, z):
    return Ball(x, z)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class FlyOrbitCamera(Entity):
    """Orbit/pan/zoom camera that can also fly around with WASD + Q/E.

    The rig sits at the focus point; the camera hangs `distance` metres behind it.
    """
    PRESETS = {
        '1': ((0, 0, -4), 0, 38, 95),       # broadcast, from the main stand
        '2': ((0, 0, 0), 0, 89, 120),       # top-down
        '3': ((-L / 2, 1, 0), 90, 18, 35),  # behind the left goal
        '4': ((0, 0, 0), 180, 25, 80),      # opposite touchline
    }

    FIRST_PERSON_PITCH = 6          # degrees; players look slightly down at the pitch
    FIRST_PERSON_FOV = 75

    def __init__(self, ball=None):
        """`ball`: (x, z) of a fixed ball, a Ball entity to follow, or None."""
        super().__init__(name='fly_orbit_camera')
        self.ball = ball
        self.follow_ball = False        # B: keep the camera centred on the (moving) ball
        self.first_person = None        # Humanoid whose eyes we're looking through
        self.look_yaw = self.look_pitch = 0
        self.first_person_hint = Text(text='', origin=(0, 0), position=(0, -0.37), scale=0.9,
                                      background=True, enabled=False)
        camera.parent = self
        camera.position = (0, 0, 0)
        camera.rotation = (0, 0, 0)
        camera.clip_plane_near = 0.3
        camera.clip_plane_far = 1500
        camera.fov = 60
        self.rotation_speed = 200
        self.distance = self.target_distance = 95
        self.apply_preset('1')

    def ball_xz(self):
        """Where the ball is now, or None if there's no visible ball."""
        if isinstance(self.ball, Entity):
            return (self.ball.x, self.ball.z) if self.ball.enabled else None
        return self.ball

    def enter_first_person(self, player):
        self.exit_first_person()
        self.follow_ball = False
        self.first_person = player
        player.head.visible = False       # otherwise we'd be looking at the inside of the head
        self.look_yaw, self.look_pitch = 0, self.FIRST_PERSON_PITCH
        camera.clip_plane_near = 0.05
        camera.fov = self.FIRST_PERSON_FOV
        self.first_person_hint.text = 'Player view  -  right drag to look all around, Esc to leave'
        self.first_person_hint.enabled = True

    def exit_first_person(self):
        if self.first_person is None:
            return
        self.first_person.head.visible = True
        self.first_person = None
        camera.clip_plane_near = 0.3
        camera.fov = 60
        self.first_person_hint.enabled = False

    def apply_preset(self, key):
        self.exit_first_person()
        self.follow_ball = False
        pos, yaw, pitch, dist = self.PRESETS[key]
        self.position = Vec3(*pos)
        self.rotation_y, self.rotation_x = yaw, pitch
        self.distance = self.target_distance = dist

    def input(self, key):
        if self.first_person is not None:
            if key == 'escape':
                self.exit_first_person()
                self.apply_preset('1')
            elif key in self.PRESETS or key == 'r':
                self.apply_preset('1' if key == 'r' else key)
            return

        if key == 'scroll up':
            self.target_distance *= 0.88
        elif key == 'scroll down':
            self.target_distance /= 0.88
        elif key in self.PRESETS:
            self.apply_preset(key)
        elif key == 'r':
            self.apply_preset('1')
        elif key == 'b' and self.ball_xz() is not None:
            bx, bz = self.ball_xz()
            self.position = Vec3(bx, 0, bz)
            self.rotation_x = 25
            self.target_distance = 10
            self.follow_ball = True
        elif key == 'escape':
            application.quit()
        self.target_distance = clamp(self.target_distance, 2, 300)

    def update(self):
        if self.first_person is not None:
            # Position stays locked to the player's eyes; looking around is unrestricted
            # (full turn, straight up to straight down), not limited to what a neck can do.
            if held_keys['right mouse']:
                self.look_yaw = (self.look_yaw + mouse.velocity[0] * self.rotation_speed) % 360
                self.look_pitch = clamp(self.look_pitch - mouse.velocity[1] * self.rotation_speed, -89, 89)
            player = self.first_person
            if player.enabled:
                self.position = player.eye_position()
                self.rotation_y = player.world_rotation_y + self.look_yaw
                self.first_person_hint.text = 'Player view  -  right drag to look all around, Esc to leave'
            else:
                # Their track has a gap (e.g. off camera): hold the last view until they're back
                self.rotation_y = player.world_rotation_y + self.look_yaw
                self.first_person_hint.text = 'Player out of view  -  holding their last position'
            self.rotation_x = self.look_pitch
            camera.z = 0
            return

        if held_keys['right mouse']:
            self.rotation_y += mouse.velocity[0] * self.rotation_speed
            self.rotation_x = clamp(self.rotation_x - mouse.velocity[1] * self.rotation_speed, 2, 89)

        yaw = math.radians(self.rotation_y)
        forward = Vec3(math.sin(yaw), 0, math.cos(yaw))
        right = Vec3(math.cos(yaw), 0, -math.sin(yaw))

        if mouse.middle:
            self.follow_ball = False
            k = self.distance * 0.9
            self.position -= right * mouse.velocity[0] * k
            self.position -= forward * mouse.velocity[1] * k

        speed = max(8, self.distance * 0.5) * (3 if held_keys['shift'] else 1)
        move = (forward * (held_keys['w'] - held_keys['s'])
                + right * (held_keys['d'] - held_keys['a'])
                + Vec3(0, held_keys['e'] - held_keys['q'], 0))
        if move.length() > 0:
            self.follow_ball = False
        self.position += move * speed * time.dt

        ball = self.ball_xz() if self.follow_ball else None
        if ball is not None:
            target = Vec3(ball[0], self.y, ball[1])
            self.position = lerp(self.position, target, min(1, time.dt * 6))
        self.position = Vec3(clamp(self.x, -L, L), clamp(self.y, 0, 80), clamp(self.z, -W, W))

        self.distance = lerp(self.distance, self.target_distance, min(1, time.dt * 10))
        camera.z = -self.distance


# ---------------------------------------------------------------------------
# Playback of a tracks file
# ---------------------------------------------------------------------------

def _angle_lerp(a, b, t):
    """Interpolate between two angles (degrees) the short way round."""
    d = (b - a + 180) % 360 - 180
    return a + d * t


class Playback(Entity):
    """Plays a tracks file: moves players and the ball over time, with play/pause,
    a scrub bar, frame stepping and playback speed. The camera stays fully usable
    (orbit, fly, follow the ball, player view) whether playing or paused."""

    SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
    TURN_RATE = 8.0           # how quickly players turn to face their running direction

    def __init__(self, tracks, players, ball):
        super().__init__(name='playback')
        self.tracks = tracks
        self.players = players            # list of (Track, Humanoid)
        self.ball = ball                  # Ball or None
        self.current = 0.0                # seconds
        self.playing = True
        self.speed_index = self.SPEEDS.index(1.0)

        y = -0.455
        self.play_button = Button(text='Pause', position=(-0.66, y), scale=(0.11, 0.045), text_size=0.8,
                                  on_click=self.toggle)
        self.scrubber = Slider(0, max(tracks.duration, 1e-3), default=0, dynamic=True, position=(-0.58, y),
                               scale_x=2.1, on_value_changed=self._scrubbed)
        self.scrubber.knob.text_entity.visible = False
        self.readout = Text(text='', position=(0.53, y), origin=(-0.5, 0), scale=0.85, background=True)
        self.apply(snap=True)

    # --- controls ---------------------------------------------------------
    @property
    def speed(self):
        return self.SPEEDS[self.speed_index]

    def toggle(self):
        if not self.playing and self.current >= self.tracks.duration:
            self.current = 0.0            # play again from the start once finished
        self.playing = not self.playing
        self.play_button.text = 'Pause' if self.playing else 'Play'

    def seek(self, seconds):
        self.current = clamp(seconds, 0, self.tracks.duration)
        self.apply(snap=True)

    def _scrubbed(self):
        self.seek(self.scrubber.value)

    def input(self, key):
        frame = 1 / self.tracks.fps
        if key == 'space':
            self.toggle()
        elif key in ('right arrow', 'right arrow hold'):
            self.seek(self.current + (frame if not self.playing else 5))
        elif key in ('left arrow', 'left arrow hold'):
            self.seek(self.current - (frame if not self.playing else 5))
        elif key == ']':
            self.speed_index = min(self.speed_index + 1, len(self.SPEEDS) - 1)
        elif key == '[':
            self.speed_index = max(self.speed_index - 1, 0)
        elif key == 'home':
            self.seek(0)

    # --- per frame --------------------------------------------------------
    def update(self):
        if self.playing and not self.scrubber.knob.dragging:
            self.current += time.dt * self.speed
            if self.current >= self.tracks.duration:
                self.current = self.tracks.duration
                self.toggle()             # stop at the end
            self.apply(snap=False)
        if not self.scrubber.knob.dragging:
            self.scrubber.value_setter(self.current, call_on_value_changed=False)
        self._update_readout()

    def apply(self, snap):
        """Put everything where it is at self.current. snap=True skips turn smoothing (seeking)."""
        t = self.current
        turn = 1.0 if snap else min(1.0, time.dt * self.speed * self.TURN_RATE)
        for track, body in self.players:
            state = self.tracks.player_state(track, t)
            if state is None:
                body.enabled = False
                continue
            body.enabled = True
            x, z, yaw = state
            body.x, body.z = x, z
            if yaw is not None:
                body.rotation_y = _angle_lerp(body.rotation_y, yaw, turn)

        if self.ball is not None:
            state = self.tracks.ball_state(t)
            self.ball.enabled = state is not None
            if state is not None:
                self.ball.place(*state)

    def _update_readout(self):
        frame = int(round(self.tracks.frame_at(self.current)))
        fmt = lambda s: f"{int(s // 60)}:{s % 60:04.1f}"
        self.readout.text = (f"{fmt(self.current)} / {fmt(self.tracks.duration)}   "
                             f"frame {frame}/{self.tracks.num_frames - 1}   {self.speed:g}x")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_environment():
    Sky()
    build_pitch()
    DirectionalLight(shadows=False).look_at(Vec3(0.4, -1, 0.3))
    AmbientLight(color=color.rgba32(140, 140, 140, 255))


def show_controls(extra=''):
    controls = __doc__.split('Controls:')[1].split('Playback')[0].strip()
    Text(text=controls + extra, position=window.top_left, origin=(-0.5, 0.5), scale=0.8, background=True)


def make_double_clickable(players, cam):
    for player in players:
        player.hitbox.on_double_click = lambda p=player: cam.enter_first_person(p)


def build_scene(positions, teams, ball=None, poses=None):
    build_environment()
    players = spawn_players(positions, teams, poses)
    if ball is not None:
        create_ball(float(ball[0]), float(ball[1]))
    cam = FlyOrbitCamera(ball)
    make_double_clickable(players, cam)
    show_controls()
    return cam


def build_playback_scene(tracks):
    """Scene for a tracks file: one humanoid per track, the ball, and playback controls."""
    build_environment()
    skins = [color.rgb32(224, 180, 146), color.rgb32(198, 134, 96), color.rgb32(141, 85, 54), color.rgb32(240, 200, 170)]
    rng = random.Random(1)
    players = []
    for track in tracks.players:
        body = Humanoid(float(track.x[0]) if len(track.x) else 0.0, float(track.z[0]) if len(track.z) else 0.0,
                        TEAM_COLORS.get(track.team, color.gray), pose_lift.default_pose(team_facing(track.team)),
                        skin=rng.choice(skins), height=rng.uniform(0.95, 1.06))
        players.append((track, body))
    ball = Ball() if tracks.ball is not None else None

    playback = Playback(tracks, players, ball)
    cam = FlyOrbitCamera(ball)
    make_double_clickable([body for _, body in players], cam)
    show_controls('\n' + __doc__.split('Playback controls:')[1].split('"""')[0].strip())
    return cam, playback


def main(argv):
    demo = '--demo' in argv
    paths = [a for a in argv if not a.startswith('--')]

    if '--tracks' in argv:
        path = paths[0] if paths else DEFAULT_TRACKS
        if not os.path.exists(path):
            hint = " Create the demo file with: python scripts/make_demo_tracks.py" if path == DEFAULT_TRACKS else ""
            raise SystemExit(f"Tracks file not found: {path}.{hint}")
        tracks = tracks_io.load_tracks(path)
        print(f"Playing {len(tracks.players)} player tracks, {tracks.duration:.1f} s at {tracks.fps:g} fps "
              f"({tracks.source or path})")
        app = Ursina(title="Soccer 3D Reconstruction", borderless=False)
        window.color = color.rgb32(30, 30, 30)
        build_playback_scene(tracks)
        app.run()
        return

    image_path = paths[0] if paths else DEFAULT_IMAGE

    # Compute positions before opening the window so model errors show up in the console
    posed = ENABLE_POSE_ESTIMATION or '--pose' in argv
    positions, teams, ball, poses = demo_positions(posed=posed) if demo else compute_player_positions(image_path, posed)
    print(f"Spawning {len(positions)} players" + (" and the ball" if ball is not None else ""))

    app = Ursina(title="Soccer 3D Reconstruction", borderless=False)
    window.color = color.rgb32(30, 30, 30)
    build_scene(positions, teams, ball, poses)
    app.run()


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main(sys.argv[1:])
