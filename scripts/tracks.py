"""Tracks file: players and ball over time, in pitch metres, for 3D playback.

This is the hand-off between the (future) video processing step and the renderer.
The renderer only reads this file, so playback never loads the detection models.

File format (JSON):
{
  "fps": 25,
  "num_frames": 750,
  "source": "free text, e.g. the video it came from",
  "players": [
    {"id": 7, "team": 0,              # team 0/1; 2 = referee
     "frames": [0, 1, 2, 5, ...],     # frames where this player was seen (ascending)
     "x": [...], "z": [...]}          # pitch metres at those frames
  ],
  "ball": {"frames": [...], "x": [...], "z": [...], "y": [...]}   # y (height) optional
}

Pitch coordinates match render_field: origin at the centre spot, x along the pitch
(goal lines at +-52.5), z across it (touchlines at +-34), metres.

Between two samples of a track positions are interpolated linearly. A gap longer
than MAX_GAP_SECONDS is treated as "not visible" rather than bridged, and a track
is not shown before its first or after its last frame.
"""
from dataclasses import dataclass
import json
import math

import numpy as np

MAX_GAP_SECONDS = 1.0          # longer gaps than this are not interpolated across
FACING_WINDOW_SECONDS = 0.2    # velocity for facing is measured over +- this
MIN_FACING_SPEED = 0.6         # m/s; slower than this keeps the previous facing


@dataclass
class Track:
    id: int
    team: int
    frames: np.ndarray     # (K,) float frame numbers, ascending
    x: np.ndarray          # (K,)
    z: np.ndarray          # (K,)
    y: np.ndarray = None   # (K,) height, ball only

    def sample(self, frame, max_gap):
        """Interpolated (x, z, y) at a (fractional) frame, or None if not visible then.

        Each sample counts for its whole frame (half a frame either side), so a track
        seen in a single frame is shown for that frame's duration, not just an instant."""
        f = self.frames
        if len(f) == 0 or frame < f[0] - 0.5 or frame > f[-1] + 0.5:
            return None
        frame = min(max(frame, f[0]), f[-1])
        i = int(np.searchsorted(f, frame, side='right'))
        if 0 < i < len(f) and f[i] - f[i - 1] > max_gap:
            return None
        x = float(np.interp(frame, f, self.x))
        z = float(np.interp(frame, f, self.z))
        y = float(np.interp(frame, f, self.y)) if self.y is not None else 0.0
        return x, z, y

    def velocity(self, frame, fps, max_gap):
        """(vx, vz) in m/s around a frame, or None when it can't be measured."""
        half = FACING_WINDOW_SECONDS * fps
        a = self.sample(max(frame - half, self.frames[0]), max_gap)
        b = self.sample(min(frame + half, self.frames[-1]), max_gap)
        if a is None or b is None:
            return None
        dt = (min(frame + half, self.frames[-1]) - max(frame - half, self.frames[0])) / fps
        if dt <= 0:
            return None
        return (b[0] - a[0]) / dt, (b[1] - a[1]) / dt


class Tracks:
    def __init__(self, fps, num_frames, players, ball=None, source=""):
        self.fps = float(fps)
        self.num_frames = int(num_frames)
        self.players = players          # list[Track]
        self.ball = ball                # Track or None
        self.source = source
        self.max_gap = MAX_GAP_SECONDS * self.fps

    @property
    def duration(self):
        """Seconds from the first to the last frame."""
        return max(self.num_frames - 1, 0) / self.fps

    def frame_at(self, seconds):
        return min(max(seconds * self.fps, 0.0), self.num_frames - 1)

    def player_state(self, track, seconds):
        """(x, z, facing yaw in degrees or None) for one player, or None if not visible."""
        frame = self.frame_at(seconds)
        pos = track.sample(frame, self.max_gap)
        if pos is None:
            return None
        v = track.velocity(frame, self.fps, self.max_gap)
        yaw = None
        if v is not None and math.hypot(*v) >= MIN_FACING_SPEED:
            # ursina rotation_y: 0 faces +z, 90 faces +x
            yaw = math.degrees(math.atan2(v[0], v[1]))
        return pos[0], pos[1], yaw

    def ball_state(self, seconds):
        """(x, z, height) of the ball, or None if not visible."""
        if self.ball is None:
            return None
        return self.ball.sample(self.frame_at(seconds), self.max_gap)


# ---------------------------------------------------------------------------
# Loading / saving
# ---------------------------------------------------------------------------

def _track_from_dict(d, default_id=-1, default_team=0):
    frames = np.asarray(d["frames"], dtype=float)
    order = np.argsort(frames, kind="stable")
    get = lambda key: np.asarray(d[key], dtype=float)[order]
    return Track(id=int(d.get("id", default_id)), team=int(d.get("team", default_team)),
                 frames=frames[order], x=get("x"), z=get("z"),
                 y=get("y") if "y" in d else None)


def load_tracks(path):
    with open(path, "r") as f:
        data = json.load(f)
    players = [_track_from_dict(p) for p in data.get("players", [])]
    ball = _track_from_dict(data["ball"]) if data.get("ball") else None
    return Tracks(data["fps"], data["num_frames"], players, ball, data.get("source", ""))


def save_tracks(tracks, path):
    def to_dict(t, is_ball=False):
        d = {"frames": [int(f) if float(f).is_integer() else float(f) for f in t.frames],
             "x": np.round(t.x, 3).tolist(), "z": np.round(t.z, 3).tolist()}
        if t.y is not None:
            d["y"] = np.round(t.y, 3).tolist()
        if not is_ball:
            d = {"id": t.id, "team": t.team, **d}
        return d

    data = {"fps": tracks.fps, "num_frames": tracks.num_frames, "source": tracks.source,
            "players": [to_dict(p) for p in tracks.players],
            "ball": to_dict(tracks.ball, is_ball=True) if tracks.ball is not None else None}
    with open(path, "w") as f:
        json.dump(data, f)
