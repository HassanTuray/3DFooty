"""Generate a synthetic tracks file to develop and test 3D playback before the real
video tracking exists.

Simulates two 4-4-2 teams and a referee: the teams shift with the ball, the nearest
player of each side chases it, and the ball is dribbled and passed (long passes are
lofted). It also mimics the imperfections real tracking will have: dropped frames,
a player leaving the camera's view for a few seconds, an ID switch, and ball gaps.

Usage:
    python scripts/make_demo_tracks.py [output.json] [--seconds 30] [--seed 0]
"""
import argparse
import math
import os

import numpy as np

from tracks import Track, Tracks, save_tracks

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "tracks", "demo_tracks.json")

L, W = 105.0, 68.0
FPS = 25

# 4-4-2 for a team attacking +x, as (x, z) in metres
FORMATION = [(-48, 0),                                              # keeper
             (-33, -22), (-35, -7), (-35, 7), (-33, 22),            # defenders
             (-15, -24), (-18, -8), (-18, 8), (-15, 24),            # midfielders
             (-3, -8), (-2, 9)]                                     # forwards

RUN_SPEED, CHASE_SPEED, ACCEL = 5.5, 7.5, 6.0      # m/s, m/s, m/s^2
PASS_SPEED = 17.0
LOFT_DISTANCE, LOFT_HEIGHT = 25.0, 3.5


def simulate(seconds, seed):
    rng = np.random.default_rng(seed)
    n_frames = int(seconds * FPS)
    dt = 1.0 / FPS

    home = np.array([(x, z) for x, z in FORMATION] + [(-x, -z) for x, z in FORMATION], dtype=float)
    team = np.array([0] * 11 + [1] * 11 + [2])
    is_keeper = np.zeros(23, bool); is_keeper[[0, 11]] = True
    n = len(team)

    pos = np.vstack([home, [[0, -8]]]).astype(float) + rng.normal(0, 1, (n, 2))
    vel = np.zeros((n, 2))
    # Slow personal wander so players don't move in lockstep
    wander_phase = rng.uniform(0, 2 * np.pi, (n, 2))
    wander_freq = rng.uniform(0.05, 0.15, (n, 2))

    holder = 18                                   # team 1 forward kicks off
    ball = pos[holder].copy(); ball_y = 0.0
    dribble_left = 1.0
    pass_from = pass_to = None; pass_progress = 0.0; pass_length = 1.0

    out_pos = np.zeros((n_frames, n, 2)); out_ball = np.zeros((n_frames, 3))
    for f in range(n_frames):
        t = f * dt
        in_possession = team[holder] if holder is not None else team[pass_to]
        attack_dir = 1 if in_possession == 0 else -1

        # --- player targets -------------------------------------------------
        targets = np.empty((n, 2))
        for i in range(n):
            if team[i] == 2:                      # referee: stays near play, off the ball line
                targets[i] = ball + np.array([-6, -10 if ball[1] > 0 else 10])
                continue
            shift = np.array([ball[0] * 0.45, ball[1] * 0.35])
            if team[i] == in_possession:          # attacking side pushes up
                shift[0] += 8 * (1 if team[i] == 0 else -1)
            wander = 3 * np.sin(wander_freq[i] * 2 * np.pi * t + wander_phase[i])
            targets[i] = home[i] + (shift if not is_keeper[i] else shift * [0.1, 0.15]) + wander

        # Nearest outfield player of each team goes for the ball
        for side in (0, 1):
            outfield = np.where((team == side) & ~is_keeper)[0]
            chaser = outfield[np.argmin(np.linalg.norm(pos[outfield] - ball, axis=1))]
            if chaser != holder:
                targets[chaser] = ball
        if holder is not None:                    # the holder dribbles towards goal
            goal = np.array([52.5 * attack_dir, 0.0])
            targets[holder] = pos[holder] + (goal - pos[holder]) / (np.linalg.norm(goal - pos[holder]) + 1e-9) * 5

        # --- move players (speed and acceleration limited) ------------------
        for i in range(n):
            to = targets[i] - pos[i]
            dist = np.linalg.norm(to)
            top = CHASE_SPEED if np.allclose(targets[i], ball) else RUN_SPEED
            if team[i] == 2:
                top = 6.0
            desired = to / dist * min(top, dist * 1.5) if dist > 1e-6 else np.zeros(2)
            dv = desired - vel[i]
            dv_len = np.linalg.norm(dv)
            if dv_len > ACCEL * dt:
                dv *= ACCEL * dt / dv_len
            vel[i] += dv
            pos[i] += vel[i] * dt
            pos[i] = np.clip(pos[i], [-L / 2 - 2, -W / 2 - 2], [L / 2 + 2, W / 2 + 2])

        # --- ball ------------------------------------------------------------
        if holder is not None:
            heading = vel[holder] / (np.linalg.norm(vel[holder]) + 1e-9)
            ball = pos[holder] + heading * 0.6; ball_y = 0.0
            dribble_left -= dt
            if dribble_left <= 0:
                mates = np.where((team == team[holder]) & (np.arange(n) != holder))[0]
                # Mostly pass forward-ish; sometimes it's intercepted by an opponent
                if rng.random() < 0.15:
                    pool = np.where(team == 1 - team[holder])[0]
                else:
                    forward = mates[(pos[mates, 0] - pos[holder, 0]) * attack_dir > -10]
                    pool = forward if len(forward) else mates
                pass_to = int(rng.choice(pool)); pass_from = ball.copy()
                pass_length = max(np.linalg.norm(pos[pass_to] - pass_from), 1.0)
                pass_progress = 0.0; holder = None
        else:
            pass_progress += PASS_SPEED * dt / pass_length
            s = min(pass_progress, 1.0)
            ball = pass_from + (pos[pass_to] - pass_from) * s
            ball_y = 4 * LOFT_HEIGHT * s * (1 - s) if pass_length > LOFT_DISTANCE else 0.0
            if s >= 1.0:
                holder = pass_to; dribble_left = rng.uniform(0.8, 2.5)

        out_pos[f] = pos; out_ball[f] = (ball[0], ball[1], ball_y)
    return out_pos, out_ball, team


def to_tracks(positions, ball, team, seed):
    """Turn the clean simulation into tracker-like output with realistic gaps."""
    rng = np.random.default_rng(seed + 1)
    n_frames, n = positions.shape[:2]
    all_frames = np.arange(n_frames)
    players, next_id = [], 1

    def keep_mask(drop_rate):
        return rng.random(n_frames) >= drop_rate

    off_screen = int(rng.integers(1, 22))            # leaves the camera's view for a while
    id_switch = int(rng.integers(1, 22))
    while id_switch == off_screen:
        id_switch = int(rng.integers(1, 22))

    for i in range(n):
        keep = keep_mask(0.08)                        # ~8% missed detections
        if i == off_screen:
            start = int(n_frames * 0.35)
            keep[start:start + 3 * FPS] = False       # 3 s out of view -> hidden, not bridged
        segments = [keep]
        if i == id_switch:                            # tracker loses them and gives a new id
            split = int(n_frames * 0.6)
            first, second = keep.copy(), keep.copy()
            first[split:] = False; second[:split + 2] = False
            segments = [first, second]
        for seg in segments:
            f = all_frames[seg]
            players.append(Track(id=next_id, team=int(team[i]), frames=f.astype(float),
                                 x=positions[f, i, 0], z=positions[f, i, 1]))
            next_id += 1

    # Ball: short runs of missed frames (small, fast, often occluded)
    keep = np.ones(n_frames, bool)
    for start in rng.choice(n_frames, size=n_frames // 60, replace=False):
        keep[start:start + int(rng.integers(2, 10))] = False
    f = all_frames[keep]
    ball_track = Track(id=0, team=-1, frames=f.astype(float), x=ball[f, 0], z=ball[f, 1], y=ball[f, 2])
    return players, ball_track


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", nargs="?", default=DEFAULT_OUTPUT)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    positions, ball, team = simulate(args.seconds, args.seed)
    players, ball_track = to_tracks(positions, ball, team, args.seed)
    tracks = Tracks(FPS, len(positions), players, ball_track,
                    source=f"synthetic (make_demo_tracks.py, seed {args.seed})")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_tracks(tracks, args.output)
    print(f"Wrote {len(players)} player tracks and the ball, {tracks.duration:.1f} s at {FPS} fps -> {args.output}")


if __name__ == "__main__":
    main()
