"""Clean raw per-frame tracker output into tracks worth playing back.

Steps (in order):
  1. Drop positions off the pitch (beyond a small margin): homography glitches.
  2. Drop spikes: samples far from the running median of their own track.
  3. Drop very short tracks (flicker detections).
  4. Assign teams: referees by detector class; players by clustering each track's
     median shirt colour into two groups.
  5. Rejoin broken tracks: when the tracker loses a player and gives them a new id,
     a track that starts shortly after another one ended, nearby and on the same
     team, is treated as the same player.
  6. Smooth positions (jitter from tiny boxes and a homography refitted every frame).
  7. Ball: same off-pitch and spike filtering, lighter smoothing.
Gaps are left in place: the renderer interpolates short gaps and hides long ones.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from sklearn.cluster import KMeans

from tracks import Track

PITCH_HALF_LENGTH, PITCH_HALF_WIDTH = 52.5, 34.0
OFF_PITCH_MARGIN = 5.0          # metres beyond the lines still accepted (players run off a little)

SPIKE_WINDOW = 5                # samples in the running median
SPIKE_DISTANCE = 3.0            # metres from the running median = glitch
MIN_TRACK_SECONDS = 0.5

STITCH_MAX_GAP_SECONDS = 2.0
STITCH_MAX_SPEED = 8.0          # m/s a player could cover during the gap
STITCH_SLACK = 1.5              # metres of extra allowance for position noise

SMOOTH_SIGMA = 3.0              # samples (Gaussian)
SMOOTH_MAX_GAP_SECONDS = 1.0    # smoothing doesn't run across gaps longer than this

BALL_SPIKE_DISTANCE = 6.0
BALL_SMOOTH_SIGMA = 1.0

REFEREE_TEAM = 2
REFEREE_CLASS = 2


def _on_pitch(x, z):
    return (np.abs(x) <= PITCH_HALF_LENGTH + OFF_PITCH_MARGIN) & (np.abs(z) <= PITCH_HALF_WIDTH + OFF_PITCH_MARGIN)


def _despike(frames, x, z, distance):
    """Remove samples far from the running median of the track."""
    if len(frames) < SPIKE_WINDOW:
        return frames, x, z
    mx = median_filter(x, size=SPIKE_WINDOW, mode="nearest")
    mz = median_filter(z, size=SPIKE_WINDOW, mode="nearest")
    keep = np.hypot(x - mx, z - mz) <= distance
    return frames[keep], x[keep], z[keep]


def _smooth(frames, values, sigma, max_gap):
    """Gaussian smoothing within runs of samples, never across a long gap."""
    out = values.astype(float).copy()
    if len(frames) < 3 or sigma <= 0:
        return out
    breaks = np.where(np.diff(frames) > max_gap)[0] + 1
    for run in np.split(np.arange(len(frames)), breaks):
        if len(run) >= 3:
            out[run] = gaussian_filter1d(values[run].astype(float), sigma, mode="nearest")
    return out


def _assign_teams(entries):
    """Team per entry: 2 for referees, else 0/1 from shirt-colour clustering."""
    teams = np.zeros(len(entries), dtype=int)
    colour_rows, colour_idx = [], []
    for i, e in enumerate(entries):
        if np.mean(np.asarray(e["classes"]) == REFEREE_CLASS) > 0.5:
            teams[i] = REFEREE_TEAM
        elif e["colours"]:
            colour_rows.append(np.median(np.asarray(e["colours"]), axis=0))
            colour_idx.append(i)
    if len(colour_rows) >= 2:
        km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(np.asarray(colour_rows))
        teams[colour_idx] = km.labels_
        # Players without a usable colour sample stay on team 0
    return teams


def _stitch(tracks, fps):
    """Join tracks that look like one player whose tracker id changed. Returns new list."""
    max_gap = STITCH_MAX_GAP_SECONDS * fps
    order = sorted(range(len(tracks)), key=lambda i: tracks[i].frames[0])
    candidates = []
    for a in order:
        ta = tracks[a]
        for b in order:
            tb = tracks[b]
            if a == b or ta.team != tb.team:
                continue
            gap = tb.frames[0] - ta.frames[-1]
            if not 0 < gap <= max_gap:
                continue
            dist = float(np.hypot(tb.x[0] - ta.x[-1], tb.z[0] - ta.z[-1]))
            if dist <= STITCH_MAX_SPEED * gap / fps + STITCH_SLACK:
                candidates.append((dist, a, b))

    next_of, has_prev = {}, set()
    for dist, a, b in sorted(candidates):           # closest matches first
        if a not in next_of and b not in has_prev:
            next_of[a] = b
            has_prev.add(b)

    merged = []
    for start in order:
        if start in has_prev:
            continue
        chain, i = [start], start
        while i in next_of:
            i = next_of[i]
            chain.append(i)
        parts = [tracks[i] for i in chain]
        merged.append(Track(id=parts[0].id, team=parts[0].team,
                            frames=np.concatenate([p.frames for p in parts]),
                            x=np.concatenate([p.x for p in parts]),
                            z=np.concatenate([p.z for p in parts])))
    return merged, len(next_of)


def clean(entries, ball, fps):
    """entries: raw tracker output per track id, dicts with frames, x, z, classes, colours.
    ball: dict with frames, x, z. Returns (players [Track], ball Track or None, report)."""
    report = {"raw_tracks": len(entries)}
    min_len = MIN_TRACK_SECONDS * fps

    teams = _assign_teams(entries)
    tracks, dropped_points, dropped_short = [], 0, 0
    for i, e in enumerate(entries):
        frames = np.asarray(e["frames"], dtype=float)
        x, z = np.asarray(e["x"], dtype=float), np.asarray(e["z"], dtype=float)
        order = np.argsort(frames, kind="stable")
        frames, x, z = frames[order], x[order], z[order]
        n0 = len(frames)
        keep = _on_pitch(x, z)
        frames, x, z = frames[keep], x[keep], z[keep]
        frames, x, z = _despike(frames, x, z, SPIKE_DISTANCE)
        dropped_points += n0 - len(frames)
        if len(frames) < min_len:
            dropped_short += 1
            continue
        tracks.append(Track(id=i, team=int(teams[i]), frames=frames, x=x, z=z))
    report.update(dropped_points=dropped_points, dropped_short_tracks=dropped_short)

    tracks, joins = _stitch(tracks, fps)
    report["rejoined"] = joins

    max_gap = SMOOTH_MAX_GAP_SECONDS * fps
    for new_id, t in enumerate(sorted(tracks, key=lambda t: t.frames[0]), start=1):
        t.id = new_id
        t.x = _smooth(t.frames, t.x, SMOOTH_SIGMA, max_gap)
        t.z = _smooth(t.frames, t.z, SMOOTH_SIGMA, max_gap)
    tracks.sort(key=lambda t: t.id)
    report["tracks"] = len(tracks)
    report["teams"] = {team: sum(t.team == team for t in tracks) for team in (0, 1, REFEREE_TEAM)}

    ball_track = None
    if ball["frames"]:
        frames = np.asarray(ball["frames"], dtype=float)
        x, z = np.asarray(ball["x"], dtype=float), np.asarray(ball["z"], dtype=float)
        keep = _on_pitch(x, z)
        frames, x, z = _despike(frames[keep], x[keep], z[keep], BALL_SPIKE_DISTANCE)
        if len(frames):
            ball_track = Track(id=0, team=-1, frames=frames,
                               x=_smooth(frames, x, BALL_SMOOTH_SIGMA, max_gap),
                               z=_smooth(frames, z, BALL_SMOOTH_SIGMA, max_gap))
    report["ball_samples"] = 0 if ball_track is None else len(ball_track.frames)
    return tracks, ball_track, report


def format_report(r):
    teams = r.get("teams", {})
    return (f"Tracks: {r['raw_tracks']} raw -> {r['tracks']} kept "
            f"({r['dropped_short_tracks']} too short dropped, {r['rejoined']} broken tracks rejoined, "
            f"{r['dropped_points']} glitch positions removed)\n"
            f"Teams: {teams.get(0, 0)} / {teams.get(1, 0)} players, {teams.get(REFEREE_TEAM, 0)} referee tracks; "
            f"ball seen in {r['ball_samples']} frames")
