"""Fix pitch-keypoint labels that the YOLO trainer would silently skip.

  * Keypoints just outside the image (x or y below 0 or above 1): the trainer rejects
    the whole image for these. They're outside the frame, so they're marked hidden
    (v = 0) and their coordinates clamped into 0-1, the same treatment as other
    hidden keypoints.
  * A box whose centre or size is outside 0-1: clamped to the image.
  * Repeated identical lines (the same object listed twice): kept once.

Only the values that need changing are rewritten; everything else in the file is
kept exactly as it was. Run with --dry-run first to see what would change.

Usage:
    python scripts/fix_labels.py [labels folder] [--dry-run]
"""
import argparse
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fmt(v):
    return f"{v:.6f}".rstrip("0").rstrip(".") if v not in (0.0, 1.0) else str(int(v))


def fix_line(tokens):
    """Returns (new tokens, list of change descriptions)."""
    changes = []
    out = list(tokens)

    # Box: only when one of its stored values is outside 0-1 (what the trainer rejects;
    # edges a hair past the image from rounding are fine and left alone)
    cx, cy, w, h = (float(t) for t in tokens[1:5])
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    if not all(0 <= v <= 1 for v in (cx, cy, w, h)):
        x1, y1 = max(x1, 0.0), max(y1, 0.0)
        x2, y2 = min(x2, 1.0), min(y2, 1.0)
        out[1:5] = [_fmt((x1 + x2) / 2), _fmt((y1 + y2) / 2), _fmt(x2 - x1), _fmt(y2 - y1)]
        changes.append("box clamped to image")

    # Keypoints outside the image: hidden, coordinates clamped
    for k, i in enumerate(range(5, len(tokens) - 2, 3)):
        x, y = float(tokens[i]), float(tokens[i + 1])
        if 0 <= x <= 1 and 0 <= y <= 1:
            continue
        out[i], out[i + 1] = _fmt(min(max(x, 0.0), 1.0)), _fmt(min(max(y, 0.0), 1.0))
        was_visible = float(tokens[i + 2]) > 0
        out[i + 2] = "0"
        changes.append(f"keypoint {k} at ({x:.4f}, {y:.4f}) outside image"
                       + (": hidden" if was_visible else " (already hidden): clamped"))
    return out, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="?", default=os.path.join(PROJECT_ROOT, "dataset", "labels"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    fixed_files = 0
    for name in sorted(os.listdir(args.labels)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(args.labels, name)
        with open(path) as f:
            lines = [line.split() for line in f.read().splitlines() if line.strip()]

        notes, new_lines, seen = [], [], set()
        for tokens in lines:
            key = tuple(tokens)
            if key in seen:
                notes.append("duplicate line removed")
                continue
            seen.add(key)
            tokens, changes = fix_line(tokens)
            notes += changes
            new_lines.append(" ".join(tokens))

        if notes:
            fixed_files += 1
            print(f"{name}: " + "; ".join(notes))
            if not args.dry_run:
                with open(path, "w") as f:
                    f.write("\n".join(new_lines))

    print(f"\n{fixed_files} label files {'would be ' if args.dry_run else ''}fixed")


if __name__ == "__main__":
    main()
