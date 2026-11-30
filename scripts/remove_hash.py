"""Strip Roboflow's hash suffix from an export's file names.

Roboflow exports files as e.g. screenshot_71_jpg.rf.600cdb10....jpg; this renames
them back to screenshot_71.jpg (and the matching .txt labels).

Usage:
    python scripts/remove_hash.py "<export folder>"

where the export folder contains images/ and labels/, e.g.
    "C:/Users/<you>/Downloads/Soccer Field Keypoints Detection.v6i.yolov5pytorch/train"
"""
import os
import sys


def clean_name(name, label=False):
    for ext in ("png", "jpg"):
        marker = f"_{ext}.rf."
        if marker in name:
            return name.split(marker)[0] + (".txt" if label else "." + ext)
    return name                                   # no Roboflow hash: leave as is


def clean_folder(folder, label=False):
    for name in os.listdir(folder):
        new_name = clean_name(name, label)
        if new_name != name:
            os.rename(os.path.join(folder, name), os.path.join(folder, new_name))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    export = sys.argv[1]
    clean_folder(os.path.join(export, "images"))
    clean_folder(os.path.join(export, "labels"), label=True)
