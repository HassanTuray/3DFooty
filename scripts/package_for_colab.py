"""Package a training split into a self-contained zip for cloud training (Google Colab).

The split files (model_configs/<name>/train.txt, val.txt) list absolute Windows
paths, which don't exist in the cloud. This copies the listed images and their
labels into the standard YOLO layout with a data.yaml that uses relative paths:

    <name>/
      data.yaml
      yolo11n-pose.pt            base model to start from
      images/train/...  images/val/...
      labels/train/...  labels/val/...

and zips it, next to the Colab notebook (colab/train_on_colab.ipynb).

The zip contains SoccerNet frames, which are licensed for non-commercial research
only: keep it in your own (private) Google Drive and out of git (cloud/ is ignored).

Usage:
    python scripts/package_for_colab.py [model4]
"""
import os
import shutil
import sys
import zipfile

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "cloud")


def label_for(image_path):
    folder, name = os.path.split(image_path)
    return os.path.join(os.path.dirname(folder), "labels", os.path.splitext(name)[0] + ".txt")


def main(name="model4"):
    config_dir = os.path.join(PROJECT_ROOT, "model_configs", name)
    with open(os.path.join(config_dir, "data.yaml")) as f:
        config = yaml.safe_load(f)

    staging = os.path.join(OUT_DIR, name)
    if os.path.exists(staging):
        shutil.rmtree(staging)

    counts = {}
    for split in ("train", "val"):
        with open(os.path.join(config_dir, config[split])) as f:
            images = [line.strip() for line in f if line.strip()]
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(staging, sub, split), exist_ok=True)
        missing = []
        for image in images:
            label = label_for(image)
            if not (os.path.exists(image) and os.path.exists(label)):
                missing.append(image)
                continue
            shutil.copy2(image, os.path.join(staging, "images", split, os.path.basename(image)))
            shutil.copy2(label, os.path.join(staging, "labels", split, os.path.basename(label)))
        if missing:
            raise SystemExit(f"{len(missing)} {split} images or labels missing, e.g. {missing[0]}")
        counts[split] = len(images)

    # Same keypoint settings as the local config; only the paths change
    data = {"path": ".", "train": "images/train", "val": "images/val",
            "kpt_shape": config["kpt_shape"], "flip_idx": config["flip_idx"], "names": config["names"]}
    if "kpt_names" in config:
        data["kpt_names"] = config["kpt_names"]
    with open(os.path.join(staging, "data.yaml"), "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    shutil.copy2(os.path.join(PROJECT_ROOT, "yolo11n-pose.pt"), staging)

    zip_path = os.path.join(OUT_DIR, f"{name}_colab.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:     # images are already compressed
        for root, _, files in os.walk(staging):
            for file in files:
                full = os.path.join(root, file)
                z.write(full, os.path.join(name, os.path.relpath(full, staging)))
    shutil.rmtree(staging)

    print(f"Packaged {counts['train']} train + {counts['val']} val images -> {zip_path} "
          f"({os.path.getsize(zip_path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:2])
