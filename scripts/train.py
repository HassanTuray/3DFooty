from ultralytics import YOLO
import os

# Project root (the folder above scripts/), so paths work wherever the repo is cloned
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    # Train from scratch: the earlier runs learned from flip-corrupted labels (see fliplr below).
    model = YOLO(os.path.join(PROJECT_ROOT, "yolo11n-pose.pt"))

    model.train(
        epochs=1000,
        # Split made by annotations.py with rotated copies kept next to their originals.
        data=os.path.join(PROJECT_ROOT, "model_configs", "model4", "data.yaml"),
        name="model4",
        batch=8,
        workers=8,
        device=0,
        lr0=0.01,
        patience=600,
        mosaic=0.0,
        # Horizontal flips must stay off while the dataset contains rotated images.
        # flip_idx swaps left/right keypoints, which is only correct for an unrotated
        # pitch; on a 90-degree-rotated image a horizontal flip swaps the near and far
        # touchlines instead, so every flipped rotated image gets mislabelled.
        fliplr=0.0,
    )

if __name__ == "__main__":
    main()
