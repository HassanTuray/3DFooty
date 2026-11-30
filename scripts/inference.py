from ultralytics import YOLO
import os

# Project root (the folder above scripts/), so paths work wherever the repo is cloned
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = YOLO(os.path.join(PROJECT_ROOT, "runs", "pose", "model1-6", "weights", "best.pt"))

results = model(os.path.join(PROJECT_ROOT, "birds_eye_view_field.png"))

for result in results:
    result.show()