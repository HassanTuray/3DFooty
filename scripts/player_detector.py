from ultralytics import YOLO
import os

# Project root (the folder above scripts/), so paths work wherever the repo is cloned
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

player_detector = os.path.join(PROJECT_ROOT, "player_detector.pt")

model = YOLO(player_detector)

def detect_players(img):
    result = model(img)[0]

    return result.boxes.xyxy
    