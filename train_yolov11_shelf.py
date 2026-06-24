from ultralytics import YOLO
from pathlib import Path

DATA_YAML = "custom_shelf/custom.yaml"
MODEL = "yolo11m.pt"

if __name__ == "__main__":
    model = YOLO(MODEL)
    results = model.train(data=DATA_YAML, epochs=500, imgsz=640, device=[0])
