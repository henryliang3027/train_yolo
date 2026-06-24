from ultralytics import YOLO
from pathlib import Path

DATA_YAML = "custom_bottle_caps/custom.yaml"
MODEL = "best_L_421_20260413.pt"

if __name__ == "__main__":
    model = YOLO(MODEL)
    results = model.train(data=DATA_YAML, epochs=1000, imgsz=640, device=[1])
