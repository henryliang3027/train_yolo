from ultralytics import YOLO

DATA_YAML = "custom_box_date_with_exdpate_dataset/custom.yaml"
MODEL = "yolo11m.pt"

if __name__ == "__main__":
    model = YOLO(MODEL)
    results = model.train(data=DATA_YAML, epochs=1000, imgsz=1280, device=[0])
