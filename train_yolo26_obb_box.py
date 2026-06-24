from ultralytics import YOLO

DATA_YAML = "custom_obb_box/custom.yaml"
MODEL = "yolo26m-obb.pt"

if __name__ == "__main__":
    model = YOLO(MODEL)
    results = model.train(
        data=DATA_YAML,
        task="obb",
        epochs=600,
        imgsz=640,
        device=[0],
    )
