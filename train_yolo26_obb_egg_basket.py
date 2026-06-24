from ultralytics import YOLO

DATA_YAML = "custom_egg_basket/custom.yaml"
MODEL = "yolo26m-obb.pt"

if __name__ == "__main__":
    model = YOLO(MODEL)
    results = model.train(
        data=DATA_YAML,
        task="obb",
        epochs=500,
        imgsz=640,
        device=[0],
    )
