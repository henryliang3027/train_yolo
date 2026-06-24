from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

MODEL = "/home/itrib30156/git_projects/train_yolo/runs/obb/train2/weights/best.pt"
IMAGE = "/home/itrib30156/git_projects/train_yolo/test_images/egg_basket4.jpg"
OUTPUT_DIR = Path("detected_obb_egg_basket")

CLASS_NAMES = ["type0", "type1", "type2", "type3", "type4"]
COLORS = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (255, 165, 0),
    (128, 0, 128),
]

if __name__ == "__main__":
    model = YOLO(MODEL)
    results = model.predict(IMAGE, task="obb", imgsz=640, device=[0], conf=0.4)

    img = cv2.imread(IMAGE)
    result = results[0]

    if result.obb is not None:
        for obb in result.obb:
            cls_id = int(obb.cls.item())
            conf = float(obb.conf.item())
            # xyxyxyxy: shape (1, 4, 2) — four corners in pixel coords
            pts = obb.xyxyxyxy.squeeze().cpu().numpy().astype(np.int32)
            color = COLORS[cls_id % len(COLORS)]
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
            label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
            cv2.putText(img, label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        1, color, 2, cv2.LINE_AA)

    out_path = OUTPUT_DIR / Path(IMAGE).name
    cv2.imwrite(str(out_path), img)
    print(f"Saved: {out_path}")
