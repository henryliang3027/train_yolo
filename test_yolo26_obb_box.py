import os
import time
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO


# ========== Model Config ==========
MODEL_PATH = (
    "/home/itrib30156/git_projects/train_yolo/runs/obb/train/weights/best_26m_obb_20260527.pt"
)
CONF_THRESHOLD = 0.8

CLASS_NAMES = {0: "a0", 1: "a1", 2: "b0", 3: "c0", 4: "d0"}

# BGR colors, one per class
CLASS_COLORS = {
    0: (0, 255, 0),      # green   — a0
    1: (255, 0, 0),      # blue    — a1
    2: (0, 0, 255),      # red     — b0
    3: (255, 165, 0),    # orange  — c0
    4: (128, 0, 128),    # purple  — d0
}


# ========== Output Dir ==========
OUTPUT_DIR = Path("detected_obb_box")
OUTPUT_DIR.mkdir(exist_ok=True)


def detect_obb(image_path: str, model: YOLO):
    t_start = time.time()

    results = model.predict(
        image_path, task="obb", imgsz=640, conf=CONF_THRESHOLD, verbose=False
    )
    t_infer = time.time()
    print(f"[YOLO obb] infer={round(t_infer - t_start, 3)}s", end="")

    img = cv2.imread(image_path)
    result = results[0]

    count = 0
    if result.obb is not None:
        for obb in result.obb:
            cls_id = int(obb.cls.item())
            conf = float(obb.conf.item())
            # xyxyxyxy: four corner points in pixel coords, shape (1, 4, 2)
            pts = obb.xyxyxyxy.squeeze().cpu().numpy().astype(np.int32)
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            label = f"{CLASS_NAMES.get(cls_id, str(cls_id))} {conf:.2f}"

            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(
                img, label, tuple(pts[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA,
            )
            count += 1

    print(f", found={count}")

    out_path = OUTPUT_DIR / Path(image_path).name
    cv2.imwrite(str(out_path), img)
    print(f"  saved → {out_path}  total={round(time.time()-t_start, 3)}s")


if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    print(f"✅ OBB YOLO 模型載入完成: {MODEL_PATH}")

    image_list = [
        "/home/itrib30156/git_projects/train_yolo/test_images/box4.jpg",
    ]

    for image_path in image_list:
        detect_obb(image_path, model)
