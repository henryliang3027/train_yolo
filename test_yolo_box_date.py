import os
import time
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

from ultralytics import YOLO

_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
debug_font = ImageFont.truetype(_FONT_PATH, size=18)


# ========== Model Config ==========
DATE_YOLO_MODEL_PATH = (
    "/home/itrib30156/git_projects/train_yolo/runs/detect/train2/weights/best_26m_obb_20260526.pt"
)
DATE_CONF_THRESHOLD = 0.5

CLASS_NAMES = {0: "date"}
CLASS_COLORS = {0: "cyan"}


# ========== Global Objects ==========
date_yolo_model = None


# ========== Debug Dirs ==========
DEBUG_DIR = "detected_box_date"
LABEL_BOXES_DIR = "label_boxes"
LABEL_IMAGES_DIR = "label_images"

for _dir in (DEBUG_DIR, LABEL_BOXES_DIR, LABEL_IMAGES_DIR):
    os.makedirs(_dir, exist_ok=True)


def detect_date(image_path: str):
    start_time = time.time()

    pil_image = Image.open(image_path).convert("RGB")

    # 1. YOLO date 偵測
    t0 = time.time()
    date_results = date_yolo_model(pil_image, conf=DATE_CONF_THRESHOLD, imgsz=1280, verbose=False)
    date_bboxes = []
    for result in date_results:
        for box in result.boxes:
            box_conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            date_bboxes.append((box_conf, cls_id, (x1, y1, x2, y2)))
    print(f"[YOLO date] detect={round(time.time()-t0, 3)}s, found={len(date_bboxes)}")

    # 儲存標註圖與 label 檔
    t0 = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pil_image.save(os.path.join(LABEL_IMAGES_DIR, f"input_{timestamp}.jpg"), quality=95)

    overview = pil_image.copy()
    draw = ImageDraw.Draw(overview)
    for box_conf, cls_id, (x1, y1, x2, y2) in date_bboxes:
        color = CLASS_COLORS.get(cls_id, "blue")
        label = CLASS_NAMES.get(cls_id, str(cls_id))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text(
            (x1, max(0, y1 - 30)),
            f"{label} {box_conf:.2f}",
            fill=color,
            font=debug_font,
        )
    overview.save(os.path.join(DEBUG_DIR, f"overview_{timestamp}.jpg"), quality=95)

    iw, ih = pil_image.width, pil_image.height

    box_lines = []
    for _conf, cls_id, (x1, y1, x2, y2) in date_bboxes:
        cx, cy = (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih
        w, h = (x2 - x1) / iw, (y2 - y1) / ih
        box_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(os.path.join(LABEL_BOXES_DIR, f"input_{timestamp}.txt"), "w") as f:
        f.write("\n".join(box_lines))

    print(f"image saving time={round(time.time()-t0, 3)}s")
    print(f"total time={round(time.time()-start_time, 3)}s")


if __name__ == "__main__":

    date_yolo_model = YOLO(DATE_YOLO_MODEL_PATH)
    print(f"✅ Date YOLO 模型載入完成: {DATE_YOLO_MODEL_PATH}")

    image_list = [
        "/home/itrib30156/git_projects/train_yolo/test_images/box2.jpg",
    ]

    for image_path in image_list:
        detect_date(image_path)
