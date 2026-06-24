import os
import time
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

from ultralytics import YOLO


_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
debug_font = ImageFont.truetype(_FONT_PATH, size=18)


# ========== Model & DB Config ==========
SHELF_YOLO_MODEL_PATH = (
    "/home/itrib30156/git_projects/train_yolo/runs/detect/train4/weights/best.pt"
)
SHELF_CONF_THRESHOLD = 0.60


# ========== Global Objects ==========
shelf_yolo_model = None


# ========== Debug Dirs ==========
DEBUG_DIR = "detected_shelf"
LABEL_SHELVES_DIR = "label_shelves"
LABEL_IMAGES_DIR = "label_images"

for _dir in (DEBUG_DIR, LABEL_SHELVES_DIR, LABEL_IMAGES_DIR):
    os.makedirs(_dir, exist_ok=True)


def inventory(image_path: str):
    start_time = time.time()

    pil_image = Image.open(image_path).convert("RGB")

    # 1. YOLO shelf 偵測
    t0 = time.time()
    shelf_results = shelf_yolo_model(pil_image, conf=SHELF_CONF_THRESHOLD, verbose=False)
    shelf_bboxes = []
    for result in shelf_results:
        for box in result.boxes:
            shelf_conf = float(box.conf[0])
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            shelf_bboxes.append((shelf_conf, (x1, y1, x2, y2)))
    print(f"[YOLO shelf] detect={round(time.time()-t0, 3)}s, found={len(shelf_bboxes)}")

    # 儲存標註圖與 label 檔
    t0 = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pil_image.save(os.path.join(LABEL_IMAGES_DIR, f"input_{timestamp}.jpg"))

    overview = pil_image.copy()
    draw = ImageDraw.Draw(overview)
    for shelf_conf, (x1, y1, x2, y2) in shelf_bboxes:
        draw.rectangle([x1, y1, x2, y2], outline="blue", width=2)
        draw.text(
            (x1, max(0, y1 - 30)), f"shelf {shelf_conf:.2f}", fill="blue", font=debug_font
        )
    overview.save(os.path.join(DEBUG_DIR, f"overview_{timestamp}.jpg"))

    iw, ih = pil_image.width, pil_image.height

    shelf_lines = []
    for _conf, (x1, y1, x2, y2) in shelf_bboxes:
        cx, cy = (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih
        w, h = (x2 - x1) / iw, (y2 - y1) / ih
        shelf_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(os.path.join(LABEL_SHELVES_DIR, f"input_{timestamp}.txt"), "w") as f:
        f.write("\n".join(shelf_lines))

    print(f"image saving time={round(time.time()-t0, 3)}s")


if __name__ == "__main__":

    shelf_yolo_model = YOLO(SHELF_YOLO_MODEL_PATH)
    print(f"✅ Shelf YOLO 模型載入完成: {SHELF_YOLO_MODEL_PATH}")

    image_list = [
        "/home/itrib30156/git_projects/train_yolo/test_images/s0.jpg",
        "/home/itrib30156/git_projects/train_yolo/test_images/s1.jpg",
    ]

    for image_path in image_list:
        inventory(image_path)
