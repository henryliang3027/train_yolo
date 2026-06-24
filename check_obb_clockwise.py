import os
import glob

def signed_area(pts):
    """Shoelace formula. In image coords (y-down), positive = clockwise."""
    n = len(pts)
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += (x1 * y2 - x2 * y1)
    return area  # positive => clockwise in image coords (y-down)

label_dir = "/home/itrib30156/git_projects/train_yolo/custom_obb_box/labels"
splits = ["train", "val"]

total = 0
cw_count = 0
ccw_count = 0
ccw_files = []

for split in splits:
    folder = os.path.join(label_dir, split)
    if not os.path.isdir(folder):
        continue
    for txt in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(txt) as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 9:
                    print(f"WARN: {txt}:{line_no} unexpected columns: {len(parts)}")
                    continue
                coords = list(map(float, parts[1:]))
                pts = [(coords[i*2], coords[i*2+1]) for i in range(4)]
                sa = signed_area(pts)
                total += 1
                if sa >= 0:
                    cw_count += 1
                else:
                    ccw_count += 1
                    rel = os.path.relpath(txt, label_dir)
                    ccw_files.append((rel, line_no, sa, pts))

print(f"總計標注數: {total}")
print(f"  順時針 (clockwise):         {cw_count}")
print(f"  逆時針 (counter-clockwise): {ccw_count}")
print()
if ccw_files:
    print("=== 逆時針的標注 ===")
    for rel, ln, sa, pts in ccw_files[:30]:
        print(f"  {rel}  行{ln}  signed_area={sa:.6f}")
        print(f"    pts: {pts}")
    if len(ccw_files) > 30:
        print(f"  ... 共 {len(ccw_files)} 筆，只顯示前30筆")
else:
    print("全部標注均為順時針順序。")
