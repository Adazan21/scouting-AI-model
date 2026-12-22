"""Build "pollen detection v5": v4 plus synthetic far-away training photos.

For every labeled training photo, two copies are shrunk to 20-50% (as if taken from
2-5x further away), lightly blurred, and pasted onto a random pollen-free background
photo, so the model sees small sacs surrounded by real plant clutter. Labels shrink with
the photo; sacs that end up under 5 px are dropped. Valid and test are unchanged.

    py scripts\\make_distance_set.py
"""
import os
import random
import shutil
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
SRC, DST = REPO / "pollen detection v4", REPO / "pollen detection v5"
COPIES, MIN_PX = 2, 5

rng = random.Random(0)
if DST.exists():
    shutil.rmtree(DST)
for split in ("train", "valid", "test"):
    (DST / split / "images").mkdir(parents=True)
    shutil.copytree(SRC / split / "labels", DST / split / "labels")
    for img in (SRC / split / "images").iterdir():
        os.link(img, DST / split / "images" / img.name)

labeled, bg = [], []
for img in sorted((SRC / "train" / "images").iterdir()):
    lab = SRC / "train" / "labels" / (img.stem + ".txt")
    (labeled if lab.exists() and lab.stat().st_size > 0 else bg).append(img)

made, boxes = [], 0
for img_path in labeled:
    img = cv2.imread(str(img_path))
    rows = [[float(x) for x in l.split()[1:5]] for l in (SRC / "train" / "labels" / (img_path.stem + ".txt")).read_text().splitlines() if l.strip()]
    for k in range(COPIES):
        canvas = cv2.imread(str(rng.choice(bg)))
        H, W = canvas.shape[:2]
        s = rng.uniform(0.2, 0.5)
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            small = cv2.GaussianBlur(small, (3, 3), 0)
        h, w = small.shape[:2]
        if h >= H or w >= W:
            continue
        ox, oy = rng.randint(0, W - w), rng.randint(0, H - h)
        canvas[oy : oy + h, ox : ox + w] = small
        lines = []
        for cx, cy, bw, bh in rows:
            if min(bw * w, bh * h) >= MIN_PX:
                lines.append(f"0 {(ox + cx * w) / W:.6f} {(oy + cy * h) / H:.6f} {bw * w / W:.6f} {bh * h / H:.6f}")
        if not lines:
            continue
        name = f"far{k}_{img_path.stem}"
        cv2.imwrite(str(DST / "train" / "images" / (name + ".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (DST / "train" / "labels" / (name + ".txt")).write_text("\n".join(lines) + "\n")
        made.append(f"./train/images/{name}.jpg")
        boxes += len(lines)

rng.shuffle(bg)
keep = [f"./train/images/{p.name}" for p in labeled] + made + sorted(f"./train/images/{p.name}" for p in bg[:1000])
(DST / "train_distance.txt").write_text("\n".join(keep) + "\n")
(DST / "data_distance.yaml").write_text(
    "# For Ultralytics (YOLO11): paths are relative to this file.\n"
    "# v4 labels plus synthetic far-away photos from scripts/make_distance_set.py, and 1,000 backgrounds.\n"
    "train: train_distance.txt\nval: valid/images\ntest: test/images\n\nnc: 1\nnames: ['pollen']\n")
print(len(labeled), "labeled,", len(made), "far-away photos with", boxes, "boxes")
