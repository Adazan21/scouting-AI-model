"""Add missing pollen labels where two trained models agree.

Copies "pollen detection v3" to "pollen detection v3 repaired" (images are hard links, so
no extra disk space) and, for train and valid, appends a label for every detection that
  - one model gives at least --conf, and
  - the other model also finds (overlap IoU >= 0.3, confidence >= 0.25), and
  - does not overlap any existing label.
The test split is copied unchanged. Original labels are never edited.
Also writes runs/label_repair/added_*.jpg so the additions can be checked by eye.

    .venv-rocm\\Scripts\\python.exe scripts\\repair_labels.py
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
SRC, DST = REPO / "pollen detection v3", REPO / "pollen detection v3 repaired"
MODELS = [(REPO / "runs/yolo11s_1280/weights/best.pt", 1280), (REPO / "runs/yolo11s_trimmed/weights/best.pt", 640)]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path, w, h):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conf", type=float, default=0.6)
    args = p.parse_args()

    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "valid", "test"):
        (DST / split / "images").mkdir(parents=True)
        shutil.copytree(SRC / split / "labels", DST / split / "labels")
        for img in (SRC / split / "images").iterdir():
            os.link(img, DST / split / "images" / img.name)
    for f in ("data_trimmed.yaml", "train_trimmed.txt"):
        shutil.copy(SRC / f, DST / f)

    models = [(YOLO(str(w)), sz) for w, sz in MODELS]
    review_dir = REPO / "runs" / "label_repair"
    review_dir.mkdir(parents=True, exist_ok=True)
    tiles, stats = [], {}
    for split in ("train", "valid"):
        added = touched = new_positive = 0
        for img in sorted((DST / split / "images").iterdir()):
            preds = []
            for model, sz in models:
                r = model.predict(str(img), imgsz=sz, conf=0.25, verbose=False)[0]
                preds.append(list(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())))
                h, w = r.orig_shape
            lab_path = DST / split / "labels" / (img.stem + ".txt")
            labels = read_labels(lab_path, w, h)
            new = []
            for i in (0, 1):
                for box, c in preds[i]:
                    if c < args.conf or not any(iou(box, b) >= 0.3 for b, _ in preds[1 - i]):
                        continue
                    if any(iou(box, g) >= 0.1 for g in labels + new):
                        continue
                    new.append(box)
            if not new:
                continue
            added += len(new); touched += 1; new_positive += not labels
            with open(lab_path, "a") as f:
                for x1, y1, x2, y2 in new:
                    f.write(f"\n0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            lab_path.write_text(lab_path.read_text().strip() + "\n")
            canvas = cv2.imread(str(img))
            for g in labels:
                cv2.rectangle(canvas, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 220, 0), 3)
            for g in new:
                cv2.rectangle(canvas, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (255, 0, 255), 3)
            tiles.append((split, img.name, canvas))
        stats[split] = (added, touched, new_positive)
        print(f"{split}: added {added} labels on {touched} images ({new_positive} of them had no labels before)")

    # Training list: every image that now has labels, plus half as many backgrounds.
    labeled, bg = [], []
    for img in sorted((DST / "train" / "images").iterdir()):
        lab = DST / "train" / "labels" / (img.stem + ".txt")
        (labeled if lab.exists() and lab.stat().st_size else bg).append(img)
    keep = random.Random(0).sample(bg, min(len(bg), len(labeled) // 2))
    (DST / "train_trimmed.txt").write_text("\n".join(f"./train/images/{q.name}" for q in sorted(labeled + keep)) + "\n")
    print(f"train list: {len(labeled)} labeled + {len(keep)} backgrounds")

    random.Random(0).shuffle(tiles)
    size = 420
    for i in range(0, min(len(tiles), 36), 9):
        row_imgs = []
        for split, name, canvas in tiles[i : i + 9]:
            h, w = canvas.shape[:2]
            s = size / max(h, w)
            small = cv2.resize(canvas, (round(w * s), round(h * s)))
            t = np.full((size, size, 3), 40, np.uint8)
            t[: small.shape[0], : small.shape[1]] = small
            cv2.putText(t, f"{split} {name[:40]}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            row_imgs.append(t)
        while len(row_imgs) % 3:
            row_imgs.append(np.zeros_like(row_imgs[0]))
        cv2.imwrite(str(review_dir / f"added_{i // 9 + 1:02d}.jpg"), np.vstack([np.hstack(row_imgs[r : r + 3]) for r in range(0, len(row_imgs), 3)]))


if __name__ == "__main__":
    main()
