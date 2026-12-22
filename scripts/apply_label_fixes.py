"""Build "pollen detection v4": v3 repaired plus the label fixes checked by eye.

Candidates come from scripts/find_label_fixes.py (runs/label_fix/candidates.csv). The ids
below are the ones accepted after looking at each crop: ADD = real pollen sacs that had no
label, REMOVE = labels that are clearly not pollen. The chosen rows are also saved to
"pollen detection v4/label_fixes.csv". Images are hard links; v3 is not modified.

    py scripts\\apply_label_fixes.py
"""
import csv
import os
import random
import shutil
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
SRC, DST = REPO / "pollen detection v3 repaired", REPO / "pollen detection v4"
ADD = {0, 1, 2, 28, 34, 36, 64, 68, 69, 70, 93, 97, 100, 111, 131, 112, 136, 144, 148, 154, 162, 163, 164, 178,
       188, 212, 213, 214, 219, 220, 222, 223, 229, 232, 243, 245, 247, 248, 249, 258, 273, 275, 284, 285, 286,
       298, 303, 324, 338, 341, 342, 344, 348, 350, 366, 367, 381, 383, 388, 389, 390, 393, 395, 396, 397}
REMOVE = {41, 147}


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


rows = list(csv.DictReader(open(REPO / "runs/label_fix/candidates.csv")))
chosen = [r for r in rows if int(r["id"]) in ADD | REMOVE]
assert len(chosen) == len(ADD | REMOVE)

if DST.exists():
    shutil.rmtree(DST)
for split in ("train", "valid", "test"):
    (DST / split / "images").mkdir(parents=True)
    shutil.copytree(SRC / split / "labels", DST / split / "labels")
    for img in (SRC / split / "images").iterdir():
        os.link(img, DST / split / "images" / img.name)

added = removed = 0
kept = {}
for r in sorted(chosen, key=lambda r: -float(r["conf"])):
    box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
    img = DST / r["image"]
    lab = img.parent.parent / "labels" / (img.stem + ".txt")
    h, w = cv2.imread(str(img)).shape[:2]
    if r["kind"] == "add":
        # skip an addition that mostly repeats one already accepted for this photo
        if any(inter(box, b) / min(area(box), area(b)) > 0.5 for b in kept.get(r["image"], [])):
            continue
        kept.setdefault(r["image"], []).append(box)
        line = f"0 {(box[0] + box[2]) / 2 / w:.6f} {(box[1] + box[3]) / 2 / h:.6f} {(box[2] - box[0]) / w:.6f} {(box[3] - box[1]) / h:.6f}"
        text = lab.read_text().rstrip("\n")
        lab.write_text(text + "\n" + line + "\n")
        added += 1
    else:
        out = []
        for line in lab.read_text().splitlines():
            v = line.split()
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            b = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            if max(abs(p - q) for p, q in zip(b, box)) < 1.5:
                removed += 1
            else:
                out.append(line)
        lab.write_text("\n".join(out) + ("\n" if out else ""))

with open(DST / "label_fixes.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(chosen)

labeled, bg = [], []
for img in sorted((DST / "train" / "images").iterdir()):
    lab = DST / "train" / "labels" / (img.stem + ".txt")
    (labeled if lab.exists() and lab.stat().st_size > 0 else bg).append(f"./train/images/{img.name}")
random.Random(0).shuffle(bg)
(DST / "train_bg1000.txt").write_text("\n".join(labeled + sorted(bg[:1000])) + "\n")
(DST / "data_bg1000.yaml").write_text(
    "# For Ultralytics (YOLO11): paths are relative to this file.\n"
    "# Roboflow \"male cannabis detection\" v2 (fit within 1280x1280, no augmentation) with labels corrected by\n"
    "# scripts/repair_labels.py and scripts/apply_label_fixes.py.\n"
    "# Training uses every labeled image plus 1,000 random background images (seed 0).\n"
    "train: train_bg1000.txt\nval: valid/images\ntest: test/images\n\nnc: 1\nnames: ['pollen']\n")
print("added", added, "removed", removed, "train labeled", len(labeled))
