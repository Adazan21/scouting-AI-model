"""List likely label mistakes using the fold models (see make_folds.py).

Every labeled photo is checked by the fold model that never trained on it:
  add     - the model finds a pollen sac where there is no label
  suspect - a label the model does not detect at all (possibly a wrong label)
Writes runs/label_fix/candidates.csv and numbered contact sheets (sheet_add_*.jpg,
sheet_suspect_*.jpg) for checking by eye. Green = existing labels, red = proposed
new label, yellow = suspect label. Nothing in the dataset is changed.

    .venv-rocm\\Scripts\\python.exe scripts\\find_label_fixes.py
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "pollen detection v3 repaired"
OUT = REPO / "runs" / "label_fix"
TILE, COLS, ROWS = 400, 4, 3


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def overlaps(a, b):
    """True when the boxes share a real part of either one (IoU or containment)."""
    i = inter(a, b)
    return i > 0 and (i / (area(a) + area(b) - i) >= 0.1 or i / min(area(a), area(b)) >= 0.3)


def read_labels(path, w, h):
    out = []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) >= 5:
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def tile(img, labels, box, color, text):
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(max(box[2] - box[0], box[3] - box[1]) * 1.5, 160)
    x1, y1, x2, y2 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
    crop = img[y1:y2, x1:x2].copy()
    s = TILE / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s)
    for b in labels:
        cv2.rectangle(crop, (int((b[0] - x1) * s), int((b[1] - y1) * s)), (int((b[2] - x1) * s), int((b[3] - y1) * s)), (0, 220, 0), 1)
    cv2.rectangle(crop, (int((box[0] - x1) * s), int((box[1] - y1) * s)), (int((box[2] - x1) * s), int((box[3] - y1) * s)), color, 2)
    canvas = np.zeros((TILE, TILE, 3), np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    cv2.rectangle(canvas, (0, 0), (150, 24), (0, 0, 0), -1)
    cv2.putText(canvas, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--add-conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("sheet_*.jpg"):
        f.unlink()

    rows, tiles = [], {"add": [], "suspect": []}
    for k in range(3):
        model = YOLO(str(REPO / "runs" / f"fold{k}" / "weights" / "best.pt"))
        for rel in (DS / f"fold{k}_held.txt").read_text().split("\n"):
            if not rel:
                continue
            path = DS / rel
            img = cv2.imread(str(path))
            h, w = img.shape[:2]
            labels = read_labels(path.parent.parent / "labels" / (path.stem + ".txt"), w, h)
            r = model.predict(img, imgsz=args.imgsz, conf=0.05, device=0, verbose=False)[0]
            dets = [(tuple(b), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
            found = []
            for box, conf in dets:
                if conf >= args.add_conf and not any(overlaps(box, l) for l in labels):
                    found.append(("add", box, conf))
            for l in labels:
                if not any(overlaps(l, box) for box, _ in dets):
                    found.append(("suspect", l, 0.0))
            for kind, box, conf in found:
                i = len(rows)
                rows.append([i, kind, rel, *(round(v, 1) for v in box), round(conf, 3)])
                color = (0, 0, 255) if kind == "add" else (0, 255, 255)
                tiles[kind].append(tile(img, labels, box, color, f"{i} {conf:.2f}" if kind == "add" else str(i)))

    with open(OUT / "candidates.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "kind", "image", "x1", "y1", "x2", "y2", "conf"])
        wr.writerows(rows)
    for kind, ts in tiles.items():
        per = COLS * ROWS
        for n in range(0, len(ts), per):
            sheet = np.zeros((ROWS * TILE, COLS * TILE, 3), np.uint8)
            for j, t in enumerate(ts[n : n + per]):
                sheet[(j // COLS) * TILE : (j // COLS + 1) * TILE, (j % COLS) * TILE : (j % COLS + 1) * TILE] = t
            cv2.imwrite(str(OUT / f"sheet_{kind}_{n // per + 1:03d}.jpg"), sheet)
        print(kind, len(ts))


if __name__ == "__main__":
    main()
