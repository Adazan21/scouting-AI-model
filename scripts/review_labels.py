"""Find validation images where the model and the labels disagree, and draw them for review.

Writes contact sheets to runs/label_review/:
  unlabeled_*.jpg  confident detections with no label nearby (possible missing labels)
  missed_*.jpg     labeled boxes the model does not find (possible bad labels, or hard cases)
Each case shows the whole image on the left and a zoom on the box on the right.
Green = label, red = model detection.

    .venv-rocm\\Scripts\\python.exe scripts\\review_labels.py
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "pollen detection v2"
GREEN, RED = (0, 220, 0), (0, 0, 255)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path, w, h):
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def tile(img, labels, preds, focus, caption, size=320):
    """Whole image + zoom on `focus`, with labels (green) and detections (red) drawn."""
    drawn = img.copy()
    for b in labels:
        cv2.rectangle(drawn, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GREEN, 2)
    for b, _ in preds:
        cv2.rectangle(drawn, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), RED, 2)
    h, w = img.shape[:2]
    cx, cy = (focus[0] + focus[2]) / 2, (focus[1] + focus[3]) / 2
    half = max(focus[2] - focus[0], focus[3] - focus[1], 60) * 1.5
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    x2, y2 = int(min(w, cx + half)), int(min(h, cy + half))
    # Zoom shows the clean image with only a thin outline, so the object itself stays visible.
    zoom = img[y1:y2, x1:x2].copy()
    scale = size / max(zoom.shape[:2])
    zoom = cv2.resize(zoom, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), 40, np.uint8)
    canvas[: zoom.shape[0], : zoom.shape[1]] = zoom[:size, :size]
    left = cv2.resize(drawn, (size, size))
    out = np.hstack([left, canvas])
    cv2.rectangle(out, (0, 0), (2 * size, 18), (0, 0, 0), -1)
    cv2.putText(out, caption, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def sheets(tiles, out_dir, prefix, per_sheet=8, cols=2):
    for i in range(0, len(tiles), per_sheet):
        chunk = tiles[i : i + per_sheet]
        while len(chunk) % cols:
            chunk.append(np.zeros_like(chunk[0]))
        rows = [np.hstack(chunk[r : r + cols]) for r in range(0, len(chunk), cols)]
        cv2.imwrite(str(out_dir / f"{prefix}_{i // per_sheet + 1:02d}.jpg"), np.vstack(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO_DIR / "runs" / "yolo11s_trimmed" / "weights" / "best.pt"))
    p.add_argument("--split", default="valid")
    p.add_argument("--top", type=int, default=40, help="how many cases of each kind to draw")
    args = p.parse_args()

    out_dir = REPO_DIR / "runs" / "label_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    images = sorted((DATA_DIR / args.split / "images").iterdir())

    unlabeled, missed = [], []  # (score, image path, focus box)
    cache = {}
    for start in range(0, len(images), 32):
        batch = images[start : start + 32]
        for path, res in zip(batch, model.predict([str(b) for b in batch], conf=0.05, verbose=False)):
            h, w = res.orig_shape
            labels = read_labels(DATA_DIR / args.split / "labels" / (path.stem + ".txt"), w, h)
            preds = [(tuple(b), float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
            cache[path] = (labels, preds)
            for box, conf in preds:
                # Confident detection that overlaps no label at all.
                if conf >= 0.25 and all(iou(box, g) < 0.1 for g in labels):
                    unlabeled.append((conf, path, box))
            for g in labels:
                # Label with no detection on it, even at very low confidence.
                best = max((c for b, c in preds if iou(b, g) >= 0.3), default=0.0)
                if best < 0.25:
                    missed.append((best, path, g))

    unlabeled.sort(key=lambda t: -t[0])
    missed.sort(key=lambda t: t[0])
    with open(out_dir / "cases.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "index", "score", "image", "x1", "y1", "x2", "y2"])
        for kind, cases in (("unlabeled", unlabeled), ("missed", missed)):
            tiles = []
            for i, (score, path, box) in enumerate(cases, 1):
                wr.writerow([kind, i, f"{score:.2f}", path.name] + [round(v) for v in box])
                if i <= args.top:
                    labels, preds = cache[path]
                    shown = [pr for pr in preds if pr[1] >= 0.25]
                    tiles.append(tile(cv2.imread(str(path)), labels, shown, box, f"{kind} #{i} conf {score:.2f} {path.name[:34]}"))
            if tiles:
                sheets(tiles, out_dir, kind)

    n_labels = sum(len(v[0]) for v in cache.values())
    print(f"{len(images)} images, {n_labels} labels")
    print(f"{len(unlabeled)} confident detections with no label, {len(missed)} labels the model misses")
    print(f"sheets written to {out_dir}")


if __name__ == "__main__":
    main()
