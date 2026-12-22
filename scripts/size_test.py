"""Measure how detection falls off as pollen sacs get smaller in the picture.

Shrinks every labeled valid/test photo by several factors, runs the model on each shrunken
copy at its own resolution, and reports the share of labeled sacs found, grouped by how
many pixels wide the sac is after shrinking. This says how many pixels per sac the camera
must deliver, which converts directly into distance for a given lens.

    .venv-rocm\\Scripts\\python.exe scripts\\size_test.py --weights models\\pollen_yolo11s_1280.pt
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
BINS = [(0, 4), (4, 6), (6, 8), (8, 12), (12, 16), (16, 24), (24, 40), (40, 80), (80, 9999)]
SCALES = [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08]


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO / "models" / "pollen_yolo11s_1280.pt"))
    p.add_argument("--dataset", default="pollen detection v4")
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()
    model = YOLO(args.weights)
    found = {b: [0, 0] for b in BINS}
    per_scale = {s: [0, 0, 0] for s in SCALES}  # found, labels, detections
    for split in ("valid", "test"):
        for lab in sorted((REPO / args.dataset / split / "labels").glob("*.txt")):
            lines = [l.split() for l in lab.read_text().splitlines() if l.strip()]
            if not lines:
                continue
            img = cv2.imread(str(lab.parent.parent / "images" / (lab.stem + ".jpg")))
            for s in SCALES:
                small = img if s == 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                h, w = small.shape[:2]
                size = max(64, (max(h, w) + 31) // 32 * 32)
                r = model.predict(small, imgsz=size, conf=args.conf, device=0, verbose=False)[0]
                dets = r.boxes.xyxy.cpu().numpy().tolist()
                per_scale[s][2] += len(dets)
                for v in lines:
                    cx, cy, bw, bh = (float(x) for x in v[1:5])
                    gt = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                    px = min(bw * w, bh * h)
                    hit = any(iou(gt, d) >= 0.3 for d in dets)
                    b = next(b for b in BINS if b[0] <= px < b[1])
                    found[b][1] += 1
                    found[b][0] += hit
                    per_scale[s][1] += 1
                    per_scale[s][0] += hit
    print("sac size in pixels (shorter side) -> share of labeled sacs found")
    for b, (f, n) in found.items():
        if n:
            print(f"  {b[0]:>3}-{b[1]:<4} px: {f / n:5.0%}  ({f}/{n})")
    print("by shrink factor: found / labels, boxes drawn")
    for s, (f, n, d) in per_scale.items():
        print(f"  x{s:<4}: {f / n:5.0%}  ({f}/{n}), {d} boxes")


if __name__ == "__main__":
    main()
