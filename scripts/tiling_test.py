"""Compare whole-frame detection with tiled detection on simulated 4K camera frames.

Each simulated frame is a 3840x2160 canvas holding six labeled valid/test photos at their
full detail, the way a 4K camera would see six plants at once. "whole" shrinks the frame
to 1280 px like the old server; "tiled" uses server/tiling.py.

    .venv-rocm\\Scripts\\python.exe scripts\\tiling_test.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))
from tiling import detect_tiled  # noqa: E402

W, H, CW, CH = 3840, 2160, 1280, 1080


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    model = YOLO(str(REPO / "models" / "pollen_yolo11s_1280.pt"))
    labs = [l for s in ("valid", "test") for l in sorted((REPO / "pollen detection v4" / s / "labels").glob("*.txt")) if l.stat().st_size]
    stats = {"whole": [0, 0], "tiled": [0, 0]}
    total = 0
    for n in range(0, len(labs) - 5, 6):
        canvas = np.full((H, W, 3), 60, np.uint8)
        gts = []
        for j, lab in enumerate(labs[n : n + 6]):
            img = cv2.imread(str(lab.parent.parent / "images" / (lab.stem + ".jpg")))
            s = min(CW / img.shape[1], CH / img.shape[0], 1.0)
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
            h, w = img.shape[:2]
            ox, oy = (j % 3) * CW, (j // 3) * CH
            canvas[oy : oy + h, ox : ox + w] = img
            for v in (l.split() for l in lab.read_text().splitlines() if l.strip()):
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                gts.append((ox + (cx - bw / 2) * w, oy + (cy - bh / 2) * h, ox + (cx + bw / 2) * w, oy + (cy + bh / 2) * h))
        total += len(gts)
        r = model.predict(canvas, imgsz=1280, conf=0.4, device=0, verbose=False)[0]
        results = {"whole": r.boxes.xyxy.cpu().numpy().tolist(), "tiled": detect_tiled(model, canvas, conf=0.4, device=0)[0]}
        for k, dets in results.items():
            stats[k][0] += sum(any(iou(g, d) >= 0.3 for d in dets) for g in gts)
            stats[k][1] += len(dets)
    for k, (f, d) in stats.items():
        print(f"{k}: found {f}/{total} labeled sacs ({f / total:.0%}), drew {d} boxes")


if __name__ == "__main__":
    main()
