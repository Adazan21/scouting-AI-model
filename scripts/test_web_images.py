"""Run the detector on the photos in web_test_images/ and draw the results.

Writes runs/web_test/sheet_*.jpg (photos sorted by top confidence, detections in red)
and runs/web_test/results.csv (one row per photo).

    .venv-rocm\\Scripts\\python.exe scripts\\test_web_images.py --device cpu
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO_DIR = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO_DIR / "runs" / "yolo11s_trimmed" / "weights" / "best.pt"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="web_test")
    args = p.parse_args()

    out = REPO_DIR / "runs" / args.out
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    images = sorted(q for q in (REPO_DIR / "web_test_images").iterdir() if q.suffix.lower() in (".jpg", ".png"))
    rows = []
    for path in images:
        res = model.predict(str(path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        confs = res.boxes.conf.tolist()
        img = res.orig_img.copy()
        thick = max(2, round(max(img.shape[:2]) / 300))
        for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.tolist(), confs):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), thick)
        rows.append((max(confs, default=0.0), len(confs), path.name, img))
    rows.sort(key=lambda r: -r[0])

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "detections", "top_confidence"])
        for top, n, name, _ in rows:
            w.writerow([name, n, f"{top:.2f}"])

    size, cols, per = 420, 3, 9
    for i in range(0, len(rows), per):
        tiles = []
        for j, (top, n, name, img) in enumerate(rows[i : i + per], i + 1):
            h, w_ = img.shape[:2]
            s = size / max(h, w_)
            small = cv2.resize(img, (round(w_ * s), round(h * s)))
            canvas = np.full((size, size, 3), 40, np.uint8)
            canvas[: small.shape[0], : small.shape[1]] = small
            cv2.rectangle(canvas, (0, 0), (size, 18), (0, 0, 0), -1)
            cv2.putText(canvas, f"#{j} {n} boxes top {top:.2f} {name[:26]}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(canvas)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"sheet_{i // per + 1:02d}.jpg"), np.vstack([np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)]))

    with_det = sum(1 for r in rows if r[1])
    print(f"{len(rows)} photos: {with_det} with detections, {len(rows) - with_det} with none; {sum(r[1] for r in rows)} boxes")


if __name__ == "__main__":
    main()
