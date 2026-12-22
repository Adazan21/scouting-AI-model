"""Label audit, step 1: run the current best model once on every real photo.

Real photos = everything in "pollen detection v5" train/valid/test except the synthetic
far-away composites (far*_ from make_distance_set.py) and the web look-alikes (neg_* from
make_negatives_set.py). Detection is tiled (server/tiling.py) at conf 0.15. All boxes go
to label_audit/predictions.jsonl, one line per photo. Nothing in the dataset is changed.
Takes the shared GPU lock (runs/gpu.lock) for the duration of the run.

    .venv-rocm\\Scripts\\python.exe scripts\\audit_predict.py
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "pollen detection v5"
OUT = REPO / "label_audit"
LOCK = REPO / "runs" / "gpu.lock"
sys.path.insert(0, str(REPO))


def real_photos():
    for split in ("train", "valid", "test"):
        for p in sorted((DS / split / "images").iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if split == "train" and (p.name.startswith("neg_") or p.name.startswith("far")):
                continue
            yield split, p


def take_lock(owner="label-audit", wait=60, max_wait=3 * 3600):
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.txt").write_text(owner)
            return
        except FileExistsError:
            if time.time() - t0 > max_wait:
                raise SystemExit("GPU lock not free after 3 hours")
            print("GPU busy, waiting...", flush=True)
            time.sleep(wait)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO / "models" / "pollen_yolo11s_1280.pt"))
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    photos = list(real_photos())
    print(len(photos), "real photos", flush=True)

    take_lock()
    try:
        import cv2
        from ultralytics import YOLO
        from server.tiling import detect_tiled

        model = YOLO(args.weights)
        t0 = time.time()
        tmp = OUT / "predictions.jsonl.tmp"
        with open(tmp, "w") as f:
            for i, (split, path) in enumerate(photos):
                img = cv2.imread(str(path))
                if img is None:
                    print("unreadable", path, flush=True)
                    continue
                h, w = img.shape[:2]
                boxes, confs, _ = detect_tiled(model, img, tile=1280, overlap=0.2, conf=args.conf, device=args.device)
                f.write(json.dumps({
                    "image": f"{split}/images/{path.name}", "split": split, "w": w, "h": h,
                    "boxes": [[round(v, 1) for v in b] for b in boxes],
                    "confs": [round(c, 4) for c in confs]}) + "\n")
                if (i + 1) % 200 == 0:
                    print(i + 1, f"{time.time() - t0:.0f}s", flush=True)
        os.replace(tmp, OUT / "predictions.jsonl")
        print(f"done: {len(photos)} photos in {time.time() - t0:.0f}s (inference only)", flush=True)
    finally:
        shutil.rmtree(LOCK, ignore_errors=True)
        print("GPU lock released", flush=True)


if __name__ == "__main__":
    main()
