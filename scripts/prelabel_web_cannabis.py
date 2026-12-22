"""Pre-label the photos in web_cannabis/images/ with two detectors.

The current model (models/pollen_yolo11s_1280.pt) finds nothing on many real web photos
that do show male sacs; the earlier "far" model (models/pollen_yolo11s_1280_far.pt) finds
about twice as many. Both are run, one after the other, on overlapping 1280 px tiles
(server/tiling.py) at a low confidence (0.15) so reviewers see weak guesses too.
web_cannabis_sheets.py merges the two results.

Writes one JSON line per photo to web_cannabis/predictions.jsonl (current model) and
web_cannabis/predictions_far.jsonl (far model):
    {"photo_id", "file", "width", "height", "boxes": [[x1, y1, x2, y2], ...], "confs": [...]}
Boxes are in pixels of the image as loaded by OpenCV (EXIF rotation applied), sorted by
confidence, highest first. The script can be re-run; photos already done are skipped.

The GPU is shared: the script waits for runs/gpu.lock and removes it when finished.

    python scripts/prelabel_web_cannabis.py
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web_cannabis"
LOCK = ROOT / "runs" / "gpu.lock"
MODELS = [(ROOT / "models" / "pollen_yolo11s_1280.pt", OUT / "predictions.jsonl"),
          (ROOT / "models" / "pollen_yolo11s_1280_far.pt", OUT / "predictions_far.jsonl")]
CONF = 0.15
OWNER = "web-positives"


def take_lock(max_wait=3 * 3600):
    start = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.txt").write_text(OWNER)
            return
        except FileExistsError:
            if time.time() - start > max_wait:
                raise SystemExit("GPU lock still held after 3 hours")
            print("GPU busy, waiting 60 s", flush=True)
            time.sleep(60)


def release_lock():
    try:
        if (LOCK / "owner.txt").read_text().strip() != OWNER:
            return  # not ours
        (LOCK / "owner.txt").unlink()
        os.rmdir(LOCK)
    except OSError as e:
        print("could not remove lock:", e, flush=True)


def pending(rows, out_path):
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["photo_id"] for line in f if line.strip()}
    return [r for r in rows if r["photo_id"] not in done]


def main():
    with open(OUT / "sources.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    jobs = [(m, o, pending(rows, o)) for m, o in MODELS]
    for m, o, todo in jobs:
        print(m.name, ":", len(rows), "photos,", len(todo), "to do", flush=True)
    if not any(todo for _, _, todo in jobs):
        return

    take_lock()
    try:
        import cv2
        from ultralytics import YOLO
        sys.path.insert(0, str(ROOT / "server"))
        from tiling import detect_tiled

        for model_path, out_path, todo in jobs:  # one model at a time
            if not todo:
                continue
            model = YOLO(str(model_path))
            with open(out_path, "a", encoding="utf-8") as out:
                for i, r in enumerate(todo, 1):
                    img = cv2.imread(str(OUT / "images" / r["file"]), cv2.IMREAD_COLOR)
                    if img is None:
                        print("unreadable", r["file"], flush=True)
                        continue
                    boxes, confs, _ = detect_tiled(model, img, tile=1280, overlap=0.2, conf=CONF, device=0, merge_iou=0.5)
                    order = sorted(range(len(confs)), key=lambda k: -confs[k])
                    out.write(json.dumps({"photo_id": r["photo_id"], "file": r["file"],
                                          "width": img.shape[1], "height": img.shape[0],
                                          "boxes": [[round(v, 1) for v in boxes[k]] for k in order],
                                          "confs": [round(confs[k], 4) for k in order]}) + "\n")
                    out.flush()
                    if i % 50 == 0:
                        print(model_path.name, i, "/", len(todo), flush=True)
            del model
            print("done ->", out_path, flush=True)
    finally:
        release_lock()


if __name__ == "__main__":
    main()
