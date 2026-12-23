"""Box-level precision and recall at every confidence threshold, for the chart on the demo page.

Uses the same photos as the scorecard (the labelled validation and test splits, minus the photos
on the exclude lists). A box is correct when it overlaps a labelled sac with IoU 0.5 or more;
each label can be matched once, most confident box first.

    .venv-rocm\\Scripts\\python.exe scripts\\pr_curve.py

Writes runs/scorecards/pr_curve.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from evaluate import drop_excluded, iou, load_exclude_lists, read_labels, split_images, to_pixels  # noqa: E402

MATCH_IOU = 0.5
EXCLUDE = ["pollen detection v6/real/valid_leaked.txt", "pollen detection v6/real/test_leaked.txt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(REPO / "models" / "pollen_yolo11s_1280.pt"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    names, _ = load_exclude_lists([REPO / e for e in EXCLUDE])
    out = {"weights": Path(args.weights).name, "match_iou": MATCH_IOU, "splits": {}}
    for split in ("valid", "test"):
        files, _ = drop_excluded(split_images(split), names)
        hits, labels = [], 0          # hits: (confidence, correct)
        for p in files:
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            gts = to_pixels(read_labels(p), w, h)
            labels += len(gts)
            r = model.predict(im, imgsz=1280, conf=0.01, device=args.device, verbose=False)[0]
            used = set()
            for b, c in sorted(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()), key=lambda t: -t[1]):
                best, bi = 0.0, -1
                for i, g in enumerate(gts):
                    if i not in used:
                        v = iou(b, g)
                        if v > best:
                            best, bi = v, i
                ok = best >= MATCH_IOU
                if ok:
                    used.add(bi)
                hits.append((c, ok))
        hits.sort(key=lambda t: -t[0])
        curve, tp = [], 0
        for n, (c, ok) in enumerate(hits, 1):
            tp += ok
            curve.append((c, tp / n, tp / labels))
        def at(t):
            rows = [r for r in curve if r[0] >= t]
            return {"conf": t, "precision": round(rows[-1][1], 4), "recall": round(rows[-1][2], 4)} if rows else None
        step = max(1, len(curve) // 150)
        out["splits"][split] = {
            "photos": len(files), "labels": labels, "boxes": len(hits),
            "curve": [[round(c, 3), round(p, 4), round(r, 4)] for c, p, r in curve[::step]] + [[round(v, 4) for v in curve[-1]]],
            "points": [at(t) for t in (0.2, 0.35, 0.5, 0.6)],
        }
        print(split, len(files), labels, out["splits"][split]["points"], flush=True)
    (REPO / "runs" / "scorecards" / "pr_curve.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
