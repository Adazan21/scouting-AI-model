"""Score the two ways the browser page can check a photo that is larger than 1280 px.

  whole  the photo is shrunk so its long side is 1280 px and checked once
  tiled  the photo keeps its own size (up to 16 megapixels) and is checked in 1280 px tiles with
         20% overlap, merged with NMS at IoU 0.5 (server/tiling.py)
  both   the boxes of the two, merged the same way: the page's "full resolution" option

Both go through the same decision rule (server/grouping.py). The photos are held-out web photos
that are larger than 1280 px, so the modes really differ on them, and labelled close-ups enlarged
three times as a stand-in for full-size phone originals:

  web_cannabis/held_out      26 cannabis photos with labelled male sacs, 126 without
  negatives_thai/held_out    cannabis photos without male sacs

    .venv-rocm\\Scripts\\python.exe scripts\\tiling_score.py [--weights models/pollen_yolo11s_1280.pt]

Writes runs/scorecards/tiled_mode.json and docs/tiled_mode.md.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))
from grouping import WEAK_CONF, photo_verdict  # noqa: E402
from tiling import detect_tiled  # noqa: E402

TILE = 1280
MAX_PIXELS = 16_000_000      # the page's canvas limit
MATCH_IOU, MATCH_CONF = 0.3, 0.25   # a labelled sac counts as found by a box like this, as in evaluate.py
MODES = ("whole", "tiled", "both")
ENLARGE = 3                 # close-ups are enlarged this much to stand in for full-size phone originals
EXCLUDE = ["pollen detection v6/real/valid_leaked.txt", "pollen detection v6/real/test_leaked.txt"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def detect_whole(model, image, device):
    """Shrink to 1280 on the long side, detect once, return boxes in the photo's own pixels."""
    h, w = image.shape[:2]
    s = min(1.0, TILE / max(h, w))
    small = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else image
    r = model.predict(small, imgsz=TILE, conf=WEAK_CONF, device=device, verbose=False)[0]
    return [[v / s for v in b] for b in r.boxes.xyxy.tolist()], r.boxes.conf.tolist()


def detect_full(model, image, device):
    """Keep the photo's size (capped at 16 megapixels like the page) and detect in tiles."""
    h, w = image.shape[:2]
    s = min(1.0, math.sqrt(MAX_PIXELS / (h * w)))
    work = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else image
    boxes, confs, _ = detect_tiled(model, work, tile=TILE, overlap=0.2, conf=WEAK_CONF, device=device)
    return [[v / s for v in b] for b in boxes], confs


def detect_both(model, image, device):
    """The whole-photo pass and the tile pass together, merged like tile overlaps are."""
    import torch
    from torchvision.ops import nms
    b1, c1 = detect_whole(model, image, device)
    b2, c2 = detect_full(model, image, device)
    boxes, confs = b1 + b2, c1 + c2
    if not boxes:
        return [], []
    keep = nms(torch.tensor(boxes), torch.tensor(confs), 0.5).tolist()
    return [boxes[i] for i in keep], [confs[i] for i in keep]


def read_labels(path, w, h):
    rows = []
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return rows


def photo_sets():
    held = REPO / "web_cannabis" / "held_out"
    pos, neg = [], []
    for img in sorted((held / "images").iterdir()):
        lab = held / "labels" / (img.stem + ".txt")
        (pos if lab.exists() and lab.stat().st_size else neg).append((img, lab))
    thai = REPO / "negatives_thai"
    names = [n.strip() for n in (thai / "held_out.txt").read_text().split("\n") if n.strip()]
    thai_files = [(thai / "images" / n, None) for n in names if (thai / "images" / n).exists()]
    # close-ups from the labelled validation and test splits (duplicates of training photos removed)
    v5 = REPO / "pollen detection v5"
    skip = set()
    for e in EXCLUDE:
        skip |= {Path(l.strip().replace("\\", "/")).name for l in (REPO / e).read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.startswith("#")}
    close_pos, close_neg = [], []
    for split in ("valid", "test"):
        for img in sorted((v5 / split / "images").iterdir()):
            if img.name in skip:
                continue
            lab = v5 / split / "labels" / (img.stem + ".txt")
            (close_pos if lab.exists() and lab.stat().st_size else close_neg).append((img, lab))
    close_neg = close_neg[::3]
    return [
        ("closeup_sacs_x3", f"Close-up photos with sacs, enlarged {ENLARGE}x", "detected", close_pos),
        ("closeup_empty_x3", f"Photos without sacs from the same set, every third, enlarged {ENLARGE}x", "clear", close_neg),
        ("web_male", "Web cannabis photos with labelled male sacs", "detected", pos),
        ("web_no_male", "Web cannabis photos without male sacs", "clear", neg),
        ("thai_no_male", "Cannabis photos without male sacs, second source", "clear", thai_files),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(REPO / "models" / "pollen_yolo11s_1280.pt"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    out = {"weights": Path(args.weights).name, "sets": []}
    for key, title, expect, files in photo_sets():
        res = {"key": key, "title": title, "expect": expect, "photos": 0, "larger_than_1280": 0,
               "modes": {m: {"detected": 0, "possible": 0, "clear": 0, "sacs": 0, "sacs_found": 0, "tiles": 0} for m in MODES},
               "per_photo": {}}
        for n, (img, lab) in enumerate(files):
            image = cv2.imread(str(img))
            if image is None:
                continue
            if key.endswith("_x3"):
                image = cv2.resize(image, None, fx=ENLARGE, fy=ENLARGE, interpolation=cv2.INTER_CUBIC)
            h, w = image.shape[:2]
            res["photos"] += 1
            res["larger_than_1280"] += max(h, w) > TILE
            labels = read_labels(lab, w, h) if lab else []
            row = {"w": w, "h": h}
            for mode, fn in (("whole", detect_whole), ("tiled", detect_full), ("both", detect_both)):
                boxes, confs = fn(model, image, args.device)
                verdict, _ = photo_verdict(boxes, confs)
                m = res["modes"][mode]
                m[verdict] += 1
                good = [b for b, c in zip(boxes, confs) if c >= MATCH_CONF]
                m["sacs"] += len(labels)
                m["sacs_found"] += sum(any(iou(g, b) >= MATCH_IOU for b in good) for g in labels)
                row[mode] = verdict
            res["per_photo"][img.name] = row
            if (n + 1) % 50 == 0:
                print(f"  [{key}] {n + 1}/{len(files)}", flush=True)
        out["sets"].append(res)
        print(key, {m: {k: v for k, v in res["modes"][m].items() if k != "tiles"} for m in MODES}, flush=True)

    (REPO / "runs" / "scorecards").mkdir(parents=True, exist_ok=True)
    (REPO / "runs" / "scorecards" / "tiled_mode.json").write_text(json.dumps(out, indent=1))

    def pct(k, n):
        lo, hi = wilson(k, n)
        return f"{100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]" if n else "-"

    lines = ["# Whole photo at 1280 px against full-resolution tiles", "",
             f"Weights: `{out['weights']}`. Written by `scripts/tiling_score.py`.", "",
             "Three ways to check a photo larger than 1280 px. `whole` shrinks it to 1280 px on its long side and",
             "checks it once (the browser page with its full-resolution box unticked). `tiled` keeps the photo's",
             "own size (up to 16 megapixels) and checks it in 1280 px tiles with 20% overlap (the server and the",
             "scanners). `both` merges the boxes of the two with NMS at IoU 0.5 (the page with the box ticked).",
             "",
             "The web photos are held out and larger than 1280 px. The close-ups are the labelled validation and",
             "test photos enlarged three times, a stand-in for full-size phone originals. Brackets are 95% Wilson",
             "intervals.", "",
             "| Photos | Count | Mode | Detected | Possible | Clear | Flagged |",
             "|---|---:|---|---:|---:|---:|---|"]
    for s in out["sets"]:
        for mode in MODES:
            m = s["modes"][mode]
            lines.append(f"| {s['title']} | {s['photos']} | {mode} | {m['detected']} | {m['possible']} | {m['clear']} | "
                         f"{pct(m['detected'] + m['possible'], s['photos'])} |")
    male = next(s for s in out["sets"] if s["key"] == "web_male")
    lines += ["", "Labelled sacs found on the photos with male sacs (a box at confidence 0.25 or more overlapping the",
              "label with IoU 0.3 or more):", ""]
    for mode in MODES:
        m = male["modes"][mode]
        lines.append(f"- {mode}: {m['sacs_found']} of {m['sacs']} ({pct(m['sacs_found'], m['sacs'])})")
    lines += ["", "The labels on 16 of the 26 photos with sacs are partial (not every sac is boxed), so the share of",
              "sacs found is a comparison between the modes, not an absolute recall figure.", ""]
    (REPO / "docs" / "tiled_mode.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote docs/tiled_mode.md")


if __name__ == "__main__":
    main()
