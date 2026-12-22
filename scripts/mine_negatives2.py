"""Find which of the second-round no-pollen photos (negatives_web2/) still fool the detector.

Step 1 (needs the GPU, takes runs/gpu.lock): run the model on every photo the way the demo
page does (enlarge to 1280 px on the long side, overlapping 1280 px tiles, keep boxes from
confidence 0.15) and save every box to negatives_web2/predictions.jsonl. Re-running skips
photos already done.

Step 2 (no GPU): apply the demo page's alarm rules to each photo and write
  results.csv           one line per photo: taxon, verdict (detected / possible / clear), top confidence, boxes
  summary_by_taxon.csv  false-alarm counts and rates per taxon
  held_out.txt          every 5th photo (sorted by name), never to be trained on
  train_candidates.txt  the other photos, the ones that fooled the model first
  false_alarms/         contact sheets of the photos that raised an alarm, boxes drawn
Photos listed in exclude.txt (not really negatives) are left out of both lists and the rates.

    python scripts/mine_negatives2.py            # both steps
    python scripts/mine_negatives2.py --report   # step 2 only
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NEG = REPO / "negatives_web2"
IMG = NEG / "images"
WEIGHTS = REPO / "models" / "pollen_yolo11s_1280.pt"
LOCK = REPO / "runs" / "gpu.lock"
OWNER = "negatives-2"
TILE, OVERLAP, SAVE_CONF = 1280, 0.2, 0.15
# The demo page's rules (demo/index.html).
PAGE_CONF = 0.2      # boxes below this are never shown
CORE_CONF = 0.35     # a box this confident can start or form a cluster
TRAIN_FIRST_CONF = 0.3


# ---------- step 1: predictions ----------
def take_lock(max_wait=3 * 3600):
    start = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.txt").write_text(OWNER)
            return
        except FileExistsError:
            if time.time() - start > max_wait:
                raise SystemExit("GPU lock still held after 3 hours, giving up")
            print("GPU busy, waiting 60 s", flush=True)
            time.sleep(60)


def release_lock():
    try:
        (LOCK / "owner.txt").unlink(missing_ok=True)
        os.rmdir(LOCK)
    except OSError as e:
        print("could not remove lock:", e)


def predict(files):
    pred_path = NEG / "predictions.jsonl"
    done = set()
    if pred_path.exists():
        with open(pred_path, encoding="utf-8") as f:
            done = {json.loads(line)["file"] for line in f if line.strip()}
    todo = [f for f in files if f not in done]
    print(f"{len(done)} photos already predicted, {len(todo)} to do", flush=True)
    if not todo:
        return
    take_lock()
    try:
        import cv2
        from ultralytics import YOLO
        sys.path.insert(0, str(REPO / "server"))
        from tiling import detect_tiled
        model = YOLO(str(WEIGHTS))
        with open(pred_path, "a", encoding="utf-8") as out:
            for i, name in enumerate(todo):
                image = cv2.imread(str(IMG / name))
                if image is None:
                    rec = {"file": name, "error": "unreadable"}
                else:
                    h, w = image.shape[:2]
                    scale = max(TILE / max(h, w), 1.0)     # the page enlarges small pictures to 1280 px
                    if scale > 1:
                        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
                    boxes, confs, _ = detect_tiled(model, image, tile=TILE, overlap=OVERLAP, conf=SAVE_CONF,
                                                   device=0, merge_iou=0.5)
                    rec = {"file": name, "width": w, "height": h,
                           "boxes": [[round(v / scale, 1) for v in b] + [round(c, 4)] for b, c in zip(boxes, confs)]}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                if (i + 1) % 200 == 0:
                    print(f"{i + 1}/{len(todo)}", flush=True)
    finally:
        release_lock()
    print("predictions saved, GPU lock released", flush=True)


# ---------- step 2: the page's alarm rules ----------
def group_detections(boxes):
    """boxes: [x1, y1, x2, y2, conf]. Returns clusters as dicts with count, top, strong, members."""
    boxes = [b for b in boxes if b[4] >= PAGE_CONF]
    core = [b for b in boxes if b[4] >= CORE_CONF]
    weak = [b for b in boxes if b[4] < CORE_CONF]

    def grow(b):
        m = max(b[2] - b[0], b[3] - b[1])       # reach out one box-width each way
        return (b[0] - m, b[1] - m, b[2] + m, b[3] + m)

    def touches(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    grown = [grow(b) for b in core]
    parent = list(range(len(core)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(core)):
        for j in range(i + 1, len(core)):
            if touches(grown[i], grown[j]):
                parent[find(i)] = find(j)
    by_root = {}
    for i, b in enumerate(core):
        g = by_root.setdefault(find(i), {"members": [], "idx": [], "top": 0.0})
        g["members"].append(b)
        g["idx"].append(i)
        g["top"] = max(g["top"], b[4])
    # A weaker box right beside a confirmed cluster (two or more confident boxes) joins it.
    confirmed = [g for g in by_root.values() if len(g["members"]) >= 2]
    for g in confirmed:
        g["core"] = [grown[i] for i in g["idx"]]
    for b in weak:
        box = grow(b)
        for g in confirmed:
            if any(touches(c, box) for c in g["core"]):
                g["members"].append(b)
                break

    def same_sac(a, b):
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            return False
        small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return w * h / small > 0.5

    groups = []
    for g in by_root.values():
        kept = []
        for b in sorted(g["members"], key=lambda b: -b[4]):
            if not any(same_sac(k, b) for k in kept):
                kept.append(b)
        g["members"], g["count"] = kept, len(kept)
        if g["count"] == 1 and g["top"] < 0.5:      # lone weak box: ignored
            continue
        g["strong"] = g["count"] >= 3 or g["top"] >= 0.6
        groups.append(g)
    return groups


def verdict(groups):
    if any(g["strong"] for g in groups):
        return "detected"
    return "possible" if groups else "clear"


def contact_sheets(alarms, taxon_of):
    """alarms: list of (file, verdict, top, groups, boxes). 12 photos per sheet, worst first."""
    from PIL import Image, ImageDraw
    out = NEG / "false_alarms"
    out.mkdir(exist_ok=True)
    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    cell, cols, rows_per = 560, 4, 3
    index = []
    for s in range(0, len(alarms), cols * rows_per):
        sheet = Image.new("RGB", (cols * cell, rows_per * (cell + 34)), "white")
        name = f"sheet_{s // (cols * rows_per) + 1:03d}.jpg"
        for k, (file, v, top, groups, boxes) in enumerate(alarms[s:s + cols * rows_per]):
            try:
                im = Image.open(IMG / file).convert("RGB")
            except Exception:
                continue
            f = cell / max(im.size)
            im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))))
            d = ImageDraw.Draw(im)
            for b in boxes:                              # every box the page would keep, thin white
                if b[4] >= PAGE_CONF:
                    d.rectangle([b[0] * f, b[1] * f, b[2] * f, b[3] * f], outline="white", width=1)
            for g in groups:                             # clusters: red = "detected", orange = "possible"
                xs1 = min(b[0] for b in g["members"]); ys1 = min(b[1] for b in g["members"])
                xs2 = max(b[2] for b in g["members"]); ys2 = max(b[3] for b in g["members"])
                colour = (255, 40, 30) if g["strong"] else (255, 170, 0)
                d.rectangle([xs1 * f - 4, ys1 * f - 4, xs2 * f + 4, ys2 * f + 4], outline=colour, width=3)
                d.text((xs1 * f, max(0, ys1 * f - 16)), f"{g['count']} / {g['top']:.2f}", fill=colour)
            x, y = (k % cols) * cell, (k // cols) * (cell + 34)
            sheet.paste(im, (x, y + 34))
            dd = ImageDraw.Draw(sheet)
            dd.text((x + 4, y + 2), f"{file}  {v} {top:.2f}", fill="black")
            dd.text((x + 4, y + 17), taxon_of.get(file, ""), fill="black")
            index.append((name, file, taxon_of.get(file, ""), v, f"{top:.3f}"))
        sheet.save(out / name, quality=85)
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "file", "taxon", "verdict", "top_conf"])
        w.writerows(index)


def report(sources):
    taxon_of = {r["file"]: r["taxon"] for r in sources}
    group_of = {r["taxon"]: r["group"] for r in sources}
    preds = {}
    with open(NEG / "predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                preds[rec["file"]] = rec
    ex_path = NEG / "exclude.txt"
    exclude = set()
    if ex_path.exists():
        exclude = {l.split()[0] for l in ex_path.read_text(encoding="utf-8").splitlines()
                   if l.strip() and not l.startswith("#")}
    files = sorted(f for f in taxon_of if f in preds and "boxes" in preds[f])
    unreadable = sorted(f for f in taxon_of if f not in preds or "boxes" not in preds[f])

    rows, alarms, first, rest, held = [], [], [], [], []
    per = defaultdict(lambda: {"photos": 0, "detected": 0, "possible": 0, "any_box_030": 0, "top": 0.0})
    for i, file in enumerate(files):                     # i counts every readable photo: stable held-out split
        boxes = preds[file]["boxes"]
        groups = group_detections(boxes)
        v = verdict(groups)
        shown = [b for b in boxes if b[4] >= PAGE_CONF]
        top = max((b[4] for b in boxes), default=0.0)
        is_held = i % 5 == 0
        excluded = file in exclude
        rows.append({"file": file, "taxon": taxon_of[file], "group": group_of[taxon_of[file]], "verdict": v,
                     "top_conf": f"{top:.4f}", "n_boxes_015": len(boxes), "n_boxes_020": len(shown),
                     "n_boxes_035": sum(b[4] >= CORE_CONF for b in boxes),
                     "split": "excluded" if excluded else ("held_out" if is_held else "train_candidate")})
        if excluded:
            continue
        p = per[taxon_of[file]]
        p["photos"] += 1
        p["top"] = max(p["top"], top)
        if v != "clear":
            p[v] += 1
            alarms.append((file, v, top, groups, boxes))
        if top >= TRAIN_FIRST_CONF:
            p["any_box_030"] += 1
        if is_held:
            held.append(file)
        elif v != "clear" or top >= TRAIN_FIRST_CONF:
            first.append((top, file))
        else:
            rest.append(file)

    with open(NEG / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (NEG / "held_out.txt").write_text("\n".join(held) + "\n")
    first.sort(key=lambda t: (-t[0], t[1]))
    (NEG / "train_candidates.txt").write_text("\n".join([f for _, f in first] + rest) + "\n")

    table = []
    for taxon, p in per.items():
        fa = p["detected"] + p["possible"]
        table.append({"taxon": taxon, "group": group_of[taxon], "photos": p["photos"], "detected": p["detected"],
                      "possible": p["possible"], "alarm_rate": f"{fa / p['photos']:.3f}",
                      "detected_rate": f"{p['detected'] / p['photos']:.3f}",
                      "photos_with_box_030": p["any_box_030"], "max_conf": f"{p['top']:.3f}"})
    table.sort(key=lambda r: (-float(r["alarm_rate"]), -float(r["detected_rate"]), r["taxon"]))
    with open(NEG / "summary_by_taxon.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)

    n = sum(p["photos"] for p in per.values())
    det = sum(p["detected"] for p in per.values())
    pos = sum(p["possible"] for p in per.values())
    print(f"{n} photos, {len(per)} taxa ({len(exclude)} excluded, {len(unreadable)} unreadable)")
    print(f"detected {det} ({det / n:.1%}), possible {pos} ({pos / n:.1%}), any alarm {(det + pos) / n:.1%}")
    hd = [r for r in rows if r["split"] == "held_out"]
    ha = sum(r["verdict"] != "clear" for r in hd)
    print(f"held out {len(held)} (alarms {ha}, {ha / max(1, len(hd)):.1%}); train candidates {len(first) + len(rest)}, "
          f"{len(first)} of them listed first (alarm or a box >= {TRAIN_FIRST_CONF})")
    by_group = defaultdict(lambda: [0, 0, 0])
    for r in table:
        g = by_group[r["group"]]
        g[0] += r["photos"]; g[1] += r["detected"]; g[2] += r["possible"]
    for gname, (a, b, c) in by_group.items():
        print(f"  {gname:26s} {a:5d} photos  detected {b:3d}  possible {c:3d}  alarm rate {(b + c) / a:.1%}")
    print(f"{'taxon':30s} photos det pos  rate  maxconf")
    for r in table:
        print(f"{r['taxon']:30s} {r['photos']:5d} {r['detected']:3d} {r['possible']:3d} {float(r['alarm_rate']):6.1%} {r['max_conf']}")
    alarms.sort(key=lambda a: (a[1] != "detected", -a[2]))
    contact_sheets(alarms, taxon_of)
    print(f"{len(alarms)} alarm photos drawn into {NEG / 'false_alarms'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="skip the model run, only rebuild the tables and sheets")
    args = ap.parse_args()
    with open(NEG / "sources.csv", newline="", encoding="utf-8") as f:
        sources = [r for r in csv.DictReader(f) if (IMG / r["file"]).exists()]
    if not args.report:
        predict(sorted(r["file"] for r in sources))
    report(sources)


if __name__ == "__main__":
    main()
