"""Why does the model miss photos that contain labelled pollen sacs?

    .venv-rocm\\Scripts\\python.exe scripts\\analyse_misses.py            (stats + renders)
    .venv-rocm\\Scripts\\python.exe scripts\\analyse_misses.py --no-render
    .venv-rocm\\Scripts\\python.exe scripts\\analyse_misses.py --zoom      (viewing sheets, after the first run)

CPU only, no torch: reads the raw predictions cached by scripts/evaluate.py
(runs/scorecards/cache/<weights key>/pred_valid.json and pred_test.json), reproduces the
web page's photo verdict (server/grouping.py) for every valid/test photo with labels, and writes

  runs/analysis/misses.csv        one row per labelled photo (missed, possible AND detected)
  runs/analysis/missed/NNN_*.jpg  missed/possible photos, labels green, predictions red
  runs/analysis/summary.json      missed-vs-detected comparison, near-miss counts
                                  (+ cause counts when runs/analysis/miss_causes.csv exists)

The cache only holds predictions with confidence >= 0.2 (WEAK_CONF), so "best confidence"
is 0 when the model produced nothing at or above 0.2.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))
import grouping  # noqa: E402  (pure Python, read only)

DATASET = "pollen detection v5"
SPLITS = ("valid", "test")
CACHE = REPO / "runs" / "scorecards" / "cache" / "pollen_yolo11s_1280_c1b5deb4c5"
OUT = REPO / "runs" / "analysis"
MATCH_IOU = 0.3
RENDER_MAX = 1600
RENDER_MIN_CONF = 0.15


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def read_labels(image_path, w, h):
    lab = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
    out = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def verdict_with(boxes, confs, **rules):
    """Photo verdict with some grouping constants temporarily changed."""
    old = {k: getattr(grouping, k) for k in rules}
    try:
        for k, v in rules.items():
            setattr(grouping, k, v)
        return grouping.photo_verdict(boxes, confs, rules.get("CORE_CONF", old.get("CORE_CONF", grouping.CORE_CONF)),
                                      grouping.WEAK_CONF)[0]
    finally:
        for k, v in old.items():
            setattr(grouping, k, v)


def image_stats(img, labels):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, g, r = (float(img[..., i].mean()) for i in range(3))
    # sharpness inside the label boxes (padded), where it matters
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lab_sharp = []
    for x0, y0, x1, y1 in labels:
        p = max(4, int(0.25 * max(x1 - x0, y1 - y0)))
        c = lap[max(0, int(y0) - p):int(y1) + p, max(0, int(x0) - p):int(x1) + p]
        if c.size:
            lab_sharp.append(float(c.var()))
    sat = hsv[..., 1].astype(np.float32)
    hue = hsv[..., 0].astype(np.float32) * 2.0           # degrees
    wgt = sat + 1e-3                                     # saturation-weighted circular mean hue
    ang = np.deg2rad(hue)
    mean_hue = float(np.rad2deg(np.arctan2((np.sin(ang) * wgt).sum(), (np.cos(ang) * wgt).sum())) % 360)
    return {
        "sharpness": round(float(lap.var()), 1),
        "label_sharpness": round(statistics.median(lab_sharp), 1) if lab_sharp else "",
        "brightness": round(float(gray.mean()), 1),
        "contrast": round(float(gray.std()), 1),
        "saturation": round(float(sat.mean()), 1),
        "mean_hue": round(mean_hue, 0),
        "r_over_g": round(r / max(g, 1e-6), 3),
        "b_over_g": round(b / max(g, 1e-6), 3),
        "green_share": round(float(((hue > 60) & (hue < 170) & (sat > 40)).mean()), 3),
        "magenta_share": round(float(((hue > 260) & (hue < 345) & (sat > 60)).mean()), 3),
    }


def render(img, labels, boxes, confs, dst):
    s = min(1.0, RENDER_MAX / max(img.shape[:2]))
    up = 1.0
    if max(img.shape[:2]) < 1000:                         # small photos: enlarge so boxes are readable
        up = 1000 / max(img.shape[:2])
    s *= up
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if s != 1 else img.copy()
    for x0, y0, x1, y1 in labels:
        cv2.rectangle(im, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (0, 255, 0), 2)
    for (x0, y0, x1, y1), c in zip(boxes, confs):
        if c < RENDER_MIN_CONF:
            continue
        cv2.rectangle(im, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (0, 0, 255), 2)
        org = (int(x0 * s), max(14, int(y0 * s) - 4))
        cv2.putText(im, f"{c:.2f}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(im, f"{c:.2f}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


RULES = [  # name, grouping constants changed, extra rule
    ("current (core 0.35, lone box needs 0.50)", {}, None),
    ("lone box needs 0.45", {"LONE_MIN_CONF": 0.45}, None),
    ("lone box needs 0.40", {"LONE_MIN_CONF": 0.40}, None),
    ("lone box needs 0.35", {"LONE_MIN_CONF": 0.35}, None),
    ("core 0.25, lone box needs 0.35", {"CORE_CONF": 0.25, "LONE_MIN_CONF": 0.35}, None),
    ("current + 'possible' when >= 2 boxes >= 0.35 anywhere", {}, "two_core"),
    ("lone box needs 0.40 + 'possible' when >= 2 boxes >= 0.35 anywhere", {"LONE_MIN_CONF": 0.40}, "two_core"),
]


def rule_table():
    """What other page rules would say: labelled valid+test photos, empty valid+test photos,
    held-out look-alike plants, and the web cannabis photos with hand-made truth."""
    sets = {"labelled": [], "empty": [], "held_out_negatives": [], "web_male": [], "web_no_male": []}
    for split in SPLITS:
        for key, pr in json.loads((CACHE / f"pred_{split}.json").read_text()).items():
            if "error" in pr:
                continue
            lab = (REPO / key).parent.parent / "labels" / (Path(key).stem + ".txt")
            has = lab.exists() and any(len(l.split()) >= 5 for l in lab.read_text().splitlines())
            sets["labelled" if has else "empty"].append(pr)
    f = CACHE / "pred_held_out_negatives.json"
    if f.exists():
        sets["held_out_negatives"] = [v for v in json.loads(f.read_text()).values() if "error" not in v]
    truth = {}
    for t in sorted(REPO.glob("web_test_images/truth/part*.csv")):
        for r in csv.DictReader(t.open(encoding="utf-8-sig", errors="replace")):
            if r.get("file") and r.get("verdict"):
                truth[Path(r["file"].replace("\\", "/")).name.lower()] = r["verdict"].strip().lower()
    f = CACHE / "pred_web_cannabis.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            t = truth.get(Path(k).name.lower())
            if "error" not in v and t in ("male_sacs_visible", "no_male_sacs"):
                sets["web_male" if t == "male_sacs_visible" else "web_no_male"].append(v)
    out = []
    for name, consts, extra in RULES:
        row = {"rule": name}
        for sname, items in sets.items():
            c = {"detected": 0, "possible": 0, "clear": 0}
            for pr in items:
                v = verdict_with(pr["boxes"], pr["confs"], **consts)
                if v == "clear" and extra == "two_core" and sum(x >= 0.35 for x in pr["confs"]) >= 2:
                    v = "possible"
                c[v] += 1
            row[sname] = c
        out.append(row)
    return out


def med(xs):
    xs = [x for x in xs if x != ""]
    return round(statistics.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    (OUT / "missed").mkdir(parents=True, exist_ok=True)

    rows = []
    for split in SPLITS:
        preds = json.loads((CACHE / f"pred_{split}.json").read_text())
        for key in sorted(preds):
            pr = preds[key]
            if "error" in pr or not key.startswith(f"{DATASET}/{split}/"):
                continue
            path = REPO / key
            w, h = pr["w"], pr["h"]
            labels = read_labels(path, w, h)
            if not labels:
                continue
            boxes, confs = pr["boxes"], pr["confs"]
            verdict, groups = grouping.photo_verdict(boxes, confs)
            img = cv2.imread(str(path))
            short = sorted(min(b[2] - b[0], b[3] - b[1]) for b in labels)
            longs = sorted(max(b[2] - b[0], b[3] - b[1]) for b in labels)
            best_iou, best_iou_conf = 0.0, 0.0
            for bx, c in zip(boxes, confs):
                for g in labels:
                    v = iou(g, bx)
                    if v > best_iou:
                        best_iou, best_iou_conf = v, c
            on_label = [c for bx, c in zip(boxes, confs) if any(iou(g, bx) >= MATCH_IOU for g in labels)]
            off_label = [c for bx, c in zip(boxes, confs) if not any(iou(g, bx) >= MATCH_IOU for g in labels)]
            found = sum(1 for g in labels if any(iou(g, bx) >= MATCH_IOU for bx in boxes))
            row = {
                "split": split, "file": path.name, "verdict": verdict,
                "n_labels": len(labels), "img_w": w, "img_h": h,
                "label_short_min": round(short[0], 1), "label_short_med": round(statistics.median(short), 1),
                "label_short_max": round(short[-1], 1), "label_long_max": round(longs[-1], 1),
                "label_area_share": round(sum((b[2] - b[0]) * (b[3] - b[1]) for b in labels) / (w * h), 4),
                "n_preds_ge_0.2": len(boxes), "best_conf": max(confs) if confs else 0.0,
                "best_conf_on_label": max(on_label) if on_label else 0.0,
                "best_conf_off_label": max(off_label) if off_label else 0.0,
                "best_iou": round(best_iou, 3), "best_iou_conf": best_iou_conf,
                "labels_found_at_0.2": found,
                # what other page rules would have said
                "v_lone_0.35": verdict_with(boxes, confs, LONE_MIN_CONF=0.35),
                "v_core_0.25": verdict_with(boxes, confs, CORE_CONF=0.25, LONE_MIN_CONF=0.35),
                "v_core_0.2_lone_0.2": verdict_with(boxes, confs, CORE_CONF=0.2, LONE_MIN_CONF=0.2),
            }
            row.update(image_stats(img, labels))
            row["_img"], row["_labels"], row["_pred"] = path, labels, (boxes, confs)
            rows.append(row)

    order = {"clear": 0, "possible": 1, "detected": 2}
    rows.sort(key=lambda r: (order[r["verdict"]], r["split"], r["file"]))
    n = 0
    for r in rows:
        r["id"] = ""
        if r["verdict"] != "detected":
            n += 1
            r["id"] = f"{n:03d}"
            r["render"] = f"{r['id']}_{'miss' if r['verdict'] == 'clear' else 'poss'}_{r['file'][:40]}.jpg"
            if not args.no_render:
                render(cv2.imread(str(r["_img"])), r["_labels"], *r["_pred"], OUT / "missed" / r["render"])
        else:
            r["render"] = ""

    cols = ["id"] + [k for k in rows[0] if not k.startswith("_") and k != "id"]
    with open(OUT / "misses.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    # ---- comparison missed vs possible vs detected
    num = ["n_labels", "label_short_min", "label_short_med", "label_short_max", "label_area_share", "img_w",
           "best_conf", "best_iou", "sharpness", "label_sharpness", "brightness", "contrast", "saturation",
           "r_over_g", "b_over_g", "green_share", "magenta_share"]
    summary = {"counts": {}, "medians": {}, "near_miss": {}, "size_bins": {}}
    for v in ("clear", "possible", "detected"):
        sub = [r for r in rows if r["verdict"] == v]
        summary["counts"][v] = len(sub)
        summary["medians"][v] = {k: med([r[k] for r in sub]) for k in num}
        summary["medians"][v]["mean_n_labels"] = round(sum(r["n_labels"] for r in sub) / max(1, len(sub)), 2)
        summary["medians"][v]["share_single_label"] = round(sum(r["n_labels"] == 1 for r in sub) / max(1, len(sub)), 3)
    bins = [(0, 12), (12, 16), (16, 24), (24, 40), (40, 80), (80, 1e9)]
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r["label_short_med"] < hi]
        summary["size_bins"][f"{lo}-{int(hi) if hi < 1e9 else '+'}"] = {
            v: sum(r["verdict"] == v for r in sub) for v in ("clear", "possible", "detected")}
    for lo, hi, name in ((1, 1, "1"), (2, 3, "2-3"), (4, 9, "4-9"), (10, 10 ** 9, "10+")):
        sub = [r for r in rows if lo <= r["n_labels"] <= hi]
        summary["size_bins"][f"labels {name}"] = {v: sum(r["verdict"] == v for r in sub) for v in ("clear", "possible", "detected")}
    for v in ("clear", "possible"):
        sub = [r for r in rows if r["verdict"] == v]
        summary["near_miss"][v] = {
            "photos": len(sub),
            "no_prediction_ge_0.2": sum(r["n_preds_ge_0.2"] == 0 for r in sub),
            "has_box_on_a_label_ge_0.2": sum(r["best_conf_on_label"] >= 0.2 for r in sub),
            "has_box_on_a_label_ge_0.35": sum(r["best_conf_on_label"] >= 0.35 for r in sub),
            "only_off_label_boxes": sum(r["n_preds_ge_0.2"] > 0 and r["best_conf_on_label"] == 0 for r in sub),
        }
        for rule in ("v_lone_0.35", "v_core_0.25", "v_core_0.2_lone_0.2"):
            summary["near_miss"][v][rule] = {x: sum(r[rule] == x for r in sub) for x in ("detected", "possible", "clear")}

    summary["rules"] = rule_table()
    causes_file = OUT / "miss_causes.csv"
    if causes_file.exists():
        cc = {}
        for r in csv.DictReader(causes_file.open(encoding="utf-8")):
            cc.setdefault(r["cause"], []).append(r["id"])
        summary["causes"] = {k: {"count": len(v), "ids": v} for k, v in sorted(cc.items(), key=lambda kv: -len(kv[1]))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))




def zoom_sheets():
    """Viewing aid: per missed/possible photo, [whole photo with boxes | clean crop around the
    labels | same crop with boxes] in runs/analysis/missed_zoom/. Run: analyse_misses.py --zoom"""
    P = 640
    (OUT / "missed_zoom").mkdir(parents=True, exist_ok=True)
    preds = {}
    for split in SPLITS:
        preds.update(json.loads((CACHE / f"pred_{split}.json").read_text()))

    def fit(im):
        s = P / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        pad = np.zeros((P, P, 3), np.uint8)
        pad[:im.shape[0], :im.shape[1]] = im
        return pad, s

    def draw(im, s, ox, oy, labels, boxes, confs, t):
        for x0, y0, x1, y1 in labels:
            cv2.rectangle(im, (int((x0 - ox) * s), int((y0 - oy) * s)), (int((x1 - ox) * s), int((y1 - oy) * s)), (0, 255, 0), t)
        for (x0, y0, x1, y1), c in zip(boxes, confs):
            cv2.rectangle(im, (int((x0 - ox) * s), int((y0 - oy) * s)), (int((x1 - ox) * s), int((y1 - oy) * s)), (0, 0, 255), t)
            cv2.putText(im, f"{c:.2f}", (int((x0 - ox) * s), max(12, int((y0 - oy) * s) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    for r in csv.DictReader((OUT / "misses.csv").open(encoding="utf-8")):
        if not r["id"]:
            continue
        key = f"{DATASET}/{r['split']}/images/{r['file']}"
        img = cv2.imread(str(REPO / key))
        h, w = img.shape[:2]
        labels = read_labels(REPO / key, w, h)
        boxes, confs = preds[key]["boxes"], preds[key]["confs"]
        full, s = fit(img)
        draw(full, s, 0, 0, labels, boxes, confs, 1)
        x0 = min(b[0] for b in labels); y0 = min(b[1] for b in labels)
        x1 = max(b[2] for b in labels); y1 = max(b[3] for b in labels)
        side = max(x1 - x0, y1 - y0)
        side = max(side * 1.6, 3 * max(max(b[2] - b[0], b[3] - b[1]) for b in labels), 160)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ax = int(max(0, min(w - side, cx - side / 2))); ay = int(max(0, min(h - side, cy - side / 2)))
        crop = img[ay:int(ay + side), ax:int(ax + side)]
        clean, cs = fit(crop)
        boxed = clean.copy()
        draw(boxed, cs, ax, ay, labels, boxes, confs, 1)
        cv2.imwrite(str(OUT / "missed_zoom" / f"{r['id']}.jpg"), np.hstack([full, clean, boxed]), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    if "--zoom" in sys.argv:
        zoom_sheets()
    else:
        main()
