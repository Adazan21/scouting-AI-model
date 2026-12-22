"""Label audit, step 2: list every place where the model and the human labels disagree.

Reads label_audit/predictions.jsonl (audit_predict.py) and the v5 labels of the real photos
and writes label_audit/candidates.csv, one row per thing to check by eye:

  missing - prediction with conf >= 0.4 that overlaps no label (IoU < 0.2): unlabelled sac?
  suspect - label that no prediction (conf >= 0.15) overlaps (IoU < 0.2): wrong label, or a hard sac?
  loose   - label whose best match is a prediction with conf >= 0.5 at IoU 0.2-0.5: sloppy box?
            (the prediction box is given in px1..py2)

Ids are M0001.., S0001.., L0001.. in review order (missing: confidence high to low; suspect:
largest label first; loose: confidence high to low). Disagreements already decided in the
first audit (runs/label_fix/candidates.csv, looked at by eye for "pollen detection v4") are
left out and listed in label_audit/skipped_prior.csv instead. Nothing in the dataset is changed.

    .venv-rocm\\Scripts\\python.exe scripts\\audit_candidates.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "pollen detection v5"
OUT = REPO / "label_audit"
PRIOR = REPO / "runs" / "label_fix" / "candidates.csv"
MISSING_CONF, LOOSE_CONF, NO_OVERLAP, GOOD = 0.4, 0.5, 0.2, 0.5
FIELDS = ["id", "kind", "split", "image", "x1", "y1", "x2", "y2", "conf", "best_iou",
          "px1", "py1", "px2", "py2", "img_w", "img_h", "n_labels"]


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def read_labels(path, w, h):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def load_prior():
    """First-audit candidates per image file name: every one of them was judged by eye."""
    prior = {}
    if PRIOR.exists():
        for r in csv.DictReader(open(PRIOR)):
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            prior.setdefault(Path(r["image"]).name, []).append((r["kind"], box, r["id"]))
    return prior


def main():
    prior = load_prior()
    cands, skipped = [], []
    for line in open(OUT / "predictions.jsonl"):
        d = json.loads(line)
        w, h = d["w"], d["h"]
        name = Path(d["image"]).name
        labels = read_labels(DS / d["split"] / "labels" / (Path(name).stem + ".txt"), w, h)
        preds = list(zip([tuple(b) for b in d["boxes"]], d["confs"]))
        old = prior.get(name, [])
        base = {"split": d["split"], "image": d["image"], "img_w": w, "img_h": h, "n_labels": len(labels)}

        def add(kind, box, conf, best, pbox=None):
            row = dict(base, kind=kind, conf=round(conf, 3), best_iou=round(best, 3))
            row.update(zip(("x1", "y1", "x2", "y2"), (round(v, 1) for v in box)))
            if pbox:
                row.update(zip(("px1", "py1", "px2", "py2"), (round(v, 1) for v in pbox)))
            # already decided in the first audit?
            if kind == "missing":
                hit = [i for k, b, i in old if k == "add" and iou(b, box) >= 0.3]
            elif kind == "suspect":
                hit = [i for k, b, i in old if k == "suspect" and max(abs(p - q) for p, q in zip(b, box)) < 2]
            else:
                hit = []
            if hit:
                skipped.append(dict(row, prior_id=hit[0]))
            else:
                cands.append(row)

        for box, conf in preds:
            if conf >= MISSING_CONF:
                best = max((iou(box, l) for l in labels), default=0.0)
                if best < NO_OVERLAP:
                    add("missing", box, conf, best)
        for l in labels:
            ious = [(iou(l, b), c, b) for b, c in preds]
            best = max((i for i, _, _ in ious), default=0.0)
            if best < NO_OVERLAP:
                add("suspect", l, 0.0, best)
            elif best < GOOD:
                strong = [(i, c, b) for i, c, b in ious if c >= LOOSE_CONF and i >= NO_OVERLAP]
                if strong:
                    i, c, b = max(strong)
                    add("loose", l, c, i, b)

    order = {
        "missing": lambda r: (-r["conf"], r["image"], r["x1"], r["y1"]),
        "suspect": lambda r: (-(r["x2"] - r["x1"]) * (r["y2"] - r["y1"]), r["image"], r["x1"], r["y1"]),
        "loose": lambda r: (-r["conf"], r["image"], r["x1"], r["y1"]),
    }
    rows = []
    for kind, key in order.items():
        for n, r in enumerate(sorted((c for c in cands if c["kind"] == kind), key=key), 1):
            rows.append(dict(r, id=f"{kind[0].upper()}{n:04d}"))
    with open(OUT / "candidates.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        wr.writeheader()
        wr.writerows(rows)
    with open(OUT / "skipped_prior.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["prior_id"] + FIELDS[1:], restval="")
        wr.writeheader()
        wr.writerows(skipped)

    count = Counter((r["kind"], r["split"]) for r in rows)
    for kind in order:
        print(kind, {s: count[(kind, s)] for s in ("train", "valid", "test")}, "total", sum(count[(kind, s)] for s in ("train", "valid", "test")))
    print("missing on photos with no label at all:", sum(r["kind"] == "missing" and r["n_labels"] == 0 for r in rows))
    print("skipped (decided in first audit):", dict(Counter(r["kind"] for r in skipped)))


if __name__ == "__main__":
    main()
