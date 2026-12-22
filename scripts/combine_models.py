"""Can the `far` and `neg` pollen models be combined, using only their cached predictions?

    .venv-rocm\\Scripts\\python.exe scripts\\combine_models.py

No model is run and torch is never imported: the script only reads the raw tiled detections
that scripts/evaluate.py cached in runs/scorecards/cache/<weights key>/pred_<set>.json
(confidence >= 0.2), the v5 label files and the hand-made web truth.

Protocol
  1. Reproduce both single-model baselines and assert they match runs/scorecards/{far,neg}.json.
  2. SELECTION data: v5 valid photos + a deterministic half (even positions of the sorted file
     list) of the 173 held-out look-alike photos. Every parameter is chosen here, per family,
     under two false-alarm budgets, by one fixed rule (see `pick`).
  3. CHECK data, looked at once with the chosen parameters: v5 test photos, the other half of
     the look-alike photos, and the 90 web cannabis photos with truth.
  4. Bootstrap (photo resampling) intervals and paired differences against both single models.
The grouping / verdict / cluster-matching rules are copied from server/grouping.py and
scripts/evaluate.py (not imported, so those files can change without breaking this one; the
baseline assertion catches any drift).

Writes runs/analysis/combine_models.json and prints markdown tables (used in
docs/model_combination.md).
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "runs" / "scorecards" / "cache"
CARDS = REPO / "runs" / "scorecards"
OUT = REPO / "runs" / "analysis" / "combine_models.json"
DATASET = "pollen detection v5"
WEB_TRUTH_GLOB = "web_test_images/truth/part*.csv"
WEB_TRUTH_VERDICTS = ("male_sacs_visible", "no_male_sacs", "unclear")

CORE_CONF, WEAK_CONF, LONE_MIN_CONF, STRONG_COUNT, STRONG_CONF, DUPLICATE_COVER = 0.35, 0.2, 0.5, 3, 0.6, 0.5
CLUSTER_COVER = 0.3
MATCH_IOU = 0.3
BOOT_N, BOOT_SEED = 4000, 20261222


# ----------------------------------------------------------------------------- copied rules
def _grow(b):
    m = max(b[2] - b[0], b[3] - b[1])
    return (b[0] - m, b[1] - m, b[2] + m, b[3] + m)


def _touches(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _same_sac(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return small > 0 and w * h / small > DUPLICATE_COVER


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def group_detections(boxes, confs, core_conf=CORE_CONF, weak_conf=WEAK_CONF, lone=LONE_MIN_CONF,
                     scount=STRONG_COUNT, sconf=STRONG_CONF):
    """server/grouping.py group_detections with the thresholds exposed."""
    boxes = [tuple(float(v) for v in b[:4]) for b in boxes]
    confs = [float(c) for c in confs]
    core = [i for i, c in enumerate(confs) if c >= core_conf]
    weak = [i for i, c in enumerate(confs) if weak_conf <= c < core_conf]
    n = len(core)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [_grow(boxes[i]) for i in core]
    for i in range(n):
        for j in range(i + 1, n):
            if _touches(grown[i], grown[j]):
                parent[find(i)] = find(j)
    by_root = {}
    for k, i in enumerate(core):
        b = boxes[i]
        g = by_root.get(find(k))
        if g is None:
            g = by_root[find(k)] = {"xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3],
                                    "count": 0, "top": 0.0, "members": [], "_core": []}
        g["xmin"] = min(g["xmin"], b[0]); g["ymin"] = min(g["ymin"], b[1])
        g["xmax"] = max(g["xmax"], b[2]); g["ymax"] = max(g["ymax"], b[3])
        g["count"] += 1
        g["top"] = max(g["top"], confs[i])
        g["members"].append(i)
        g["_core"].append(grown[k])
    confirmed = [g for g in by_root.values() if g["count"] >= 2]
    for i in weak:
        b = boxes[i]
        box = _grow(b)
        g = next((g for g in confirmed if any(_touches(c, box) for c in g["_core"])), None)
        if g is None:
            continue
        g["xmin"] = min(g["xmin"], b[0]); g["ymin"] = min(g["ymin"], b[1])
        g["xmax"] = max(g["xmax"], b[2]); g["ymax"] = max(g["ymax"], b[3])
        g["count"] += 1
        g["members"].append(i)
    groups = []
    for g in by_root.values():
        kept = []
        for i in sorted(g["members"], key=lambda i: -confs[i]):
            if not any(_same_sac(boxes[k], boxes[i]) for k in kept):
                kept.append(i)
        g["members"] = kept
        g["count"] = len(kept)
        del g["_core"]
        if g["count"] == 1 and g["top"] < lone:
            continue
        g["strong"] = g["count"] >= scount or g["top"] >= sconf
        groups.append(g)
    return groups


def verdict_of(groups):
    if any(g["strong"] for g in groups):
        return "detected"
    return "possible" if groups else "clear"


def _outline(g):
    return (g["xmin"], g["ymin"], g["xmax"], g["ymax"])


def truth_clusters(label_boxes):
    n = len(label_boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [_grow(b) for b in label_boxes]
    for i in range(n):
        for j in range(i + 1, n):
            if _touches(grown[i], grown[j]):
                parent[find(i)] = find(j)
    by_root = {}
    for i, b in enumerate(label_boxes):
        c = by_root.get(find(i))
        if c is None:
            c = by_root[find(i)] = {"xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3], "members": []}
        c["xmin"] = min(c["xmin"], b[0]); c["ymin"] = min(c["ymin"], b[1])
        c["xmax"] = max(c["xmax"], b[2]); c["ymax"] = max(c["ymax"], b[3])
        c["members"].append(i)
    return list(by_root.values())


def group_finds_cluster(group, cluster, label_boxes):
    g, c = _outline(group), _outline(cluster)
    area = (c[2] - c[0]) * (c[3] - c[1])
    inter = max(0.0, min(g[2], c[2]) - max(g[0], c[0])) * max(0.0, min(g[3], c[3]) - max(g[1], c[1]))
    if area > 0 and inter / area >= CLUSTER_COVER:
        return True
    for i in cluster["members"]:
        b = label_boxes[i]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
            return True
    return False


def match_clusters(clusters, groups, label_boxes):
    cluster_status, matched = [], set()
    for c in clusters:
        hits = [j for j, g in enumerate(groups) if group_finds_cluster(g, c, label_boxes)]
        matched.update(hits)
        cluster_status.append("missed" if not hits else
                              "detected" if any(groups[j]["strong"] for j in hits) else "possible")
    group_status = []
    for j, g in enumerate(groups):
        if j in matched:
            group_status.append("match")
        elif any(_touches(_outline(g), b) for b in label_boxes):
            group_status.append("touch")
        else:
            group_status.append("false_alarm")
    return cluster_status, group_status


# ----------------------------------------------------------------------------- data
def cache_dir(tag):
    """far = the cache folder with `_far_` in its name, neg = the other one."""
    dirs = [d for d in CACHE.iterdir() if d.is_dir() and d.name.startswith("pollen_yolo11s_1280")]
    far = [d for d in dirs if "_far_" in d.name]
    neg = [d for d in dirs if "_far_" not in d.name]
    assert len(far) == 1 and len(neg) == 1, f"expected one far and one neg cache folder, got {dirs}"
    return far[0] if tag == "far" else neg[0]


def load_pred(tag, set_key):
    d = json.loads((cache_dir(tag) / f"pred_{set_key}.json").read_text())
    return {k: v for k, v in d.items() if "error" not in v}


def read_labels_px(key, w, h):
    p = REPO / key
    lab = p.parent.parent / "labels" / (p.stem + ".txt")
    out = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def load_web_truth():
    truth = {}
    for f in sorted(REPO.glob(WEB_TRUTH_GLOB)):
        text = f.read_text(encoding="utf-8-sig", errors="replace")
        for row in csv.DictReader(text.splitlines()):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
            name, verdict = Path(row.get("file", "").replace("\\", "/")).name, row.get("verdict", "").lower()
            if name and verdict in WEB_TRUTH_VERDICTS:
                truth.setdefault(name, verdict)
    return truth


def build_photos():
    """One record per photo: set, far/neg detections, labels (v5 only), kind."""
    photos = []
    for split in ("valid", "test"):
        far, neg = load_pred("far", split), load_pred("neg", split)
        assert set(far) == set(neg)
        for k in sorted(far):
            labels = read_labels_px(k, far[k]["w"], far[k]["h"])
            photos.append({"key": k, "set": split, "kind": "sacs" if labels else "empty", "labels": labels,
                           "far": (far[k]["boxes"], far[k]["confs"]), "neg": (neg[k]["boxes"], neg[k]["confs"])})
    far, neg = load_pred("far", "held_out_negatives"), load_pred("neg", "held_out_negatives")
    assert set(far) == set(neg)
    for n, k in enumerate(sorted(far)):                      # deterministic halves: even / odd position
        photos.append({"key": k, "set": "negA" if n % 2 == 0 else "negB", "kind": "empty", "labels": None,
                       "far": (far[k]["boxes"], far[k]["confs"]), "neg": (neg[k]["boxes"], neg[k]["confs"])})
    far, neg = load_pred("far", "web_cannabis"), load_pred("neg", "web_cannabis")
    truth = load_web_truth()
    lower = {Path(k).name.lower(): k for k in far}
    for name, verdict in truth.items():
        k = lower.get(name.lower())
        if k is None:
            continue
        photos.append({"key": k, "set": "web", "kind": {"male_sacs_visible": "sacs", "no_male_sacs": "empty",
                                                        "unclear": "unclear"}[verdict], "labels": None,
                       "far": (far[k]["boxes"], far[k]["confs"]), "neg": (neg[k]["boxes"], neg[k]["confs"])})
    for p in photos:                                          # the two single-model group lists, product rules
        p["gfar"] = group_detections(*p["far"])
        p["gneg"] = group_detections(*p["neg"])
    return photos


# ----------------------------------------------------------------------------- combination rules
def neg_support(group, neg, t, scope):
    """Number of neg boxes with confidence >= t at the group: `overlap` = box intersects the group
    outline; `near` = box grown by its longer side intersects it (the page's proximity rule)."""
    o = _outline(group)
    n = 0
    for b, c in zip(*neg):
        if c >= t and _touches(o, b if scope == "overlap" else _grow(b)):
            n += 1
    return n


def with_neg_groups(kept, gneg):
    """neg is trusted: its own groups are always shown. A neg group lying on a kept group only
    upgrades that group to strong; otherwise it is added."""
    out = [dict(g) for g in kept]
    for g in gneg:
        on = [k for k in out if _touches(_outline(k), _outline(g))]
        if on:
            if g["strong"]:
                for k in on:
                    k["strong"] = True
        else:
            out.append(dict(g))
    return out


def rule_far(p, cfg):
    return p["gfar"]


def rule_neg(p, cfg):
    return p["gneg"]


def rule_far_strict(p, cfg):
    """Single-model control: far alone with stricter thresholds."""
    return group_detections(*p["far"], core_conf=cfg["core"], lone=cfg["lone"], scount=cfg["scount"], sconf=cfg["sconf"])


def rule_neg_loose(p, cfg):
    """Single-model control: neg alone with looser thresholds (the cache stops at 0.2)."""
    return group_detections(*p["neg"], core_conf=cfg["core"], lone=cfg["lone"], scount=cfg["scount"], sconf=cfg["sconf"])


def rule_veto(p, cfg):
    """far's groups, kept only with >= nmin neg boxes of confidence >= t at the group.
    action `demote`: an unsupported group is kept as "possible" instead of dropped."""
    kept = []
    for g in p["gfar"]:
        if neg_support(g, p["neg"], cfg["t"], cfg["scope"]) >= cfg["nmin"]:
            kept.append(g)
        elif cfg["action"] == "demote":
            kept.append({**g, "strong": False})
    return with_neg_groups(kept, p["gneg"])


def rule_asym(p, cfg):
    """Veto, except that a far group with top confidence >= T and >= N sacs needs no support."""
    kept = [g for g in p["gfar"]
            if neg_support(g, p["neg"], cfg["t"], cfg["scope"]) >= 1 or (g["top"] >= cfg["T"] and g["count"] >= cfg["N"])]
    return with_neg_groups(kept, p["gneg"])


def rule_gate(p, cfg):
    """Photo-level gate: far's verdict is trusted only if a neg statistic over the whole photo
    reaches thr (max confidence, sum of confidences, or number of boxes >= 0.2)."""
    c = p["neg"][1]
    stat = {"max": max(c) if c else 0.0, "sum": float(sum(c)), "count": len(c)}[cfg["stat"]]
    return with_neg_groups(p["gfar"] if stat >= cfg["thr"] else [], p["gneg"])


def rule_fusion(p, cfg):
    """Score fusion: far and neg boxes of the same sac (IoU >= 0.5, one to one, most confident far
    box first) become one box with a combined confidence; a far-only box is multiplied by pf, a
    neg-only box by pn. Then the normal rules."""
    fb, fc = p["far"]
    nb, nc = p["neg"]
    used = set()
    boxes, confs = [], []
    for i in sorted(range(len(fb)), key=lambda i: -fc[i]):
        best, bj = 0.5, None
        for j in range(len(nb)):
            if j not in used:
                v = iou(fb[i], nb[j])
                if v >= best:
                    best, bj = v, j
        if bj is None:
            boxes.append(fb[i]); confs.append(fc[i] * cfg["pf"])
        else:
            used.add(bj)
            a, b = fc[i], nc[bj]
            c = {"mean": (a + b) / 2, "geo": (a * b) ** 0.5, "max": max(a, b), "min": min(a, b)}[cfg["mode"]]
            boxes.append([(x + y) / 2 for x, y in zip(fb[i], nb[bj])]); confs.append(c)
    for j in range(len(nb)):
        if j not in used:
            boxes.append(nb[j]); confs.append(nc[j] * cfg["pn"])
    return group_detections(boxes, confs)


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


# Grids are ordered from most permissive to strictest where that is meaningful (see `pick`).
FAMILIES = {
    "far_strict (control, one model)": (rule_far_strict, [c for c in grid(
        core=[0.35, 0.45, 0.55], lone=[0.5, 0.6, 0.7, 0.8], sconf=[0.6, 0.7, 0.8, 0.9], scount=[3, 4, 5])
        if c["lone"] >= c["core"]]),
    "neg_loose (control, one model)": (rule_neg_loose, grid(
        core=[0.2, 0.25, 0.3, 0.35], lone=[0.3, 0.4, 0.5], sconf=[0.4, 0.5, 0.6], scount=[2, 3])),
    "veto": (rule_veto, grid(t=[0.2, 0.25, 0.3, 0.35, 0.4, 0.5], scope=["near", "overlap"], nmin=[1, 2],
                             action=["drop", "demote"])),
    "asymmetric": (rule_asym, grid(t=[0.2, 0.3, 0.35], scope=["near", "overlap"], T=[0.7, 0.8, 0.9], N=[1, 3, 5])),
    "photo gate": (rule_gate, [{"stat": "max", "thr": t} for t in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)]
                   + [{"stat": "sum", "thr": t} for t in (0.4, 0.6, 1.0, 1.5)]
                   + [{"stat": "count", "thr": t} for t in (2, 3)]),
    "score fusion": (rule_fusion, grid(mode=["max", "mean", "geo", "min"], pf=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
                                       pn=[1.0, 0.8])),
}


# ----------------------------------------------------------------------------- scoring
def evaluate(photos, rule, cfg):
    """Per-photo verdicts plus cluster tallies for the photos that have label boxes."""
    verdicts = []
    cl = {"clusters": 0, "found_detected": 0, "found_possible": 0, "missed": 0,
          "fa_detected_groups": 0, "fa_possible_groups": 0}
    for p in photos:
        groups = rule(p, cfg)
        verdicts.append(verdict_of(groups))
        if p["labels"] is not None:
            clusters = truth_clusters(p["labels"])
            cs, gs = match_clusters(clusters, groups, p["labels"])
            for st in cs:
                cl["clusters"] += 1
                cl["missed" if st == "missed" else "found_" + st] += 1
            for g, st in zip(groups, gs):
                if st == "false_alarm":
                    cl["fa_detected_groups" if g["strong"] else "fa_possible_groups"] += 1
    return verdicts, cl


def counts(photos, verdicts, set_name, kind):
    v = [x for p, x in zip(photos, verdicts) if p["set"] == set_name and p["kind"] == kind]
    return {"photos": len(v), "detected": v.count("detected"), "possible": v.count("possible"), "clear": v.count("clear")}


def summarise(photos, verdicts, cl, sets):
    out = {}
    for s in sets:
        for kind in ("sacs", "empty", "unclear"):
            c = counts(photos, verdicts, s, kind)
            if c["photos"]:
                out[f"{s}:{kind}"] = c
    out["clusters"] = cl
    return out


def sel_stats(photos, rule, cfg):
    verdicts, cl = evaluate(photos, rule, cfg)
    s = summarise(photos, verdicts, cl, ("valid", "negA"))
    return {"cfg": cfg,
            "valid_detected": s["valid:sacs"]["detected"], "valid_possible": s["valid:sacs"]["possible"],
            "valid_clusters_detected": cl["found_detected"], "valid_clusters_possible": cl["found_possible"],
            "valid_empty_flagged": s["valid:empty"]["detected"] + s["valid:empty"]["possible"],
            "negA_detected": s["negA:empty"]["detected"], "negA_possible": s["negA:empty"]["possible"],
            "negA_flagged": s["negA:empty"]["detected"] + s["negA:empty"]["possible"]}


def pick(rows, budget, valid_empty_cap):
    """The one selection rule, fixed before any check set was looked at:
    among settings that flag at most `budget` of the selection-half look-alike photos (detected or
    possible) and no more empty valid photos than far does, take the one with the most valid
    photos-with-sacs detected (+ half a point per "possible"); ties: more valid clusters found by
    a detected group, then fewer look-alike photos flagged, then the earliest (most permissive)
    grid position."""
    ok = [(i, r) for i, r in enumerate(rows) if r["negA_flagged"] <= budget and r["valid_empty_flagged"] <= valid_empty_cap]
    if not ok:
        return None
    return max(ok, key=lambda ir: (ir[1]["valid_detected"] + 0.5 * ir[1]["valid_possible"],
                                   ir[1]["valid_clusters_detected"], -ir[1]["negA_flagged"], -ir[0]))[1]


# ----------------------------------------------------------------------------- bootstrap
def boot_metrics(photos, verdict_sets, rng):
    """Photo-resampling bootstrap on the check sets. verdict_sets: {name: verdict list}.
    Returns per name the share with 95% interval for each metric, and paired differences."""
    metrics = {
        "web male: detected": ("web", "sacs", ("detected",)),
        "web male: detected or possible": ("web", "sacs", ("detected", "possible")),
        "test sacs: detected": ("test", "sacs", ("detected",)),
        "test sacs: detected or possible": ("test", "sacs", ("detected", "possible")),
        "look-alike half B: flagged": ("negB", "empty", ("detected", "possible")),
        "web no-male: flagged": ("web", "empty", ("detected", "possible")),
    }
    out = {n: {} for n in verdict_sets}
    for m, (s, kind, hits) in metrics.items():
        idx = [i for i, p in enumerate(photos) if p["set"] == s and p["kind"] == kind]
        n = len(idx)
        draws = rng.integers(0, n, size=(BOOT_N, n))
        arr = {name: np.array([v[i] in hits for i in idx], dtype=float) for name, v in verdict_sets.items()}
        for name, a in arr.items():
            b = a[draws].mean(axis=1)
            e = {"n": n, "count": int(a.sum()), "share": round(float(a.mean()), 4),
                 "ci95": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]}
            for ref in ("far", "neg"):
                if name != ref:
                    d = (a - arr[ref])[draws].mean(axis=1)
                    e[f"minus_{ref}"] = {"diff_count": int(a.sum() - arr[ref].sum()),
                                         "diff_share": round(float((a - arr[ref]).mean()), 4),
                                         "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])],
                                         "gained": int(((a == 1) & (arr[ref] == 0)).sum()),
                                         "lost": int(((a == 0) & (arr[ref] == 1)).sum())}
            out[name][m] = e
    return out


# ----------------------------------------------------------------------------- diagnostics
def diagnostics(photos):
    """Where are the real sacs in neg's output? (descriptive; uses all sets, selects nothing)"""
    levels = (0.2, 0.25, 0.3, 0.35, 0.5, 0.6)
    d = {}
    # (1) neg's highest confidence anywhere in the photo, by photo type
    rows = {}
    for title, sel in (("web male (39)", lambda p: p["set"] == "web" and p["kind"] == "sacs"),
                       ("web no-male (32)", lambda p: p["set"] == "web" and p["kind"] == "empty"),
                       ("look-alike plants (173)", lambda p: p["set"] in ("negA", "negB")),
                       ("v5 valid+test with sacs", lambda p: p["set"] in ("valid", "test") and p["kind"] == "sacs"),
                       ("v5 valid+test empty", lambda p: p["set"] in ("valid", "test") and p["kind"] == "empty")):
        mx = [max(p["neg"][1]) if p["neg"][1] else 0.0 for p in photos if sel(p)]
        rows[title] = {"photos": len(mx), **{f">={t}": sum(1 for x in mx if x >= t) for t in levels}}
    d["neg_max_conf_per_photo"] = rows
    # (2) far's groups: share with neg support at confidence t (near), true-ish vs false
    rows = {}
    for title, sel in (("far groups on web male photos", lambda p: p["set"] == "web" and p["kind"] == "sacs"),
                       ("far groups on look-alike photos", lambda p: p["set"] in ("negA", "negB")),
                       ("far groups matching a labelled cluster (v5)", None),
                       ("far false-alarm groups (v5)", None)):
        groups = []
        for p in photos:
            if sel is not None:
                if sel(p):
                    groups += [(g, p) for g in p["gfar"]]
            elif p["labels"] is not None:
                _, gs = match_clusters(truth_clusters(p["labels"]), p["gfar"], p["labels"])
                want = "match" if "matching" in title else "false_alarm"
                groups += [(g, p) for g, st in zip(p["gfar"], gs) if st == want]
        rows[title] = {"groups": len(groups),
                       **{f">={t}": sum(1 for g, p in groups if neg_support(g, p["neg"], t, "near") >= 1) for t in levels}}
    d["far_groups_with_neg_support"] = rows
    # (3) labelled sacs (v5 valid+test) that far finds at >= 0.35: neg's confidence on the same sac
    bins = {"neg >= 0.35": 0, "neg 0.2-0.35": 0, "neg < 0.2 (not in cache)": 0}
    total = far_found = 0
    for p in photos:
        if not p["labels"]:
            continue
        for g in p["labels"]:
            total += 1
            if not any(c >= CORE_CONF and iou(g, b) >= MATCH_IOU for b, c in zip(*p["far"])):
                continue
            far_found += 1
            best = max([c for b, c in zip(*p["neg"]) if iou(g, b) >= MATCH_IOU], default=0.0)
            bins["neg >= 0.35" if best >= 0.35 else "neg 0.2-0.35" if best >= 0.2 else "neg < 0.2 (not in cache)"] += 1
    d["labelled_sacs_far_finds"] = {"labelled": total, "far_finds_at_0.35": far_found, **bins}
    # (4) web male photos: what neg has where far says detected / possible but neg says clear
    lost = [p for p in photos if p["set"] == "web" and p["kind"] == "sacs"
            and verdict_of(p["gfar"]) != "clear" and verdict_of(p["gneg"]) == "clear"]
    rows = []
    for p in lost:
        c = p["neg"][1]
        rows.append({"file": Path(p["key"]).name, "far_verdict": verdict_of(p["gfar"]),
                     "far_boxes>=0.35": sum(1 for x in p["far"][1] if x >= 0.35),
                     "neg_boxes>=0.2": len(c), "neg_max_conf": round(max(c), 3) if c else 0.0})
    d["web_male_far_finds_neg_misses"] = rows
    return d


# ----------------------------------------------------------------------------- main
def check_baselines(photos):
    """Reproduce the scorecards from the caches; stop if anything differs."""
    for tag, rule in (("far", rule_far), ("neg", rule_neg)):
        card = json.loads((CARDS / f"{tag}.json").read_text())
        v5 = [p for p in photos if p["set"] in ("valid", "test")]
        verdicts, cl = evaluate(v5, rule, None)
        for kind, ckey in (("sacs", "labelled"), ("empty", "empty")):
            mine = [x for p, x in zip(v5, verdicts) if p["kind"] == kind]
            want = card["detection"]["verdicts"][ckey]
            got = {"photos": len(mine), **{k: mine.count(k) for k in ("detected", "possible", "clear")}}
            assert all(got[k] == want[k] for k in got), (tag, ckey, got, want)
        c = card["clusters"]
        assert (cl["clusters"], cl["found_detected"], cl["found_possible"], cl["missed"]) == \
               (c["clusters"], c["found_detected"], c["found_possible"], c["missed"]), (tag, cl)
        assert cl["fa_detected_groups"] == c["groups"]["detected"]["false_alarm"], (tag, cl)
        assert cl["fa_possible_groups"] == c["groups"]["possible"]["false_alarm"], (tag, cl)
        negs = [p for p in photos if p["set"] in ("negA", "negB")]
        nv, _ = evaluate(negs, rule, None)
        want = next(s for s in card["photo_sets"] if s["key"] == "held_out_negatives")
        assert (len(nv), nv.count("detected"), nv.count("possible")) == (want["photos"], want["detected"], want["possible"]), tag
        web = [p for p in photos if p["set"] == "web"]
        wv, _ = evaluate(web, rule, None)
        for kind, tkey in (("sacs", "male_sacs_visible"), ("empty", "no_male_sacs"), ("unclear", "unclear")):
            mine = [x for p, x in zip(web, wv) if p["kind"] == kind]
            want = card["web_truth"]["by_truth"][tkey]
            got = {"photos": len(mine), **{k: mine.count(k) for k in ("detected", "possible", "clear")}}
            assert all(got[k] == want[k] for k in got), (tag, tkey, got, want)
    print("baselines reproduced: verdicts, clusters, look-alike set and web truth match far.json and neg.json")


def fmt_cfg(cfg):
    return ", ".join(f"{k}={v}" for k, v in cfg.items()) if cfg else "product rules"


def main():
    photos = build_photos()
    check_baselines(photos)
    sel = [p for p in photos if p["set"] in ("valid", "negA")]
    chk = [p for p in photos if p["set"] in ("test", "negB", "web")]
    n_negA = sum(1 for p in sel if p["set"] == "negA")

    base_sel = {"far": sel_stats(sel, rule_far, None), "neg": sel_stats(sel, rule_neg, None)}
    budgets = {"tight": base_sel["neg"]["negA_flagged"] + 1, "loose": round(0.05 * n_negA)}
    cap = base_sel["far"]["valid_empty_flagged"]

    result = {"protocol": {"selection_sets": {"valid": sum(1 for p in sel if p["set"] == "valid"), "negA": n_negA},
                           "check_sets": {s: sum(1 for p in chk if p["set"] == s) for s in ("test", "negB", "web")},
                           "budgets_negA_flagged": budgets, "valid_empty_cap": cap,
                           "bootstrap": {"resamples": BOOT_N, "seed": BOOT_SEED}},
              "selection_baselines": base_sel, "families": {}, "chosen": {}}

    chosen = {"far": (rule_far, None), "neg": (rule_neg, None)}
    for fam, (rule, cfgs) in FAMILIES.items():
        rows = [sel_stats(sel, rule, c) for c in cfgs]
        result["families"][fam] = {"selection_sweep": rows, "picked": {}}
        for bname, b in budgets.items():
            r = pick(rows, b, cap)
            result["families"][fam]["picked"][bname] = r
            if r is not None:
                chosen[f"{fam} [{bname}]"] = (rule, r["cfg"])

    # ---- check sets, once, with the chosen settings
    verdict_sets = {}
    for name, (rule, cfg) in chosen.items():
        verdicts, cl = evaluate(chk, rule, cfg)
        verdict_sets[name] = verdicts
        result["chosen"][name] = {"cfg": cfg, "check": summarise(chk, verdicts, cl, ("test", "negB", "web"))}
    boot = boot_metrics(chk, verdict_sets, np.random.default_rng(BOOT_SEED))
    for name in chosen:
        result["chosen"][name]["bootstrap"] = boot[name]

    # ---- descriptive only: whole sweeps on the check sets (to see how fragile the chosen point is)
    for fam, (rule, cfgs) in FAMILIES.items():
        rows = []
        for c in cfgs:
            v, cl = evaluate(chk, rule, c)
            s = summarise(chk, v, cl, ("test", "negB", "web"))
            rows.append({"cfg": c, "web_male_detected": s["web:sacs"]["detected"], "web_male_possible": s["web:sacs"]["possible"],
                         "negB_flagged": s["negB:empty"]["detected"] + s["negB:empty"]["possible"],
                         "web_nomale_flagged": s["web:empty"]["detected"] + s["web:empty"]["possible"],
                         "test_detected": s["test:sacs"]["detected"], "test_possible": s["test:sacs"]["possible"]})
        result["families"][fam]["check_sweep_descriptive_only"] = rows

    result["diagnostics"] = diagnostics(photos)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))

    # ---- markdown tables
    P = print
    P(f"\nselection: valid {result['protocol']['selection_sets']['valid']} photos + {n_negA} look-alike photos; "
      f"budgets (look-alike photos flagged): {budgets}; empty valid photos flagged <= {cap}\n")
    P("### Selection (valid + look-alike half A)\n")
    P("| candidate | chosen setting | valid sacs photos detected / possible | valid clusters detected / possible | look-alike A detected / possible | empty valid flagged |")
    P("|---|---|---|---|---|---|")
    for name, (rule, cfg) in chosen.items():
        r = sel_stats(sel, rule, cfg)
        P(f"| {name} | {fmt_cfg(cfg)} | {r['valid_detected']} / {r['valid_possible']} | {r['valid_clusters_detected']} / "
          f"{r['valid_clusters_possible']} | {r['negA_detected']} / {r['negA_possible']} | {r['valid_empty_flagged']} |")
    P("\n### Check sets\n")
    P("| candidate | web male (39) det / poss / missed | web no-male (32) det / poss | web unclear (19) det / poss | look-alike B det / poss | "
      "test sacs photos det / poss / missed | test clusters det / poss / missed | test empty flagged | test false-alarm groups det / poss |")
    P("|---|---|---|---|---|---|---|---|---|")
    for name in chosen:
        c = result["chosen"][name]["check"]
        wm, wn, wu, nb, ts, te, cl = (c["web:sacs"], c["web:empty"], c["web:unclear"], c["negB:empty"], c["test:sacs"],
                                      c["test:empty"], c["clusters"])
        P(f"| {name} | {wm['detected']} / {wm['possible']} / {wm['clear']} | {wn['detected']} / {wn['possible']} | "
          f"{wu['detected']} / {wu['possible']} | {nb['detected']} / {nb['possible']} (of {nb['photos']}) | "
          f"{ts['detected']} / {ts['possible']} / {ts['clear']} (of {ts['photos']}) | {cl['found_detected']} / {cl['found_possible']} / "
          f"{cl['missed']} | {te['detected'] + te['possible']} of {te['photos']} | {cl['fa_detected_groups']} / {cl['fa_possible_groups']} |")
    P("\n### Bootstrap, check sets (share, 95% interval; difference to far and to neg in photos, 95% interval of the share difference)\n")
    for m in next(iter(boot.values())):
        P(f"\n**{m}**\n")
        P("| candidate | count | share [95%] | vs far: photos (gained/lost), share diff [95%] | vs neg: photos (gained/lost), share diff [95%] |")
        P("|---|---|---|---|---|")
        for name in chosen:
            e = boot[name][m]
            def d(ref):
                x = e.get(f"minus_{ref}")
                if x is None:
                    return "-"
                return f"{x['diff_count']:+d} (+{x['gained']}/-{x['lost']}), {100 * x['diff_share']:+.0f} pt [{100 * x['ci95'][0]:+.0f}, {100 * x['ci95'][1]:+.0f}]"
            P(f"| {name} | {e['count']}/{e['n']} | {100 * e['share']:.0f}% [{100 * e['ci95'][0]:.0f}, {100 * e['ci95'][1]:.0f}] | {d('far')} | {d('neg')} |")
    P("\n### Diagnostics\n")
    dg = result["diagnostics"]
    for key in ("neg_max_conf_per_photo", "far_groups_with_neg_support"):
        P(f"\n{key}\n")
        first = next(iter(dg[key].values()))
        P("| | " + " | ".join(first) + " |")
        P("|---|" + "---|" * len(first))
        for t, r in dg[key].items():
            P(f"| {t} | " + " | ".join(str(v) for v in r.values()) + " |")
    P("\nlabelled_sacs_far_finds:", dg["labelled_sacs_far_finds"])
    P("\nweb male photos far flags and neg calls clear:")
    for r in dg["web_male_far_finds_neg_misses"]:
        P("  ", r)
    P(f"\nwrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
