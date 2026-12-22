"""Tune the photo-verdict rules (server/grouping.py constants) on cached predictions.

    .venv-rocm\\Scripts\\python.exe scripts\\tune_rules.py              (full run, writes the outputs)
    .venv-rocm\\Scripts\\python.exe scripts\\tune_rules.py --skip-final (tuning set only, writes nothing)

No model is run: everything comes from runs/scorecards/cache/<weights key>/pred_*.json, written by
scripts/evaluate.py. numpy only.

Protocol
  tuning set       v5 VALID photos + a deterministic half of negatives_web/held_out.txt
  final check set  v5 TEST photos + the other half of the negatives (scored once, for the
                   settings picked on the tuning set; never used to pick anything)
  web cannabis     scored for the picked settings only, against web_test_images/truth/part*.csv,
                   and only when all five parts exist; never used to pick anything

The grouping logic below is a parametrised copy of server/grouping.py; the script asserts that it
gives the same verdict as server/grouping.py at the default constants on every cached photo.

Writes runs/analysis/rule_tuning.json and docs/rule_tuning.md.
"""
import argparse
import csv
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))
import grouping as reference  # noqa: E402  (read only: used to check the copy below)

CACHE = REPO / "runs" / "scorecards" / "cache" / "pollen_yolo11s_1280_c1b5deb4c5"
DATASET = "pollen detection v5"
NEG_DIR = REPO / "negatives_web"
TRUTH_DIR = REPO / "web_test_images" / "truth"
OUT_JSON = REPO / "runs" / "analysis" / "rule_tuning.json"
OUT_MD = REPO / "docs" / "rule_tuning.md"

DUPLICATE_COVER = 0.5      # not tuned
NAMES = ("core", "weak", "grow", "join", "lone", "count", "sconf")
LONG = {"core": "core confidence", "weak": "weak-box floor", "grow": "grow factor (box widths)",
        "join": "min core boxes for weak joining", "lone": "lone-box minimum",
        "count": "strong: min boxes", "sconf": "strong: top confidence"}
CURRENT = {"core": 0.35, "weak": 0.2, "grow": 1.0, "join": 2, "lone": 0.5, "count": 3, "sconf": 0.6}

# Search grid. weak = None means "no weak boxes" (then `join` is irrelevant and fixed at 2).
GRID = {
    "core": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
    "weak": [0.2, 0.25, 0.3, None],
    "grow": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    "join": [1, 2, 3],
    "lone": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
    "count": [2, 3, 4, 5, 6],
    "sconf": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85],
}
# Operating points: limits on pollen-free photos (false "detected", false "detected or possible").
# "strict" allows no false alarm at all on the tuning set.
POINTS = {"strict": (0.0, 0.0), "balanced": (0.01, 0.03), "sensitive": (0.02, 0.06)}
TOLERANCE = 0.01           # settings within this much "detected" share of the best count as equal
N_BOOT = 2000              # bootstrap resamples for confidence intervals
N_BOOT_SELECT = 300        # bootstrap resamples in which the whole selection is repeated
SEED = 20261222


# ----------------------------------------------------------------------------- grouping (copy)
def _grow(b, factor):
    m = factor * max(b[2] - b[0], b[3] - b[1])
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


def raw_groups(boxes, confs, core, weak, grow, join):
    """Steps 1-4 of server/grouping.py: [(count after duplicate removal, top core confidence)].
    The lone-box and strong rules are applied later, so they can be searched cheaply."""
    boxes = [tuple(float(v) for v in b[:4]) for b in boxes]
    confs = [float(c) for c in confs]
    core_i = [i for i, c in enumerate(confs) if c >= core]
    weak_i = [] if weak is None else [i for i, c in enumerate(confs) if weak <= c < core]
    n = len(core_i)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [_grow(boxes[i], grow) for i in core_i]
    for i in range(n):
        for j in range(i + 1, n):
            if _touches(grown[i], grown[j]):
                parent[find(i)] = find(j)
    by_root = {}
    for k, i in enumerate(core_i):
        g = by_root.setdefault(find(k), {"count": 0, "top": 0.0, "members": [], "core": []})
        g["count"] += 1
        g["top"] = max(g["top"], confs[i])
        g["members"].append(i)
        g["core"].append(grown[k])
    confirmed = [g for g in by_root.values() if g["count"] >= join]
    for i in weak_i:
        box = _grow(boxes[i], grow)
        g = next((g for g in confirmed if any(_touches(c, box) for c in g["core"])), None)
        if g is not None:
            g["members"].append(i)
    out = []
    for g in by_root.values():
        kept = []
        for i in sorted(g["members"], key=lambda i: -confs[i]):
            if not any(_same_sac(boxes[k], boxes[i]) for k in kept):
                kept.append(i)
        out.append((len(kept), g["top"]))
    return out


def verdict(groups, lone, count, sconf):
    """Steps 5-6 and the verdict, from raw_groups output."""
    kept = [(c, t) for c, t in groups if not (c == 1 and t < lone)]
    if any(c >= count or t >= sconf for c, t in kept):
        return "detected"
    return "possible" if kept else "clear"


def features(groups):
    """(top confidence over all groups, largest count, top confidence over one-box groups).
    With sconf >= lone and count >= 2 these three numbers decide the verdict:
      detected          <=> largest count >= count  or  top >= sconf
      detected/possible <=> largest count >= 2      or  top of one-box groups >= lone"""
    if not groups:
        return 0.0, 0, 0.0
    return (max(t for _, t in groups), max(c for c, _ in groups),
            max([t for c, t in groups if c == 1], default=0.0))


# ----------------------------------------------------------------------------- data
def load_pred(name):
    d = json.loads((CACHE / f"pred_{name}.json").read_text())
    return {k: v for k, v in d.items() if "error" not in v}


def has_labels(rel):
    p = REPO / rel
    lab = p.parent.parent / "labels" / (p.stem + ".txt")
    return lab.exists() and any(len(line.split()) >= 5 for line in lab.read_text().splitlines())


def negative_halves(keys):
    """Deterministic split: order by sha1 of the file name, alternate tuning / final."""
    order = sorted(keys, key=lambda k: hashlib.sha1(Path(k).name.encode()).hexdigest())
    return order[0::2], order[1::2]


def load_sets():
    valid, test, neg = load_pred("valid"), load_pred("test"), load_pred("held_out_negatives")
    listed = {n.strip() for n in (NEG_DIR / "held_out.txt").read_text().split("\n") if n.strip()}
    neg = {k: v for k, v in neg.items() if Path(k).name in listed}
    tune_neg, final_neg = negative_halves(list(neg))

    def build(split, neg_keys):
        pos = [(k, v) for k, v in split.items() if has_labels(k)]
        emp = [(k, v) for k, v in split.items() if not has_labels(k)]
        return {"pos": pos, "neg": emp + [(k, neg[k]) for k in neg_keys],
                "n_empty": len(emp), "n_web_neg": len(neg_keys)}

    floor = min(c for d in (valid, test, neg) for v in d.values() for c in v["confs"])
    return build(valid, tune_neg), build(test, final_neg), load_pred("web_cannabis"), floor


def check_copy(all_preds):
    """The parametrised copy and the feature shortcut must reproduce server/grouping.py."""
    c = CURRENT
    for k, v in all_preds:
        want = reference.photo_verdict(v["boxes"], v["confs"])[0]
        g = raw_groups(v["boxes"], v["confs"], c["core"], c["weak"], c["grow"], c["join"])
        got = verdict(g, c["lone"], c["count"], c["sconf"])
        t, n, ts = features(g)
        short = "detected" if (n >= c["count"] or t >= c["sconf"]) else \
            "possible" if (n >= 2 or ts >= c["lone"]) else "clear"
        assert want == got == short, f"grouping copy differs from server/grouping.py on {k}: {want} {got} {short}"
    return len(all_preds)


# ----------------------------------------------------------------------------- search
def structural_configs():
    out = []
    for core, weak, grow, join in itertools.product(GRID["core"], GRID["weak"], GRID["grow"], GRID["join"]):
        if weak is not None and weak >= core:
            continue
        if weak is None and join != 2:
            continue
        out.append((core, weak, grow, join))
    return out


def rule_configs():
    return [(lone, count, sconf) for lone, count, sconf in itertools.product(GRID["lone"], GRID["count"], GRID["sconf"])
            if sconf >= lone]


def build_configs():
    S, R = structural_configs(), rule_configs()
    configs = [s + r for s in S for r in R if r[0] >= s[0]]       # a lone minimum under core changes nothing
    index = {c: i for i, c in enumerate(configs)}
    return S, R, configs, index


def neighbours(configs, index):
    """For each setting, the settings one grid step away in one constant (-1 where none)."""
    nb = np.full((len(configs), 2 * len(NAMES)), -1, dtype=np.int32)
    for i, c in enumerate(configs):
        for j, name in enumerate(NAMES):
            vals = GRID[name]
            pos = vals.index(c[j])
            for d, step in enumerate((-1, 1)):
                if 0 <= pos + step < len(vals):
                    other = list(c)
                    other[j] = vals[pos + step]
                    if other[1] is None:
                        other[3] = 2
                    nb[i, 2 * j + d] = index.get(tuple(other), -1)
    return nb


def verdict_matrices(photos, S, R, configs):
    """Boolean (settings x photos) matrices: verdict is "detected", verdict is not "clear".
    Only photos with at least one cached box are included; the others are always "clear"."""
    photos = [(k, v) for k, v in photos if v["confs"]]
    det = np.zeros((len(configs), len(photos)), dtype=bool)
    anyv = np.zeros_like(det)
    lone = np.array([c[4] for c in configs])
    count = np.array([c[5] for c in configs])
    sconf = np.array([c[6] for c in configs])
    s_of = {}
    for i, c in enumerate(configs):
        s_of.setdefault(c[:4], []).append(i)
    for s in S:
        rows = np.array(s_of[s])
        f = np.array([features(raw_groups(v["boxes"], v["confs"], *s)) for _, v in photos]).reshape(-1, 3)
        top, big, single = f[:, 0][None, :], f[:, 1][None, :], f[:, 2][None, :]
        det[rows] = (big >= count[rows, None]) | (top >= sconf[rows, None])
        anyv[rows] = (big >= 2) | (single >= lone[rows, None])
    return det, anyv, len(photos)


def changed(c):
    cur = tuple(CURRENT[n] for n in NAMES)
    return sum(1 for j, a in enumerate(c) if a != cur[j] and not (NAMES[j] == "join" and c[1] is None))


def select(det_share, any_share, fdet, fany, limits, nb, n_changed):
    """Pick a setting: within the false-alarm limits; "detected" share within TOLERANCE of the best;
    then the most neighbours (one grid step away) that also stay within the limits; then the fewest
    constants changed from the current rules; then the higher detected / detected-or-possible share."""
    ok = (fdet <= limits[0] + 1e-12) & (fany <= limits[1] + 1e-12)
    if not ok.any():
        return -1
    best = det_share[ok].max()
    cand = np.flatnonzero(ok & (det_share >= best - TOLERANCE - 1e-12))
    nbc = nb[cand]
    stable = np.where(nbc >= 0, ok[np.clip(nbc, 0, None)], False).sum(1) / np.maximum((nbc >= 0).sum(1), 1)
    key = np.lexsort((-any_share[cand], -det_share[cand], n_changed[cand], -np.round(stable, 6)))
    return int(cand[key[0]])


def rates(det, anyv, n_total, w=None):
    """Share of photos (of n_total, or of the weighted total) with each verdict, per setting."""
    if w is None:
        return det.sum(1) / n_total, anyv.sum(1) / n_total
    return det.astype(np.float32) @ w / n_total, anyv.astype(np.float32) @ w / n_total


# ----------------------------------------------------------------------------- scoring one setting
def as_dict(c):
    return dict(zip(NAMES, c))


def score(cset, c):
    """Counts for one setting on one photo set, straight from the grouping copy."""
    out = {}
    for part in ("pos", "neg"):
        n = {"photos": 0, "detected": 0, "possible": 0, "clear": 0, "files": {"detected": [], "possible": [], "clear": []}}
        for k, v in cset[part]:
            vd = verdict(raw_groups(v["boxes"], v["confs"], *c[:4]), *c[4:])
            n["photos"] += 1
            n[vd] += 1
            if (part == "neg") != (vd == "clear"):
                n["files"][vd].append(Path(k).name)
        out[part] = n
    p, q = out["pos"], out["neg"]
    out["detected_share"] = p["detected"] / p["photos"]
    out["found_share"] = (p["detected"] + p["possible"]) / p["photos"]
    out["false_detected_share"] = q["detected"] / q["photos"]
    out["false_alarm_share"] = (q["detected"] + q["possible"]) / q["photos"]
    return out


def bootstrap_ci(mats, sizes, rows, rng):
    """Percentile intervals (photos resampled within sac / pollen-free groups) for each setting in
    `rows`, and for the difference of each against rows[0] (the current rules)."""
    dp, ap, dn, an = (m[rows].astype(np.float64) for m in mats)
    npos, nneg = sizes
    wp = rng.multinomial(npos, np.full(npos, 1 / npos), size=N_BOOT)[:, :dp.shape[1]].T   # photos with boxes come first
    wn = rng.multinomial(nneg, np.full(nneg, 1 / nneg), size=N_BOOT)[:, :dn.shape[1]].T
    stats = {"detected_share": dp @ wp / npos, "found_share": ap @ wp / npos,
             "false_detected_share": dn @ wn / nneg, "false_alarm_share": an @ wn / nneg}
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    return [{"ci95": {k: ci(v[i]) for k, v in stats.items()},
             "ci95_change_vs_current": {k: ci(v[i] - v[0]) for k, v in stats.items()}} for i in range(len(rows))]


def bootstrap_selection(mats, sizes, nb, n_changed, cur, limits, rng):
    """Repeat the whole selection on resampled tuning photos and score the pick on the photos left
    out of that resample: an estimate of the gain that survives the search itself."""
    dp, ap, dn, an = (m.astype(np.float32) for m in mats)
    npos, nneg = sizes
    gains = {"detected_share": [], "found_share": [], "false_detected_share": [], "false_alarm_share": []}
    picks = {}
    for _ in range(N_BOOT_SELECT):
        wp = rng.multinomial(npos, np.full(npos, 1 / npos))
        wn = rng.multinomial(nneg, np.full(nneg, 1 / nneg))
        op, on = (wp == 0), (wn == 0)
        a, b = wp[:dp.shape[1]].astype(np.float32), wn[:dn.shape[1]].astype(np.float32)
        i = select(dp @ a / npos, ap @ a / npos, dn @ b / nneg, an @ b / nneg, limits, nb, n_changed)
        if i < 0 or not op.any() or not on.any():
            continue
        picks[i] = picks.get(i, 0) + 1
        a, b = op[:dp.shape[1]].astype(np.float32), on[:dn.shape[1]].astype(np.float32)
        for name, m, w, n in (("detected_share", dp, a, op.sum()), ("found_share", ap, a, op.sum()),
                              ("false_detected_share", dn, b, on.sum()), ("false_alarm_share", an, b, on.sum())):
            gains[name].append(float((m[i] @ w - m[cur] @ w) / n))
    return {"resamples": len(gains["detected_share"]),
            "mean_change_vs_current_on_left_out_photos": {k: round(float(np.mean(v)), 4) for k, v in gains.items()},
            "share_of_resamples_where_pick_was_worse_on_detected": round(float(np.mean(np.array(gains["detected_share"]) < 0)), 3),
            "share_of_resamples_picking_current_rules": round(picks.get(cur, 0) / max(1, sum(picks.values())), 3),
            "distinct_settings_picked": len(picks)}, picks


# ----------------------------------------------------------------------------- web truth
def web_truth():
    files = sorted(TRUTH_DIR.glob("part*.csv"))
    if len(files) < 5:
        return None, [f.name for f in files]
    truth = {}
    for f in files:
        for row in csv.DictReader(f.read_text(encoding="utf-8-sig", errors="replace").splitlines()):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
            name, vd = Path(row.get("file", "").replace("\\", "/")).name, row.get("verdict", "").lower()
            if name and vd in ("male_sacs_visible", "no_male_sacs", "unclear"):
                truth.setdefault(name, vd)
    return truth, [f.name for f in files]


def score_web(web, truth, c):
    out = {t: {"photos": 0, "detected": 0, "possible": 0, "clear": 0} for t in ("male_sacs_visible", "no_male_sacs", "unclear")}
    lower = {k.lower(): v for k, v in truth.items()}
    for k, v in web.items():
        t = lower.get(Path(k).name.lower())
        if t is None:
            continue
        vd = verdict(raw_groups(v["boxes"], v["confs"], *c[:4]), *c[4:])
        out[t]["photos"] += 1
        out[t][vd] += 1
    return out


# ----------------------------------------------------------------------------- report
def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def fmt(v):
    return "none" if v is None else f"{v:g}"


def to_markdown(r):
    L = []
    a = L.append
    t, f = r["tuning_set"], r["final_set"]
    names = ["current"] + list(POINTS)
    a("# Tuning the photo-verdict rules")
    a("")
    a(f"Written by `scripts/tune_rules.py` on {r['date']}. No model was run: the script uses the cached "
      f"predictions of `models/pollen_yolo11s_1280.pt` (`{r['cache']}`). Nothing in the web pages or in "
      "`server/grouping.py` was changed; this page only recommends.")
    a("")
    a("## Recommendation")
    a("")
    for line in r["recommendation"]["text"]:
        a(line)
        a("")
    a("## Data and method")
    a("")
    a(f"- Tuning set: {t['pos']} v5 valid photos with labelled sacs; {t['neg']} pollen-free photos "
      f"({t['n_empty']} empty v5 valid photos + {t['n_web_neg']} of the 173 held-out look-alike plants).")
    a(f"- Final check set: {f['pos']} v5 test photos with labelled sacs; {f['neg']} pollen-free photos "
      f"({f['n_empty']} empty v5 test photos + the other {f['n_web_neg']} look-alike plants). It was scored only "
      "for the settings chosen on the tuning set.")
    a("- The look-alike plants were split by ordering the file names by their SHA-1 and alternating.")
    a(f"- Lowest confidence stored in the cache: {r['cache_floor']:.4f} (the cache keeps boxes from 0.2 up). "
      "A weak-box floor or core confidence under 0.2 could therefore not be tried.")
    a(f"- The grouping code in the script is a copy of `server/grouping.py` with the constants as arguments. "
      f"At the current constants it gives the same verdict as `server/grouping.py` on all {r['copy_checked']} cached photos.")
    a(f"- {r['settings_searched']} settings were tried (every combination of the values below).")
    a("")
    a("| constant | values tried |")
    a("|---|---|")
    for n in NAMES:
        a(f"| {LONG[n]} | {', '.join(fmt(v) for v in GRID[n])} |")
    a("")
    a("How a setting is picked for an operating point: it must keep false alarms on pollen-free tuning photos "
      "within the limits; among those, settings whose share of sac photos judged \"detected\" is within "
      f"{pc(TOLERANCE, 0)} of the best are treated as equal; of these the script takes the one whose neighbours "
      "(one constant moved one step) most often also stay within the limits, then the one that changes the fewest "
      "constants, then the highest \"detected\" and \"detected or possible\" share.")
    a("")
    a("| operating point | false \"detected\" limit | false \"detected or possible\" limit |")
    a("|---|---|---|")
    for n, (x, y) in POINTS.items():
        a(f"| {n} | {pc(x)} | {pc(y)} |")
    a("")
    a("## Constants")
    a("")
    a("| constant | " + " | ".join(names) + " |")
    a("|---|" + "---|" * len(names))
    for n in NAMES:
        a(f"| {LONG[n]} | " + " | ".join(fmt(r["settings"][k]["constants"][n]) for k in names) + " |")
    a("")
    a("## Results")
    a("")
    a("Photos with sacs: detected / possible / missed. Pollen-free photos: false \"detected\" / false \"possible\".")
    a("")
    a("| setting | set | photos with sacs | detected | possible | missed | pollen-free photos | false detected | false possible |")
    a("|---|---|---|---|---|---|---|---|---|")
    for k in names:
        for s, title in (("tuning", "tuning"), ("final", "final check")):
            x = r["settings"][k].get(s)
            if not x:
                continue
            p, q = x["pos"], x["neg"]
            a(f"| {k} | {title} | {p['photos']} | {p['detected']} ({pc(p['detected'] / p['photos'])}) | "
              f"{p['possible']} ({pc(p['possible'] / p['photos'])}) | {p['clear']} ({pc(p['clear'] / p['photos'])}) | "
              f"{q['photos']} | {q['detected']} ({pc(q['detected'] / q['photos'])}) | "
              f"{q['possible']} ({pc(q['possible'] / q['photos'])}) |")
    a("")
    a("### Uncertainty on the tuning set")
    a("")
    a(f"95% intervals from {N_BOOT} resamples of the tuning photos. \"Change\" is the difference against the "
      "current rules on the same resample.")
    a("")
    a("| setting | detected | detected or possible | false detected | false detected or possible | change in detected | change in detected or possible |")
    a("|---|---|---|---|---|---|---|")
    iv = lambda v: f"{pc(v[0])} to {pc(v[1])}"
    for k in names:
        b = r["settings"][k]["bootstrap"]
        c, d = b["ci95"], b["ci95_change_vs_current"]
        a(f"| {k} | {iv(c['detected_share'])} | {iv(c['found_share'])} | {iv(c['false_detected_share'])} | "
          f"{iv(c['false_alarm_share'])} | {iv(d['detected_share'])} | {iv(d['found_share'])} |")
    a("")
    a(f"The whole selection was also repeated on {N_BOOT_SELECT} resamples and each pick scored on the tuning "
      "photos left out of that resample. This shows how much of the gain is left once the search no longer sees the photos it is scored on.")
    a("")
    a("| operating point | change in detected | change in detected or possible | change in false detected | change in false detected or possible | picks that did worse than current on detected | distinct settings picked |")
    a("|---|---|---|---|---|---|---|")
    for k in POINTS:
        b = r["settings"][k]["selection_bootstrap"]
        m = b["mean_change_vs_current_on_left_out_photos"]
        sg = lambda v: f"{100 * v:+.1f} pts"
        a(f"| {k} | {sg(m['detected_share'])} | {sg(m['found_share'])} | {sg(m['false_detected_share'])} | "
          f"{sg(m['false_alarm_share'])} | {pc(b['share_of_resamples_where_pick_was_worse_on_detected'], 0)} | {b['distinct_settings_picked']} |")
    a("")
    a("## Trade-off curve (tuning set)")
    a("")
    a(f"Setting picked when at most k of the {t['neg']} pollen-free tuning photos may get a verdict other than "
      f"\"clear\". Only {r['tuning_negatives_with_boxes']} of them have any cached box at all (confidence 0.2 or more), "
      "so the curve has only these points and the limits of the balanced and sensitive operating points are never reached.")
    a("")
    a("| false-alarm photos allowed (k) | detected | detected or possible | false detected | false detected or possible | constants (core, weak, grow, join, lone, count, top) |")
    a("|---|---|---|---|---|---|")
    for p in r["tradeoff_curve"]:
        a(f"| {p['false_alarm_photos_allowed']} | {pc(p['detected_share'])} | {pc(p['found_share'])} | "
          f"{pc(p['false_detected_share'])} | {pc(p['false_alarm_share'])} | {', '.join(fmt(p['constants'][n]) for n in NAMES)} |")
    a("")
    a("## Sensitivity (tuning set)")
    a("")
    a("One constant moved one grid step, the others kept. \"pts\" are percentage points against the setting itself.")
    for k in ("current", "balanced", "sensitive"):
        a("")
        a(f"### Around the {k} setting")
        a("")
        a("| constant | value | detected | detected or possible | false detected | false detected or possible |")
        a("|---|---|---|---|---|---|")
        for s in r["settings"][k]["sensitivity"]:
            sg = lambda v: f"{100 * v:+.1f} pts"
            a(f"| {LONG[s['constant']]} | {fmt(s['from'])} -> {fmt(s['to'])} | {sg(s['detected_share'])} | "
              f"{sg(s['found_share'])} | {sg(s['false_detected_share'])} | {sg(s['false_alarm_share'])} |")
    a("")
    w = r.get("web_cannabis")
    a("## Web cannabis photos (not used for tuning)")
    a("")
    if not w:
        a("Not scored: the five truth files `web_test_images/truth/part1..5.csv` were not all present.")
    else:
        a(f"{w['photos_with_truth']} of {w['photos']} photos have a hand-made truth verdict "
          f"({', '.join(w['truth_files'])}). These photos played no part in choosing anything.")
        a("")
        a("| setting | truth | photos | detected | possible | clear |")
        a("|---|---|---|---|---|---|")
        for k in names:
            for tr, x in w["by_setting"][k].items():
                a(f"| {k} | {tr} | {x['photos']} | {x['detected']} | {x['possible']} | {x['clear']} |")
    a("")
    a("## Limits of this analysis")
    a("")
    a("- \"Detected\" on a photo with sacs is counted at photo level: the script does not check that the group sits on the labelled sacs.")
    a("- The v5 valid and test photos come from the same source as the training photos, so both sets are easier than photos from the field.")
    a("- One false alarm is a large step at these sizes: "
      f"{pc(1 / t['neg'], 2)} of the pollen-free tuning photos and {pc(1 / f['neg'], 2)} of the final check ones.")
    a("- The cached boxes stop at confidence 0.2, and the duplicate rule (0.5 cover) was not tuned. The balanced "
      "setting sits on that floor, so the search might have gone lower still had lower boxes been stored.")
    a("- The sensitivity tables leave out moves that are not valid settings (a weak-box floor at or above the core "
      "confidence, a lone-box minimum below the core confidence or above the strong top confidence).")
    return "\n".join(L) + "\n"


def recommend(r):
    """Decision rule, fixed before the final check set and the web photos were scored."""
    cur = r["settings"]["current"]
    cf = cur["final"]
    web = r.get("web_cannabis")
    line = lambda x: (f"{x['pos']['detected']}/{x['pos']['photos']} detected ({pc(x['detected_share'])}), "
                      f"{x['pos']['possible']} possible, {x['pos']['clear']} missed; pollen-free photos: "
                      f"{x['neg']['detected']} false detected and {x['neg']['possible']} false possible of {x['neg']['photos']}")

    def web_shares(k):
        m, n = web["by_setting"][k]["male_sacs_visible"], web["by_setting"][k]["no_male_sacs"]
        return (m["detected"] / m["photos"] if m["photos"] else 0.0, n["detected"] / n["photos"] if n["photos"] else 0.0, m, n)

    def judge(k):
        s = r["settings"][k]
        lim = POINTS[k]
        f = s["final"]
        diff = ", ".join(f"{LONG[n]} {fmt(cur['constants'][n])} -> {fmt(s['constants'][n])}" for n in NAMES
                         if cur["constants"][n] != s["constants"][n]) or "no change"
        why = []
        if s["constants"] == cur["constants"]:
            why.append("it is the same as the current rules")
        d_det, d_found = f["detected_share"] - cf["detected_share"], f["found_share"] - cf["found_share"]
        if d_det <= 0:
            why.append(f"it did not raise the detected share on the final check set ({100 * d_det:+.1f} points)")
        if d_found < 0:
            why.append(f"it lowered the detected-or-possible share on the final check set ({100 * d_found:+.1f} points)")
        if not (f["false_detected_share"] <= max(lim[0], POINTS["balanced"][0] if k != "strict" else 0, cf["false_detected_share"]) + 1e-12
                and f["false_alarm_share"] <= max(lim[1], cf["false_alarm_share"]) + 1e-12):
            why.append(f"it went over its false-alarm limits on the final check set ({f['neg']['detected']} false detected, "
                       f"{f['neg']['possible']} false possible of {f['neg']['photos']})")
        ci = s["bootstrap"]["ci95_change_vs_current"]["detected_share"]
        if ci[0] <= 0:
            why.append(f"its gain on the tuning set is not clear of zero (95% interval {pc(ci[0])} to {pc(ci[1])})")
        if web:
            (m1, n1, _, _), (m0, n0, _, _) = web_shares(k), web_shares("current")
            if n1 - n0 > m1 - m0:
                why.append("on the web cannabis photos it adds more false \"detected\" on photos without male sacs "
                           f"({100 * (n1 - n0):+.1f} points) than it adds \"detected\" on photos with male sacs ({100 * (m1 - m0):+.1f} points)")
        return diff, why, d_det, d_found

    text, pick, results = [], None, {}
    for k in ("balanced", "strict"):
        diff, why, d_det, d_found = judge(k)
        results[k] = {"changes": diff, "passes": not why, "reasons_against": why,
                      "final_change_detected_share": round(d_det, 4), "final_change_found_share": round(d_found, 4)}
        if not why and pick is None:
            pick = k
    if pick:
        text.append(f"**Adopt the {pick} setting** ({results[pick]['changes']}). It passed every check below.")
    else:
        text.append("**Keep the current rules.**")
    for k in ("balanced", "strict"):
        if k != pick:
            x = results[k]
            text.append(f"The {k} setting ({x['changes']}) " + ("also passed every check." if x["passes"] else
                        "is not recommended because " + "; ".join(x["reasons_against"]) + "."))
    if r["settings"]["sensitive"]["constants"] == r["settings"]["balanced"]["constants"]:
        text.append("The sensitive setting is the same as the balanced one: the tuning set has too few false alarms "
                    "for the looser limits to make a difference.")
    for k in ("current", "strict", "balanced", "sensitive"):
        text.append(f"Final check set, {k}: {line(r['settings'][k]['final'])}.")
    if web:
        for k in ("current", "strict", "balanced", "sensitive"):
            _, _, m, n = web_shares(k)
            text.append(f"Web cannabis photos, {k}: with male sacs {m['detected']} detected, {m['possible']} possible, "
                        f"{m['clear']} missed of {m['photos']}; without male sacs {n['detected']} false detected, "
                        f"{n['possible']} false possible of {n['photos']}.")
    text.append("The checks were fixed before the final check set and the web photos were scored. A setting is adopted "
                "only if it differs from the current rules, raises the detected share on the final check set without "
                "lowering the detected-or-possible share, stays within its false-alarm limits there (or is no worse than "
                "the current rules), has a gain on the tuning set whose 95% interval is clear of zero, and, on the web "
                "cannabis photos, does not add more false \"detected\" on photos without male sacs than it adds "
                "\"detected\" on photos with male sacs. The balanced setting is tried first, then the strict one.")
    # Added after the final check was seen; it changes no decision, it only states the trade plainly.
    for k in ("strict", "balanced"):
        f = r["settings"][k]["final"]
        text.append(f"Note written after the final check: the {k} setting is a trade, not a free gain. On the final check "
                    f"set it moves {f['pos']['detected'] - cf['pos']['detected']:+d} of {cf['pos']['photos']} sac photos to "
                    f"\"detected\" and {(f['pos']['detected'] + f['pos']['possible']) - (cf['pos']['detected'] + cf['pos']['possible']):+d} "
                    f"to \"detected or possible\", and changes the pollen-free photos with a false \"detected\" from "
                    f"{cf['neg']['detected']} to {f['neg']['detected']} of {cf['neg']['photos']} "
                    f"(any false alarm: {cf['neg']['detected'] + cf['neg']['possible']} to {f['neg']['detected'] + f['neg']['possible']}).")
    return {"adopt": pick, "checks": results, "text": text}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-final", action="store_true", help="tuning set only; prints a summary, writes nothing")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    tune, final, web, floor = load_sets()
    checked = check_copy(tune["pos"] + tune["neg"] + final["pos"] + final["neg"] + list(web.items()))
    print(f"grouping copy matches server/grouping.py on {checked} photos; cache floor {floor:.4f}", flush=True)
    print(f"tuning: {len(tune['pos'])} sac photos, {len(tune['neg'])} pollen-free "
          f"({tune['n_empty']} empty valid + {tune['n_web_neg']} look-alikes)", flush=True)

    S, R, configs, index = build_configs()
    nb = neighbours(configs, index)
    n_changed = np.array([changed(c) for c in configs])
    cur = index[tuple(CURRENT[n] for n in NAMES)]
    # photos with boxes first, so matrix columns line up with the first entries of the weight vectors
    for part in ("pos", "neg"):
        tune[part].sort(key=lambda kv: not kv[1]["confs"])
    dp, ap_, _ = verdict_matrices(tune["pos"], S, R, configs)
    dn, an, _ = verdict_matrices(tune["neg"], S, R, configs)
    mats, sizes = (dp, ap_, dn, an), (len(tune["pos"]), len(tune["neg"]))
    det_share, any_share = rates(dp, ap_, sizes[0])
    fdet, fany = rates(dn, an, sizes[1])
    print(f"{len(configs)} settings, matrices built in {time.time() - t0:.0f} s", flush=True)

    chosen = {"current": cur}
    for name, limits in POINTS.items():
        chosen[name] = select(det_share, any_share, fdet, fany, limits, nb, n_changed)
        assert chosen[name] >= 0, f"no setting within the {name} limits"

    curve = []
    for k in range(0, int(round(fany.max() * sizes[1])) + 1):
        i = select(det_share, any_share, fdet, fany, (k / sizes[1], k / sizes[1]), nb, n_changed)
        if i >= 0:
            curve.append({"false_alarm_photos_allowed": k, "constants": as_dict(configs[i]),
                          "detected_share": round(float(det_share[i]), 4), "found_share": round(float(any_share[i]), 4),
                          "false_detected_share": round(float(fdet[i]), 4), "false_alarm_share": round(float(fany[i]), 4)})

    order = list(chosen)
    boots = bootstrap_ci(mats, sizes, [chosen[k] for k in order], rng)
    settings = {}
    for k, b in zip(order, boots):
        i = chosen[k]
        c = configs[i]
        s = {"constants": as_dict(c), "tuning": score(tune, c), "bootstrap": b, "sensitivity": []}
        assert abs(s["tuning"]["detected_share"] - det_share[i]) < 1e-9 and abs(s["tuning"]["false_alarm_share"] - fany[i]) < 1e-9
        for j, n in enumerate(NAMES):
            for d in (0, 1):
                o = nb[i, 2 * j + d]
                if o >= 0 and not (n == "join" and c[1] is None):
                    s["sensitivity"].append({"constant": n, "from": c[j], "to": configs[o][j],
                                             "detected_share": round(float(det_share[o] - det_share[i]), 4),
                                             "found_share": round(float(any_share[o] - any_share[i]), 4),
                                             "false_detected_share": round(float(fdet[o] - fdet[i]), 4),
                                             "false_alarm_share": round(float(fany[o] - fany[i]), 4)})
        if k in POINTS:
            s["limits"] = {"false_detected": POINTS[k][0], "false_detected_or_possible": POINTS[k][1]}
            s["selection_bootstrap"], _ = bootstrap_selection(mats, sizes, nb, n_changed, cur, POINTS[k], rng)
        settings[k] = s
        t = s["tuning"]
        print(f"{k:9s} {s['constants']}\n          tuning: detected {pc(t['detected_share'])}, found {pc(t['found_share'])}, "
              f"false detected {pc(t['false_detected_share'])}, false any {pc(t['false_alarm_share'])}; "
              f"change CI {b['ci95_change_vs_current']['detected_share']}", flush=True)
        if k in POINTS:
            print(f"          selection bootstrap: {s['selection_bootstrap']}", flush=True)
    for p in curve:
        print("curve", p, flush=True)

    if args.skip_final:
        print(f"--skip-final: nothing written ({time.time() - t0:.0f} s)")
        return

    for k in order:
        settings[k]["final"] = score(final, configs[chosen[k]])
    truth, truth_files = web_truth()
    web_out = None
    if truth is not None:
        by = {k: score_web(web, truth, configs[chosen[k]]) for k in order}
        web_out = {"photos": len(web), "photos_with_truth": sum(x["photos"] for x in by["current"].values()),
                   "truth_files": truth_files, "by_setting": by}
    r = {"date": time.strftime("%Y-%m-%d %H:%M"), "cache": CACHE.relative_to(REPO).as_posix(),
         "cache_floor": floor, "copy_checked": checked, "settings_searched": len(configs), "grid": GRID,
         "operating_points": {k: {"false_detected": v[0], "false_detected_or_possible": v[1]} for k, v in POINTS.items()},
         "tolerance": TOLERANCE, "seed": SEED,
         "tuning_set": {"pos": len(tune["pos"]), "neg": len(tune["neg"]), "n_empty": tune["n_empty"], "n_web_neg": tune["n_web_neg"]},
         "final_set": {"pos": len(final["pos"]), "neg": len(final["neg"]), "n_empty": final["n_empty"], "n_web_neg": final["n_web_neg"]},
         "tuning_negatives_with_boxes": int(dn.shape[1]), "tuning_sac_photos_with_boxes": int(dp.shape[1]),
         "settings": settings, "tradeoff_curve": curve, "web_cannabis": web_out}
    r["recommendation"] = recommend(r)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(r, indent=1))
    OUT_MD.write_text(to_markdown(r), encoding="utf-8")
    for line in r["recommendation"]["text"]:
        print(line)
    print(f"wrote {OUT_JSON} and {OUT_MD} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
