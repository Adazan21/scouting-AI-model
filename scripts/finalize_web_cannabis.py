"""Turn the reviewers' verdicts on the web cannabis photos into training data.

Reads   web_cannabis/verdicts/batch_XXX_{a,b}.csv   (photo_id,photo_verdict,box_number,box_verdict,note)
        web_cannabis/review/manifest.csv            (candidate boxes in ORIGINAL-photo pixels, review_scale)
        web_cannabis/sources.csv                    (licence, observation id)
Writes  web_cannabis/final/images/<photo>.jpg + final/labels/<photo>.txt   training copy (Ultralytics layout)
        web_cannabis/labels_final/<photo>.txt       same labels again (older layout, kept for convenience)
        web_cannabis/train_list.txt                 paths (relative to the list file) of final/images/*.jpg (held-out excluded)
        web_cannabis/held_out/{images,labels}/, held_out/ignore_regions.csv, web_cannabis/held_out.txt
        web_cannabis/final_report.md, web_cannabis/final_preview/*.jpg

Decisions per photo
  male_sacs_visible + >=1 real_sac box -> POSITIVE: labels = real_sac boxes (duplicates with IoU > 0.6 merged).
      In the training copy every `unclear` box, every unreviewed box and every `missed:` region (padded 10 %)
      is filled with grey (114,114,114), never inside a kept box. Skipped when coverage is partial/none, when
      more than 45 % of the image would be grey, or when more than 60 % of its boxes are unreviewed.
      A real_sac box that encloses other kept boxes (a clump box) is not kept as a label: it is greyed outside
      the boxes it holds; a box lying inside exactly one larger kept box is dropped.
      ISLANDS (--partial islands, default): when coverage is partial, or most without `missed:` regions, the
      photo is still used, but the training copy is grey everywhere except a padded window round each kept box.
  female_or_no_sacs -> NEGATIVE (empty label, image untouched).
  not_cannabis_or_unusable -> NEGATIVE unless the note says unusable / blank / microscope / diagram ...
  unclear, or male_sacs_visible without a real_sac box -> skipped.
  NoDerivatives licences are never modified: such a photo is dropped if it would need greying or resizing.
A deterministic ~15 % of observations is held out (all photos of one observation together) as a test set;
held-out images are never greyed, their uncertain regions go to held_out/ignore_regions.csv instead.

Everything this script owns is rebuilt from scratch on every run, so it can be re-run as verdicts arrive:
    .venv-rocm\\Scripts\\python.exe scripts\\finalize_web_cannabis.py [--preview-seed 0]
CPU only; needs Pillow and numpy.
"""
import argparse
import csv
import difflib
import hashlib
import io
import json
import os
import random
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
WEBC = REPO / "web_cannabis"
VERD, FINAL, HELD = WEBC / "verdicts", WEBC / "final", WEBC / "held_out"
LABELS_FINAL, PREVIEW = WEBC / "labels_final", WEBC / "final_preview"
OUTDIR = WEBC              # --out: where final/, held_out/, train_list.txt, the report ... are written
GREY = (114, 114, 114)
MAX_SIDE = 2560
JPEG_Q = 92
DUP_IOU = 0.6
NEST_AREA = 1.8            # a kept box this many times larger than a kept box lying inside it is a "container"
NEST_INSIDE = 0.8          # ... where "inside" means this share of the smaller box
PAD = 0.10                 # grey regions are grown by this fraction of their width / height on every side
MAX_GREY = 0.45
MAX_UNREVIEWED = 0.60
HOLD_FRAC = 0.15
PARTIAL_MODE = "islands"   # --partial: islands = salvage coverage=partial / most-without-missed photos; skip = drop them
ISLAND_PAD = 0.35          # window round a kept box: this share of its longer side on every side ...
ISLAND_MIN_PAD = 12        # ... but at least this many (original) pixels
ISLAND_MIN_VISIBLE = 0.005 # an island photo showing less than this share of the image is skipped
CLUSTER_MODE = "keep"      # --cluster: keep `cluster`-noted real_sac boxes as labels, or grey them
MISSING_COVERAGE = "most"  # how a positive photo without a coverage tag is treated (reported)
EXPECTED = [f"batch_{i:03d}_{s}" for i in range(1, 76) for s in "ab"]
BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 9)]

PHOTO_ALIASES = {
    "male_sacs_visible": "male_sacs_visible", "male_sac_visible": "male_sacs_visible", "male_sacs": "male_sacs_visible",
    "male": "male_sacs_visible", "males_sacs_visible": "male_sacs_visible", "male_visible": "male_sacs_visible",
    "male_sacs_visable": "male_sacs_visible", "male_sacs_visibile": "male_sacs_visible",
    "female_or_no_sacs": "female_or_no_sacs", "female_or_no_sac": "female_or_no_sacs", "female": "female_or_no_sacs",
    "no_sacs": "female_or_no_sacs", "female_no_sacs": "female_or_no_sacs", "female_or_none": "female_or_no_sacs",
    "not_cannabis_or_unusable": "not_cannabis_or_unusable", "not_cannabis": "not_cannabis_or_unusable",
    "unusable": "not_cannabis_or_unusable", "not_cannabis_or_unusuable": "not_cannabis_or_unusable",
    "not_cannabis_or_unuseable": "not_cannabis_or_unusable", "not_cannabis_unusable": "not_cannabis_or_unusable",
    "unclear": "unclear", "uncertain": "unclear", "unsure": "unclear",
}
BOX_ALIASES = {
    "real_sac": "real_sac", "real_sacs": "real_sac", "real": "real_sac", "realsac": "real_sac", "sac": "real_sac",
    "real_sack": "real_sac", "true_sac": "real_sac", "male_sac": "real_sac",
    "not_sac": "not_sac", "not_sacs": "not_sac", "notsac": "not_sac", "no_sac": "not_sac", "not_a_sac": "not_sac",
    "not_real_sac": "not_sac", "non_sac": "not_sac", "not_sack": "not_sac",
    "unclear": "unclear", "uncertain": "unclear", "unsure": "unclear", "not_reviewed": "unclear", "unreviewed": "unclear",
}
UNUSABLE_NOTE = re.compile(
    r"unusable|unuseable|blank|microscop|micrograph|diagram|drawing|illustration|engraving|painting|sketch|"
    r"herbarium|corrupt|too (dark|blurr?(y|ed)?|small)|out of focus|screenshot|logo|\bmap\b|\btext\b|chart|graph", re.I)
NOT_REVIEWED = re.compile(r"not[ _-]?reviewed|unreviewed", re.I)
COVERAGE = re.compile(r"coverage\s*[=:]\s*(complete|most|partial|none)", re.I)
REGION = re.compile(r"x\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:-|–|—|to|\.\.)\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*[,;]?\s*"
                    r"y\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:-|–|—|to|\.\.)\s*(\d+(?:\.\d+)?)", re.I)
MISSED = re.compile(r"missed\s*[:=]\s*(.*)", re.I | re.S)
MISSED_NONE = re.compile(r"^\s*(none|no\b|nothing|n/?a|0\b|-)?\s*[.;]?\s*$", re.I)


def norm(s):
    return re.sub(r"[\s\-]+", "_", (s or "").strip().strip("`'\"").lower())


def alias(table, raw):
    """Verdict word -> canonical value; small typos are matched to the closest known spelling."""
    k = norm(raw)
    if k in table:
        return table[k]
    close = difflib.get_close_matches(k, list(table), n=1, cutoff=0.82) if k else []
    return table[close[0]] if close else None


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def is_nd(lic):
    return bool(re.search(r"(^|[\s\-_])nd($|[\s\-_\d])|no\s*deriv", lic or "", re.I))


KNOWN_LIC = re.compile(r"^(cc0|cc[\s\-]by|public domain|pd)", re.I)


# ---------------------------------------------------------------------------------------------- parsing
def parse_verdicts(manifest, problems):
    """-> {photo_id: {"file", "verdict", "boxes": {n: (verdict, note)}, "notes": [..]}}, list of files seen."""
    files = sorted(VERD.glob("*.csv"), key=lambda p: (p.stat().st_mtime, p.name)) if VERD.is_dir() else []
    photos = {}
    for path in files:
        try:
            text = path.read_bytes().decode("utf-8-sig", errors="replace")
        except OSError as e:
            problems.append(f"{path.name}: cannot read ({e})")
            continue
        text = text.replace("\x00", "")
        rows = list(csv.reader(io.StringIO(text, newline="")))
        per = {}
        for ln, row in enumerate(rows, 1):
            row = [c.strip() for c in row]
            if not any(row):
                continue
            if norm(row[0]).lstrip("\ufeff") in ("photo_id", "photo", "id") or row[0].startswith("```"):
                continue
            if len(row) < 2:
                problems.append(f"{path.name}:{ln}: too few columns: {row!r}")
                continue
            row += [""] * (5 - len(row))
            pid = re.sub(r"\.(jpe?g|png)$", "", row[0].strip("`'\" "), flags=re.I)
            if pid not in manifest:
                problems.append(f"{path.name}:{ln}: unknown photo_id {row[0]!r}")
                continue
            pv = alias(PHOTO_ALIASES, row[1])
            if pv is None:
                problems.append(f"{path.name}:{ln}: {pid}: photo_verdict {row[1]!r} not understood")
                continue
            note = ", ".join(c for c in row[4:] if c)      # unquoted commas in the note spill into extra columns
            rec = per.setdefault(pid, {"file": path.name, "verdicts": [], "boxes": {}, "notes": []})
            rec["verdicts"].append(pv)
            if note:
                rec["notes"].append(note)
            num, bv = row[2].lstrip("#").strip(), row[3]
            if not num and not bv:
                continue
            m = re.fullmatch(r"(\d+)(?:\.0+)?", num)
            if not m:
                problems.append(f"{path.name}:{ln}: {pid}: box_number {row[2]!r} not understood")
                continue
            n = int(m.group(1))
            if n not in manifest[pid]["boxes"]:
                problems.append(f"{path.name}:{ln}: {pid}: box {n} does not exist (photo has {len(manifest[pid]['boxes'])})")
                continue
            v = alias(BOX_ALIASES, bv)
            if v is None:
                problems.append(f"{path.name}:{ln}: {pid}: box {n}: box_verdict {bv!r} not understood (box treated as unreviewed)")
                continue
            if n in rec["boxes"]:
                problems.append(f"{path.name}:{ln}: {pid}: box {n} listed twice (last row kept)")
            rec["boxes"][n] = (v, note)
        for pid, rec in per.items():
            c = Counter(rec["verdicts"])
            if len(c) > 1:
                problems.append(f"{path.name}: {pid}: photo_verdict differs between rows {dict(c)} (photo treated as unclear)")
                rec["verdict"] = "unclear"
            else:
                rec["verdict"] = rec["verdicts"][0]
            if pid in photos:
                problems.append(f"WARNING {pid} appears in {photos[pid]['file']} and {path.name}: the later file ({path.name}) is kept")
            photos[pid] = rec
    return photos, files


def parse_note(rec, man, problems):
    """coverage tag and missed regions (ORIGINAL-photo pixels) from all notes of a photo."""
    cov, regions, bad = None, [], False
    scale = man["scale"]
    rw, rh = man["w"] * scale, man["h"] * scale
    for note in rec["notes"]:
        m = COVERAGE.search(note)
        if m and cov is None:
            cov = m.group(1).lower()
        m = MISSED.search(note)
        if not m:
            continue
        found = REGION.findall(m.group(1))
        if not found:
            if not MISSED_NONE.match(re.split(r"[;(]", m.group(1))[0]):
                bad = True
                problems.append(f"{rec['file']}: {man['id']}: missed-region text not understood: {note[:120]!r}")
            continue
        for x1, x2, y1, y2 in found:
            x1, x2, y1, y2 = float(x1), float(x2), float(y1), float(y2)
            x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
            if x1 > rw + 60 or y1 > rh + 60 or x2 - x1 < 1 or y2 - y1 < 1:
                bad = True
                problems.append(f"{rec['file']}: {man['id']}: missed region x {x1:g}-{x2:g} y {y1:g}-{y2:g} is empty or "
                                f"outside the review image ({rw:.0f}x{rh:.0f})")
                continue
            regions.append((x1 / scale, y1 / scale, x2 / scale, y2 / scale))
    return cov, regions, bad


# ---------------------------------------------------------------------------------------------- decisions
def padded(b, w, h):
    pw, ph = (b[2] - b[0]) * PAD, (b[3] - b[1]) * PAD
    return (max(0, b[0] - pw), max(0, b[1] - ph), min(w, b[2] + pw), min(h, b[3] + ph))


def grey_mask(w, h, grey, kept, windows=None):
    """bool mask (h, w) of pixels to grey: union of the (already padded) regions minus the kept boxes.
    With `windows` (islands mode) everything outside the windows is grey as well."""
    mask = np.zeros((h, w), dtype=bool)
    if windows is not None:
        mask[:] = True
        for x1, y1, x2, y2 in windows:
            mask[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = False
    for x1, y1, x2, y2 in grey:
        mask[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
    for x1, y1, x2, y2 in kept:
        mask[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = False
    return mask


def decide(pid, rec, man, problems):
    """-> dict(decision=positive|negative|skip, reason, kept, grey, grey_frac, coverage, ...)."""
    d = {"decision": "skip", "reason": "", "kept": [], "grey": [], "grey_frac": 0.0, "coverage": None,
         "n_cluster": 0, "n_merged": 0, "n_container": 0, "n_inner": 0, "grey_src": Counter(),
         "windows": None}
    w, h, boxes = man["w"], man["h"], man["boxes"]
    cov, missed, bad_missed = parse_note(rec, man, problems)
    d["coverage"] = cov
    v = rec["verdict"]
    by = defaultdict(list)
    unreviewed = []
    for n, b in boxes.items():
        if n not in rec["boxes"]:
            unreviewed.append(n)
            continue
        bv, note = rec["boxes"][n]
        if bv == "unclear" and NOT_REVIEWED.search(note):
            unreviewed.append(n)
        else:
            by[bv].append(n)
    all_notes = " | ".join(rec["notes"])

    if v == "unclear":
        d["reason"] = "photo verdict unclear"
        return d
    if v in ("female_or_no_sacs", "not_cannabis_or_unusable"):
        if by["real_sac"]:
            d["reason"] = f"inconsistent: verdict {v} but {len(by['real_sac'])} real_sac box(es)"
            return d
        if missed or bad_missed:
            d["reason"] = f"inconsistent: verdict {v} but missed sacs noted"
            return d
        if v == "not_cannabis_or_unusable" and UNUSABLE_NOTE.search(all_notes):
            d["reason"] = "unusable image (note: " + all_notes[:80].replace("\n", " ") + ")"
            return d
        d["decision"] = "negative"
        return d

    # male_sacs_visible
    if not by["real_sac"]:
        d["reason"] = "male sacs visible but no real_sac box (no labels)"
        return d
    if cov is None:
        cov = MISSING_COVERAGE
        d["coverage"] = "missing"
    # islands: the reviewer did not (or could not) say where all the other sacs are, so only a padded window
    # round each kept box is shown and the rest of the photo is grey
    islands = PARTIAL_MODE == "islands" and (cov == "partial" or (cov == "most" and not missed))
    if cov == "none" or (cov == "partial" and not islands):
        d["reason"] = f"coverage={cov}"
        return d
    if bad_missed and not islands:
        d["reason"] = "missed-region note could not be interpreted"
        return d
    if not islands and boxes and len(unreviewed) / len(boxes) > MAX_UNREVIEWED:
        d["reason"] = f"{len(unreviewed)}/{len(boxes)} boxes unreviewed (> {MAX_UNREVIEWED:.0%})"
        return d
    kept_n = []
    for n in sorted(by["real_sac"]):                      # box 1 is the most confident
        if any(iou(boxes[n], boxes[k]) > DUP_IOU for k in kept_n):
            d["n_merged"] += 1
            continue
        kept_n.append(n)
    # Nested labels: a box drawn round a whole clump that also holds individually boxed sacs would teach the
    # detector two answers for the same pixels. A container that is noted `cluster` or holds two or more kept
    # boxes is treated as uncertain (greyed outside the boxes it holds); a container holding exactly one smaller
    # box is taken to be the sac and the inner box (a part of it) is dropped.
    area = {n: (boxes[n][2] - boxes[n][0]) * (boxes[n][3] - boxes[n][1]) for n in kept_n}
    inside = defaultdict(list)
    for a in kept_n:
        for b in kept_n:
            if a != b and area[a] >= NEST_AREA * area[b]:
                iw = min(boxes[a][2], boxes[b][2]) - max(boxes[a][0], boxes[b][0])
                ih = min(boxes[a][3], boxes[b][3]) - max(boxes[a][1], boxes[b][1])
                if iw > 0 and ih > 0 and iw * ih >= NEST_INSIDE * area[b]:
                    inside[a].append(b)
    demoted, dropped = set(), set()
    for a in sorted(inside, key=lambda n: -area[n]):
        if len(inside[a]) >= 2 or re.search(r"cluster|several|multiple|two|three|group", rec["boxes"][a][1], re.I):
            demoted.add(a)
    if CLUSTER_MODE == "grey":                            # --cluster grey: no multi-sac box is kept as a label
        demoted |= {n for n in kept_n if re.search(r"cluster", rec["boxes"][n][1], re.I)}
    for a in inside:
        if a not in demoted and len(inside[a]) == 1:
            dropped.add(inside[a][0])
    d["n_container"], d["n_inner"] = len(demoted), len(dropped - demoted)
    kept = [boxes[n] for n in kept_n if n not in demoted and n not in dropped]
    d["n_cluster"] = sum(1 for n in kept_n if n not in demoted and n not in dropped and re.search(r"cluster", rec["boxes"][n][1], re.I))
    if not kept:
        d["reason"] = "only cluster boxes, no single-sac label left"
        return d
    grey = []
    for n in demoted:
        grey.append(padded(boxes[n], w, h)); d["grey_src"]["cluster box"] += 1
    for n in by["unclear"]:
        grey.append(padded(boxes[n], w, h)); d["grey_src"]["unclear box"] += 1
    for n in unreviewed:
        grey.append(padded(boxes[n], w, h)); d["grey_src"]["unreviewed box"] += 1
    for r in missed:
        r = (max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3]))
        grey.append(padded(r, w, h)); d["grey_src"]["missed region"] += 1
    d["kept"], d["grey"] = kept, grey
    if islands:
        d["windows"] = []
        for b in kept:
            p = max(ISLAND_MIN_PAD, ISLAND_PAD * max(b[2] - b[0], b[3] - b[1]))
            d["windows"].append((max(0, b[0] - p), max(0, b[1] - p), min(w, b[2] + p), min(h, b[3] + p)))
        d["grey_frac"] = float(grey_mask(w, h, grey, kept, d["windows"]).mean())
        if 1 - d["grey_frac"] < ISLAND_MIN_VISIBLE:
            d["reason"] = f"islands: visible area {1 - d['grey_frac']:.2%} of the image (< {ISLAND_MIN_VISIBLE:.1%})"
            return d
        d["decision"] = "positive"
        return d
    if grey:
        d["grey_frac"] = float(grey_mask(w, h, grey, kept).mean())
        if d["grey_frac"] > MAX_GREY:
            d["reason"] = f"greyed area {d['grey_frac']:.0%} of the image (> {MAX_GREY:.0%})"
            return d
    d["decision"] = "positive"
    return d


def held_out_group(key):
    return int(hashlib.sha1(("webc-holdout:" + key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < HOLD_FRAC


def holdout_key(pid, src_row):
    """The key held_out_group() is called with (all photos of one observation share it)."""
    src_row = src_row or {}
    return f"{src_row.get('source', '')}:{src_row.get('obs_id') or pid}"


# ---------------------------------------------------------------------------------------------- round 2
# web_cannabis/round2/combined.json is written by scripts/web_cannabis_round2_finalize.py: per photo the merged
# round-1 + round-2 labels and grey regions (ORIGINAL-photo pixels). Read only with --round2.
ROUND2_FILE = WEBC / "round2" / "combined.json"
ROUND2 = None                      # {photo_id: entry} when --round2 is given


def decide_round2(entry, man):
    """Decision for a male photo re-reviewed in round 2 (same dict shape as decide()).
    entry: {"kept": [[x1,y1,x2,y2]..], "grey": [[..]..] (already padded / final), "status": "full" | "partial",
            "grey_src": {origin: count}, "n_cluster", "n_merged", "n_container"}.
    status full    -> FULL positive: kept boxes, grey regions filled (skipped when grey > MAX_GREY).
    status partial -> the unfinished tiles are already inside entry["grey"]; when that makes the grey share exceed
                      MAX_GREY the photo falls back to islands (a padded window round each kept box)."""
    w, h = man["w"], man["h"]
    d = {"decision": "skip", "reason": "", "kept": [tuple(b) for b in entry.get("kept", [])],
         "grey": [tuple(b) for b in entry.get("grey", [])], "grey_frac": 0.0, "coverage": "round2-" + entry.get("status", "?"),
         "n_cluster": entry.get("n_cluster", 0), "n_merged": entry.get("n_merged", 0),
         "n_container": entry.get("n_container", 0), "n_inner": 0, "grey_src": Counter(entry.get("grey_src", {})),
         "windows": None}
    if not d["kept"]:
        d["reason"] = "round 2: no label left"
        return d
    d["grey_frac"] = float(grey_mask(w, h, d["grey"], d["kept"]).mean()) if d["grey"] else 0.0
    if d["grey_frac"] <= MAX_GREY:
        d["decision"] = "positive"
        return d
    if entry.get("status") == "full":
        d["reason"] = f"round 2: greyed area {d['grey_frac']:.0%} of the image (> {MAX_GREY:.0%})"
        return d
    d["coverage"] = "round2-islands"
    d["windows"] = []
    for b in d["kept"]:
        p = max(ISLAND_MIN_PAD, ISLAND_PAD * max(b[2] - b[0], b[3] - b[1]))
        d["windows"].append((max(0, b[0] - p), max(0, b[1] - p), min(w, b[2] + p), min(h, b[3] + p)))
    d["grey_frac"] = float(grey_mask(w, h, d["grey"], d["kept"], d["windows"]).mean())
    if 1 - d["grey_frac"] < ISLAND_MIN_VISIBLE:
        d["reason"] = f"round 2 islands: visible area {1 - d['grey_frac']:.2%} of the image (< {ISLAND_MIN_VISIBLE:.1%})"
        return d
    d["decision"] = "positive"
    return d


def load_round2(path=None):
    path = Path(path or ROUND2_FILE)
    if not path.exists():
        raise SystemExit(f"--round2: {path} not found (run scripts/web_cannabis_round2_finalize.py first)")
    return json.loads(path.read_text(encoding="utf-8"))["photos"]


def load_inputs():
    """-> sources {pid: row}, manifest {pid: {"id","w","h","scale","boxes": {n: xyxy}}} (round-1 review manifest)."""
    sources = {r["photo_id"]: r for r in read_csv(WEBC / "sources.csv")}
    manifest = {}
    for r in read_csv(WEBC / "review" / "manifest.csv"):
        manifest[r["photo_id"]] = {
            "id": r["photo_id"], "w": int(r["orig_width"]), "h": int(r["orig_height"]), "scale": float(r["review_scale"]),
            "boxes": {int(b["n"]): tuple(float(x) for x in b["xyxy"]) for b in json.loads(r["boxes"] or "[]")}}
    return sources, manifest


def photo_categories(partial="islands", cluster="keep"):
    """Per-photo outcome of the round-1 finalize, WITHOUT writing anything (used by the round-2 tools).
    -> (sources, manifest, photos, {pid: {"category", "decision", "reason", "held_out_group", "d"}})
    category: train full positive | train island positive | train negative | held-out positive | held-out negative |
              skipped. held_out_group is computed for every photo (also skipped ones), so a photo that becomes
              usable later lands in the same split as the rest of its observation."""
    global CLUSTER_MODE, PARTIAL_MODE
    old = CLUSTER_MODE, PARTIAL_MODE
    CLUSTER_MODE, PARTIAL_MODE = cluster, partial
    try:
        sources, manifest = load_inputs()
        problems = []
        photos, _ = parse_verdicts(manifest, problems)
        out = {}
        for pid in sorted(photos):
            rec, man, src_row = photos[pid], manifest[pid], sources.get(pid)
            d = decide(pid, rec, man, problems)
            held = held_out_group(holdout_key(pid, src_row))
            if src_row is None:
                d["decision"], d["reason"] = "skip", "not in sources.csv (licence unknown)"
            elif d["decision"] != "skip" and not (WEBC / "images" / src_row["file"]).exists():
                d["decision"], d["reason"] = "skip", "image file missing"
            if d["decision"] == "skip":
                c = "skipped"
            elif held:
                c = "held-out " + d["decision"]
            else:
                lic = src_row.get("license", "")
                modify = bool(d["grey"]) or d["windows"] is not None or max(man["w"], man["h"]) > MAX_SIDE
                if modify and (is_nd(lic) or not KNOWN_LIC.match(lic.strip())):
                    c, d["reason"] = "skipped", "licence"
                elif d["decision"] == "negative":
                    c = "train negative"
                else:
                    c = "train island positive" if d["windows"] is not None else "train full positive"
            out[pid] = {"category": c, "decision": d["decision"], "reason": d["reason"], "held_out_group": held, "d": d}
        return sources, manifest, photos, out
    finally:
        CLUSTER_MODE, PARTIAL_MODE = old


# ---------------------------------------------------------------------------------------------- output
def clean():
    for d in (FINAL, HELD, LABELS_FINAL, PREVIEW, OUTDIR / "train_images"):
        if d.is_dir():
            shutil.rmtree(d)
    for f in ("train_list.txt", "held_out.txt"):
        (OUTDIR / f).unlink(missing_ok=True)


def place(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copyfile(src, dst)
        return "copied"


def label_text(kept, w, h):
    lines = []
    for x1, y1, x2, y2 in kept:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_training_image(src, dst, man, d):
    """Returns (how, scale). Greys and/or downsizes when needed, hard-links otherwise."""
    w, h = man["w"], man["h"]
    scale = min(1.0, MAX_SIDE / max(w, h))
    if not d["grey"] and d["windows"] is None and scale == 1.0:
        return place(src, dst), 1.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.size != (w, h):
            raise SystemExit(f"{src}: size {im.size} differs from the manifest ({w}x{h})")
        if d["grey"] or d["windows"] is not None:
            arr = np.asarray(im).copy()
            arr[grey_mask(w, h, d["grey"], d["kept"], d["windows"])] = GREY
            im = Image.fromarray(arr)
        if scale < 1.0:
            im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        im.save(dst, "JPEG", quality=JPEG_Q)
    return ("islands" if d["windows"] is not None else "greyed" if d["grey"] else "resized"), scale


def render_preview(img_path, lab_path, out):
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = max(1.0, 1800 / max(w, h)) if max(w, h) < 1800 else 1800 / max(w, h)
        s = min(s, 3.0)
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        for line in lab_path.read_text().splitlines():
            _, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * im.width, float(cy) * im.height, float(bw) * im.width, float(bh) * im.height
            dr.rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], outline=(255, 0, 255), width=2)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out, "JPEG", quality=85)


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview-seed", type=int, default=0, help="which 16 finished positives are rendered")
    ap.add_argument("--previews", type=int, default=16)
    ap.add_argument("--cluster", choices=("keep", "grey"), default="keep",
                    help="real_sac boxes noted `cluster` (2-3 sacs in one box): keep as labels (default) or grey them out")
    ap.add_argument("--partial", choices=("islands", "skip"), default="islands",
                    help="male photos with coverage=partial, or coverage=most without missed regions: islands (default) = "
                         "grey everything except a padded window round each kept box; skip = drop partial photos and "
                         "treat most-without-missed as ordinary positives (the old behaviour)")
    ap.add_argument("--island-previews", type=int, default=8)
    ap.add_argument("--round2", nargs="?", const=str(ROUND2_FILE), default=None, metavar="COMBINED_JSON",
                    help="also use the round-2 review (web_cannabis/round2/combined.json from "
                         "scripts/web_cannabis_round2_finalize.py): a male photo listed there is decided from its "
                         "merged round-1 + round-2 labels instead (see decide_round2). Default off.")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="write final/, held_out/, labels_final/, final_preview/, train_list.txt, held_out.txt and "
                         "final_report.md under DIR instead of web_cannabis/ (for trial runs)")
    args = ap.parse_args()
    global CLUSTER_MODE, PARTIAL_MODE, ROUND2, OUTDIR, FINAL, HELD, LABELS_FINAL, PREVIEW
    CLUSTER_MODE, PARTIAL_MODE = args.cluster, args.partial
    if args.out:
        OUTDIR = Path(args.out).resolve()
        FINAL, HELD, LABELS_FINAL, PREVIEW = OUTDIR / "final", OUTDIR / "held_out", OUTDIR / "labels_final", OUTDIR / "final_preview"
    ROUND2 = load_round2(args.round2) if args.round2 else None

    sources, manifest = load_inputs()

    problems = []
    photos, files = parse_verdicts(manifest, problems)
    present = {f.stem for f in files}
    missing_files = [e for e in EXPECTED if e not in present]
    unexpected_files = sorted(present - set(EXPECTED))

    clean()
    counts, skipped, how = Counter(), [], Counter()
    train_list, held_list, ignore_rows = [], [], []
    island_fracs = []
    sizes, grey_fracs, cov_count, grey_src = [], [], Counter(), Counter()
    n_boxes = Counter()
    positives_done, islands_done, held_rows = [], [], []
    cat = defaultdict(Counter)                      # category -> photos / boxes
    tier_tab = defaultdict(Counter)
    file_tab = defaultdict(Counter)
    for pid in sorted(photos):
        rec, man, src_row = photos[pid], manifest[pid], sources.get(pid)
        counts["photo verdict: " + rec["verdict"]] += 1
        d = decide(pid, rec, man, problems)
        if ROUND2 is not None and pid in ROUND2 and rec["verdict"] == "male_sacs_visible":
            d = decide_round2(ROUND2[pid], man)
            counts["round2 " + ROUND2[pid].get("status", "?")] += 1
            counts["round2 -> " + ("islands" if d["decision"] == "positive" and d["windows"] is not None else d["decision"])] += 1
        tier = (src_row or {}).get("tier", "?")
        if src_row is None:
            d["decision"], d["reason"] = "skip", "not in sources.csv (licence unknown)"
        src = WEBC / "images" / (src_row["file"] if src_row else pid + ".jpg")
        if d["decision"] != "skip" and not src.exists():
            d["decision"], d["reason"] = "skip", "image file missing"
        if d["decision"] == "skip":
            skipped.append((pid, rec["file"], d["reason"]))
            counts["skipped"] += 1
            tier_tab[tier]["skipped"] += 1
            file_tab[rec["file"]]["skipped"] += 1
            continue
        w, h = man["w"], man["h"]
        key = holdout_key(pid, src_row)
        lab = label_text(d["kept"], w, h)
        kind = d["decision"]
        island = d["windows"] is not None
        if held_out_group(key):
            truth = "" if kind == "negative" else ("partial" if island else "complete")
            held_rows.append([pid, kind, d["coverage"] or "", truth, len(d["kept"])])
            c = cat["held-out " + ("negatives" if kind == "negative" else "positives, partial truth" if island else "positives, complete truth")]
            c["photos"] += 1; c["boxes"] += len(d["kept"])
            dst = HELD / "images" / f"{pid}.jpg"
            how["held-out " + place(src, dst)] += 1
            (HELD / "labels").mkdir(parents=True, exist_ok=True)
            (HELD / "labels" / f"{pid}.txt").write_text(lab)
            held_list.append("./" + Path(os.path.relpath(dst, OUTDIR)).as_posix())   # relative to the list file
            for g in d["grey"]:
                ignore_rows.append([pid, d["coverage"] or ""] + [round(x) for x in g])
            counts[f"held out {kind}"] += 1
            n_boxes["held out"] += len(d["kept"])
            tier_tab[tier]["held out " + kind] += 1
            file_tab[rec["file"]]["held out " + kind] += 1
            continue
        lic = src_row.get("license", "")
        modify = bool(d["grey"]) or island or max(w, h) > MAX_SIDE
        if modify and (is_nd(lic) or not KNOWN_LIC.match(lic.strip())):
            why = "NoDerivatives licence" if is_nd(lic) else f"licence not recognised ({lic[:30]!r})"
            skipped.append((pid, rec["file"], f"{why}: photo would have to be {'greyed' if d['grey'] or island else 'resized'}"))
            counts["skipped"] += 1
            tier_tab[tier]["skipped"] += 1
            file_tab[rec["file"]]["skipped"] += 1
            continue
        dst = FINAL / "images" / f"{pid}.jpg"
        mode, scale = write_training_image(src, dst, man, d)
        how["train " + mode] += 1
        for sub in (FINAL / "labels", LABELS_FINAL):
            sub.mkdir(parents=True, exist_ok=True)
            (sub / f"{pid}.txt").write_text(lab)
        train_list.append("./" + Path(os.path.relpath(dst, OUTDIR)).as_posix())
        counts[f"train {kind}"] += 1
        tier_tab[tier]["train " + kind] += 1
        file_tab[rec["file"]]["train " + kind] += 1
        c = cat["train " + ("negatives" if kind == "negative" else "island positives" if island else "full positives")]
        c["photos"] += 1; c["boxes"] += len(d["kept"])
        if kind == "positive":
            (islands_done if island else positives_done).append(pid)
            n_boxes["train"] += len(d["kept"])
            n_boxes["train cluster-noted"] += d["n_cluster"]
            n_boxes["duplicates merged"] += d["n_merged"]
            n_boxes["containers"] += d["n_container"]
            n_boxes["inner"] += d["n_inner"]
            cov_count[d["coverage"]] += 1
            grey_src.update(d["grey_src"])
            (island_fracs if island else grey_fracs).append(d["grey_frac"])
            for x1, y1, x2, y2 in d["kept"]:
                sizes.append(max(x2 - x1, y2 - y1) * scale)

    (OUTDIR / "train_list.txt").write_text("".join(p + "\n" for p in train_list), encoding="utf-8")
    (OUTDIR / "held_out.txt").write_text("".join(p + "\n" for p in held_list), encoding="utf-8")
    HELD.mkdir(parents=True, exist_ok=True)
    with open(HELD / "ignore_regions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["photo_id", "coverage", "x1", "y1", "x2", "y2"])   # ORIGINAL-photo pixels: unclear / unreviewed / missed areas
        wr.writerows(ignore_rows)
    with open(HELD / "photos.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        # truth = partial: the labels are only SOME of the sacs (coverage partial, or most without missed regions);
        # a detection outside the labels and ignore regions of such a photo is not necessarily a false positive
        wr.writerow(["photo_id", "kind", "coverage", "truth", "n_boxes"])
        wr.writerows(held_rows)

    # previews
    rnd = random.Random(args.preview_seed)
    sample = rnd.sample(positives_done, min(args.previews, len(positives_done)))
    isample = rnd.sample(islands_done, min(args.island_previews, len(islands_done)))
    for pid in sample:
        render_preview(FINAL / "images" / f"{pid}.jpg", FINAL / "labels" / f"{pid}.txt", PREVIEW / f"{pid}.jpg")
    for pid in isample:
        render_preview(FINAL / "images" / f"{pid}.jpg", FINAL / "labels" / f"{pid}.txt", PREVIEW / f"island_{pid}.jpg")

    # ---- report
    R = []
    R += ["# Web cannabis: verdicts -> training data", "",
          f"Verdict files read: {len(files)} of {len(EXPECTED)} expected; photos with a usable verdict: {len(photos)} of {len(manifest)}.", ""]
    R += [f"Options: --cluster {CLUSTER_MODE} --partial {PARTIAL_MODE}" + (" --round2" if ROUND2 is not None else "") + ".", ""]
    if ROUND2 is not None:
        R += [f"Round 2 ({len(ROUND2)} photos in combined.json): " + ", ".join(
            f"{k[7:]} {v}" for k, v in sorted(counts.items()) if k.startswith("round2 ")) + ".", ""]
    R += ["## Categories", "", "| category | photos | boxes |", "|---|---|---|"]
    for k in ("train full positives", "train island positives", "train negatives", "held-out positives, complete truth",
              "held-out positives, partial truth", "held-out negatives"):
        R.append(f"| {k} | {cat[k]['photos']} | {cat[k]['boxes']} |")
    R += ["", "Full positive = coverage complete, or most with missed regions given (uncertain areas greyed). Island positive = "
          "coverage partial, or most without missed regions: everything is grey except a window round each kept box "
          f"(pad {ISLAND_PAD:.0%} of the box's longer side, at least {ISLAND_MIN_PAD} px).", ""]
    if island_fracs:
        vis = [1 - x for x in island_fracs]
        R += [f"Island positives: visible (non-grey) share of the image: median {statistics.median(vis):.1%}, "
              f"min {min(vis):.2%}, max {max(vis):.1%}.", ""]
    R += ["## Photos per decision", "", "| decision | photos |", "|---|---|"]
    for k in ("train positive", "train negative", "held out positive", "held out negative", "skipped"):
        R.append(f"| {k} | {counts[k]} |")
    R += ["", "Photo verdicts given by the reviewers: " +
          ", ".join(f"{k.split(': ')[1]} {v}" for k, v in sorted(counts.items()) if k.startswith("photo verdict")), "",
          "Files written: " + (", ".join(f"{k} {v}" for k, v in sorted(how.items())) or "none"), "",
          "By source tier:", "", "| tier | train pos | train neg | held pos | held neg | skipped |", "|---|---|---|---|---|---|"]
    for t in sorted(tier_tab):
        c = tier_tab[t]
        R.append(f"| {t} | {c['train positive']} | {c['train negative']} | {c['held out positive']} | {c['held out negative']} | {c['skipped']} |")
    R += ["", "## Boxes kept", "",
          f"- training positives: {n_boxes['train']} boxes on {counts['train positive']} photos",
          f"- of these, {n_boxes['train cluster-noted']} carry the reviewer note `cluster` (one box over 2-3 sacs)",
          f"- duplicates merged (IoU > {DUP_IOU}): {n_boxes['duplicates merged']}",
          f"- real_sac boxes that enclosed other kept boxes and were greyed instead of kept (clump boxes): {n_boxes['containers']}",
          f"- real_sac boxes dropped because they lie inside one larger kept box: {n_boxes['inner']}",
          f"- held-out positives: {n_boxes['held out']} boxes on {counts['held out positive']} photos",
          f"- coverage tag of training positives: " + (", ".join(f"{k} {v}" for k, v in cov_count.most_common()) or "-")
          + f" (`missing` is treated as `{MISSING_COVERAGE}`)", ""]
    R += ["## Box size (longer side, px, at the training-copy scale)", "", "| px | boxes |", "|---|---|"]
    for lo, hi in BINS:
        R.append(f"| {lo}-{hi if hi < 10 ** 9 else '...'} | {sum(1 for s in sizes if lo <= s < hi)} |")
    if sizes:
        R += ["", f"median {statistics.median(sizes):.0f} px, 5th-95th percentile {pct(sizes, .05):.0f}-{pct(sizes, .95):.0f} px"]
    g = [x for x in grey_fracs if x > 0]
    R += ["", "## Greyed area (training positives)", "",
          f"- photos with any grey: {len(g)} of {len(grey_fracs)}",
          f"- grey regions by origin: " + (", ".join(f"{k} {v}" for k, v in grey_src.most_common()) or "none")]
    if g:
        R += [f"- share of the image greyed, among those: median {statistics.median(g):.1%}, mean {statistics.mean(g):.1%}, "
              f"90th percentile {pct(g, .9):.1%}, max {max(g):.1%}",
              "- photos by greyed share: " + ", ".join(
                  f"{a:.0%}-{b:.0%}: {sum(1 for x in g if a < x <= b)}" for a, b in ((0, .05), (.05, .15), (.15, .30), (.30, .45)))]
    why = Counter(re.sub(r"\d+/\d+ boxes|\d+ real_sac|\d+% of|\d+\.\d+% of|\(note:.*|\('.*", "", r).strip() for _, _, r in skipped)
    R += ["", f"## Skipped photos ({len(skipped)})", "", "| reason | photos |", "|---|---|"]
    R += [f"| {k} | {v} |" for k, v in why.most_common()]
    R += ["", "| photo | verdict file | reason |", "|---|---|---|"]
    R += [f"| {p} | {f} | {r.replace('|', '/')} |" for p, f, r in skipped]
    R += ["", f"## Verdict files missing ({len(missing_files)} of {len(EXPECTED)})", "",
          ", ".join(missing_files) or "none"]
    if unexpected_files:
        R += ["", "Unexpected verdict files (read as well): " + ", ".join(unexpected_files)]
    not_judged = sorted(set(manifest) - set(photos))
    R += ["", f"Photos without any verdict: {len(not_judged)}"]
    if 0 < len(not_judged) <= 60 and not missing_files:
        R += ["", ", ".join(not_judged)]
    R += ["", f"## Parse problems ({len(problems)})", ""]
    R += [f"- {p}" for p in problems[:400]] or ["none"]
    if len(problems) > 400:
        R.append(f"- ... and {len(problems) - 400} more")
    R += ["", "## Per verdict file", "", "| file | train pos | train neg | held pos | held neg | skipped |", "|---|---|---|---|---|---|"]
    for fn in sorted(file_tab):
        c = file_tab[fn]
        R.append(f"| {fn} | {c['train positive']} | {c['train negative']} | {c['held out positive']} | {c['held out negative']} | {c['skipped']} |")
    R += ["", "Previews of this run (kept boxes in magenta, grey = neutralised): " + ", ".join(sorted(sample)), ""]
    (OUTDIR / "final_report.md").write_text("\n".join(R), encoding="utf-8")

    print(f"verdict files {len(files)}/{len(EXPECTED)}  photos judged {len(photos)}")
    if ROUND2 is not None:
        print("  round 2:", {k[7:]: v for k, v in sorted(counts.items()) if k.startswith("round2 ")})
    for k in ("train positive", "train negative", "held out positive", "held out negative", "skipped"):
        print(f"  {k:20s} {counts[k]}")
    print(f"  boxes kept: train {n_boxes['train']}, held out {n_boxes['held out']}; parse problems {len(problems)}")
    print("  skipped:", dict(why.most_common()))
    for k in sorted(cat):
        print(f"  {k:36s} {cat[k]['photos']:5d} photos {cat[k]['boxes']:6d} boxes")
    print("  previews:", " ".join(sorted(sample)))
    print("  island previews:", " ".join(sorted(isample)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
