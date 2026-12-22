"""One scorecard for any pollen-sac detector, so models can be compared fairly.

    .venv-rocm\\Scripts\\python.exe scripts\\evaluate.py --weights models\\pollen_yolo11s_1280.pt --name neg
    .venv-rocm\\Scripts\\python.exe scripts\\evaluate.py --weights X.pt --quick      (smoke test, small subset)

Writes runs/scorecards/<name>.json and <name>.md with:
  (a) Ultralytics val metrics (P, R, mAP50, mAP50-95) on the valid and test photos
  (b) share of labelled sacs found / extra boxes / empty photos flagged at several confidences,
      with tiled detection (server/tiling.py), plus the web page's photo verdict on those photos
  (c) share of sacs found by sac size in pixels (labelled photos shrunk by several factors)
  (d) the web page's photo verdict (server/grouping.py) on unlabelled photo sets: held-out
      look-alike plants (should be "clear") and flowering cannabis from the web
  (e) cluster level: label boxes grouped into clusters by the page's proximity rule, matched
      against the groups the page would show (found by a "detected" group / a "possible" group /
      missed, false-alarm groups), also by cluster size in sacs and in pixels
  (f) the photo verdict on the web cannabis photos against hand-made truth, when
      web_test_images/truth/part*.csv exist (file,verdict,sac_count,largest_sac_px,note)
  (g) outside photos, cluster level: the same web photos against cluster boxes drawn by
      annotators (web_test_images/cluster_labels/<stem>.txt, notes_part*.csv), when present
Raw predictions are cached per weights file in runs/scorecards/cache/, so sections share one
inference pass and a re-run (or an interrupted run) only computes what is missing.

The GPU is shared: by default the tool takes runs/gpu.lock (a directory) before touching the
GPU and removes it when done. Use --no-gpu-lock only when nothing else can be using the GPU.
With --cached-only the model is never loaded: photo sets that are not fully cached are skipped.

--exclude-list FILE (repeatable) leaves the listed valid/test photos (one path or file name per
line, matched by file name) out of sections (a), (b), (c) and (e), for example the photos that
also sit in the training set ("pollen detection v6/real/valid_leaked.txt"). Cached predictions
are reused; only the val metrics of (a) are computed again for the smaller set.
"""
import argparse
import atexit
import csv
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))
from grouping import CORE_CONF, WEAK_CONF, _grow, _touches, photo_verdict  # noqa: E402

# ----------------------------------------------------------------------------- config
DATASET = REPO / "pollen detection v5"          # valid/ and test/ are real labelled photos
SPLITS = ("valid", "test")
IMGSZ = 1280                                     # model input size and tile size
TILE_OVERLAP = 0.2
CACHE_CONF = WEAK_CONF                           # lowest confidence kept in the cached predictions
CONF_LEVELS = (0.3, 0.4, 0.5, 0.6)               # section (b)
MATCH_IOU = 0.3                                  # a box "finds" a labelled sac at this overlap
SIZE_CONF = 0.25                                 # section (c), as in scripts/size_test.py
SIZE_BINS = [(0, 4), (4, 6), (6, 8), (8, 12), (12, 16), (16, 24), (24, 40), (40, 80), (80, 9999)]
SIZE_SCALES = [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08]
VAL_BATCH = 8

# section (e), cluster level
CLUSTER_COVER = 0.3                              # predicted group must cover this share of a truth cluster
CLUSTER_SAC_BINS = [(1, 1, "1"), (2, 3, "2-3"), (4, 9, "4-9"), (10, 10 ** 9, "10+")]
CLUSTER_PX_BINS = [(0, 32, "< 32 px"), (32, 64, "32-64 px"), (64, 128, "64-128 px"), (128, 10 ** 9, "128+ px")]

# section (f): hand-made truth for the web cannabis photos, written by people or other tools
WEB_TRUTH_SET = "web_cannabis"
WEB_TRUTH_GLOB = "web_test_images/truth/part*.csv"
WEB_TRUTH_VERDICTS = ("male_sacs_visible", "no_male_sacs", "unclear")

# section (g): cluster boxes drawn by annotators on the web photos that show male sacs
WEB_CLUSTER_DIR = "web_test_images/cluster_labels"       # <stem>.txt, YOLO rows, one per cluster
WEB_CLUSTER_NOTES_GLOB = "web_test_images/cluster_labels/notes_part*.csv"   # file,n_clusters,confidence,note
WEB_CONFIDENCES = ("high", "medium", "low")
RAW_COVER_CONFS = (WEAK_CONF, CORE_CONF)         # raw boxes at these confidences, before the rules

# Unlabelled photo sets judged at photo level (section d). `list` is a text file of file names
# inside `dir` (one per line); without it every image in `dir` is used. `expect` is "clear" for
# sets with no pollen (every flag is a false alarm) or None when the truth is unknown.
# Sets whose folder or list file does not exist are skipped, so optional sets can be listed here.
PHOTO_SETS = [
    {"key": "held_out_negatives", "title": "Held-out look-alike plants (no pollen)",
     "dir": "negatives_web", "list": "held_out.txt", "expect": "clear"},
    {"key": "web_cannabis", "title": "Flowering cannabis photos from the web (unlabelled)",
     "dir": "web_test_images", "list": None, "expect": None},
    # optional extra sets, included when present at run time
    {"key": "held_out_negatives2", "title": "Held-out look-alike plants, set 2 (no pollen)",
     "dir": "negatives_web2", "list": "held_out.txt", "expect": "clear"},
    {"key": "held_out_negatives3", "title": "Held-out look-alike plants, set 3 (no pollen)",
     "dir": "negatives_web3", "list": "held_out.txt", "expect": "clear"},
    {"key": "held_out_positives", "title": "Held-out male plant photos (pollen present)",
     "dir": "positives_web", "list": "held_out.txt", "expect": "detected"},
]

# --quick subset sizes
QUICK = {"per_split_labelled": 12, "per_split_empty": 12, "photo_set": 15, "size_photos": 8}

OUT_DIR = REPO / "runs" / "scorecards"
CACHE_DIR = OUT_DIR / "cache"
LOCK_DIR = REPO / "runs" / "gpu.lock"
LOCK_OWNER = "scorecard"
LOCK_WAIT_S, LOCK_MAX_S = 60, 3 * 3600
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------------- GPU lock
class GpuLock:
    """Directory lock shared with the other GPU jobs in this repo. Only removes what it made."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.held = False
        self.waited = 0.0

    def acquire(self):
        if not self.enabled or self.held:
            return
        start = time.time()
        while True:
            try:
                os.mkdir(LOCK_DIR)
                break
            except FileExistsError:
                if time.time() - start > LOCK_MAX_S:
                    raise SystemExit(f"GPU lock {LOCK_DIR} still held after {LOCK_MAX_S // 3600} h, giving up")
                try:
                    owner = (LOCK_DIR / "owner.txt").read_text().strip()
                except OSError:
                    owner = "unknown"
                print(f"[gpu-lock] held by '{owner}', waiting {LOCK_WAIT_S} s ...", flush=True)
                time.sleep(LOCK_WAIT_S)
        self.held = True
        self.waited = time.time() - start
        atexit.register(self.release)
        (LOCK_DIR / "owner.txt").write_text(f"{LOCK_OWNER}\npid {os.getpid()}\n")
        print(f"[gpu-lock] acquired after {self.waited:.0f} s", flush=True)

    def release(self):
        if not self.held:
            return
        self.held = False
        try:
            (LOCK_DIR / "owner.txt").unlink(missing_ok=True)
            os.rmdir(LOCK_DIR)
            print("[gpu-lock] released", flush=True)
        except OSError as e:
            print(f"[gpu-lock] could not remove {LOCK_DIR}: {e}", flush=True)


class NotCached(Exception):
    """Raised with --cached-only when something would need the model."""


class Gpu:
    """Loads the model on first use, taking the GPU lock first. Nothing happens if all is cached."""

    def __init__(self, weights, device, lock, cached_only=False):
        self.weights, self.device, self.lock, self.cached_only = weights, device, lock, cached_only
        self._model = None
        self.seconds = 0.0

    @property
    def model(self):
        if self.cached_only:
            raise NotCached("not in the cache and --cached-only was given")
        if self._model is None:
            self.lock.acquire()
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights))
        return self._model


# ----------------------------------------------------------------------------- helpers
def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def rel(p):
    return Path(p).resolve().relative_to(REPO).as_posix()


def read_labels(image_path):
    """Normalised (cx, cy, w, h) rows from the YOLO label file beside an image."""
    p = Path(image_path)
    lab = p.parent.parent / "labels" / (p.stem + ".txt")
    if not lab.exists():
        return []
    rows = []
    for line in lab.read_text().splitlines():
        v = line.split()
        if len(v) >= 5:
            rows.append(tuple(float(x) for x in v[1:5]))
    return rows


def to_pixels(rows, w, h):
    return [((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h) for cx, cy, bw, bh in rows]


def split_images(split):
    return sorted(p for p in (DATASET / split / "images").iterdir() if p.suffix.lower() in IMG_EXT)


def load_exclude_lists(paths):
    """Read exclude lists: one path or file name per line (# comments and blank lines ignored).
    Returns ({file name}, [{"file", "names"}]); photos are matched by file name only."""
    names, info = set(), []
    for f in paths:
        own = set()
        for line in Path(f).read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                own.add(Path(line.replace("\\", "/")).name)
        names |= own
        info.append({"file": str(f), "names": len(own)})
    return names, info


def drop_excluded(files, names):
    """Split a list of image paths into (kept, dropped) by file name."""
    kept = [p for p in files if Path(p).name not in names]
    return kept, [p for p in files if Path(p).name in names]


def every_nth(items, k):
    if len(items) <= k:
        return list(items)
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def quick_subset(images):
    lab = [p for p in images if read_labels(p)]
    emp = [p for p in images if not read_labels(p)]
    return sorted(every_nth(lab, QUICK["per_split_labelled"]) + every_nth(emp, QUICK["per_split_empty"]))


def photo_set_files(spec):
    d = REPO / spec["dir"]
    if not d.is_dir():
        return None
    if spec["list"]:
        lst = d / spec["list"]
        if not lst.exists():
            return None
        names = [n.strip() for n in lst.read_text().split("\n") if n.strip()]
        # names are relative to the set folder; some collectors keep the photos in <dir>/images
        return [d / n if (d / n).exists() or not (d / "images" / n).exists() else d / "images" / n for n in names]
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


class JsonCache:
    def __init__(self, path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.dirty = 0

    def save(self):
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            os.replace(tmp, self.path)
            self.dirty = 0

    def put(self, key, value, every=50):
        self.data[key] = value
        self.dirty += 1
        if self.dirty >= every:
            self.save()


def weights_key(weights):
    h = hashlib.sha1()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"{Path(weights).stem}_{h.hexdigest()[:10]}", h.hexdigest()


# ----------------------------------------------------------------------------- inference passes
def predictions(gpu, cache_dir, set_key, files):
    """Tiled detections (conf >= CACHE_CONF) for each file: {rel path: {w, h, boxes, confs}}."""
    import cv2
    cache = JsonCache(cache_dir / f"pred_{set_key}.json")
    todo = [p for p in files if rel(p) not in cache.data]
    if todo:
        from tiling import detect_tiled
        model = gpu.model
        t0 = time.time()
        for n, p in enumerate(todo):
            im = cv2.imread(str(p))
            if im is None:
                cache.put(rel(p), {"error": "unreadable"})
                continue
            boxes, confs, _ = detect_tiled(model, im, tile=IMGSZ, overlap=TILE_OVERLAP, conf=CACHE_CONF, device=gpu.device)
            cache.put(rel(p), {"w": im.shape[1], "h": im.shape[0],
                               "boxes": [[round(v, 1) for v in b] for b in boxes],
                               "confs": [round(c, 4) for c in confs]})
            if (n + 1) % 100 == 0:
                print(f"  [{set_key}] {n + 1}/{len(todo)} photos, {time.time() - t0:.0f} s", flush=True)
        cache.save()
        gpu.seconds += time.time() - t0
    return {rel(p): cache.data[rel(p)] for p in files}


def size_predictions(gpu, cache_dir, files):
    """Boxes (conf >= SIZE_CONF) on each labelled photo shrunk by each factor, as size_test.py."""
    import cv2
    cache = JsonCache(cache_dir / "size.json")
    todo = [p for p in files if rel(p) not in cache.data]
    if todo:
        model = gpu.model
        t0 = time.time()
        for n, p in enumerate(todo):
            img = cv2.imread(str(p))
            entry = {}
            for s in SIZE_SCALES:
                small = img if s == 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                h, w = small.shape[:2]
                size = max(64, (max(h, w) + 31) // 32 * 32)
                r = model.predict(small, imgsz=size, conf=SIZE_CONF, device=gpu.device, verbose=False)[0]
                entry[str(s)] = {"w": w, "h": h, "boxes": [[round(v, 1) for v in b] for b in r.boxes.xyxy.tolist()]}
            cache.put(rel(p), entry, every=20)
            if (n + 1) % 25 == 0:
                print(f"  [size] {n + 1}/{len(todo)} photos, {time.time() - t0:.0f} s", flush=True)
        cache.save()
        gpu.seconds += time.time() - t0
    return {rel(p): cache.data[rel(p)] for p in files}


def val_metrics(gpu, cache_dir, split, files, tag):
    """Ultralytics val on a list of images; cached.

    Ultralytics writes a labels.cache next to the labels it reads, so the photos are staged
    (images hard-linked, labels copied) under runs/scorecards/cache/_data and validated there;
    nothing is written inside the dataset folder."""
    import shutil
    cache = JsonCache(cache_dir / f"val_{split}{tag}.json")
    if "metrics" in cache.data and cache.data.get("n") == len(files):
        return cache.data["metrics"]
    stage = CACHE_DIR / "_data" / f"{DATASET.name.replace(' ', '_')}_{split}{tag}"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "images").mkdir(parents=True)
    (stage / "labels").mkdir()
    for p in files:
        dst = stage / "images" / p.name
        try:
            os.link(p, dst)
        except OSError:
            shutil.copyfile(p, dst)
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        if lab.exists():
            shutil.copyfile(lab, stage / "labels" / lab.name)
    yaml = stage / "data.yaml"
    yaml.write_text(f"path: {stage.as_posix()}\ntrain: images\nval: images\nnc: 1\nnames: ['pollen']\n")
    model = gpu.model
    t0 = time.time()
    try:
        m = model.val(data=str(yaml), split="val", imgsz=IMGSZ, batch=VAL_BATCH, workers=0, device=gpu.device,
                      verbose=False, plots=False, project=str(cache_dir / "val_runs"), name=f"{split}{tag}", exist_ok=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    gpu.seconds += time.time() - t0
    p, r, m50, m5095 = (round(float(x), 4) for x in m.mean_results())
    cache.data = {"n": len(files), "metrics": {"photos": len(files), "precision": p, "recall": r, "mAP50": m50, "mAP50_95": m5095}}
    cache.dirty = 1
    cache.save()
    return cache.data["metrics"]


# ----------------------------------------------------------------------------- scoring
def score_boxes(preds, gts):
    """Section (b): per confidence level, sacs found / extra boxes / empty photos flagged."""
    out = []
    for t in CONF_LEVELS:
        found = total = extra = boxes_n = empty = empty_flagged = 0
        for k, pr in preds.items():
            gt = to_pixels(gts[k], pr["w"], pr["h"])
            b = [x for x, c in zip(pr["boxes"], pr["confs"]) if c >= t]
            total += len(gt)
            boxes_n += len(b)
            found += sum(1 for g in gt if any(iou(g, x) >= MATCH_IOU for x in b))
            extra += sum(1 for x in b if not any(iou(g, x) >= MATCH_IOU for g in gt))
            if not gt:
                empty += 1
                empty_flagged += 1 if b else 0
        out.append({"conf": t, "sacs_found": found, "sacs_labelled": total,
                    "share_found": round(found / total, 4) if total else None,
                    "boxes": boxes_n, "extra_boxes": extra,
                    "empty_photos_flagged": empty_flagged, "empty_photos": empty})
    return out


def verdict_counts(preds, keys=None):
    c = {"photos": 0, "detected": 0, "possible": 0, "clear": 0, "detected_files": [], "possible_files": []}
    for k, pr in preds.items():
        if keys is not None and k not in keys:
            continue
        v, _ = photo_verdict(pr["boxes"], pr["confs"])
        c["photos"] += 1
        c[v] += 1
        if v != "clear":
            c[v + "_files"].append(Path(k).name)
    return c


def score_sizes(size_preds, gts):
    bins = {b: [0, 0] for b in SIZE_BINS}
    scales = {s: [0, 0, 0] for s in SIZE_SCALES}
    for k, entry in size_preds.items():
        for s in SIZE_SCALES:
            e = entry[str(s)]
            w, h = e["w"], e["h"]
            scales[s][2] += len(e["boxes"])
            for (cx, cy, bw, bh), gt in zip(gts[k], to_pixels(gts[k], w, h)):
                px = min(bw * w, bh * h)
                hit = any(iou(gt, d) >= MATCH_IOU for d in e["boxes"])
                b = next(b for b in SIZE_BINS if b[0] <= px < b[1])
                bins[b][1] += 1
                bins[b][0] += hit
                scales[s][1] += 1
                scales[s][0] += hit
    label = lambda b: f"{b[0]}-{b[1]} px" if b[1] < 9999 else f"{b[0]}+ px"
    return {
        "by_size": [{"bin": label(b), "found": f, "sacs": n, "share_found": round(f / n, 4) if n else None}
                    for b, (f, n) in bins.items()],
        "by_shrink": [{"scale": s, "found": f, "sacs": n, "share_found": round(f / n, 4) if n else None, "boxes": d}
                      for s, (f, n, d) in scales.items()],
    }


# ----------------------------------------------------------------------------- cluster level
def truth_clusters(label_boxes):
    """Group label boxes (pixels) with the page's proximity rule: boxes grown by their longer
    side that intersect belong to the same cluster (transitively). Every label counts; there is
    no confidence, duplicate, lone-box or strength filtering.
    Returns [{xmin, ymin, xmax, ymax, count, members (indices into label_boxes)}]."""
    boxes = [tuple(float(v) for v in b[:4]) for b in label_boxes]
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [_grow(b) for b in boxes]
    for i in range(n):
        for j in range(i + 1, n):
            if _touches(grown[i], grown[j]):
                parent[find(i)] = find(j)
    by_root = {}
    for i, b in enumerate(boxes):
        c = by_root.get(find(i))
        if c is None:
            c = by_root[find(i)] = {"xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3], "members": []}
        c["xmin"] = min(c["xmin"], b[0]); c["ymin"] = min(c["ymin"], b[1])
        c["xmax"] = max(c["xmax"], b[2]); c["ymax"] = max(c["ymax"], b[3])
        c["members"].append(i)
    out = list(by_root.values())
    for c in out:
        c["count"] = len(c["members"])
    return out


def _outline(g):
    return (g["xmin"], g["ymin"], g["xmax"], g["ymax"])


def group_finds_cluster(group, cluster, label_boxes):
    """True if the predicted group's outline covers >= CLUSTER_COVER of the truth cluster's
    outline area, or contains the centre of at least one of the cluster's labels."""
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
    """Match the page's groups against truth clusters in one photo.
    Returns (cluster_status, group_status):
      cluster_status[i]  "detected" (found by a strong group), "possible" (found only by
                         non-strong groups) or "missed"
      group_status[j]    "match" (finds at least one truth cluster), "touch" (overlaps a label
                         but finds no cluster) or "false_alarm" (overlaps no label at all)"""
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


def cluster_sac_bin(count):
    return next(lab for lo, hi, lab in CLUSTER_SAC_BINS if lo <= count <= hi)


def cluster_px_bin(cluster):
    side = max(cluster["xmax"] - cluster["xmin"], cluster["ymax"] - cluster["ymin"])
    return next(lab for lo, hi, lab in CLUSTER_PX_BINS if lo <= side < hi)


def score_clusters(preds, gts):
    """Section (e): truth clusters found / missed and false-alarm groups over all photos."""
    def tally():
        return {"clusters": 0, "found_detected": 0, "found_possible": 0, "missed": 0}

    def blank_groups():
        return {"groups": 0, "match": 0, "touch": 0, "false_alarm": 0,
                "false_alarm_on_empty_photos": 0, "false_alarm_files": []}

    total = tally()
    by_sacs = {lab: tally() for _, _, lab in CLUSTER_SAC_BINS}
    by_px = {lab: tally() for _, _, lab in CLUSTER_PX_BINS}
    groups_out = {"detected": blank_groups(), "possible": blank_groups()}
    for k, pr in preds.items():
        labels = to_pixels(gts[k], pr["w"], pr["h"])
        clusters = truth_clusters(labels)
        _, groups = photo_verdict(pr["boxes"], pr["confs"])
        c_status, g_status = match_clusters(clusters, groups, labels)
        for c, st in zip(clusters, c_status):
            key = "missed" if st == "missed" else "found_" + st
            for t in (total, by_sacs[cluster_sac_bin(c["count"])], by_px[cluster_px_bin(c)]):
                t["clusters"] += 1
                t[key] += 1
        for g, st in zip(groups, g_status):
            o = groups_out["detected" if g["strong"] else "possible"]
            o["groups"] += 1
            o[st] += 1
            if st == "false_alarm":
                o["false_alarm_on_empty_photos"] += 0 if labels else 1
                if Path(k).name not in o["false_alarm_files"]:
                    o["false_alarm_files"].append(Path(k).name)

    def share(t):
        n = t["clusters"]
        return {**t, "share_found": round((t["found_detected"] + t["found_possible"]) / n, 4) if n else None,
                "share_found_detected": round(t["found_detected"] / n, 4) if n else None}

    return {"cover": CLUSTER_COVER, **share(total), "groups": groups_out,
            "by_sacs": [{"bin": lab, **share(t)} for lab, t in by_sacs.items()],
            "by_pixels": [{"bin": lab, **share(t)} for lab, t in by_px.items()]}


# ----------------------------------------------------------------------------- web truth
def load_web_truth(files):
    """Read truth CSVs (file,verdict,sac_count,largest_sac_px,note). Tolerates missing columns,
    half-written rows and unknown verdicts. Returns ({file name: row dict}, [problem notes])."""
    truth, notes = {}, []
    for f in files:
        try:
            text = Path(f).read_text(encoding="utf-8-sig", errors="replace")
        except OSError as e:
            notes.append(f"{Path(f).name}: unreadable ({e})")
            continue
        bad = 0
        for row in csv.DictReader(text.splitlines()):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
            name, verdict = Path(row.get("file", "").replace("\\", "/")).name, row.get("verdict", "").lower()
            if not name or verdict not in WEB_TRUTH_VERDICTS:
                bad += 1
                continue
            if name in truth and truth[name]["verdict"] != verdict:
                notes.append(f"{name}: conflicting verdicts, kept the first ({truth[name]['verdict']})")
                continue
            truth.setdefault(name, {"verdict": verdict, "sac_count": row.get("sac_count", ""),
                                    "largest_sac_px": row.get("largest_sac_px", ""), "source": Path(f).name})
        if bad:
            notes.append(f"{Path(f).name}: {bad} row(s) skipped (no file name or unknown verdict)")
    return truth, notes


def score_web_truth(model_verdicts, truth, notes=(), files=()):
    """Section (f). model_verdicts: {file name: detected/possible/clear} for the web photos."""
    lower = {n.lower(): n for n in model_verdicts}
    table = {t: {"photos": 0, "detected": 0, "possible": 0, "clear": 0,
                 "detected_files": [], "possible_files": [], "clear_files": []} for t in WEB_TRUTH_VERDICTS}
    unknown = []
    for name, row in truth.items():
        key = name if name in model_verdicts else lower.get(name.lower())
        if key is None:
            unknown.append(name)
            continue
        v, t = model_verdicts[key], table[row["verdict"]]
        t["photos"] += 1
        t[v] += 1
        t[v + "_files"].append(key)
    judged = sum(t["photos"] for t in table.values())
    return {"truth_files": [Path(f).name for f in files], "photos_in_set": len(model_verdicts),
            "photos_with_truth": judged, "photos_without_truth": len(model_verdicts) - judged,
            "truth_rows_not_in_set": unknown, "notes": list(notes), "by_truth": table}


# ----------------------------------------------------------------------------- outside photos, cluster level
def load_cluster_labels(folder):
    """Cluster boxes drawn by annotators: {image stem (lower case): [(cx, cy, w, h) normalised]}.
    One <stem>.txt per labelled photo (an empty file means "looked at, no cluster boxed").
    Malformed lines are skipped. A missing folder gives {}."""
    folder = Path(folder)
    out = {}
    if not folder.is_dir():
        return out
    for f in sorted(folder.glob("*.txt")):
        rows = []
        try:
            lines = f.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            v = line.split()
            try:
                row = tuple(float(x) for x in v[1:5])
            except ValueError:
                continue
            if len(row) == 4 and row[2] > 0 and row[3] > 0:
                rows.append(row)
        out[f.stem.lower()] = rows
    return out


def load_cluster_notes(files):
    """Annotator confidence per photo from notes CSVs (file,n_clusters,confidence,note; the
    confidence header may carry a suffix such as "confidence(high/medium/low)").
    Returns ({file stem (lower case): high/medium/low}, [problem notes])."""
    conf, notes = {}, []
    for f in files:
        try:
            text = Path(f).read_text(encoding="utf-8-sig", errors="replace")
        except OSError as e:
            notes.append(f"{Path(f).name}: unreadable ({e})")
            continue
        bad = 0
        for row in csv.DictReader(text.splitlines()):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
            name = Path(row.get("file", "").replace("\\", "/")).stem.lower()
            value = next((v.lower() for k, v in row.items() if k.startswith("confidence")), "")
            if not name or value not in WEB_CONFIDENCES:
                bad += 1
                continue
            conf.setdefault(name, value)
        if bad:
            notes.append(f"{Path(f).name}: {bad} row(s) skipped (no file name or unknown confidence)")
    return conf, notes


def box_clusters(boxes):
    """Truth that is already cluster boxes (pixels): one cluster per box, never re-grouped."""
    return [{"xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3], "members": [i], "count": 1}
            for i, b in enumerate(boxes)]


def raw_covered(cluster_boxes, boxes, confs, min_conf):
    """For each cluster box: does it contain the centre of a raw prediction with conf >= min_conf?"""
    centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b, c in zip(boxes, confs) if c >= min_conf]
    return [any(c[0] <= x <= c[2] and c[1] <= y <= c[3] for x, y in centres) for c in cluster_boxes]


def score_web_clusters(preds, labels, confidence=None, truth=None, notes=()):
    """Section (g). preds: {file name: {w, h, boxes, confs}} for the web photos;
    labels: load_cluster_labels(); confidence: load_cluster_notes()[0]; truth: load_web_truth()[0]
    (used for the photos known to show no male sacs). Returns None when no labelled photo is in
    the set. The truth is cluster boxes, so a cluster is found when a group covers
    >= CLUSTER_COVER of the box or contains its centre (the rule of section e)."""
    confidence, truth = confidence or {}, truth or {}
    by_stem = {Path(n).stem.lower(): n for n in preds}
    scored = sorted(s for s in labels if s in by_stem)
    if not scored:
        return None

    def tally():
        t = {"clusters": 0, "found_detected": 0, "found_possible": 0, "missed": 0}
        t.update({f"raw_{c}": 0 for c in RAW_COVER_CONFS})
        return t

    def blank_groups():
        return {"groups": 0, "match": 0, "touch": 0, "false_alarm": 0, "false_alarm_files": []}

    total = tally()
    by_px = {lab: tally() for _, _, lab in CLUSTER_PX_BINS}
    by_conf = {c: {"photos": 0, **tally()} for c in WEB_CONFIDENCES + ("unrated",)}
    groups_out = {"detected": blank_groups(), "possible": blank_groups()}
    verdicts = {"photos": 0, "detected": 0, "possible": 0, "clear": 0}
    photos = []
    for stem in scored:
        name = by_stem[stem]
        pr = preds[name]
        boxes = to_pixels(labels[stem], pr["w"], pr["h"])
        clusters = box_clusters(boxes)
        verdict, groups = photo_verdict(pr["boxes"], pr["confs"])
        c_status, g_status = match_clusters(clusters, groups, boxes)
        raw = {c: raw_covered(boxes, pr["boxes"], pr["confs"], c) for c in RAW_COVER_CONFS}
        rating = confidence.get(stem, "unrated")
        by_conf[rating]["photos"] += 1
        verdicts["photos"] += 1
        verdicts[verdict] += 1
        row = {"file": name, "confidence": rating, "verdict": verdict, **tally(),
               "raw_boxes": len(pr["boxes"]), "groups_detected": 0, "groups_possible": 0, "false_alarm_groups": 0}
        for i, (c, st) in enumerate(zip(clusters, c_status)):
            key = "missed" if st == "missed" else "found_" + st
            for t in (total, by_px[cluster_px_bin(c)], by_conf[rating], row):
                t["clusters"] += 1
                t[key] += 1
                for lvl in RAW_COVER_CONFS:
                    t[f"raw_{lvl}"] += raw[lvl][i]
        for g, st in zip(groups, g_status):
            kind = "detected" if g["strong"] else "possible"
            o = groups_out[kind]
            o["groups"] += 1
            o[st] += 1
            row["groups_" + kind] += 1
            if st == "false_alarm":
                row["false_alarm_groups"] += 1
                if name not in o["false_alarm_files"]:
                    o["false_alarm_files"].append(name)
        photos.append(row)

    # photos known to show no male sacs: every group is a true false alarm
    clean = {"photos": 0, "detected_groups": 0, "possible_groups": 0, "photos_with_groups": 0, "files": []}
    lower = {n.lower(): n for n in preds}
    for tname, trow in truth.items():
        name = lower.get(tname.lower())
        if name is None or trow.get("verdict") != "no_male_sacs" or Path(name).stem.lower() in labels:
            continue
        _, groups = photo_verdict(preds[name]["boxes"], preds[name]["confs"])
        clean["photos"] += 1
        clean["detected_groups"] += sum(1 for g in groups if g["strong"])
        clean["possible_groups"] += sum(1 for g in groups if not g["strong"])
        if groups:
            clean["photos_with_groups"] += 1
            clean["files"].append(name)

    def share(t):
        n = t["clusters"]
        out = {**t, "share_found": round((t["found_detected"] + t["found_possible"]) / n, 4) if n else None,
               "share_found_detected": round(t["found_detected"] / n, 4) if n else None}
        for lvl in RAW_COVER_CONFS:
            out[f"share_raw_{lvl}"] = round(t[f"raw_{lvl}"] / n, 4) if n else None
        return out

    male = sorted(n for n, r in truth.items() if r.get("verdict") == "male_sacs_visible")
    truth_lower = {n.lower(): r for n, r in truth.items()}
    return {"cover": CLUSTER_COVER, "raw_conf_levels": list(RAW_COVER_CONFS), "photos": len(scored),
            "label_files": len(labels), "label_files_not_in_set": sorted(s for s in labels if s not in by_stem),
            "male_photos_without_labels": [n for n in male if Path(n).stem.lower() not in labels],
            "labelled_photos_not_male_in_truth": sorted(
                by_stem[s] for s in scored
                if truth and truth_lower.get(by_stem[s].lower(), {}).get("verdict") != "male_sacs_visible"),
            "notes": list(notes), **share(total), "verdicts": verdicts, "groups": groups_out,
            "by_pixels": [{"bin": lab, **share(t)} for lab, t in by_px.items()],
            "by_confidence": [{"bin": lab, **share(t)} for lab, t in by_conf.items() if lab != "unrated" or t["photos"]],
            "no_male_sacs": clean if truth else None, "per_photo": photos}


# ----------------------------------------------------------------------------- report
def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def to_markdown(c):
    L = []
    a = L.append
    m = c["meta"]
    a(f"# Scorecard: {m['name']}" + ("  (QUICK subset, not comparable)" if m["quick"] else ""))
    a("")
    a(f"- weights: `{m['weights']}` (sha1 {m['weights_sha1'][:10]})")
    a(f"- date: {m['date']}, ultralytics {m['ultralytics']}, run time {m['seconds']:.0f} s "
      f"(of which GPU work {m['gpu_seconds']:.0f} s, waiting for GPU lock {m['lock_wait_seconds']:.0f} s)")
    a(f"- dataset: `{m['dataset']}`; detection at {m['imgsz']} px, tiled for larger photos")
    x = m.get("excluded")
    if x:
        a(f"- EXCLUDED from (a), (b), (c), (e): {x['photos_dropped']} valid/test photos "
          f"({', '.join(f'{k} {v}' for k, v in x['dropped_per_split'].items())}; "
          f"{x['labelled_photos_dropped']} of them with labelled sacs) listed in "
          + ", ".join(f"`{i['file']}` ({i['names']} names)" for i in x["lists"])
          + (f"; {x['names_not_found']} listed names are not in valid/test" if x["names_not_found"] else ""))
    a("")
    a("## (a) Ultralytics val")
    a("")
    a("| split | photos | precision | recall | mAP50 | mAP50-95 |")
    a("|---|---|---|---|---|---|")
    for s, v in c["val"].items():
        a(f"| {s} | {v['photos']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['mAP50']:.3f} | {v['mAP50_95']:.3f} |")
    a("")
    a("## (b) Labelled sacs found and extra boxes (valid + test, tiled detection)")
    a("")
    d = c["detection"]
    a(f"{d['photos']} photos, {d['labelled_photos']} with labelled sacs, {d['empty_photos']} empty. "
      f"A sac counts as found when a box overlaps it with IoU >= {MATCH_IOU}.")
    a("")
    a("| confidence | sacs found | extra boxes | empty photos flagged |")
    a("|---|---|---|---|")
    for r in d["by_conf"]:
        a(f"| {r['conf']} | {r['sacs_found']}/{r['sacs_labelled']} ({pct(r['share_found'])}) | {r['extra_boxes']} | "
          f"{r['empty_photos_flagged']}/{r['empty_photos']} |")
    a("")
    a("Photo verdict by the web page's rules on the same photos:")
    a("")
    a("| photos | count | detected | possible | clear |")
    a("|---|---|---|---|---|")
    for k, t in (("labelled", "with labelled sacs"), ("empty", "empty (no sacs)")):
        v = d["verdicts"][k]
        a(f"| {t} | {v['photos']} | {v['detected']} | {v['possible']} | {v['clear']} |")
    a("")
    a("## (c) Share of sacs found by sac size")
    a("")
    a(f"Labelled photos shrunk by {', '.join(str(s) for s in SIZE_SCALES)}; size is the sac's shorter side after "
      f"shrinking; confidence >= {SIZE_CONF}.")
    a("")
    a("| sac size | found | share |")
    a("|---|---|---|")
    for r in c["size"]["by_size"]:
        if r["sacs"]:
            a(f"| {r['bin']} | {r['found']}/{r['sacs']} | {pct(r['share_found'])} |")
    a("")
    a("## (d) Photo-level verdict on unlabelled sets")
    a("")
    a("| set | photos | detected | possible | clear |")
    a("|---|---|---|---|---|")
    for s in c["photo_sets"]:
        a(f"| {s['title']} | {s['photos']} | {s['detected']} | {s['possible']} | {s['clear']} |")
    for s in c["photo_sets_skipped"]:
        a(f"| {s['title']} | {s.get('reason', 'not present')} | | | |")
    a("")
    for s in c["photo_sets"]:
        if s["expect"] == "clear" and (s["detected_files"] or s["possible_files"]):
            a(f"False alarms in *{s['title']}*: detected: {', '.join(s['detected_files'][:20]) or 'none'}; "
              f"possible: {', '.join(s['possible_files'][:20]) or 'none'}")
            a("")
    e = c.get("clusters")
    if e:
        a("## (e) Cluster level (valid + test, same detections as b)")
        a("")
        a("Labels are grouped into truth clusters with the page's proximity rule (boxes grown by their longer "
          "side that intersect). A truth cluster is found when a group the page would show covers at least "
          f"{100 * e['cover']:.0f}% of its area or contains the centre of one of its labels; a group is a false "
          "alarm when it overlaps no label at all.")
        a("")
        a("| truth clusters | count | found by a detected group | found only by a possible group | missed |")
        a("|---|---|---|---|---|")

        def crow(title, t):
            n = t["clusters"]
            f = lambda k: f"{t[k]} ({pct(t[k] / n)})" if n else "0"
            a(f"| {title} | {n} | {f('found_detected')} | {f('found_possible')} | {f('missed')} |")
        crow("all", e)
        for r in e["by_sacs"]:
            crow(f"{r['bin']} sac{'s' if r['bin'] != '1' else ''}", r)
        for r in e["by_pixels"]:
            crow(f"long side {r['bin']}", r)
        a("")
        a("| groups shown by the page | count | find a truth cluster | overlap a label only | false alarm | of which on empty photos |")
        a("|---|---|---|---|---|---|")
        for k in ("detected", "possible"):
            g = e["groups"][k]
            a(f"| {k} | {g['groups']} | {g['match']} | {g['touch']} | {g['false_alarm']} | {g['false_alarm_on_empty_photos']} |")
        a("")
        for k in ("detected", "possible"):
            fa = e["groups"][k]["false_alarm_files"]
            if fa:
                a(f"Photos with a false-alarm {k} group: {', '.join(fa[:20])}" + (" ..." if len(fa) > 20 else ""))
                a("")
    w = c.get("web_truth")
    if w:
        a("## (f) Photo verdict on the web cannabis photos against hand-made truth")
        a("")
        a(f"Truth from {', '.join(w['truth_files']) or 'no files'}: {w['photos_with_truth']} of {w['photos_in_set']} "
          f"photos have a truth verdict" + (" (truth is INCOMPLETE)" if w["photos_without_truth"] else "") + ".")
        a("")
        a("| truth | photos | detected | possible | clear |")
        a("|---|---|---|---|---|")
        for k, t in w["by_truth"].items():
            a(f"| {k} | {t['photos']} | {t['detected']} | {t['possible']} | {t['clear']} |")
        a("")
        m, n = w["by_truth"]["male_sacs_visible"], w["by_truth"]["no_male_sacs"]
        if m["clear_files"]:
            a(f"Missed (truth male_sacs_visible, page says clear): {', '.join(m['clear_files'][:30])}")
            a("")
        if n["detected_files"] or n["possible_files"]:
            a(f"False alarms (truth no_male_sacs): detected: {', '.join(n['detected_files'][:30]) or 'none'}; "
              f"possible: {', '.join(n['possible_files'][:30]) or 'none'}")
            a("")
        if w["truth_rows_not_in_set"]:
            a(f"Truth rows for files not in the set: {', '.join(w['truth_rows_not_in_set'][:20])}")
            a("")
        for note in w["notes"][:20]:
            a(f"- note: {note}")
        if w["notes"]:
            a("")
    g = c.get("web_clusters")
    if g:
        lo, hi = g["raw_conf_levels"]
        a("## (g) Outside photos, cluster level (web photos from other cameras)")
        a("")
        a(f"{g['photos']} web photos with male sacs, {g['clusters']} cluster boxes drawn by annotators (one box per "
          "bunch of sacs; the boxes are used as drawn, not re-grouped). A cluster is found when a group the page "
          f"would show covers at least {100 * g['cover']:.0f}% of its box or contains its centre. \"Raw box\" columns: "
          "the cluster box contains the centre of at least one raw model box at that confidence, before the page's "
          "rules are applied.")
        a("")
        v = g["verdicts"]
        a(f"Photo verdict on these {v['photos']} photos: {v['detected']} detected, {v['possible']} possible, {v['clear']} clear.")
        a("")
        a(f"| labelled clusters | count | found by a detected group | found only by a possible group | missed | "
          f"raw box >= {lo} | raw box >= {hi} |")
        a("|---|---|---|---|---|---|---|")

        def grow(title, t):
            n = t["clusters"]
            f = lambda k: f"{t[k]} ({pct(t[k] / n)})" if n else "0"
            a(f"| {title} | {n} | {f('found_detected')} | {f('found_possible')} | {f('missed')} | "
              f"{f(f'raw_{lo}')} | {f(f'raw_{hi}')} |")
        grow("all", g)
        for r in g["by_pixels"]:
            grow(f"long side {r['bin']}", r)
        for r in g["by_confidence"]:
            grow(f"annotator confidence {r['bin']} ({r['photos']} photos)", r)
        a("")
        a("| groups shown on the labelled photos | count | find a labelled cluster | overlap a cluster only | touch no labelled cluster |")
        a("|---|---|---|---|---|")
        for k in ("detected", "possible"):
            x = g["groups"][k]
            a(f"| {k} | {x['groups']} | {x['match']} | {x['touch']} | {x['false_alarm']} |")
        a("")
        a("Caveat: the annotators say some clusters were left unboxed (blurred, tiny or hidden ones), so a group "
          "that touches no labelled cluster on these photos may still be on real sacs.")
        a("")
        for k in ("detected", "possible"):
            fa = g["groups"][k]["false_alarm_files"]
            if fa:
                a(f"Photos with a {k} group that touches no labelled cluster: {', '.join(fa[:20])}" + (" ..." if len(fa) > 20 else ""))
                a("")
        n = g.get("no_male_sacs")
        if n:
            a(f"True false alarms: on the {n['photos']} web photos with no male sacs the page shows "
              f"{n['detected_groups']} detected and {n['possible_groups']} possible group(s), on {n['photos_with_groups']} photo(s)"
              + (f" ({', '.join(n['files'][:20])})" if n["files"] else "") + ".")
        else:
            a("No photo-level truth files were found, so false alarms on photos without male sacs are not counted.")
        a("")
        for title, key in (("Photos with male sacs in the truth but no cluster label file", "male_photos_without_labels"),
                           ("Cluster label files for photos not in the set", "label_files_not_in_set"),
                           ("Labelled photos whose truth verdict is not male_sacs_visible", "labelled_photos_not_male_in_truth")):
            if g[key]:
                a(f"{title}: {', '.join(g[key][:20])}" + (" ..." if len(g[key]) > 20 else ""))
                a("")
        for note in g["notes"][:20]:
            a(f"- note: {note}")
        if g["notes"]:
            a("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", help="scorecard name (default: weights file name)")
    ap.add_argument("--quick", action="store_true", help="small subset for smoke-testing; writes <name>_quick.*")
    ap.add_argument("--device", default="0")
    ap.add_argument("--gpu-lock", action=argparse.BooleanOptionalAction, default=True,
                    help="take runs/gpu.lock before using the GPU (default on)")
    ap.add_argument("--no-cache", action="store_true", help="ignore and overwrite cached predictions")
    ap.add_argument("--cached-only", action="store_true",
                    help="never load the model: optional photo sets that are not fully cached are skipped")
    ap.add_argument("--exclude-list", action="append", default=[], metavar="FILE",
                    help="text file of valid/test photos (paths or file names) to leave out of (a), (b), (c), (e); repeatable")
    args = ap.parse_args()

    t_start = time.time()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = (Path.cwd() / weights) if (Path.cwd() / weights).exists() else REPO / weights
    if not weights.exists():
        raise SystemExit(f"weights not found: {args.weights}")
    name = (args.name or weights.stem) + ("_quick" if args.quick else "")
    wkey, sha = weights_key(weights)
    cache_dir = CACHE_DIR / wkey
    if args.no_cache and args.cached_only:
        raise SystemExit("--no-cache and --cached-only cannot be combined")
    if args.no_cache and cache_dir.exists():
        for f in cache_dir.glob("*.json"):
            f.unlink()
    tag = "_quick" if args.quick else ""
    device = int(args.device) if args.device.isdigit() else args.device

    lock = GpuLock(args.gpu_lock)
    gpu = Gpu(weights, device, lock, args.cached_only)

    def on_signal(signum, frame):
        raise SystemExit(f"stopped by signal {signum}")
    for s in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), on_signal)

    try:
        split_files = {s: split_images(s) for s in SPLITS}
        excluded = None
        if args.exclude_list:
            ex_names, ex_info = load_exclude_lists(args.exclude_list)
            dropped = {}
            for s in SPLITS:
                split_files[s], dropped[s] = drop_excluded(split_files[s], ex_names)
            gone = [p for d in dropped.values() for p in d]
            excluded = {"lists": ex_info, "photos_dropped": len(gone),
                        "dropped_per_split": {s: len(d) for s, d in dropped.items()},
                        "labelled_photos_dropped": sum(1 for p in gone if read_labels(p)),
                        "names_not_found": len(ex_names - {p.name for p in gone})}
            # the val metrics cache is per photo set: give the reduced set its own entry
            tag += "_ex" + hashlib.sha1("\n".join(sorted(p.name for p in gone)).encode()).hexdigest()[:8]
            print(f"excluded {len(gone)} valid/test photos ({excluded['dropped_per_split']})", flush=True)
        if args.quick:
            split_files = {s: quick_subset(f) for s, f in split_files.items()}
        gts = {rel(p): read_labels(p) for f in split_files.values() for p in f}

        print(f"== {name}: {weights}", flush=True)
        print("(b) tiled detection on valid + test", flush=True)
        preds = {}
        for s, files in split_files.items():
            preds.update(predictions(gpu, cache_dir, s, files))
        bad = [k for k, v in preds.items() if "error" in v]
        preds = {k: v for k, v in preds.items() if "error" not in v}
        labelled = {k for k in preds if gts[k]}
        detection = {
            "photos": len(preds), "labelled_photos": len(labelled), "empty_photos": len(preds) - len(labelled),
            "unreadable": bad,
            "by_conf": score_boxes(preds, gts),
            "by_conf_per_split": {s: score_boxes({rel(p): preds[rel(p)] for p in f if rel(p) in preds}, gts)
                                  for s, f in split_files.items()},
            "verdicts": {"labelled": verdict_counts(preds, labelled),
                         "empty": verdict_counts(preds, set(preds) - labelled)},
        }
        print("(e) cluster level", flush=True)
        clusters = score_clusters(preds, gts)

        print("(d) photo-level verdicts", flush=True)
        photo_sets, skipped, web_truth, web_clusters = [], [], None, None
        for spec in PHOTO_SETS:
            files = photo_set_files(spec)
            if files is None:
                skipped.append({"key": spec["key"], "title": spec["title"]})
                continue
            if args.quick:
                files = every_nth(files, QUICK["photo_set"])
            try:
                p = predictions(gpu, cache_dir, spec["key"], files)
            except NotCached:
                skipped.append({"key": spec["key"], "title": spec["title"], "reason": "not cached (needs the GPU)"})
                continue
            unreadable = [k for k, v in p.items() if "error" in v]
            p = {k: v for k, v in p.items() if "error" not in v}
            photo_sets.append({"key": spec["key"], "title": spec["title"], "expect": spec["expect"],
                               **verdict_counts(p), "unreadable": unreadable})
            if spec["key"] == WEB_TRUTH_SET:
                truth_files = sorted(REPO.glob(WEB_TRUTH_GLOB))
                truth = {}
                if truth_files:
                    truth, notes = load_web_truth(truth_files)
                    web_truth = score_web_truth(
                        {Path(k).name: photo_verdict(v["boxes"], v["confs"])[0] for k, v in p.items()},
                        truth, notes, truth_files)
                cluster_labels = load_cluster_labels(REPO / WEB_CLUSTER_DIR)
                if cluster_labels:
                    print("(g) outside photos, cluster level", flush=True)
                    ratings, cnotes = load_cluster_notes(sorted(REPO.glob(WEB_CLUSTER_NOTES_GLOB)))
                    web_clusters = score_web_clusters({Path(k).name: v for k, v in p.items()},
                                                      cluster_labels, ratings, truth, cnotes)

        print("(c) size table", flush=True)
        size_files = [p for f in split_files.values() for p in f if gts[rel(p)]]
        if args.quick:
            size_files = every_nth(size_files, QUICK["size_photos"])
        size = score_sizes(size_predictions(gpu, cache_dir, size_files), gts)
        size["photos"] = len(size_files)

        print("(a) Ultralytics val", flush=True)
        val = {s: val_metrics(gpu, cache_dir, s, f, tag) for s, f in split_files.items()}
    except NotCached as e:
        raise SystemExit(f"a required part (valid/test detections, size table or val metrics) is {e}")
    finally:
        gpu._model = None
        lock.release()

    import ultralytics
    card = {
        "meta": {"name": name, "weights": rel(weights) if REPO in weights.resolve().parents else str(weights),
                 "weights_sha1": sha, "quick": args.quick, "date": time.strftime("%Y-%m-%d %H:%M"),
                 "ultralytics": ultralytics.__version__, "dataset": DATASET.name, "imgsz": IMGSZ,
                 "tile_overlap": TILE_OVERLAP, "conf_levels": list(CONF_LEVELS), "match_iou": MATCH_IOU,
                 "size_conf": SIZE_CONF, "cluster_cover": CLUSTER_COVER, "core_conf": CORE_CONF, "weak_conf": WEAK_CONF,
                 "seconds": round(time.time() - t_start, 1), "gpu_seconds": round(gpu.seconds, 1),
                 "lock_wait_seconds": round(lock.waited, 1), "excluded": excluded},
        "val": val, "detection": detection, "size": size, "clusters": clusters, "web_truth": web_truth,
        "web_clusters": web_clusters,
        "photo_sets": photo_sets, "photo_sets_skipped": skipped,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(card, indent=1))
    md = to_markdown(card)
    (OUT_DIR / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {OUT_DIR / (name + '.json')} and .md in {card['meta']['seconds']:.0f} s")


if __name__ == "__main__":
    main()
