"""Round 2 of the web cannabis review: new candidate boxes + ruled review tiles for the male photos.

Round 1 (scripts/finalize_web_cannabis.py) could only label sacs that a model had proposed, so most male photos
were used as "islands" or skipped. Round 2 shows reviewers each such photo in overlapping enlarged tiles, with
every round-1 box drawn in its verdict colour, new low-confidence candidates in yellow, and a ruler in
ORIGINAL-photo pixels, so that every visible sac can be boxed (web_cannabis/round2/REVIEW_INSTRUCTIONS.md).

Target photos: round-1 photo verdict male_sacs_visible, not held out (web_cannabis/held_out.txt, and not in the
held-out observation group of finalize's held_out_group()), not already a "train full positive", and not a
NoDerivatives / unknown licence (those can never be greyed, so they cannot be used whole).

Steps (each is resumable; the script can simply be run again):
  1. detection  runs/yolo11s_1280_v6/weights/best.pt and models/pollen_yolo11s_1280_far.pt, one after the other,
                tiled (server/tiling.py, 1280 px tiles, 20 % overlap) at confidence 0.05 on the target photos
                -> web_cannabis/round2/detections_{v6,far}.jsonl. Takes runs/gpu.lock first (waits while another
                job holds it, removes it when done, also on error).
  2. candidates both models merged (NMS IoU 0.5); a candidate whose centre lies inside, or with IoU > 0.4 with, any
                box judged in round 1 (any verdict) is dropped; at most 150 per tile (highest confidence).
  3. tiles      overlapping (10 %) tiles of 450 / 560 / 750 original px depending on the typical sac size of the
                photo (see SAC_LIMITS), rendered at ~1400 px (2-3x) with a ruler in original px on all four edges:
                web_cannabis/round2/tiles/<tile_id>.jpg (boxes + ruler + 50 px grid) and <tile_id>_clean.jpg (ruler only)
                web_cannabis/round2/manifest.csv, web_cannabis/round2/batches/batch_NNN.txt

    .venv-rocm\\Scripts\\python.exe scripts\\web_cannabis_round2_prepare.py [--tiles-only] [--photos ID ...]
"""
import argparse
import atexit
import csv
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import finalize_web_cannabis as fin  # noqa: E402

WEBC = REPO / "web_cannabis"
R2 = WEBC / "round2"
TILES, BATCHES = R2 / "tiles", R2 / "batches"
MODELS = [("v6", REPO / "runs" / "yolo11s_1280_v6" / "weights" / "best.pt"),
          ("far", REPO / "models" / "pollen_yolo11s_1280_far.pt")]
CONF = 0.05
NMS_IOU = 0.5
R1_IOU = 0.4
MAX_CAND = 150

TILE_TARGET = 750          # original px per tile side (tiles are 10 % overlapping, equal size along an axis)
TILE_MAX = 800             # an axis this long or shorter is one tile
# Smaller tiles (more zoom) for photos with small sacs: typical sac size = 30th percentile of the longer side of
# the round-1 real_sac boxes (else of the new candidates with conf >= 0.1); pilot: 15 px sacs at 1.9x were
# boxed ~20 px off now and then. sac < 20 px -> 450 px tiles (~3.1x), < 32 px -> 560 px (~2.5x), else 750 (~1.9x)
SAC_LIMITS = (20, 32)
TILE_SIZES = (450, 560, 750)
OVERLAP = 0.10
RENDER_LONG = 1400         # rendered long side of the photo area of a tile (the ruler margin comes on top)
MAX_ZOOM = 3.5
MARGIN = 46                # ruler margin on every side, rendered px
JPEG_Q = 88
BATCH_TARGET, BATCH_MIN, BATCH_MAX = 12, 8, 20

COL = {"real_sac": (0, 230, 0), "not_sac": (255, 40, 40), "unclear": (165, 165, 165),
       "cand": (255, 230, 0), "neighbour": (0, 220, 255), "area": (40, 120, 255)}

LOCK_DIR = REPO / "runs" / "gpu.lock"
LOCK_OWNER = "web-round2-prepare"


# ============================================================================== pure geometry (tested)
def axis_tiles(length, target=TILE_TARGET, max_side=TILE_MAX, overlap=OVERLAP):
    """-> [(start, end, core_start, core_end)] along one axis. Tiles have equal size and `overlap` of it in
    common with the next one; the core (the part a reviewer is responsible for) ends in the middle of each overlap,
    so the cores partition [0, length)."""
    if length <= max_side:
        return [(0, length, 0, length)]
    n = max(2, round((length - overlap * target) / ((1 - overlap) * target)))
    while length / (n - (n - 1) * overlap) > max_side:
        n += 1
    size = length / (n - (n - 1) * overlap)
    step = size * (1 - overlap)
    spans = [(round(i * step), length if i == n - 1 else round(i * step + size)) for i in range(n)]
    out = []
    for i, (a, b) in enumerate(spans):
        ca = 0 if i == 0 else (a + spans[i - 1][1]) // 2
        cb = length if i == n - 1 else (spans[i + 1][0] + b) // 2
        out.append((a, b, ca, cb))
    return out


def tile_size_for(sac_px):
    """Tile side (original px) so that a typical sac is rendered at >= about 50 px: small sacs get smaller tiles
    (more zoom). sac_px None (unknown) -> the middle size."""
    if sac_px is None:
        return TILE_SIZES[1]
    for limit, size in zip(SAC_LIMITS, TILE_SIZES):
        if sac_px < limit:
            return size
    return TILE_SIZES[-1]


def photo_tiles(w, h, target=TILE_TARGET):
    """-> list of dicts {row, col, rect: (x1,y1,x2,y2), core: (x1,y1,x2,y2)} in original px."""
    out = []
    mx = TILE_MAX if target == TILE_TARGET else round(target * 1.2)   # longest axis still shown as one tile
    for r, (y1, y2, cy1, cy2) in enumerate(axis_tiles(h, target, mx)):
        for c, (x1, x2, cx1, cx2) in enumerate(axis_tiles(w, target, mx)):
            out.append({"row": r, "col": c, "rect": (x1, y1, x2, y2), "core": (cx1, cy1, cx2, cy2)})
    return out


def tile_zoom(rect, render_long=RENDER_LONG, max_zoom=MAX_ZOOM):
    return min(max_zoom, render_long / max(rect[2] - rect[0], rect[3] - rect[1]))


def to_tile(x, y, rect, zoom, margin=MARGIN):
    """original-photo px -> rendered tile px."""
    return margin + (x - rect[0]) * zoom, margin + (y - rect[1]) * zoom


def to_orig(px, py, rect, zoom, margin=MARGIN):
    """rendered tile px -> original-photo px."""
    return rect[0] + (px - margin) / zoom, rect[1] + (py - margin) / zoom


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def inside(pt, b):
    return b[0] <= pt[0] < b[2] and b[1] <= pt[1] < b[3]


def nms(boxes, confs, thr=NMS_IOU):
    """greedy NMS -> indices kept, highest confidence first."""
    order = sorted(range(len(boxes)), key=lambda i: -confs[i])
    keep = []
    for i in order:
        if all(fin.iou(boxes[i], boxes[k]) <= thr for k in keep):
            keep.append(i)
    return keep


def new_candidates(dets, round1_boxes, thr=R1_IOU):
    """dets: [(xyxy, conf, model)] from both models -> merged candidates not already judged in round 1."""
    keep = nms([d[0] for d in dets], [d[1] for d in dets])
    out = []
    for i in keep:
        b = dets[i][0]
        c = centre(b)
        if any(inside(c, r) or fin.iou(b, r) > thr for r in round1_boxes):
            continue
        # which models found it (a box of the other model with IoU > NMS_IOU counts)
        models = sorted({d[2] for d in dets if fin.iou(d[0], b) > NMS_IOU} | {dets[i][2]})
        out.append({"xyxy": [round(v, 1) for v in b], "conf": round(dets[i][1], 4), "model": "+".join(models)})
    return out


def assign_to_tiles(cands, tiles, cap=MAX_CAND):
    """Each candidate belongs to the tile whose core holds its centre; at most `cap` per tile (highest conf).
    Returns {tile index: [cand...]} numbered 1.. in reading order (top to bottom in 100 px bands, then left to right)."""
    per = defaultdict(list)
    for c in cands:
        ct = centre(c["xyxy"])
        for i, t in enumerate(tiles):
            if inside(ct, t["core"]):
                per[i].append(c)
                break
    out = {}
    for i, lst in per.items():
        lst = sorted(lst, key=lambda c: -c["conf"])[:cap]
        lst.sort(key=lambda c: (int(centre(c["xyxy"])[1] // 100), centre(c["xyxy"])[0]))
        out[i] = [dict(c, n=k) for k, c in enumerate(lst, 1)]
    return out


def make_batches(photo_tile_ids, target=BATCH_TARGET, lo=BATCH_MIN, hi=BATCH_MAX):
    """photo_tile_ids: [(photo_id, [tile_id...])] -> [[tile_id...]]. All tiles of a photo stay in one batch unless
    the photo alone has more than `hi` tiles (it is then split into near-equal parts of about `target`)."""
    batches, cur = [], []

    def flush(part):
        # a short batch joins the previous one when that stays within `hi`
        if part and len(part) < lo and batches and len(batches[-1]) + len(part) <= hi:
            batches[-1] += part
        elif part:
            batches.append(part)

    for _, tids in photo_tile_ids:
        if len(tids) > hi:
            flush(cur)
            cur = []
            k = math.ceil(len(tids) / target)
            size = math.ceil(len(tids) / k)
            batches += [tids[i:i + size] for i in range(0, len(tids), size)]
            continue
        # add the photo when that brings the batch closer to `target` (and not above `hi`), else start a new batch
        if cur and (len(cur) + len(tids) > hi or abs(len(cur) + len(tids) - target) > abs(len(cur) - target)):
            flush(cur)
            cur = []
        cur = cur + list(tids)
    flush(cur)
    return batches


# ============================================================================== targets
def targets():
    """-> (sources, manifest, photos, cats, [photo_id...]) for round 2."""
    sources, manifest, photos, cats = fin.photo_categories()
    held_txt = set()
    if (WEBC / "held_out.txt").exists():
        held_txt = {Path(l.strip()).stem for l in (WEBC / "held_out.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
    out = []
    for pid in sorted(photos):
        if photos[pid]["verdict"] != "male_sacs_visible":
            continue
        c = cats[pid]
        if c["category"] == "train full positive" or c["held_out_group"] or pid in held_txt:
            continue
        lic = (sources.get(pid) or {}).get("license", "")
        if pid not in sources or fin.is_nd(lic) or not fin.KNOWN_LIC.match(lic.strip()):
            continue
        out.append(pid)
    return sources, manifest, photos, cats, out


def round1_boxes(pid, manifest, photos):
    """-> [(xyxy, verdict)] verdict real_sac | not_sac | unclear (unreviewed boxes count as unclear)."""
    rec = photos.get(pid, {"boxes": {}})
    out = []
    for n, b in sorted(manifest[pid]["boxes"].items()):
        v, note = rec["boxes"].get(n, ("unclear", "not reviewed"))
        out.append((b, v))
    return out


# ============================================================================== GPU
class GpuLock:
    """Directory lock shared with the other GPU jobs (same protocol as scripts/evaluate.py)."""

    def __init__(self):
        self.held = False

    def acquire(self, wait_s=60, max_s=6 * 3600):
        start = time.time()
        while True:
            try:
                os.mkdir(LOCK_DIR)
                break
            except FileExistsError:
                if time.time() - start > max_s:
                    raise SystemExit(f"GPU lock {LOCK_DIR} still held after {max_s // 3600} h, giving up")
                try:
                    owner = (LOCK_DIR / "owner.txt").read_text().strip().replace("\n", " ")
                except OSError:
                    owner = "unknown"
                print(f"[gpu-lock] held by '{owner}', waiting {wait_s} s ...", flush=True)
                time.sleep(wait_s)
        self.held = True
        atexit.register(self.release)
        (LOCK_DIR / "owner.txt").write_text(f"{LOCK_OWNER}\npid {os.getpid()}\n")
        print(f"[gpu-lock] acquired after {time.time() - start:.0f} s", flush=True)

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


def load_image(path, w, h):
    """BGR array as the round-1 boxes were made (OpenCV, EXIF rotation applied); checked against the manifest."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"unreadable {path}")
    if (img.shape[1], img.shape[0]) != (w, h):
        raise RuntimeError(f"{path}: size {img.shape[1]}x{img.shape[0]} differs from the manifest {w}x{h}")
    return img


def detect(todo_paths):
    """todo_paths: {pid: (path, w, h)}; appends to detections_<name>.jsonl, skipping photos already there."""
    jobs = []
    for name, weights in MODELS:
        out = R2 / f"detections_{name}.jsonl"
        done = set()
        if out.exists():
            done = {json.loads(l)["photo_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
        todo = [p for p in todo_paths if p not in done]
        print(f"detect {name}: {len(todo_paths)} photos, {len(todo)} to do", flush=True)
        jobs.append((name, weights, out, todo))
    if not any(j[3] for j in jobs):
        return
    lock = GpuLock()
    lock.acquire()
    try:
        from ultralytics import YOLO
        sys.path.insert(0, str(REPO / "server"))
        from tiling import detect_tiled
        for name, weights, out, todo in jobs:
            if not todo:
                continue
            model = YOLO(str(weights))
            t0 = time.time()
            with open(out, "a", encoding="utf-8") as f:
                for i, pid in enumerate(todo, 1):
                    path, w, h = todo_paths[pid]
                    try:
                        img = load_image(path, w, h)
                    except RuntimeError as e:
                        print("  skip:", e, flush=True)
                        continue
                    boxes, confs, _ = detect_tiled(model, img, tile=1280, overlap=0.2, conf=CONF, device=0, merge_iou=0.5)
                    del img
                    f.write(json.dumps({"photo_id": pid, "boxes": [[round(v, 1) for v in b] for b in boxes],
                                        "confs": [round(c, 4) for c in confs]}) + "\n")
                    f.flush()
                    if i % 25 == 0:
                        print(f"  {name} {i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
            del model
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
    finally:
        lock.release()


def read_dets():
    out = defaultdict(list)
    for name, _ in MODELS:
        p = R2 / f"detections_{name}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["photo_id"]] += [(b, c, name) for b, c in zip(r["boxes"], r["confs"])]
    return out


# ============================================================================== drawing
_FONTS = {}


def font(size, bold=False):
    from PIL import ImageFont
    k = (size, bold)
    if k not in _FONTS:
        try:
            _FONTS[k] = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
        except OSError:
            _FONTS[k] = ImageFont.load_default(size)
    return _FONTS[k]


def draw_ruler(dr, rect, zoom, W, H, grid):
    """ticks in ORIGINAL-photo px on all four edges: every 10 px (short), 50 px (medium), 100 px (long + label);
    the faint grid lines (every 50 px, stronger every 100 px) are drawn by grid_overlay()."""
    f = font(15, bold=True)
    x1, y1, x2, y2 = rect
    for v in range(int(math.ceil(x1 / 10) * 10), int(x2) + 1, 10):
        X = MARGIN + (v - x1) * zoom
        L = 16 if v % 100 == 0 else 9 if v % 50 == 0 else 4
        if zoom * 10 < 6 and v % 50:
            continue
        dr.line([(X, MARGIN - L), (X, MARGIN - 1)], fill=(255, 255, 255), width=2 if v % 100 == 0 else 1)
        dr.line([(X, H - MARGIN), (X, H - MARGIN + L - 1)], fill=(255, 255, 255), width=2 if v % 100 == 0 else 1)
        if v % 100 == 0:
            t = str(v)
            tw = dr.textlength(t, font=f)
            dr.text((X - tw / 2, 4), t, fill=(255, 255, 0), font=f)
            dr.text((X - tw / 2, H - 20), t, fill=(255, 255, 0), font=f)
    for v in range(int(math.ceil(y1 / 10) * 10), int(y2) + 1, 10):
        Y = MARGIN + (v - y1) * zoom
        L = 16 if v % 100 == 0 else 9 if v % 50 == 0 else 4
        if zoom * 10 < 6 and v % 50:
            continue
        dr.line([(MARGIN - L, Y), (MARGIN - 1, Y)], fill=(255, 255, 255), width=2 if v % 100 == 0 else 1)
        dr.line([(W - MARGIN, Y), (W - MARGIN + L - 1, Y)], fill=(255, 255, 255), width=2 if v % 100 == 0 else 1)
        if v % 100 == 0:
            t = str(v)
            tw = dr.textlength(t, font=f)
            dr.text((max(1, MARGIN - 18 - tw), Y - 9), t, fill=(255, 255, 0), font=f)
            dr.text((W - MARGIN + 18, Y - 9), t, fill=(255, 255, 0), font=f)


def grid_overlay(im, rect, zoom):
    from PIL import Image, ImageDraw
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x1, y1, x2, y2 = rect
    W, H = im.size
    for v in range(int(math.ceil(x1 / 50) * 50), int(x2) + 1, 50):
        X = MARGIN + (v - x1) * zoom
        d.line([(X, MARGIN), (X, H - MARGIN)], fill=(255, 255, 255, 80 if v % 100 == 0 else 38), width=1)
    for v in range(int(math.ceil(y1 / 50) * 50), int(y2) + 1, 50):
        Y = MARGIN + (v - y1) * zoom
        d.line([(MARGIN, Y), (W - MARGIN, Y)], fill=(255, 255, 255, 80 if v % 100 == 0 else 38), width=1)
    return Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")


def dashed_rect(dr, r, col, dash=14, width=2):
    x1, y1, x2, y2 = r
    for (a, b, c, d) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(c - a, d - b)
        n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            dr.line([(a + (c - a) * t0, b + (d - b) * t0), (a + (c - a) * t1, b + (d - b) * t1)], fill=col, width=width)


def place_labels(dr, items, occupied, bounds):
    """items: [(text, box_rendered)] -> draws each number outside its box, avoiding earlier labels and boxes."""
    f = font(14, bold=True)
    placed = list(occupied)

    def free(r):
        if r[0] < bounds[0] or r[1] < bounds[1] or r[2] > bounds[2] or r[3] > bounds[3]:
            return False
        return all(r[2] <= o[0] or r[0] >= o[2] or r[3] <= o[1] or r[1] >= o[3] for o in placed)

    for text, (bx1, by1, bx2, by2) in items:
        tw, th = dr.textlength(text, font=f) + 4, 16
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        spots = [(bx1, by1 - th - 1), (bx2 - tw, by1 - th - 1), (bx1, by2 + 1), (bx2 - tw, by2 + 1),
                 (bx1 - tw - 1, by1), (bx2 + 1, by1), (bx1 - tw - 1, by2 - th), (bx2 + 1, by2 - th),
                 (cx - tw / 2, by1 - th - 1), (cx - tw / 2, by2 + 1)]
        for k in (1, 2, 3):                       # further away, with a leader line
            g = 10 * k
            spots += [(bx1 - tw - g, by1 - th - g), (bx2 + g, by1 - th - g), (bx1 - tw - g, by2 + g), (bx2 + g, by2 + g),
                      (cx - tw / 2, by1 - th - 1 - 2 * g), (cx - tw / 2, by2 + 1 + 2 * g)]
        spot = None
        for sx, sy in spots:
            r = (sx, sy, sx + tw, sy + th)
            if free(r):
                spot = r
                break
        if spot is None:                          # crowded: overlap allowed, just stay inside the image
            sx = min(max(bounds[0], bx1), bounds[2] - tw)
            sy = min(max(bounds[1], by1 - th - 1), bounds[3] - th)
            spot = (sx, sy, sx + tw, sy + th)
        lx, ly = (spot[0] + spot[2]) / 2, (spot[1] + spot[3]) / 2
        if not (bx1 - 2 <= lx <= bx2 + 2 or by1 - 2 <= ly <= by2 + 2) or min(abs(lx - cx), abs(ly - cy)) > th + 12:
            nx, ny = min(max(lx, bx1), bx2), min(max(ly, by1), by2)
            dr.line([(lx, ly), (nx, ny)], fill=COL["cand"], width=1)
        dr.rectangle(spot, fill=(0, 0, 0))
        dr.text((spot[0] + 2, spot[1]), text, fill=COL["cand"], font=f)
        placed.append(spot)


def render_tile(rgb, tile, zoom, r1, own, other):
    """rgb: PIL image of the whole photo. Returns (annotated, clean) PIL images."""
    from PIL import Image, ImageDraw
    x1, y1, x2, y2 = tile["rect"]
    pw, ph = round((x2 - x1) * zoom), round((y2 - y1) * zoom)
    crop = rgb.crop((x1, y1, x2, y2)).resize((pw, ph), Image.LANCZOS)
    W, H = pw + 2 * MARGIN, ph + 2 * MARGIN
    clean = Image.new("RGB", (W, H), (0, 0, 0))
    clean.paste(crop, (MARGIN, MARGIN))
    ann = grid_overlay(clean, tile["rect"], zoom)
    draw_ruler(ImageDraw.Draw(clean), tile["rect"], zoom, W, H, grid=False)
    dr = ImageDraw.Draw(ann)

    def R(b):
        a = to_tile(b[0], b[1], tile["rect"], zoom)
        c = to_tile(b[2], b[3], tile["rect"], zoom)
        return (a[0], a[1], c[0], c[1])

    def visible(b):
        return b[2] > x1 and b[0] < x2 and b[3] > y1 and b[1] < y2

    # responsibility area (core), only drawn when it differs from the tile
    if tuple(tile["core"]) != tuple(tile["rect"]):
        c = R(tile["core"])
        c = (max(MARGIN, c[0]), max(MARGIN, c[1]), min(W - MARGIN - 1, c[2]), min(H - MARGIN - 1, c[3]))
        dashed_rect(dr, c, COL["area"], width=3)
    for b, v in r1:
        if visible(b):
            dr.rectangle(R(b), outline=COL[v], width=2)
    for c in other:
        if visible(c["xyxy"]):
            dr.rectangle(R(c["xyxy"]), outline=COL["neighbour"], width=1)
    boxes = [R(c["xyxy"]) for c in own]
    for b in boxes:
        dr.rectangle(b, outline=COL["cand"], width=2)
    place_labels(dr, [(str(c["n"]), b) for c, b in zip(own, boxes)], boxes,
                 (MARGIN, MARGIN, W - MARGIN, H - MARGIN))
    # boxes are clipped at the photo edge: repaint the margins, then the ruler
    for r in ((0, 0, W, MARGIN - 1), (0, H - MARGIN, W, H), (0, 0, MARGIN - 1, H), (W - MARGIN, 0, W, H)):
        dr.rectangle(r, fill=(0, 0, 0))
    draw_ruler(dr, tile["rect"], zoom, W, H, grid=True)
    return ann, clean


# ============================================================================== main
FIELDS = ["photo_id", "tile_id", "batch", "file", "clean_file", "orig_width", "orig_height",
          "tile_x1", "tile_y1", "tile_x2", "tile_y2", "core_x1", "core_y1", "core_x2", "core_y2",
          "zoom", "margin", "render_width", "render_height", "n_tiles_photo", "tile_size", "sac_px", "n_candidates", "candidates"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles-only", action="store_true", help="do not run the detectors (use the detections on disk)")
    ap.add_argument("--photos", nargs="*", help="only these photo ids (a trial; manifest and batches are not written)")
    args = ap.parse_args()

    sources, manifest, photos, cats, tgt = targets()
    print(f"target photos: {len(tgt)}", flush=True)
    if args.photos:
        tgt = [p for p in tgt if p in set(args.photos)]
    paths = {p: (WEBC / "images" / sources[p]["file"], manifest[p]["w"], manifest[p]["h"]) for p in tgt}
    R2.mkdir(parents=True, exist_ok=True)
    if not args.tiles_only:
        detect(paths)
    dets = read_dets()

    from PIL import Image
    trial = bool(args.photos)
    if not trial and TILES.is_dir():
        shutil.rmtree(TILES)
    TILES.mkdir(parents=True, exist_ok=True)
    rows, per_photo, n_cand_photo, missing = [], [], [], []
    for k, pid in enumerate(tgt, 1):
        if pid not in dets:
            missing.append(pid)
        path, w, h = paths[pid]
        try:
            bgr = load_image(path, w, h)
        except RuntimeError as e:
            print("  skip:", e, flush=True)
            missing.append(pid)
            continue
        rgb = Image.fromarray(bgr[:, :, ::-1].copy())
        del bgr
        r1 = round1_boxes(pid, manifest, photos)
        cands = new_candidates(dets.get(pid, []), [b for b, _ in r1])
        sizes = sorted(max(b[2] - b[0], b[3] - b[1]) for b, v in r1 if v == "real_sac") or \
            sorted(max(c["xyxy"][2] - c["xyxy"][0], c["xyxy"][3] - c["xyxy"][1]) for c in cands if c["conf"] >= 0.1)
        sac_px = sizes[int(0.3 * len(sizes))] if len(sizes) >= 3 else None
        tsize = tile_size_for(sac_px)
        tiles = photo_tiles(w, h, tsize)
        owned = assign_to_tiles(cands, tiles)
        n_cand_photo.append(sum(len(v) for v in owned.values()))
        tids = []
        for i, t in enumerate(tiles):
            tid = f"{pid}_r{t['row']}c{t['col']}"
            zoom = tile_zoom(t["rect"])
            own = owned.get(i, [])
            other = [c for j, lst in owned.items() if j != i for c in lst]
            ann, clean = render_tile(rgb, t, zoom, r1, own, other)
            ann.save(TILES / f"{tid}.jpg", "JPEG", quality=JPEG_Q)
            clean.save(TILES / f"{tid}_clean.jpg", "JPEG", quality=JPEG_Q)
            rows.append({"photo_id": pid, "tile_id": tid, "file": f"tiles/{tid}.jpg", "clean_file": f"tiles/{tid}_clean.jpg",
                         "orig_width": w, "orig_height": h,
                         **{f"tile_{a}": v for a, v in zip(("x1", "y1", "x2", "y2"), t["rect"])},
                         **{f"core_{a}": v for a, v in zip(("x1", "y1", "x2", "y2"), t["core"])},
                         "zoom": round(zoom, 5), "margin": MARGIN, "render_width": ann.width, "render_height": ann.height,
                         "n_tiles_photo": len(tiles), "tile_size": tsize, "sac_px": sac_px if sac_px is None else round(sac_px),
                         "n_candidates": len(own),
                         "candidates": json.dumps([{"n": c["n"], "xyxy": c["xyxy"], "conf": c["conf"], "model": c["model"]}
                                                   for c in own])})
            tids.append(tid)
        per_photo.append((pid, tids))
        if k % 20 == 0:
            print(f"  tiles {k}/{len(tgt)} photos, {len(rows)} tiles", flush=True)

    if trial:
        print(f"trial: {len(rows)} tiles written to {TILES}")
        return 0
    batches = make_batches(per_photo)
    if BATCHES.is_dir():
        shutil.rmtree(BATCHES)
    BATCHES.mkdir(parents=True)
    batch_of = {}
    by_id = {r["tile_id"]: r for r in rows}
    for bi, tids in enumerate(batches, 1):
        name = f"batch_{bi:03d}"
        lines = [f"# {name}: {len(tids)} tiles. Instructions: web_cannabis/round2/REVIEW_INSTRUCTIONS.md",
                 f"# Output: web_cannabis/round2/verdicts/{name}.csv",
                 "# tile_id | annotated tile | clean tile | tile x-range | y-range (original px) | your area (dashed blue) x | y | yellow candidates"]
        for tid in tids:
            r = by_id[tid]
            batch_of[tid] = name
            lines.append(f"{tid} | web_cannabis/round2/{r['file']} | web_cannabis/round2/{r['clean_file']} | "
                         f"x {r['tile_x1']}-{r['tile_x2']} | y {r['tile_y1']}-{r['tile_y2']} | "
                         f"x {r['core_x1']}-{r['core_x2']} | y {r['core_y1']}-{r['core_y2']} | {r['n_candidates']}")
        (BATCHES / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in rows:
        r["batch"] = batch_of[r["tile_id"]]
    with open(R2 / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    sizes = [len(b) for b in batches]
    print(f"photos {len(per_photo)}  tiles {len(rows)}  batches {len(batches)} (tiles per batch {min(sizes)}-{max(sizes)}, "
          f"median {statistics.median(sizes)})")
    print(f"new candidates per photo: median {statistics.median(n_cand_photo) if n_cand_photo else 0}, "
          f"total {sum(n_cand_photo)}; per tile max {max(r['n_candidates'] for r in rows)}")
    if missing:
        print(f"WARNING {len(missing)} photos without detections or unreadable: {' '.join(missing[:20])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
