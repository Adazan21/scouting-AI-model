"""Build the "copy-paste" training set: real pollen sacs cut out and pasted into new real photos.

All sacs in the original data are seen in the same few scenes. This script cuts labelled
sacs (and tight clusters of them) out of the ORIGINAL TRAIN photos with a soft mask and
pastes 1-12 of them into other real photos: pollen-free train photos, the look-alike plant
photos (neg_*.jpg, which exclude the held-out negatives) and some labelled train photos
(whose own labels are kept unless a paste covers them). Valid/test photos and the held-out
negatives are never read.

Output (inside "pollen detection v6"): pasted/images, pasted/labels, train_pasted.txt and
pasted_preview/ (16 samples with boxes: red = pasted sac, yellow = host's own label,
blue = unlabelled decoy; plus unboxed close-ups of the first four pastes).

    .venv-rocm\\Scripts\\python.exe scripts\\make_pasted_set.py            # full set (2000)
    .venv-rocm\\Scripts\\python.exe scripts\\make_pasted_set.py --count 60  # quick trial

Deterministic (fixed seed, per-image random streams). PIL/numpy/opencv only, one image at a time.
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "pollen detection v5" / "train"
DST = REPO / "pollen detection v6"
OUT, PREVIEW = DST / "pasted", DST / "pasted_preview"
EXCLUDE = REPO / "label_audit" / "dupes" / "train_exclude.txt"

SEED = 6
MIN_SRC_PX = 24        # smallest sac (shorter side, source pixels) worth cutting out
MAX_MEMBERS = 10       # largest cluster cut out as one piece
MAX_PATCH = 700        # longest side of a cut-out in source pixels
BLUR_DROP = 0.15       # drop this fraction of the blurriest cut-outs
MIN_OUT_PX = 9         # every pasted sac must be at least this big
MAX_LONG = 1920
HOST_MIX = (("weed", 0.25), ("web", 0.45), ("labelled", 0.30))


# ----------------------------------------------------------------------------- inputs
def read_boxes(label_path, W, H):
    """YOLO rows -> pixel boxes [x1, y1, x2, y2]."""
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return out


def collect():
    excluded = set()
    if EXCLUDE.exists():
        for line in EXCLUDE.read_text().splitlines():
            if line.strip():
                excluded.add(Path(line.strip().replace("\\", "/")).stem)
    labelled, weed, web = [], [], []
    for img in sorted((SRC / "images").iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or img.name.startswith("far"):
            continue
        if img.stem in excluded:
            continue
        if img.name.startswith("neg_"):
            web.append(img)
            continue
        lab = SRC / "labels" / (img.stem + ".txt")
        (labelled if lab.exists() and lab.read_text().strip() else weed).append(img)
    return labelled, weed, web, len(excluded)


# ----------------------------------------------------------------------------- cut-outs
def clusters(boxes):
    """Group boxes that overlap or nearly touch (each box grown by 12%)."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = []
    for x1, y1, x2, y2 in boxes:
        g = 0.12 * max(x2 - x1, y2 - y1) + 2
        grown.append((x1 - g, y1 - g, x2 + g, y2 + g))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = grown[i], grown[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def ellipse_mask(shape, box, scale=1.0):
    m = np.zeros(shape, np.uint8)
    x1, y1, x2, y2 = box
    cv2.ellipse(m, (((x1 + x2) / 2, (y1 + y2) / 2), (max(1, (x2 - x1) * scale), max(1, (y2 - y1) * scale)), 0), 255, -1)
    return m


def cut_out(img, boxes):
    """Return a cut-out dict for one cluster of pixel boxes, or None if unusable."""
    H, W = img.shape[:2]
    ux1, uy1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    ux2, uy2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if ux1 < 3 or uy1 < 3 or ux2 > W - 3 or uy2 > H - 3:        # touches the photo edge
        return None
    sides = sorted(min(b[2] - b[0], b[3] - b[1]) for b in boxes)
    if sides[0] < 0.6 * MIN_SRC_PX or sides[len(sides) // 2] < MIN_SRC_PX:
        return None
    if len(boxes) > MAX_MEMBERS or max(ux2 - ux1, uy2 - uy1) > MAX_PATCH:
        return None
    margin = int(max(10, 0.35 * max(max(b[2] - b[0], b[3] - b[1]) for b in boxes)))
    px1, py1 = max(0, int(ux1) - margin), max(0, int(uy1) - margin)
    px2, py2 = min(W, int(np.ceil(ux2)) + margin), min(H, int(np.ceil(uy2)) + margin)
    patch = img[py1:py2, px1:px2]
    ph, pw = patch.shape[:2]
    local = [[b[0] - px1, b[1] - py1, b[2] - px1, b[3] - py1] for b in boxes]

    # sharpness of the sacs themselves (Laplacian variance inside the boxes)
    lap = cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    inbox = np.zeros((ph, pw), bool)
    for x1, y1, x2, y2 in local:
        inbox[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
    sharp = float(lap[inbox].var())

    # GrabCut at a working size of at most 256 px: outside the boxes is background for sure,
    # the middle of every box is sac for sure, the rest is for GrabCut to decide.
    f = min(1.0, 256 / max(ph, pw))
    small = cv2.resize(patch, (max(8, round(pw * f)), max(8, round(ph * f))), interpolation=cv2.INTER_AREA) if f < 1 else patch
    sh, sw = small.shape[:2]
    fx, fy = sw / pw, sh / ph
    gc = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    sboxes = [[b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy] for b in local]
    for b in sboxes:
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))
        gc[y1:y2, x1:x2] = np.maximum(gc[y1:y2, x1:x2], cv2.GC_PR_BGD)
    for b in sboxes:
        gc[ellipse_mask((sh, sw), b, 1.0) > 0] = cv2.GC_PR_FGD
    for b in sboxes:
        gc[ellipse_mask((sh, sw), b, 0.45) > 0] = cv2.GC_FGD
    ok = True
    try:
        cv2.setRNGSeed(0)
        cv2.grabCut(small, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    except cv2.error:
        ok, fg = False, np.zeros((sh, sw), np.uint8)
    if f < 1:
        fg = cv2.resize(fg, (pw, ph), interpolation=cv2.INTER_LINEAR)
    fg = (fg > 127).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5) if min(sides) >= 40 else (3, 3))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    # owner of every pixel: the box containing it whose centre is (relatively) nearest
    ys, xs = np.mgrid[0:ph, 0:pw].astype(np.float32)
    best = np.full((ph, pw), np.inf, np.float32)
    ids = np.zeros((ph, pw), np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(local):
        d = ((xs - (x1 + x2) / 2) / ((x2 - x1) / 2 + 1)) ** 2 + ((ys - (y1 + y2) / 2) / ((y2 - y1) / 2 + 1)) ** 2
        inside = (xs >= x1 - 1) & (xs <= x2 + 1) & (ys >= y1 - 1) & (ys <= y2 + 1) & (d < best)
        best[inside] = d[inside]
        ids[inside] = i + 1
    fg[ids == 0] = 0

    # per sac: keep the blob around its centre, fill holes; if the mask does not fill the
    # labelled box well (GrabCut lost the sac) use a soft ellipse for that sac instead.
    mask = np.zeros((ph, pw), np.uint8)
    fallbacks = 0
    for i, b in enumerate(local):
        own = ((fg > 0) & (ids == i + 1)).astype(np.uint8)
        good = False
        if ok and own.any():
            n, lab, stats, _ = cv2.connectedComponentsWithStats(own, 8)
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            own = (lab == keep).astype(np.uint8)
            cnts, _ = cv2.findContours(own, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(own, cnts, -1, 1, -1)
            bw, bh = b[2] - b[0], b[3] - b[1]
            x, y, w, h = cv2.boundingRect(own)
            good = w >= 0.6 * bw and h >= 0.6 * bh and own.sum() >= 0.28 * bw * bh
        if not good:
            fallbacks += 1
            own = ((ellipse_mask((ph, pw), b, 0.97) > 0) & (ids == i + 1)).astype(np.uint8)
        mask[own > 0] = 255

    # soft edge: pull the edge in a little, then feather
    size = float(np.median(sides))
    if size >= 36:
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    sigma = float(np.clip(0.035 * size, 0.9, 3.0))
    alpha = cv2.GaussianBlur(mask, (0, 0), sigma)
    alpha = np.minimum(alpha, cv2.dilate(mask, np.ones((3, 3), np.uint8)))  # never leak outside the sac

    lab_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = alpha < 8
    bg_lab = lab_patch[ring].mean(0) if ring.sum() > 50 else lab_patch.reshape(-1, 3).mean(0)

    # label map: a pasted sac's box is drawn around its mask plus the ellipse inscribed in its
    # labelled box, so boxes stay as generous as the hand-drawn ones even after rotation
    lab_ids = np.where(alpha >= 90, ids, 0).astype(np.uint8)
    for i, b in enumerate(local):
        lab_ids[(ellipse_mask((ph, pw), b, 0.92) > 0) & (ids == i + 1)] = i + 1
    ys_, xs_ = np.where((alpha > 0) | (lab_ids > 0))
    if len(xs_) == 0:
        return None
    c0, c1, r0, r1 = max(0, xs_.min() - 2), min(pw, xs_.max() + 3), max(0, ys_.min() - 2), min(ph, ys_.max() + 3)
    return dict(bgr=patch[r0:r1, c0:c1].copy(), alpha=alpha[r0:r1, c0:c1].copy(), ids=lab_ids[r0:r1, c0:c1].copy(),
                n=len(boxes), bg_lab=bg_lab, sharp=sharp, fallbacks=fallbacks, size=size)


def build_library(labelled):
    lib, stats = [], dict(boxes=0, clusters=0, rejected=0, fallback_sacs=0)
    for img_path in labelled:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        boxes = read_boxes(SRC / "labels" / (img_path.stem + ".txt"), W, H)
        stats["boxes"] += len(boxes)
        for group in clusters(boxes):
            stats["clusters"] += 1
            c = cut_out(img, [boxes[i] for i in group])
            if c is None:
                stats["rejected"] += 1
                continue
            c["src"] = img_path.name
            lib.append(c)
    cut = np.quantile([c["sharp"] for c in lib], BLUR_DROP)
    stats["too_blurred"] = sum(c["sharp"] < cut for c in lib)
    lib = [c for c in lib if c["sharp"] >= cut]
    # cut-outs where GrabCut lost a sac would need a plain soft ellipse, which pastes like a
    # sticker with its old background attached: leave those out
    stats["ellipse_dropped"] = sum(c["fallbacks"] > 0 for c in lib)
    lib = [c for c in lib if c["fallbacks"] == 0]
    stats["sacs"] = sum(c["n"] for c in lib)
    return lib, stats


# ----------------------------------------------------------------------------- composing
def transform(c, scale, angle, flip):
    """Scale, flip and rotate a cut-out. Returns bgr, alpha (0-1 float), ids."""
    bgr, alpha, ids = c["bgr"], c["alpha"], c["ids"]
    if flip:
        bgr, alpha, ids = bgr[:, ::-1], alpha[:, ::-1], ids[:, ::-1]
    h, w = alpha.shape
    nw, nh = max(2, round(w * scale)), max(2, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    bgr = cv2.resize(np.ascontiguousarray(bgr), (nw, nh), interpolation=interp)
    alpha = cv2.resize(np.ascontiguousarray(alpha), (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ids = cv2.resize(np.ascontiguousarray(ids), (nw, nh), interpolation=cv2.INTER_NEAREST)
    if abs(angle) > 0.5:
        M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        rw, rh = int(np.ceil(nw * cos + nh * sin)) + 2, int(np.ceil(nw * sin + nh * cos)) + 2
        M[0, 2] += rw / 2 - nw / 2
        M[1, 2] += rh / 2 - nh / 2
        bgr = cv2.warpAffine(bgr, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpAffine(alpha, M, (rw, rh), flags=cv2.INTER_LINEAR)
        ids = cv2.warpAffine(ids, M, (rw, rh), flags=cv2.INTER_NEAREST)
    return bgr, alpha.astype(np.float32) / 255.0, ids


def member_boxes(alpha, ids, n):
    """Tight box of each sac in the transformed cut-out (None if it vanished)."""
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(ids == i)
        if len(xs) < 4:
            out.append(None)
        else:
            out.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return out


def veg_mask(host):
    """Excess-green vegetation mask (uint8 0/1) of a BGR photo."""
    b, g, r = (host[..., i].astype(np.float32) for i in range(3))
    s = b + g + r + 1e-3
    exg = (2 * g - r - b) / s
    return ((exg > 0.09) & (g > 55) & (g > r) & (g > b)).astype(np.uint8)


def overlap(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def lap_var(bgr, weight=None):
    lap = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    if weight is not None:
        sel = lap[weight]
        return float(sel.var()) if sel.size > 10 else 0.0
    return float(lap.var())


def compose(idx, host_path, host_kind, lib):
    rng = random.Random(SEED * 1000003 + idx)
    host = cv2.imread(str(host_path))
    H, W = host.shape[:2]
    f = min(1.0, MAX_LONG / max(H, W))
    if f < 1:
        host = cv2.resize(host, (round(W * f), round(H * f)), interpolation=cv2.INTER_AREA)
        H, W = host.shape[:2]
    clean = host.copy()                          # untouched copy: texture for the decoys
    kept = []                                    # host's own boxes
    if host_kind == "labelled":
        kept = [[v * f for v in b] for b in read_boxes(SRC / "labels" / (host_path.stem + ".txt"), W / f, H / f)]
    own = [b[:] for b in kept]
    veg = veg_mask(host)
    veg_int = cv2.integral(veg)
    veg_share = float(veg.mean())
    pasted, footprints = [], []                  # label boxes of pasted sacs; paste rectangles

    def find_spot(pw, ph):
        """Top-left corner of a free spot whose middle is mostly green, or None."""
        best = None
        for _ in range(60):
            x, y = rng.randint(0, W - pw), rng.randint(0, H - ph)
            rect = [x, y, x + pw, y + ph]
            if any(overlap(rect, o) > 0.12 for o in footprints + kept):
                continue
            x1, y1, x2, y2 = x + pw // 4, y + ph // 4, x + pw - pw // 4, y + ph - ph // 4
            g = (veg_int[y2, x2] - veg_int[y1, x2] - veg_int[y2, x1] + veg_int[y1, x1]) / max(1, (x2 - x1) * (y2 - y1))
            if best is None or g > best[0]:
                best = (g, x, y)
            if g >= 0.7:
                break
        if best is None or (best[0] < 0.45 and veg_share > 0.04):
            return None
        return best[1], best[2]

    def blend(bgr, alpha, x, y, bg_lab):
        """Relight, soften and alpha-blend one piece into the host; drop labels it hides."""
        nonlocal kept, pasted
        ph, pw = alpha.shape
        region = host[y:y + ph, x:x + pw]
        # colour: shift the piece by the difference between its old and new surroundings
        host_lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3).mean(0)
        d = host_lab - bg_lab
        shift = np.array([np.clip(0.45 * d[0], -30, 30), np.clip(0.7 * d[1], -28, 28), np.clip(0.7 * d[2], -28, 28)], np.float32)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] = np.clip((lab[..., 0] - 128) * rng.uniform(0.92, 1.05) + 128 + shift[0], 0, 255)
        lab[..., 1:] = np.clip(lab[..., 1:] + shift[1:], 0, 255)
        bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        # sharpness: blur the piece until it is no crisper than the spot it lands on
        target = max(lap_var(region), 4.0) * 1.6
        solid = alpha > 0.6
        for sigma in (0.6, 0.9, 1.3, 1.8, 2.4):
            if lap_var(bgr, solid) <= target:
                break
            bgr = cv2.GaussianBlur(bgr, (0, 0), sigma)
        a = alpha[..., None]
        host[y:y + ph, x:x + pw] = (bgr.astype(np.float32) * a + region.astype(np.float32) * (1 - a) + 0.5).astype(np.uint8)

        def visible(b):
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            ix1, iy1, ix2, iy2 = max(x1, x), max(y1, y), min(x2, x + pw), min(y2, y + ph)
            if ix2 <= ix1 or iy2 <= iy1:
                return True
            covered = float((alpha[iy1 - y:iy2 - y, ix1 - x:ix2 - x] > 0.5).sum())
            return covered / max(1, (x2 - x1) * (y2 - y1)) < 0.45
        kept = [b for b in kept if visible(b)]
        pasted = [b for b in pasted if visible(b)]
        footprints.append([x, y, x + pw, y + ph])

    n_paste = rng.choice([1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    base = float(np.exp(rng.uniform(np.log(0.4), np.log(1.5))))   # one "camera distance" per image
    tries = n_sacs = 0
    while n_sacs < n_paste and tries < n_paste * 6:
        tries += 1
        c = lib[rng.randrange(len(lib))]
        if c["src"] == host_path.name:
            continue
        scale = float(np.clip(base * rng.uniform(0.85, 1.18), 0.4, 1.5))
        angle = rng.uniform(-180, 180) if rng.random() < 0.5 else rng.uniform(-25, 25)
        bgr, alpha, ids = transform(c, scale, angle, rng.random() < 0.5)
        ph, pw = alpha.shape
        if pw > 0.5 * W or ph > 0.5 * H:
            continue
        boxes = member_boxes(alpha, ids, c["n"])
        if any(b is None or min(b[2] - b[0], b[3] - b[1]) < MIN_OUT_PX for b in boxes):
            continue
        spot = find_spot(pw, ph)
        if spot is None:
            continue
        x, y = spot
        blend(bgr, alpha, x, y, c["bg_lab"])
        pasted += [[b[0] + x, b[1] + y, b[2] + x, b[3] + y] for b in boxes]
        n_sacs += 1

    # decoys: pieces of the host's own (pollen-free) texture, cut with the same kind of masks
    # and blended the same way but NOT labelled, so that "pasted edge" alone never means "sac"
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4])):
        c = lib[rng.randrange(len(lib))]
        if rng.random() < 0.6:                                  # a real sac silhouette
            scale = float(np.clip(base * rng.uniform(0.85, 1.18), 0.4, 1.5))
            _, alpha, _ = transform(c, scale, rng.uniform(-180, 180), rng.random() < 0.5)
        else:                                                   # a soft ellipse
            w, h = rng.randint(18, 150), rng.randint(18, 150)
            m = ellipse_mask((h + 8, w + 8), [4, 4, w + 4, h + 4])
            alpha = cv2.GaussianBlur(m, (0, 0), float(np.clip(0.035 * min(w, h), 0.9, 3.0))).astype(np.float32) / 255.0
        ph, pw = alpha.shape
        if pw > 0.4 * W or ph > 0.4 * H or pw < 8 or ph < 8:
            continue
        spot = find_spot(pw, ph)
        if spot is None:
            continue
        for _ in range(20):                                     # texture from elsewhere, away from real sacs
            sx, sy = rng.randint(0, W - pw), rng.randint(0, H - ph)
            src_rect = [sx, sy, sx + pw, sy + ph]
            if not any(overlap(src_rect, o) > 0 for o in own) and overlap(src_rect, [spot[0], spot[1], spot[0] + pw, spot[1] + ph]) < 0.3:
                break
        else:
            continue
        tex = clean[sy:sy + ph, sx:sx + pw].copy()
        if rng.random() < 0.5:
            tex = tex[:, ::-1].copy()
        tex_lab = cv2.cvtColor(tex, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3).mean(0)
        tex_lab[0] -= rng.uniform(-25, 25)                      # so it lands a little lighter or darker
        blend(tex, alpha, spot[0], spot[1], tex_lab)

    quality = rng.randint(70, 95)
    return host, kept, pasted, footprints[:n_sacs], footprints[n_sacs:], quality


def yolo_line(b, W, H):
    x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(float(W), b[2]), min(float(H), b[3])
    return f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--previews", type=int, default=16)
    args = ap.parse_args()

    labelled, weed, web, n_excl = collect()
    print(f"sources: {len(labelled)} labelled train photos, hosts: {len(weed)} pollen-free train, {len(web)} look-alike (neg_), "
          f"{n_excl} names in exclude list")
    lib, st = build_library(labelled)
    singles = sum(c["n"] == 1 for c in lib)
    print(f"cut-out library: {len(lib)} cut-outs ({singles} single sacs, {len(lib) - singles} clusters) holding {st['sacs']} sacs, "
          f"from {st['boxes']} labelled boxes in {st['clusters']} groups; {st['rejected']} groups rejected (small/edge/too big), "
          f"{st['too_blurred']} too blurred, {st['ellipse_dropped']} dropped because GrabCut could not separate a sac")

    for d in (OUT, PREVIEW):
        if d.exists():
            shutil.rmtree(d)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir(parents=True)
    PREVIEW.mkdir(parents=True)

    rng = random.Random(SEED)
    pools = {"weed": weed[:], "web": web[:], "labelled": labelled[:]}
    for p in pools.values():
        rng.shuffle(p)
    cursor = dict.fromkeys(pools, 0)
    kinds, weights = [k for k, _ in HOST_MIX], [w for _, w in HOST_MIX]
    preview_ids = set(np.linspace(0, args.count - 1, min(args.previews, args.count)).astype(int).tolist())

    names, sizes, per_kind, bad = [], [], dict.fromkeys(pools, 0), 0
    n_kept = n_pasted = empty = n_decoys = 0
    for i in range(args.count):
        kind = rng.choices(kinds, weights)[0]
        host_path = pools[kind][cursor[kind] % len(pools[kind])]
        cursor[kind] += 1
        img, kept, pasted, footprints, decoys, q = compose(i, host_path, kind, lib)
        n_decoys += len(decoys)
        H, W = img.shape[:2]
        name = f"pasted_{i:05d}"
        cv2.imwrite(str(OUT / "images" / (name + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, q])
        lines = [yolo_line(b, W, H) for b in kept + pasted]
        (OUT / "labels" / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        names.append(f"./pasted/images/{name}.jpg")
        per_kind[kind] += 1
        n_kept, n_pasted, empty = n_kept + len(kept), n_pasted + len(pasted), empty + (not pasted)
        sizes += [min(b[2] - b[0], b[3] - b[1]) for b in pasted]
        for line in lines:                                   # every label must lie inside the image
            cx, cy, w, h = (float(v) for v in line.split()[1:])
            if not (w > 0 and h > 0 and cx - w / 2 >= -1e-6 and cy - h / 2 >= -1e-6 and cx + w / 2 <= 1 + 1e-6 and cy + h / 2 <= 1 + 1e-6):
                bad += 1
        if i in preview_ids:
            saved = cv2.imread(str(OUT / "images" / (name + ".jpg")))
            tiles = []
            for x1, y1, x2, y2 in footprints[:4]:            # unboxed close-ups, 240 px windows shown at 2x
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                x0, y0 = int(np.clip(cx - 120, 0, max(0, W - 240))), int(np.clip(cy - 120, 0, max(0, H - 240)))
                t = saved[y0:y0 + 240, x0:x0 + 240]
                t = cv2.copyMakeBorder(t, 0, 240 - t.shape[0], 0, 240 - t.shape[1], cv2.BORDER_CONSTANT)
                tiles.append(cv2.resize(t, (480, 480), interpolation=cv2.INTER_CUBIC))
            if tiles:
                while len(tiles) < 4:
                    tiles.append(np.zeros_like(tiles[0]))
                cv2.imwrite(str(PREVIEW / f"{name}_closeup.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
            for b in kept:
                cv2.rectangle(saved, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 2)
            for b in pasted:
                cv2.rectangle(saved, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
            for b in decoys:                                 # unlabelled decoys: thin blue (preview only)
                cv2.rectangle(saved, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 128, 0), 1)
            cv2.imwrite(str(PREVIEW / f"{name}_boxes.jpg"), saved)
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{args.count}")

    (DST / "train_pasted.txt").write_text("\n".join(names) + "\n")
    print(f"wrote {len(names)} images: hosts {per_kind}; {n_pasted} pasted boxes, {n_kept} host boxes kept, "
          f"{n_decoys} unlabelled decoys, {empty} images got no paste; labels outside image: {bad}")
    edges = [0, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 100000]
    hist, _ = np.histogram(sizes, edges)
    print("pasted box size (shorter side, px):")
    for lo, hi, n in zip(edges, edges[1:], hist):
        label = f"{lo:>4}-{hi:<4}" if hi < 100000 else f"{lo:>4}+    "
        print(f"  {label} {n:6d} {'#' * int(round(60 * n / max(1, hist.max())))}")
    assert bad == 0, "labels outside the image"


if __name__ == "__main__":
    main()
