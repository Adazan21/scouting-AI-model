"""Build "pollen detection v6/field": simulated 4K drone frames made from real photos.

Each 3840x2160 frame is a background (backgrounds_web/, from scripts/collect_backgrounds.py)
with many shrunken plant photos pasted in rough rows. Most patches are pollen-free plants
(real training photos with an empty label, and the look-alike negatives that are not held
out); in three frames out of four a few patches are male plants, shrunk so that their pollen
sacs come out about 6-30 px long - the size they would have in a low drone or zoom-lens shot.
Patches are blended with a soft "how green is it" mask and a feathered irregular edge so the
source photo's soil, hands and frame fade out; labelled sacs are always kept fully visible.
Labels are moved with their patch, dropped when under 4 px or mostly covered by a later patch.

Plant sources come ONLY from the original real photos of the v5 TRAIN split (far*_ composites
and valid/test are never read) and from negatives_web/ minus held_out.txt.

    python scripts/make_field_set.py                 # 1,500 frames, then check + preview
    python scripts/make_field_set.py --check         # only re-check labels / print histograms
    python scripts/make_field_set.py --preview       # only re-render the preview pictures

The same --seed always gives the same frames, whatever --workers is.
"""
import argparse
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "pollen detection v5" / "train"
NEG = REPO / "negatives_web"
BG = REPO / "backgrounds_web"
DST = REPO / "pollen detection v6"
W, H = 3840, 2160
MIN_PX = 4            # drop a sac whose box long side falls below this
MIN_VISIBLE = 0.5     # drop a sac when later patches hide more than half of it
TYPICAL_SAC = 68.0    # median sac long side (px) in the 1280 px training photos
MAX_PATCHES = 420


# ----------------------------------------------------------------------------- sources
def read_sources():
    male, plain = [], []
    for img in sorted((SRC / "images").iterdir()):
        if img.name.startswith(("far", "neg_")) or img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue  # synthetic far-away composites and copies of negatives_web: not originals
        lab = SRC / "labels" / (img.stem + ".txt")
        rows = []
        if lab.exists():
            rows = [[float(x) for x in l.split()[1:5]] for l in lab.read_text().splitlines() if len(l.split()) >= 5]
        if rows:
            male.append((str(img), rows))
        else:
            plain.append(str(img))
    held = set((NEG / "held_out.txt").read_text().split())
    negs = [str(p) for p in sorted(NEG.glob("*.jpg")) if p.name not in held]
    bgs = [str(p) for p in sorted(BG.glob("*.jpg"))]
    return male, plain, negs, bgs


# ----------------------------------------------------------------------------- pieces
def smooth_noise(rng, h, w, cells=5):
    small = rng.random((cells, cells), dtype=np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def window(rng, h, w, shrink=1.0, feather=0.3):
    """Feathered, irregular blob that is 1 in the middle of the patch and 0 at its border."""
    v, u = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    r = (np.abs(u) ** 3 + np.abs(v) ** 3) ** (1 / 3) / shrink
    r += smooth_noise(rng, h, w) * 0.45  # only ever pulls the edge inwards, so the border is always 0
    t = np.clip((1.0 - r) / feather, 0, 1)
    return t * t * (3 - 2 * t)


def vegetation(img):
    """Soft mask of green vegetation (excess-green index), 0..1."""
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    exg = (2 * g - r - b) / (r + g + b + 1)
    m = np.clip((exg - 0.035) / 0.09, 0, 1)
    sig = max(0.6, max(img.shape[:2]) / 400)
    return np.clip(cv2.GaussianBlur(m, (0, 0), sig) * 1.5 - 0.25, 0, 1)  # slightly shrunk: no pale fringe


def background(rng, bgs):
    img = cv2.imread(bgs[rng.integers(len(bgs))])
    if img.shape[0] > img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    h, w = img.shape[:2]
    cw_max = min(w, h * W / H)
    cw = max(min(cw_max, 1400), cw_max * rng.uniform(0.35, 1.0))
    ch = cw * H / W
    x, y = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
    crop = img[int(y):int(y + ch), int(x):int(x + cw)]
    out = cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC if cw < W else cv2.INTER_AREA)
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    if rng.random() < 0.5:
        out = cv2.flip(out, 0)
    if cw < W * 0.8:  # enlarged crop: put back some fine grain so it is not perfectly smooth
        grain = rng.normal(0, rng.uniform(2, 5), (H // 2, W // 2)).astype(np.float32)
        grain = cv2.resize(grain, (W, H), interpolation=cv2.INTER_LINEAR)
        out = np.clip(out.astype(np.float32) + grain[..., None], 0, 255).astype(np.uint8)
    return out


def make_patch(rng, img, rows, s, tone, decoy_px):
    """Shrink / flip / rotate one photo. Returns (bgr float32, alpha, boxes) in patch pixels.

    boxes are (cx, cy, half_w, half_h): each sac is treated as the ellipse inscribed in its
    label box, so the box stays tight after rotation.
    """
    h0, w0 = img.shape[:2]
    small = cv2.resize(img, (max(8, round(w0 * s)), max(8, round(h0 * s))), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    sx, sy = w / w0, h / h0
    mb, _, mr = small.reshape(-1, 3).mean(axis=0) + 1.0
    if mr / mb > 1.7:  # strong orange cast (indoor grow lights): pull red and blue back together
        k = math.sqrt(1.35 / (mr / mb))
        small = np.clip(small.astype(np.float32) * np.float32([1 / k, 1.0, k]), 0, 255).astype(np.uint8)
    boxes = [(cx * w0 * sx, cy * h0 * sy, bw * w0 * sx / 2, bh * h0 * sy / 2) for cx, cy, bw, bh in rows]

    veg = vegetation(small)
    win = window(rng, h, w)
    alpha = veg * win
    if alpha.mean() < 0.06 or rng.random() < 0.15:  # hardly any green (or for variety): paste a soft blob of the photo
        alpha = window(rng, h, w, shrink=rng.uniform(0.6, 0.9), feather=0.4)

    if rng.random() < 0.5:  # mirror
        small, alpha = cv2.flip(small, 1), cv2.flip(alpha, 1)
        boxes = [(w - x, y, a, b) for x, y, a, b in boxes]
    k = int(rng.integers(4)) if rng.random() < 0.5 else 0  # quarter turns
    for _ in range(k):
        small, alpha = cv2.rotate(small, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(alpha, cv2.ROTATE_90_CLOCKWISE)
        boxes = [(h - y, x, b, a) for x, y, a, b in boxes]
        h, w = w, h

    ang = rng.uniform(-25, 25)  # slight extra rotation
    c, sn = abs(math.cos(math.radians(ang))), abs(math.sin(math.radians(ang)))
    nw, nh = int(math.ceil(w * c + h * sn)), int(math.ceil(w * sn + h * c))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    small = cv2.warpAffine(small, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    alpha = cv2.warpAffine(alpha, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    out = []
    for x, y, a, b in boxes:
        px, py = M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]
        out.append((px, py, math.sqrt(a * a * c * c + b * b * sn * sn), math.sqrt(a * a * sn * sn + b * b * c * c), a, b))

    # A sac that the green mask already shows is left alone. One that it would hide (yellow or
    # purple sac, or one in the feathered edge of the patch) is made opaque with a small soft
    # ellipse. Pollen-free patches now and then get the same kind of opaque spot at a random
    # place, so that "small opaque spot" on its own never means "sac".
    spots = []
    for px, py, hw, hh, a, b in out:
        x0, y0, x1, y1 = int(px - hw), int(py - hh), int(math.ceil(px + hw)) + 1, int(math.ceil(py + hh)) + 1
        box = alpha[max(y0, 0):y1, max(x0, 0):x1]
        if box.size == 0 or box.mean() < 0.6:
            spots.append((px, py, a * 1.1 + 1, b * 1.1 + 1, -ang))
    if not rows and rng.random() < 0.3:
        r = decoy_px * rng.uniform(0.4, 1.0)
        spots.append((rng.uniform(0.2, 0.8) * nw, rng.uniform(0.2, 0.8) * nh, r * rng.uniform(0.6, 1.3), r, rng.uniform(0, 180)))
    if spots:
        force = np.zeros((nh, nw), np.float32)
        for px, py, a, b, rot in spots:
            cv2.ellipse(force, (int(round(px)), int(round(py))), (max(1, int(round(a))), max(1, int(round(b)))), rot, 0, 360, 1.0, -1, cv2.LINE_AA)
        alpha = np.maximum(alpha, cv2.GaussianBlur(force, (0, 0), 0.8))

    f = small.astype(np.float32)
    gain = tone["gain"] * rng.uniform(0.88, 1.12)
    f *= gain * (1 + rng.uniform(-0.04, 0.04, 3)).astype(np.float32) * tone["tint"]
    if rng.random() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 0.9))
    np.clip(f, 0, 255, out=f)
    return f, alpha, [(px, py, hw, hh) for px, py, hw, hh, _, _ in out]


def paste(canvas, f, alpha, ox, oy, labels, shadow):
    """Alpha-blend a patch with its top-left corner at (ox, oy); update how visible old labels are."""
    ph, pw = alpha.shape
    x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + pw, W), min(oy + ph, H)
    if x1 <= x0 or y1 <= y0:
        return False
    a = alpha[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    if shadow["k"] > 0:
        sig = max(1.0, max(ph, pw) * 0.02)
        T = np.float32([[1, 0, shadow["dx"] * max(ph, pw)], [0, 1, shadow["dy"] * max(ph, pw)]])
        sh = cv2.warpAffine(cv2.GaussianBlur(alpha, (0, 0), sig), T, (pw, ph))[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        roi *= (1 - shadow["k"] * sh)[..., None]
    a3 = a[..., None]
    canvas[y0:y1, x0:x1] = (roi * (1 - a3) + f[y0 - oy:y1 - oy, x0 - ox:x1 - ox] * a3 + 0.5).astype(np.uint8)
    for lab in labels:
        bx0, by0, bx1, by1 = max(lab[0], x0), max(lab[1], y0), min(lab[2], x1), min(lab[3], y1)
        if bx1 > bx0 and by1 > by0:
            ix0, iy0, ix1, iy1 = int(bx0) - x0, int(by0) - y0, int(math.ceil(bx1)) - x0, int(math.ceil(by1)) - y0
            cover = float(a[iy0:iy1, ix0:ix1].sum()) / max(1.0, (lab[2] - lab[0]) * (lab[3] - lab[1]))
            lab[4] *= max(0.0, 1 - cover)
    return True


# ----------------------------------------------------------------------------- one frame
def make_frame(idx, seed, src, with_male):
    male, plain, negs, bgs = src
    rng = np.random.default_rng([seed, idx])
    canvas = background(rng, bgs)

    target = rng.uniform(6, 24)                   # sac long side (px) aimed at in this frame = "flying height"
    base_s = target / TYPICAL_SAC                 # shrink factor for a typical 1280 px photo
    P = 1150 * base_s                             # typical patch size in the frame
    tone = {"gain": rng.uniform(0.82, 1.12), "tint": (1 + rng.uniform(-0.05, 0.05, 3)).astype(np.float32)}
    shadow = {"k": rng.uniform(0, 0.4) if rng.random() < 0.7 else 0.0, "dx": rng.uniform(-0.05, 0.05), "dy": rng.uniform(-0.05, 0.05)}

    # planting positions: rough rows at a random direction, jittered, with gaps
    phi = rng.uniform(0, math.pi)
    row_gap = P * rng.uniform(0.6, 1.4)
    step = P * rng.uniform(0.35, 0.8)
    keep = rng.uniform(0.7, 1.0)
    ux, uy, vx, vy = math.cos(phi), math.sin(phi), -math.sin(phi), math.cos(phi)
    diag = math.hypot(W, H) / 2 + P
    rows_of_pts = []
    for r in np.arange(-diag, diag, row_gap):
        if rng.random() < 0.08:
            continue  # a missing row
        r_off, row = rng.uniform(0, step), []
        for t in np.arange(-diag, diag, step):
            x = W / 2 + ux * (t + r_off) + vx * r + rng.normal(0, 0.08 * P)
            y = H / 2 + uy * (t + r_off) + vy * r + rng.normal(0, 0.08 * P)
            if -0.3 * P < x < W + 0.3 * P and -0.3 * P < y < H + 0.3 * P and rng.random() < keep:
                row.append((x, y))
        if row:
            rows_of_pts.append(row)
    rng.shuffle(rows_of_pts)  # too many plants for one frame: keep whole rows, not a random sprinkle
    pts = []
    for row in rows_of_pts:
        if len(pts) + len(row) > MAX_PATCHES and pts:
            break
        pts += row
    pts = pts[:MAX_PATCHES]
    rng.shuffle(pts)

    n_male = min(len(pts), int(rng.integers(1, 9))) if with_male else 0
    # a small pool of photos is reused within the frame (neighbouring plants look alike, and it is fast)
    pool = []
    for _ in range(int(min(32, max(6, len(pts) // 4)))):
        if rng.random() < 0.35:
            pool.append((negs[rng.integers(len(negs))], 1.25))   # 1024 px web photos
        else:
            pool.append((plain[rng.integers(len(plain))], 1.0))
    pool = [(cv2.imread(p), k) for p, k in pool]
    pool = [(im, k) for im, k in pool if im is not None]
    males = [male[rng.integers(len(male))] for _ in range(n_male)]

    # male plants mostly go on top so their sacs are rarely buried
    jobs = [None] * (len(pts) - n_male)
    for m in males:
        pos = len(jobs) if rng.random() < 0.7 else int(rng.integers(0, len(jobs) + 1))
        jobs.insert(pos, m)

    labels = []  # [x0, y0, x1, y1, visible]
    for (x, y), job in zip(pts, jobs):
        if job is None:
            img, k = pool[rng.integers(len(pool))]
            f, alpha, boxes = make_patch(rng, img, [], base_s * k * rng.uniform(0.7, 1.35), tone, target)
        else:
            path, rows = job
            img = cv2.imread(path)
            longs = [max(bw * img.shape[1], bh * img.shape[0]) for _, _, bw, bh in rows]
            s = target * rng.uniform(0.8, 1.25) / np.median(longs)
            s = float(np.clip(min(s, 45 / max(longs)), 0.04, 1.0))  # no sac (or box around a cluster) over 45 px
            f, alpha, boxes = make_patch(rng, img, rows, s, tone, target)
        ph, pw = alpha.shape
        ox, oy = int(round(x - pw / 2)), int(round(y - ph / 2))
        if not paste(canvas, f, alpha, ox, oy, labels, shadow):
            continue
        for px, py, hw, hh in boxes:
            if 2 * max(hw, hh) < MIN_PX:
                continue
            fx0, fy0, fx1, fy1 = ox + px - hw, oy + py - hh, ox + px + hw, oy + py + hh
            cx0, cy0, cx1, cy1 = max(fx0, 0.0), max(fy0, 0.0), min(fx1, float(W)), min(fy1, float(H))
            if cx1 <= cx0 or cy1 <= cy0 or (cx1 - cx0) * (cy1 - cy0) < 0.6 * (fx1 - fx0) * (fy1 - fy0):
                continue  # (mostly) outside the frame
            if max(cx1 - cx0, cy1 - cy0) < MIN_PX:
                continue
            labels.append([cx0, cy0, cx1, cy1, 1.0])

    # whole-frame camera effects
    f = canvas.astype(np.float32)
    f = (f - 127.5) * rng.uniform(0.9, 1.1) + 127.5 + rng.uniform(-12, 12)
    f *= (1 + rng.uniform(-0.04, 0.04, 3)).astype(np.float32)
    u = rng.random()
    if u < 0.45:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.1))
    elif u < 0.55:  # slight motion blur
        n = int(rng.integers(3, 6))
        kern = np.zeros((n, n), np.float32)
        if rng.random() < 0.5:
            kern[n // 2, :] = 1 / n
        else:
            kern[:, n // 2] = 1 / n
        f = cv2.filter2D(f, -1, kern)
    if rng.random() < 0.5:
        f += rng.normal(0, rng.uniform(1, 4), f.shape).astype(np.float32)
    canvas = np.clip(f, 0, 255).astype(np.uint8)

    name = f"field_{idx:05d}"
    cv2.imwrite(str(DST / "field" / "images" / (name + ".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(84, 96))])
    lines = [f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}"
             for a, b, c, d, vis in labels if vis >= MIN_VISIBLE]
    (DST / "field" / "labels" / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    return idx, len(lines), len(labels) - len(lines), len(pts)


_SRC = None


def _work(args):
    global _SRC
    if _SRC is None:
        _SRC = read_sources()
    idx, seed, with_male = args
    return make_frame(idx, seed, _SRC, with_male)


# ----------------------------------------------------------------------------- checks
def bar(n, top):
    return "#" * int(round(40 * n / max(1, top)))


def check():
    labs = sorted((DST / "field" / "labels").glob("*.txt"))
    imgs = {p.stem for p in (DST / "field" / "images").glob("*.jpg")}
    assert {p.stem for p in labs} == imgs, "images and labels do not match one to one"
    long_side, short_side, per_frame, bad = [], [], [], 0
    for p in labs:
        rows = [l.split() for l in p.read_text().splitlines() if l.strip()]
        per_frame.append(len(rows))
        for r in rows:
            c, cx, cy, bw, bh = int(r[0]), *map(float, r[1:])
            ok = len(r) == 5 and c == 0 and 0 < bw <= 1 and 0 < bh <= 1 and cx - bw / 2 >= -1e-6 and cx + bw / 2 <= 1 + 1e-6 and cy - bh / 2 >= -1e-6 and cy + bh / 2 <= 1 + 1e-6
            bad += not ok
            long_side.append(max(bw * W, bh * H))
            short_side.append(min(bw * W, bh * H))
    long_side, per_frame = np.array(long_side), np.array(per_frame)
    first = cv2.imread(str(DST / "field" / "images" / (labs[0].stem + ".jpg")))
    print(f"\n{len(labs)} frames ({first.shape[1]}x{first.shape[0]}), {len(long_side)} sac boxes, "
          f"{int((per_frame == 0).sum())} frames without any sac ({(per_frame == 0).mean():.0%})")
    print(f"labels outside the image or not normalised: {bad}")
    print(f"sac long side px: min {long_side.min():.1f}  5% {np.percentile(long_side, 5):.1f}  median {np.median(long_side):.1f}  "
          f"95% {np.percentile(long_side, 95):.1f}  max {long_side.max():.1f};  in 6-30 px: {((long_side >= 6) & (long_side <= 30)).mean():.0%}")
    print(f"sac short side px: min {min(short_side):.1f}  median {np.median(short_side):.1f}")
    edges = [4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 40, 60, 1e9]
    counts = [int(((long_side >= a) & (long_side < b)).sum()) for a, b in zip(edges, edges[1:])]
    print("\nsac box long side (px)")
    for a, b, n in zip(edges, edges[1:], counts):
        print(f"  {a:>3}-{'+' if b > 1e8 else b:<3} {n:6d} {bar(n, max(counts))}")
    edges = [0, 1, 3, 6, 11, 21, 41, 81, 10**9]
    counts = [int(((per_frame >= a) & (per_frame < b)).sum()) for a, b in zip(edges, edges[1:])]
    print("\nsacs per frame")
    for a, b, n in zip(edges, edges[1:], counts):
        name = "0" if b == 1 else (f"{a}+" if b > 10**8 else f"{a}-{b - 1}")
        print(f"  {name:>6} {n:6d} {bar(n, max(counts))}")
    listed = (DST / "train_field.txt").read_text().split()
    assert len(listed) == len(labs) and all((DST / l).exists() for l in listed), "train_field.txt does not match the frames"
    print(f"\ntrain_field.txt lists {len(listed)} frames, all present")
    return bad == 0


def preview(n=12):
    out = DST / "preview"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    labs = sorted((DST / "field" / "labels").glob("*.txt"))
    picks = [labs[i] for i in np.linspace(0, len(labs) - 1, n).astype(int)]
    crops = 0
    for p in picks:
        img = cv2.imread(str(DST / "field" / "images" / (p.stem + ".jpg")))
        boxes = []
        for l in p.read_text().splitlines():
            _, cx, cy, bw, bh = map(float, l.split())
            boxes.append((int((cx - bw / 2) * W), int((cy - bh / 2) * H), int(math.ceil((cx + bw / 2) * W)), int(math.ceil((cy + bh / 2) * H))))
        if boxes and crops < 2:  # full-resolution 1280x960 crop around the first sac, drawn with thin boxes
            crops += 1
            x = int(np.clip((boxes[0][0] + boxes[0][2]) // 2 - 640, 0, W - 1280))
            y = int(np.clip((boxes[0][1] + boxes[0][3]) // 2 - 480, 0, H - 960))
            crop = img[y:y + 960, x:x + 1280].copy()
            cv2.imwrite(str(out / f"{p.stem}_crop_plain.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            for a, b, c, d in boxes:
                cv2.rectangle(crop, (a - x - 2, b - y - 2), (c - x + 2, d - y + 2), (0, 0, 255), 1)
            cv2.imwrite(str(out / f"{p.stem}_crop_boxes.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for a, b, c, d in boxes:
            cv2.rectangle(img, (a - 4, b - 4), (c + 4, d + 4), (0, 0, 255), 3)
        small = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
        cv2.putText(small, f"{p.stem}: {len(boxes)} sacs", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.imwrite(str(out / f"{p.stem}_boxes.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"preview: {n} downscaled frames and {crops} full-resolution crops in {out}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-male", type=float, default=0.25, help="share of frames without any male plant")
    ap.add_argument("--check", action="store_true", help="only check the existing output")
    ap.add_argument("--preview", action="store_true", help="only re-render the preview pictures")
    args = ap.parse_args()
    if args.check or args.preview:
        if args.check:
            check()
        if args.preview:
            preview()
        return

    src = read_sources()
    print(f"sources: {len(src[0])} male photos, {len(src[1])} pollen-free train photos, {len(src[2])} negatives, {len(src[3])} backgrounds")
    assert all(src), "a source folder is empty (run scripts/collect_backgrounds.py first?)"
    if (DST / "field").exists():
        shutil.rmtree(DST / "field")
    (DST / "field" / "images").mkdir(parents=True)
    (DST / "field" / "labels").mkdir(parents=True)

    # exactly --no-male of the frames have no male plant; which ones is decided by the seed
    order = np.random.default_rng([args.seed, 10**6]).permutation(args.frames)
    no_male = set(order[: round(args.frames * args.no_male)].tolist())
    jobs = [(i, args.seed, i not in no_male) for i in range(args.frames)]
    done = kept = hidden = 0
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            results = ex.map(_work, jobs, chunksize=4)
            for _, n, drop, _ in results:
                done, kept, hidden = done + 1, kept + n, hidden + drop
                if done % 50 == 0:
                    print(f"{done}/{args.frames} frames, {kept} boxes", flush=True)
    else:
        for j in jobs:
            _, n, drop, _ = make_frame(j[0], j[1], src, j[2])
            done, kept, hidden = done + 1, kept + n, hidden + drop
            if done % 50 == 0:
                print(f"{done}/{args.frames} frames, {kept} boxes", flush=True)
    (DST / "train_field.txt").write_text("".join(f"./field/images/field_{i:05d}.jpg\n" for i in range(args.frames)))
    print(f"{done} frames written, {kept} boxes kept, {hidden} dropped because a later patch covered them")
    check()
    preview()


if __name__ == "__main__":
    main()
