"""Cut the simulated drone-field frames into native-resolution 1280 px training tiles.

The trainer resizes every image to 1280 px on its long side, so a 3840 px field frame would be
shrunk three times and its 6-30 px sacs would vanish. Inference (server/tiling.py) never does
that: it runs the model on overlapping 1280 x 1280 tiles at full detail. This script gives
training the same view.

Per frame:
  - every tile of the inference grid (20 % overlap) that holds at least one sac is a candidate;
    at most --max-tiles (3) are taken, chosen greedily to cover the most distinct sacs
  - with probability --empty-prob (0.35) one random sac-free tile is added
  - a frame without sacs gives one random tile
  - the tile origin is jittered by up to --jitter (150) px and clamped to the frame
Labels:
  - a box is kept (clipped to the tile) when at least 60 % of its area is inside the tile
  - a box 20-60 % inside is ambiguous: its visible part is filled with grey (114), no label
  - a kept box whose short side is under 4 px, or whose long side is under --min-box (6) px,
    is dropped and greyed out as well, so it does not stay behind as an unlabelled sac
  - grey never covers the pixels of a box that is kept

Reads   pollen detection v6/field/images + labels (never changed)
Writes  pollen detection v6/field_tiles/{images,labels,report.md}, train_field_tiles.txt,
        field_tiles_preview/ (12 tiles with boxes, each with a sheet of enlarged box crops)

    .venv-rocm\\Scripts\\python.exe scripts\\tile_field_set.py [--min-box 6] [--workers 4]

CPU only (Pillow + numpy), deterministic for a given --seed.
"""
import argparse
import random
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
V6 = REPO / "pollen detection v6"
SRC, OUT, PREVIEW, LIST = V6 / "field", V6 / "field_tiles", V6 / "field_tiles_preview", V6 / "train_field_tiles.txt"
TILE, OVERLAP, GREY = 1280, 0.2, 114
KEEP_FRAC, AMBIG_FRAC, MIN_SHORT = 0.6, 0.2, 4.0
BINS = [(0, 6), (6, 8), (8, 10), (10, 12), (12, 16), (16, 24), (24, 32), (32, 48), (48, 10 ** 9)]


def tile_starts(length, tile, overlap):
    """Same tile origins as server/tiling.py (kept in step by hand: that module imports torch)."""
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


def read_boxes(path, w, h):
    """YOLO label file -> list of pixel boxes (x1, y1, x2, y2)."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in p[1:])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def inside(box, x0, y0, tw, th):
    """(fraction of the box's area inside the tile, box clipped to the tile in tile pixels)."""
    x1, y1, x2, y2 = max(box[0], x0), max(box[1], y0), min(box[2], x0 + tw), min(box[3], y0 + th)
    area = (box[2] - box[0]) * (box[3] - box[1])
    if x2 <= x1 or y2 <= y1 or area <= 0:
        return 0.0, None
    return (x2 - x1) * (y2 - y1) / area, (x1 - x0, y1 - y0, x2 - x0, y2 - y0)


def classify(boxes, x0, y0, tw, th, min_box):
    """Split a frame's boxes for one tile into kept boxes and regions to grey out (tile pixels)."""
    keep, grey, why = [], [], Counter()
    for b in boxes:
        frac, c = inside(b, x0, y0, tw, th)
        if frac < AMBIG_FRAC:
            continue
        if frac < KEEP_FRAC:
            grey.append(c)
            why["cut by the tile edge (20-60 % inside)"] += 1
        elif min(c[2] - c[0], c[3] - c[1]) < MIN_SHORT:
            grey.append(c)
            why[f"short side under {MIN_SHORT:g} px"] += 1
        elif max(c[2] - c[0], c[3] - c[1]) < min_box:
            grey.append(c)
            why["long side under --min-box"] += 1
        else:
            keep.append(c)
    return keep, grey, why


def choose_tiles(boxes, w, h, rng, args):
    """Tile origins for one frame: [(x0, y0, kind)]."""
    tw, th = min(TILE, w), min(TILE, h)

    def rand_origin():
        return rng.randint(0, w - tw), rng.randint(0, h - th)

    if not boxes:
        return [(*rand_origin(), "empty_frame")]
    cover = {}
    for y in tile_starts(h, TILE, OVERLAP):
        for x in tile_starts(w, TILE, OVERLAP):
            got = {i for i, b in enumerate(boxes) if inside(b, x, y, tw, th)[0] >= KEEP_FRAC}
            if got:
                cover[(x, y)] = got
    picked, done = [], set()
    while cover and len(picked) < args.max_tiles:
        # most sacs not covered yet; ties: most sacs in total, then grid order
        best = max(sorted(cover), key=lambda k: (len(cover[k] - done), len(cover[k])))
        picked.append(best)
        done |= cover.pop(best)
    out = []
    for x, y in picked:
        jx, jy = rng.randint(-args.jitter, args.jitter), rng.randint(-args.jitter, args.jitter)
        out.append((min(max(x + jx, 0), w - tw), min(max(y + jy, 0), h - th), "sacs"))
    if rng.random() < args.empty_prob:
        for _ in range(40):                      # a tile that no sac touches at all
            x, y = rand_origin()
            if all(inside(b, x, y, tw, th)[0] == 0 for b in boxes):
                out.append((x, y, "sac_free"))
                break
    return out


def work(job):
    """One frame -> its tiles on disk. Returns a list of per-tile records."""
    idx, name, args = job
    rng = random.Random(args.seed * 1_000_003 + idx)
    img_path = SRC / "images" / name
    with Image.open(img_path) as im:
        w, h = im.size
        boxes = read_boxes(SRC / "labels" / (Path(name).stem + ".txt"), w, h)
        tiles = choose_tiles(boxes, w, h, rng, args)
        frame = np.asarray(im.convert("RGB"))
    tw, th = min(TILE, w), min(TILE, h)
    records = []
    for t, (x0, y0, kind) in enumerate(tiles):
        keep, grey, why = classify(boxes, x0, y0, tw, th, args.min_box)
        tile = frame[y0:y0 + th, x0:x0 + tw].copy()
        if grey:
            orig = tile.copy()
            for x1, y1, x2, y2 in grey:
                tile[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = GREY
            for x1, y1, x2, y2 in keep:          # a kept sac is never painted over
                ys, xs = slice(int(np.floor(y1)), int(np.ceil(y2))), slice(int(np.floor(x1)), int(np.ceil(x2)))
                tile[ys, xs] = orig[ys, xs]
        stem = f"{Path(name).stem}_t{t}"
        Image.fromarray(tile).save(OUT / "images" / f"{stem}.jpg", quality=90)
        (OUT / "labels" / f"{stem}.txt").write_text("".join(
            f"0 {(x1 + x2) / 2 / tw:.6f} {(y1 + y2) / 2 / th:.6f} {(x2 - x1) / tw:.6f} {(y2 - y1) / th:.6f}\n"
            for x1, y1, x2, y2 in keep))
        records.append({"stem": stem, "kind": kind, "origin": (x0, y0), "boxes": keep, "grey": dict(why)})
    return records


def render_preview(records, n=12, zoom_boxes=12):
    """n tiles with their boxes drawn, plus a sheet of enlarged box crops for each."""
    if PREVIEW.exists():
        shutil.rmtree(PREVIEW)
    PREVIEW.mkdir(parents=True)
    with_sacs = [r for r in records if r["boxes"]]
    if not with_sacs:
        return
    step = max(1, len(with_sacs) // n)
    for r in with_sacs[::step][:n]:
        im = Image.open(OUT / "images" / f"{r['stem']}.jpg").convert("RGB")
        boxed = im.copy()
        d = ImageDraw.Draw(boxed)
        for x1, y1, x2, y2 in r["boxes"]:        # outline sits 3 px outside so the sac stays visible
            d.rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline=(255, 235, 0), width=1)
        boxed.save(PREVIEW / f"{r['stem']}_boxes.jpg", quality=92)
        cell, cols = 200, 4
        pick = r["boxes"][::max(1, len(r["boxes"]) // zoom_boxes)][:zoom_boxes]
        rows = (len(pick) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 16)), (30, 30, 30))
        sd = ImageDraw.Draw(sheet)
        for i, (x1, y1, x2, y2) in enumerate(pick):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half = max(x2 - x1, y2 - y1) * 1.5 + 4      # context: three box widths
            crop = im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((cell, cell), Image.BICUBIC)
            s = cell / (2 * int(half)) if int(half) else 1
            ox, oy = (i % cols) * cell, (i // cols) * (cell + 16)
            sheet.paste(crop, (ox, oy))
            bx, by = int(cx - half), int(cy - half)
            sd.rectangle((ox + (x1 - bx) * s - 2, oy + (y1 - by) * s - 2, ox + (x2 - bx) * s + 2, oy + (y2 - by) * s + 2), outline=(255, 235, 0))
            sd.text((ox + 3, oy + cell + 2), f"#{i} {x2 - x1:.0f}x{y2 - y1:.0f} px  x{s:.1f}", fill=(255, 255, 255))
        sheet.save(PREVIEW / f"{r['stem']}_zoom.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--min-box", type=float, default=6.0, help="drop (and grey out) boxes whose long side is under this many pixels")
    ap.add_argument("--max-tiles", type=int, default=3, help="most sac tiles taken from one frame")
    ap.add_argument("--empty-prob", type=float, default=0.35, help="chance of one extra sac-free tile per frame with sacs")
    ap.add_argument("--jitter", type=int, default=150, help="largest random shift of a tile origin, pixels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (for a quick test)")
    args = ap.parse_args()

    names = sorted(p.name for p in (SRC / "images").glob("field_*.jpg"))
    if args.limit:
        names = names[:args.limit]
    if not names:
        raise SystemExit(f"no frames found in {SRC / 'images'}")
    for d in ("images", "labels"):               # our own output: rebuilt from scratch
        if (OUT / d).exists():
            shutil.rmtree(OUT / d)
        (OUT / d).mkdir(parents=True)

    jobs = [(i, n, args) for i, n in enumerate(names)]
    records = []
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            for i, recs in enumerate(ex.map(work, jobs, chunksize=8)):   # map keeps frame order
                records += recs
                if (i + 1) % 250 == 0:
                    print(f"{i + 1}/{len(names)} frames", flush=True)
    else:
        for j in jobs:
            records += work(j)

    listed = [r["stem"] for r in records]        # shuffled, so that a cap (build_v6.py --field-tiles N) takes
    random.Random(args.seed).shuffle(listed)     # a random sample of all frames, not the first few hundred
    LIST.write_text("".join(f"./field_tiles/images/{s}.jpg\n" for s in listed), encoding="utf-8")

    kinds, grey, hist = Counter(r["kind"] for r in records), Counter(), Counter()
    sizes = []
    for r in records:
        grey.update(r["grey"])
        for x1, y1, x2, y2 in r["boxes"]:
            long_side = max(x2 - x1, y2 - y1)
            sizes.append(long_side)
            hist[next(i for i, (a, b) in enumerate(BINS) if a <= long_side < b)] += 1
    n_sacs = sum(1 for r in records if r["boxes"])
    per_frame = Counter(r["stem"].rsplit("_t", 1)[0] for r in records)
    R = ["# field_tiles: native-resolution 1280 px tiles of the simulated drone-field frames", "",
         f"Built by `scripts/tile_field_set.py --min-box {args.min_box:g} --max-tiles {args.max_tiles} "
         f"--empty-prob {args.empty_prob:g} --jitter {args.jitter} --seed {args.seed}` from {len(names)} frames.", "",
         "| | count |", "|---|---:|",
         f"| tiles | {len(records)} |",
         f"| tiles with sacs | {n_sacs} |",
         f"| empty tiles | {len(records) - n_sacs} |",
         f"| boxes | {len(sizes)} |",
         f"| boxes per tile with sacs (mean) | {len(sizes) / max(1, n_sacs):.1f} |",
         f"| tiles per frame (mean / max) | {len(records) / len(names):.2f} / {max(per_frame.values())} |", "",
         "Tiles by how they were chosen: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + ".", "",
         "Sacs greyed out instead of labelled: " + (", ".join(f"{v} {k}" for k, v in grey.most_common()) or "none") + ".", "",
         "## Box sizes (long side, tile pixels)", "", "| long side | boxes | share |", "|---|---:|---:|"]
    for i, (a, b) in enumerate(BINS):
        R.append(f"| {a}-{b} px | {hist[i]} | {100 * hist[i] / max(1, len(sizes)):.1f} % |" if b < 10 ** 9
                 else f"| {a}+ px | {hist[i]} | {100 * hist[i] / max(1, len(sizes)):.1f} % |")
    if sizes:
        q = np.percentile(sizes, [0, 5, 25, 50, 75, 95, 100])
        R += ["", "Long side percentiles (min, 5, 25, 50, 75, 95, max): " + ", ".join(f"{v:.1f}" for v in q) + " px."]
    (OUT / "report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print("\n".join(R))

    render_preview(records)
    print(f"\n{len(records)} tiles -> {OUT}\nlist -> {LIST}\npreview -> {PREVIEW}")


if __name__ == "__main__":
    sys.exit(main())
