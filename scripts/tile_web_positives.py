"""Cut the web cannabis training positives into native-resolution 1280 px tiles.

Training shrinks every photo to 1280 px, while detection runs on 1280 px tiles at native
resolution, so sacs on large web photos were trained much smaller than they are detected.
Reads the web positives listed in "pollen detection v6/train_all.txt", writes
"pollen detection v6/web_tiles/{images,labels}" and train_all_tiled.txt (the same list with
each large positive replaced by its tiles). Photos whose long side is <= 1400 px stay whole.
    .venv-rocm\\Scripts\\python.exe scripts\\tile_web_positives.py
"""
import random, shutil
from pathlib import Path
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
V6 = REPO / "pollen detection v6"
TILE, OVERLAP, KEEP_WHOLE, EMPTY_KEEP = 1280, 0.2, 1400, 0.25


def starts(n):
    if n <= TILE:
        return [0]
    step = int(TILE * (1 - OVERLAP))
    s = list(range(0, n - TILE, step)) + [n - TILE]
    return sorted(set(s))


def main():
    random.seed(0)
    out_i, out_l = V6 / "web_tiles" / "images", V6 / "web_tiles" / "labels"
    shutil.rmtree(V6 / "web_tiles", ignore_errors=True)
    out_i.mkdir(parents=True), out_l.mkdir(parents=True)
    lines = [l.strip() for l in open(V6 / "train_all.txt") if l.strip()]
    new, n_photos, n_tiles, n_boxes = [], 0, 0, 0
    for line in lines:
        p = (V6 / line) if not Path(line).is_absolute() else Path(line)
        lab = Path(str(p).replace("images", "labels")).with_suffix(".txt") if "web_cannabis" in line else None
        if lab is None or not lab.exists() or lab.stat().st_size == 0:
            new.append(line); continue
        im = Image.open(p).convert("RGB"); W, H = im.size
        if max(W, H) <= KEEP_WHOLE:
            new.append(line); continue
        boxes = []
        for r in lab.read_text().split("\n"):
            v = r.split()
            if len(v) >= 5:
                cx, cy, w, h = (float(x) for x in v[1:5])
                boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        n_photos += 1
        for y0 in starts(H):
            for x0 in starts(W):
                tw, th = min(TILE, W), min(TILE, H)
                rows = []
                for x1, y1, x2, y2 in boxes:
                    a, b, c, d = max(x1, x0), max(y1, y0), min(x2, x0 + tw), min(y2, y0 + th)
                    if c <= a or d <= b:
                        continue
                    if (c - a) * (d - b) < 0.5 * (x2 - x1) * (y2 - y1):
                        continue
                    rows.append("0 %.6f %.6f %.6f %.6f" % (((a + c) / 2 - x0) / tw, ((b + d) / 2 - y0) / th, (c - a) / tw, (d - b) / th))
                if not rows and random.random() > EMPTY_KEEP:
                    continue
                name = f"{p.stem}_t{y0}_{x0}"
                im.crop((x0, y0, x0 + tw, y0 + th)).save(out_i / f"{name}.jpg", quality=92)
                (out_l / f"{name}.txt").write_text("\n".join(rows))
                new.append(f"./web_tiles/images/{name}.jpg"); n_tiles += 1; n_boxes += len(rows)
    (V6 / "train_all_tiled.txt").write_text("\n".join(new) + "\n")
    print(f"{n_photos} large web positives -> {n_tiles} tiles, {n_boxes} boxes; list {len(lines)} -> {len(new)} images")


if __name__ == "__main__":
    main()
