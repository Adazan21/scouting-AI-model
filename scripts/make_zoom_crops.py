"""Add 2x-enlarged crops to the training list, so the model also works on photos enlarged before detection.

Small sacs on whole-plant photos are found far more often when the photo is enlarged 2-3x first,
but look-alike plants then raise more false alarms because no enlarged look-alikes were trained on.
For every web positive (tile or whole photo) one 640 px crop round a random sac, and for a sample of
the negatives one random 640 px crop, each enlarged to 1280 px.
Reads "pollen detection v6/train_all_tiled.txt", writes "pollen detection v6/zoom/{images,labels}" and
train_all_zoom.txt.   .venv-rocm\\Scripts\\python.exe scripts\\make_zoom_crops.py
"""
import random, shutil
from pathlib import Path
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
V6 = REPO / "pollen detection v6"
CROP, OUT, NEG_SHARE = 640, 1280, 0.5


def label_of(p):
    s = str(p).replace("\\", "/")
    i = s.rfind("/images/")
    return Path(s[:i] + "/labels/" + s[i + 8:]).with_suffix(".txt")


def main():
    random.seed(1)
    oi, ol = V6 / "zoom" / "images", V6 / "zoom" / "labels"
    shutil.rmtree(V6 / "zoom", ignore_errors=True)
    oi.mkdir(parents=True), ol.mkdir(parents=True)
    lines = [l.strip() for l in open(V6 / "train_all_tiled.txt") if l.strip()]
    new, npos, nneg, nbox = list(lines), 0, 0, 0
    for k, line in enumerate(lines):
        low = line.lower()
        is_webpos = "web_tiles" in low or "web_cannabis" in low
        is_neg = any(t in low for t in ("neg2", "negatives", "web_cannabis"))
        if not (is_webpos or is_neg):
            continue
        p = Path(line) if Path(line).is_absolute() else V6 / line
        lab = label_of(p)
        rows = [r.split() for r in lab.read_text().split("\n") if len(r.split()) >= 5] if lab.exists() else []
        if not rows and (not is_neg or random.random() > NEG_SHARE):
            continue
        if rows and not is_webpos:
            continue
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        W, H = im.size
        cw, ch = min(CROP, W), min(CROP, H)
        boxes = [((float(r[1]) - float(r[3]) / 2) * W, (float(r[2]) - float(r[4]) / 2) * H,
                  (float(r[1]) + float(r[3]) / 2) * W, (float(r[2]) + float(r[4]) / 2) * H) for r in rows]
        if boxes:
            b = random.choice(boxes)
            x0 = int(min(max((b[0] + b[2]) / 2 - random.uniform(0.2, 0.8) * cw, 0), W - cw))
            y0 = int(min(max((b[1] + b[3]) / 2 - random.uniform(0.2, 0.8) * ch, 0), H - ch))
        else:
            x0, y0 = random.randint(0, W - cw), random.randint(0, H - ch)
        out = []
        for x1, y1, x2, y2 in boxes:
            a, bb, c, d = max(x1, x0), max(y1, y0), min(x2, x0 + cw), min(y2, y0 + ch)
            if c > a and d > bb and (c - a) * (d - bb) >= 0.5 * (x2 - x1) * (y2 - y1):
                out.append("0 %.6f %.6f %.6f %.6f" % (((a + c) / 2 - x0) / cw, ((bb + d) / 2 - y0) / ch, (c - a) / cw, (d - bb) / ch))
        name = f"z{k:05d}_{p.stem[:60]}"
        s = OUT / max(cw, ch)
        im.crop((x0, y0, x0 + cw, y0 + ch)).resize((round(cw * s), round(ch * s)), Image.BICUBIC).save(oi / f"{name}.jpg", quality=90)
        (ol / f"{name}.txt").write_text("\n".join(out))
        new.append(f"./zoom/images/{name}.jpg")
        nbox += len(out); npos += bool(out); nneg += not out
    (V6 / "train_all_zoom.txt").write_text("\n".join(new) + "\n")
    print(f"zoom crops: {npos} with sacs ({nbox} boxes), {nneg} empty; list {len(lines)} -> {len(new)}")


if __name__ == "__main__":
    main()
