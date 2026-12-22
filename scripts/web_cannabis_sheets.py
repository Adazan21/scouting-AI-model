"""Build review images for the pre-labelled web cannabis photos.

The boxes are machine guesses from two models: predictions.jsonl (current model, "C") and
predictions_far.jsonl (earlier "far" model, "F"). Per photo the two box lists are merged:
boxes overlapping with IoU >= 0.5 are reduced to the more confident one, and each kept box
records which model(s) produced it ("C", "F" or "C+F").

For every photo:
  review/<photo_id>.jpg        the photo (long side at most 1600 px) with every predicted box
                               drawn thin and numbered, and pixel rulers (review-image
                               coordinates of the photo) on the top and left edge.
                               Colour = confidence band:
                               magenta >= 0.5, yellow 0.3-0.5, cyan 0.15-0.3.
  review/<photo_id>_crops1.jpg, _crops2.jpg, ...
                               only when there are boxes: each box enlarged from the
                               full-size photo with some surroundings, same numbers,
                               35 boxes per page.
  review/manifest.csv          one row per photo with the numbered box list
                               (pixel xyxy in the ORIGINAL photo, confidence, model).
  review/batches/batch_XXX.csv the manifest split into batches of 20 photos.

Box number 1 is the most confident box. Photos without predictions still get a review image.

    python scripts/web_cannabis_sheets.py
"""
import csv
import json
import shutil
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web_cannabis"
REVIEW = OUT / "review"
LONG_SIDE = 1600
BATCH = 20
CELL = 220          # size of one enlarged crop
RULER = 30          # width of the coordinate rulers on the top and left edge
PER_PAGE = 35       # boxes per crops page (7 x 5)
BANDS = [(0.5, (255, 0, 255), "magenta >=0.5"), (0.3, (255, 235, 0), "yellow 0.3-0.5"), (0.0, (0, 255, 255), "cyan 0.15-0.3")]
FIELDS = ["photo_id", "file", "crops_file", "tier", "orig_width", "orig_height", "review_scale",
          "n_boxes", "n_conf_ge_0.5", "n_conf_ge_0.3", "n_current_model", "n_far_model", "boxes"]
MERGE_IOU = 0.5


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def merge(cur, far):
    """Greedy NMS over both models' boxes. Returns boxes, confs, models (most confident first)."""
    items = [(c, b, "C") for b, c in zip(cur["boxes"], cur["confs"])] if cur else []
    items += [(c, b, "F") for b, c in zip(far["boxes"], far["confs"])] if far else []
    items.sort(key=lambda t: -t[0])
    kept = []  # [conf, box, set of models]
    for c, b, m in items:
        for k in kept:
            if iou(b, k[1]) >= MERGE_IOU:
                k[2].add(m)
                break
        else:
            kept.append([c, b, {m}])
    return [k[1] for k in kept], [k[0] for k in kept], ["+".join(sorted(k[2])) for k in kept]


def load(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {p["photo_id"]: p for p in (json.loads(line) for line in f if line.strip())}


def font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def colour(conf):
    return next(c for lo, c, _ in BANDS if conf >= lo)


def label(draw, x, y, text, col, f, bounds):
    """Number on a dark tag with a coloured outline, kept inside the picture."""
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    w, h = r - l + 4, b - t + 4
    x = max(0, min(x, bounds[0] - w))
    y = max(0, min(y, bounds[1] - h))
    draw.rectangle([x, y, x + w, y + h], fill=(0, 0, 0), outline=col)
    draw.text((x + 2 - l, y + 2 - t), text, fill=col, font=f)


def review_image(img, boxes, confs, photo_id, tier):
    w0, h0 = img.size
    scale = min(1.0, LONG_SIDE / max(w0, h0))
    small = img.resize((round(w0 * scale), round(h0 * scale)), Image.LANCZOS) if scale < 1 else img.copy()
    draw = ImageDraw.Draw(small)
    f = font(13)
    # weakest first so the confident boxes and their numbers end up on top
    for n in range(len(boxes), 0, -1):
        x1, y1, x2, y2 = [v * scale for v in boxes[n - 1]]
        col = colour(confs[n - 1])
        draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=(0, 0, 0), width=1)
        draw.rectangle([x1, y1, x2, y2], outline=col, width=1)
    for n in range(len(boxes), 0, -1):
        x1, y1, x2, y2 = [v * scale for v in boxes[n - 1]]
        label(draw, x1, y1 - 17, str(n), colour(confs[n - 1]), f, small.size)
    # caption strip under the photo
    strip = Image.new("RGB", (small.width, 26), (20, 20, 20))
    d = ImageDraw.Draw(strip)
    f2 = font(15)
    text = f"{photo_id}   tier: {tier}   boxes: {len(boxes)}   "
    d.text((6, 4), text, fill=(255, 255, 255), font=f2)
    x = 6 + d.textlength(text, font=f2)
    for _, col, name in BANDS:
        d.text((x, 4), name, fill=col, font=f2)
        x += d.textlength(name, font=f2) + 18
    # rulers on the top and left edge: review-image pixel coordinates of the photo, tick every 100 px
    sheet = Image.new("RGB", (small.width + RULER, small.height + RULER + 26), (20, 20, 20))
    sheet.paste(small, (RULER, RULER))
    sheet.paste(strip, (RULER, RULER + small.height))
    d = ImageDraw.Draw(sheet)
    f3 = font(11)
    for x in range(0, small.width, 100):
        d.line([RULER + x, RULER - 6, RULER + x, RULER - 1], fill=(255, 255, 255))
        d.text((RULER + x + 2, 2), str(x), fill=(255, 255, 255), font=f3)
    for y in range(0, small.height, 100):
        d.line([RULER - 6, RULER + y, RULER - 1, RULER + y], fill=(255, 255, 255))
        d.text((1, RULER + y + 2), str(y), fill=(255, 255, 255), font=f3)
    return sheet, scale


def crops_sheet(img, boxes, confs, models, first):
    """One page of enlarged boxes, starting at box index `first` (0-based)."""
    n_show = min(len(boxes) - first, PER_PAGE)
    cols = min(n_show, 7)
    rows = (n_show + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (CELL + 4) + 4, rows * (CELL + 26) + 4), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    f = font(15)
    for j in range(n_show):
        i = first + j
        x1, y1, x2, y2 = boxes[i]
        side = max(x2 - x1, y2 - y1) * 3  # the box plus one box-width of surroundings on each side
        side = max(side, 96)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        region = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
        crop = img.crop(region).resize((CELL, CELL), Image.LANCZOS)  # outside the photo is black
        k = CELL / side
        d = ImageDraw.Draw(crop)
        col = colour(confs[i])
        bx = [(x1 - region[0]) * k, (y1 - region[1]) * k, (x2 - region[0]) * k, (y2 - region[1]) * k]
        d.rectangle(bx, outline=col, width=1)
        ox, oy = 4 + (j % cols) * (CELL + 4), 4 + (j // cols) * (CELL + 26)
        sheet.paste(crop, (ox, oy + 22))
        draw.text((ox + 2, oy + 2), f"#{i + 1}  {confs[i]:.2f}  {models[i]}", fill=col, font=f)
    return sheet


def main():
    tiers = {}
    with open(OUT / "sources.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tiers[r["photo_id"]] = r["tier"]
    cur, far = load(OUT / "predictions.jsonl"), load(OUT / "predictions_far.jsonl")
    preds = []
    for pid in tiers:  # sources.csv order
        if pid not in cur and pid not in far:
            continue
        if pid not in cur or pid not in far:
            print("warning: only one model's predictions for", pid)
        boxes, confs, models = merge(cur.get(pid), far.get(pid))
        preds.append({"photo_id": pid, "file": (cur.get(pid) or far.get(pid))["file"],
                      "boxes": boxes, "confs": confs, "models": models})
    REVIEW.mkdir(parents=True, exist_ok=True)
    for old in REVIEW.glob("*_crops*.jpg"):  # pages from an earlier run
        old.unlink()
    manifest = []
    for i, p in enumerate(preds, 1):
        bgr = cv2.imread(str(OUT / "images" / p["file"]), cv2.IMREAD_COLOR)  # same loader as the pre-labelling
        if bgr is None:
            print("unreadable", p["file"])
            continue
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        boxes, confs, models = p["boxes"], p["confs"], p["models"]
        tier = tiers[p["photo_id"]]
        sheet, scale = review_image(img, boxes, confs, p["photo_id"], tier)
        name = p["photo_id"] + ".jpg"
        sheet.save(REVIEW / name, quality=88)
        crop_names = []
        for page, first in enumerate(range(0, len(boxes), PER_PAGE), 1):
            crop_names.append(f"{p['photo_id']}_crops{page}.jpg")
            crops_sheet(img, boxes, confs, models, first).save(REVIEW / crop_names[-1], quality=88)
        crops_name = ";".join(crop_names)
        manifest.append({
            "photo_id": p["photo_id"], "file": name, "crops_file": crops_name, "tier": tier,
            "orig_width": img.width, "orig_height": img.height, "review_scale": round(scale, 4),
            "n_boxes": len(boxes), "n_conf_ge_0.5": sum(c >= 0.5 for c in confs),
            "n_conf_ge_0.3": sum(c >= 0.3 for c in confs),
            "n_current_model": sum("C" in m for m in models), "n_far_model": sum("F" in m for m in models),
            "boxes": json.dumps([{"n": n + 1, "xyxy": [round(v) for v in b], "conf": round(c, 3), "model": m}
                                 for n, (b, c, m) in enumerate(zip(boxes, confs, models))])})
        if i % 100 == 0:
            print(i, "/", len(preds), flush=True)

    def write(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader(); w.writerows(rows)

    write(REVIEW / "manifest.csv", manifest)
    batches = REVIEW / "batches"
    if batches.exists():
        shutil.rmtree(batches)
    batches.mkdir()
    n_batches = 0
    for start in range(0, len(manifest), BATCH):
        n_batches += 1
        write(batches / f"batch_{n_batches:03d}.csv", manifest[start:start + BATCH])
    print(len(manifest), "photos,", n_batches, "batches")
    print("photos with a box >= 0.5:", sum(m["n_conf_ge_0.5"] > 0 for m in manifest),
          " >= 0.3:", sum(m["n_conf_ge_0.3"] > 0 for m in manifest),
          " any box:", sum(m["n_boxes"] > 0 for m in manifest),
          " any current-model box:", sum(m["n_current_model"] > 0 for m in manifest),
          " any far-model box:", sum(m["n_far_model"] > 0 for m in manifest))


if __name__ == "__main__":
    main()
