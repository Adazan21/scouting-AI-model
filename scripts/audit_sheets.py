"""Label audit, step 3: draw the candidates as review sheets for checking by eye.

Reads label_audit/candidates.csv (audit_candidates.py) and writes label_audit/sheets/
<kind>_NNN.jpg: 12 crops per sheet (4 x 3, 1600 x 1248). Each crop is centred on the
candidate box with about one box-size of surroundings on every side, enlarged so the box
is at least ~130 px. Thin outlines, drawn just outside the box so the object stays visible:

  red     the candidate of a "missing" sheet (a model detection with no label)
  yellow  the candidate of a "suspect" or "loose" sheet (an existing label)
  magenta on "loose" sheets, the model's box for the same object
  green   other existing labels

The id is printed under each crop. label_audit/sheets.csv maps sheet -> ids (row by row,
left to right). Nothing in the dataset is changed.

    .venv-rocm\\Scripts\\python.exe scripts\\audit_sheets.py
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "pollen detection v5"
OUT = REPO / "label_audit"
COLS, ROWS, CW, CH, CAP = 4, 3, 400, 380, 36
RED, YELLOW, MAGENTA, GREEN = (0, 0, 255), (0, 255, 255), (255, 0, 255), (0, 220, 0)


def read_labels(path, w, h):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def cell(img, labels, r, margin, min_view):
    box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
    pbox = tuple(float(r[k]) for k in ("px1", "py1", "px2", "py2")) if r["px1"] else None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1])
    if pbox:
        side = max(side, pbox[2] - pbox[0], pbox[3] - pbox[1])
    view = max(side * margin, min_view)          # source pixels shown across the cell width
    s = CW / view
    # affine map: source (cx, cy) -> cell centre; outside the photo stays grey
    M = np.float32([[s, 0, CW / 2 - cx * s], [0, s, CH / 2 - cy * s]])
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    out = cv2.warpAffine(img, M, (CW, CH), flags=interp, borderValue=(70, 70, 70))

    def draw(b, color, grow):
        p1 = (int(round(b[0] * s + M[0, 2])) - grow, int(round(b[1] * s + M[1, 2])) - grow)
        p2 = (int(round(b[2] * s + M[0, 2])) + grow, int(round(b[3] * s + M[1, 2])) + grow)
        cv2.rectangle(out, p1, p2, color, 1, cv2.LINE_AA)

    for l in labels:
        if max(abs(p - q) for p, q in zip(l, box)) > 1.5:
            draw(l, GREEN, 1)
    if r["kind"] == "missing":
        draw(box, RED, 2)
    else:
        draw(box, YELLOW, 2)
        if pbox:
            draw(pbox, MAGENTA, 2)
    cap = np.zeros((CAP, CW, 3), np.uint8)
    cv2.putText(cap, r["id"], (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    info = f"{r['split']}  {box[2] - box[0]:.0f}x{box[3] - box[1]:.0f}px"
    if r["kind"] != "suspect":
        info = f"conf {float(r['conf']):.2f}  " + info
    cv2.putText(cap, info, (125, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    out = np.vstack([out, cap])
    cv2.rectangle(out, (0, 0), (CW - 1, CH + CAP - 1), (0, 0, 0), 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--margin", type=float, default=3.0, help="crop width as a multiple of the box size")
    p.add_argument("--min-view", type=float, default=96, help="never show fewer source pixels than this across a crop")
    p.add_argument("--limit", type=int, default=0, help="only the first N candidates of each kind (for a quick look)")
    args = p.parse_args()
    sheets_dir = OUT / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for f in sheets_dir.glob("*.jpg"):
        f.unlink()

    rows = list(csv.DictReader(open(OUT / "candidates.csv")))
    index = []
    for kind in ("missing", "suspect", "loose"):
        todo = [r for r in rows if r["kind"] == kind]
        if args.limit:
            todo = todo[: args.limit]
        per = COLS * ROWS
        for n in range(0, len(todo), per):
            sheet = np.full((ROWS * (CH + CAP), COLS * CW, 3), 25, np.uint8)
            chunk = todo[n : n + per]
            for j, r in enumerate(chunk):
                img = cv2.imread(str(DS / r["image"]))        # one photo in memory at a time
                h, w = img.shape[:2]
                labels = read_labels(DS / r["split"] / "labels" / (Path(r["image"]).stem + ".txt"), w, h)
                y, x = (j // COLS) * (CH + CAP), (j % COLS) * CW
                sheet[y : y + CH + CAP, x : x + CW] = cell(img, labels, r, args.margin, args.min_view)
            name = f"{kind}_{n // per + 1:03d}.jpg"
            cv2.imwrite(str(sheets_dir / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            index.append([name, kind, len(chunk), " ".join(r["id"] for r in chunk)])
        print(kind, len(todo), "candidates,", -(-len(todo) // per), "sheets")
    with open(OUT / "sheets.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sheet", "kind", "n", "ids"])
        wr.writerows(index)


if __name__ == "__main__":
    main()
