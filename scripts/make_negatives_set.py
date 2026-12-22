"""Add the look-alike plant photos (negatives_web/) to "pollen detection v5" as no-pollen examples.

Four out of five photos go into training (copied to train/images as neg_*.jpg with no label
file, which tells the trainer "nothing to find here"). Every fifth photo is held back and
listed in negatives_web/held_out.txt so false alarms can be measured on photos the model
has never trained on. Writes train_negatives.txt and data_negatives.yaml in the v5 folder.

    python scripts/make_negatives_set.py
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NEG, DST = REPO / "negatives_web", REPO / "pollen detection v5"

photos = sorted(NEG.glob("*.jpg"))
train, held = [], []
for i, p in enumerate(photos):
    (held if i % 5 == 0 else train).append(p)

lines = (DST / "train_distance.txt").read_text().split()
for p in train:
    name = f"neg_{p.name}"
    shutil.copyfile(p, DST / "train" / "images" / name)
    lines.append(f"./train/images/{name}")
(DST / "train_negatives.txt").write_text("\n".join(lines) + "\n")
(NEG / "held_out.txt").write_text("\n".join(p.name for p in held) + "\n")
(DST / "data_negatives.yaml").write_text(
    "# For Ultralytics (YOLO11): paths are relative to this file.\n"
    "# data_distance.yaml plus look-alike plant photos as extra no-pollen examples (scripts/make_negatives_set.py).\n"
    "train: train_negatives.txt\nval: valid/images\ntest: test/images\n\nnc: 1\nnames: ['pollen']\n")
print(f"{len(train)} negatives added to training, {len(held)} held out, {len(lines)} training photos in total")
