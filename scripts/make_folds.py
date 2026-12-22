"""Split every labeled photo into 3 folds for label checking.

Each fold model trains on two thirds of the labeled photos and is then used to check the
remaining third, so every photo is checked by a model that never saw it (a model trained on
a photo learns its missing labels as "not pollen" and cannot find them again).

    py scripts\\make_folds.py
"""
import random
from pathlib import Path

DS = Path(__file__).resolve().parent.parent / "pollen detection v3 repaired"
K = 3

labeled, bg_train, bg_valid = [], [], []
for split in ("train", "valid", "test"):
    for img in sorted((DS / split / "images").iterdir()):
        lab = DS / split / "labels" / (img.stem + ".txt")
        rel = f"./{split}/images/{img.name}"
        if lab.exists() and lab.stat().st_size > 0:
            labeled.append(rel)
        elif split == "train":
            bg_train.append(rel)
        elif split == "valid":
            bg_valid.append(rel)

rng = random.Random(0)
rng.shuffle(labeled)
bg_t = rng.sample(bg_train, 600)
bg_v = rng.sample(bg_valid, 100)
for k in range(K):
    held = labeled[k::K]
    rest = [x for x in labeled if x not in set(held)]
    (DS / f"fold{k}_train.txt").write_text("\n".join(rest + bg_t) + "\n")
    (DS / f"fold{k}_val.txt").write_text("\n".join(held + bg_v) + "\n")
    (DS / f"fold{k}_held.txt").write_text("\n".join(held) + "\n")
    (DS / f"data_fold{k}.yaml").write_text(
        f"# Label-checking fold {k}: see scripts/make_folds.py\n"
        f"train: fold{k}_train.txt\nval: fold{k}_val.txt\n\nnc: 1\nnames: ['pollen']\n")
    print(k, len(rest), len(held))
