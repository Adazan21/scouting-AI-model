"""Assemble the "pollen detection v6" training set from v5 plus every review and new data source.

Nothing outside "pollen detection v6/" is written, and inside it only real/, far/, neg2/,
train_all.txt, data_v6.yaml and build_report.md (those are rebuilt from scratch on every run).
Inputs that do not exist yet are skipped with a message, so the script can be re-run as they arrive.

  A  label_audit/candidates.csv + verdicts/*.csv   crop verdicts (remove / add / replace boxes)
  B  label_audit/photo_review/*.csv                whole-photo reviews (remove boxes, drop unusable photos)
  C  label_audit/dupes/                            duplicates between train and valid/test (see --leak-policy)
  D  negatives_web2/                               new look-alike negatives (first --neg2 of train_candidates.txt)
  E  pollen detection v6/train_field.txt, train_pasted.txt   synthetic sets (owned by another script)
     pollen detection v6/train_field_tiles.txt              native-resolution 1280 px tiles of the field frames
                                                            (scripts/tile_field_set.py); when present they replace
                                                            the full frames unless --field is given
  F  web_cannabis/train_list.txt + final/{images,labels}/   reviewed real web cannabis photos (finalize_web_cannabis.py)

    .venv-rocm\\Scripts\\python.exe scripts\\build_v6.py [--neg2 1500] [--pasted 2000] [--field-tiles 1500] [--field N]

CPU only; needs Pillow. Train with:
    scripts\\train.py --dataset "pollen detection v6" --data data_v6.yaml
"""
import argparse
import csv
import hashlib
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
V5, V6 = REPO / "pollen detection v5", REPO / "pollen detection v6"
AUDIT, NEG1, NEG2, WEBC, WEBTEST = REPO / "label_audit", REPO / "negatives_web", REPO / "negatives_web2", REPO / "web_cannabis", REPO / "web_test_images"
V5_LIST = V5 / "train_negatives.txt"
OWN_DIRS = ("real", "far", "neg2")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_PX = 3            # labels narrower or shorter than this are removed
ADD_MAX_IOU = 0.3     # a "missing" box is only added if it overlaps no label more than this
MATCH_IOU = 0.9       # a candidate box must match a label line at least this well
REJECT_NOTE = re.compile(
    r"\b(cluster|several|group|multi|two|three|partial|fragment|half|already|cover|span|only|tip|anther|sepal|widen|"
    r"cuts off|may include|overlap|low res|uncertain)|sac\(s\)", re.I)
BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 9)]

warnings, changes, excluded, linked = [], [], [], Counter()


def warn(msg):
    warnings.append(msg)
    print("WARNING:", msg)


def read_lines(path):
    """Non-empty, non-comment lines of a text list."""
    return [l.strip() for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.lstrip().startswith("#")]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def place(src, dst):
    """Hard-link src to dst (copy when linking is not possible)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        linked["linked"] += 1
    except OSError:
        shutil.copyfile(src, dst)
        linked["copied"] += 1


def parse_label(text, where):
    """YOLO label text -> list of (raw line, (cx, cy, w, h) normalised). Polygon lines give their bounding box."""
    out = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        p = raw.split()
        try:
            v = [float(x) for x in p[1:]]
            int(p[0])
        except ValueError:
            raise SystemExit(f"cannot parse label line in {where}: {raw!r}")
        if len(v) == 4:
            box = tuple(v)
        elif len(v) >= 6 and len(v) % 2 == 0:
            xs, ys = v[0::2], v[1::2]
            box = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))
        else:
            raise SystemExit(f"unexpected number of fields in {where}: {raw!r}")
        out.append((raw.strip(), box))
    return out


def to_px(box, w, h):
    cx, cy, bw, bh = box
    return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def img_size(path):
    with Image.open(path) as im:   # header only
        return im.size


def is_real(name):
    return not (name.startswith("far") or name.startswith("neg_"))


# ---------------------------------------------------------------- real photos + label corrections
class Photo:
    def __init__(self, split, img):
        self.split, self.img = split, img
        self.w, self.h = img_size(img)
        lab = V5 / split / "labels" / (img.stem + ".txt")
        rows = parse_label(lab.read_text(), lab) if lab.exists() else []
        # each line: [raw, px box, state] with state in keep / removed / replaced / added
        self.lines = [[raw, to_px(box, self.w, self.h), "keep"] for raw, box in rows]
        self.said_real = set()     # line numbers a whole-photo review called real_sac
        self.changed = False

    def key(self):
        return f"{self.split}/{self.img.name}"

    def match(self, box):
        """Index of the still-present original line that best matches a pixel box, or None."""
        best, bi = 0.0, None
        for i, (_, b, state) in enumerate(self.lines):
            if state in ("keep", "replaced"):
                v = iou(box, b)
                if v > best:
                    best, bi = v, i
        return (bi, best)

    def fmt(self, b):
        x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(self.w, b[2]), min(self.h, b[3])
        return f"0 {(x1 + x2) / 2 / self.w:.6f} {(y1 + y2) / 2 / self.h:.6f} {(x2 - x1) / self.w:.6f} {(y2 - y1) / self.h:.6f}"

    def text(self):
        out = [raw for raw, _, state in self.lines if state != "removed"]
        return "\n".join(out) + "\n" if out else ""

    def n(self):
        return sum(1 for l in self.lines if l[2] != "removed")


def change(src_id, photo, line, what, why):
    changes.append((src_id, photo.key(), "" if line is None else str(line), what, why))
    photo.changed = True


def apply_reviews(photos):
    """Apply B then A to the Photo objects. Returns the set of train file names to drop (growlight unusable)."""
    by_name = {(p.split, p.img.name): p for p in photos}
    drop_train = {}

    # ---- B: whole-photo reviews
    pr = AUDIT / "photo_review"
    for fn in ("female_photos.csv", "growlight_photos.csv"):
        if not (pr / fn).exists():
            warn(f"input missing, skipped: {pr / fn}")
            continue
        tag = fn.split("_")[0]
        for r in read_csv(pr / fn):
            p = by_name.get((r["split"], r["file"]))
            if p is None:
                warn(f"{fn}: photo not found in v5: {r['split']}/{r['file']}")
                continue
            try:
                i = int(r["line"])
            except ValueError:
                warn(f"{fn}: bad line number {r['line']!r} for {r['file']}")
                continue
            if not 0 <= i < len(p.lines):
                warn(f"{fn}: line {i} out of range for {p.key()} ({len(p.lines)} lines)")
                continue
            v = r["verdict"].strip()
            if v == "real_sac":
                p.said_real.add(i)
            elif v == "not_sac" and p.lines[i][2] == "keep":
                p.lines[i][2] = "removed"
                change(f"{tag}:{i}", p, i, "removed", f"photo review not_sac: {r['note']}")
    gs = pr / "growlight_summary.csv"
    if gs.exists():
        for r in read_csv(gs):
            if r["usable"].strip().lower() != "no":
                continue
            if (r["split"], r["file"]) not in by_name:
                warn(f"growlight_summary.csv: photo not found in v5: {r['split']}/{r['file']}")
            elif r["split"] == "train":
                drop_train[r["file"]] = f"growlight review: not usable (plant: {r['plant']})"
            else:
                excluded.append((f"{r['split']}/{r['file']}", f"NOT excluded (kept in {r['split']}), but growlight review says not usable (plant: {r['plant']})"))
    else:
        warn(f"input missing, skipped: {gs}")

    # ---- A: crop verdicts
    cand_f, verd_d = AUDIT / "candidates.csv", AUDIT / "verdicts"
    if not cand_f.exists() or not verd_d.is_dir():
        warn(f"input missing, skipped: {cand_f} / {verd_d}")
        return drop_train
    cands = {r["id"]: r for r in read_csv(cand_f)}
    verdicts = {}
    for f in sorted(verd_d.glob("*.csv")):
        for r in read_csv(f):
            cid = (r.get("id") or "").strip()
            if not cid:
                continue
            if cid not in cands:
                warn(f"{f.name}: id {cid} is not in candidates.csv")
            elif cid in verdicts and verdicts[cid][0] != r["verdict"].strip():
                warn(f"{f.name}: id {cid} has two different verdicts; first one kept")
            else:
                verdicts[cid] = (r["verdict"].strip(), (r.get("note") or "").strip())
    todo = [c for c in cands if c not in verdicts]
    if todo:
        warn(f"{len(todo)} of {len(cands)} audit candidates have no verdict yet (e.g. {', '.join(todo[:5])}); nothing done for them")

    def photo_of(cid):
        c = cands[cid]
        p = by_name.get((c["split"], Path(c["image"]).name))
        if p is None:
            warn(f"{cid}: photo not found in v5: {c['image']}")
        return p

    def box_of(cid, pre=""):
        c = cands[cid]
        return tuple(float(c[pre + k]) for k in ("x1", "y1", "x2", "y2"))

    order = sorted(verdicts)
    for cid in order:                                  # suspects: remove
        verdict, note = verdicts[cid]
        if not (cid.startswith("S") and verdict == "not_sac"):
            continue
        p = photo_of(cid)
        if p is None:
            continue
        i, v = p.match(box_of(cid))
        if i is None or v < MATCH_IOU:
            if not any(iou(box_of(cid), b) >= MATCH_IOU for _, b, s in p.lines if s == "removed"):
                warn(f"{cid}: no label line matches the candidate box in {p.key()} (best IoU {v:.2f}); not removed")
            continue
        if i in p.said_real:
            warn(f"{cid}: crop verdict not_sac but the photo review says line {i} of {p.key()} is real_sac; label kept")
            continue
        p.lines[i][2] = "removed"
        change(cid, p, i, "removed", f"audit not_sac: {note}")
    for cid in order:                                  # loose: replace with the prediction box
        verdict, note = verdicts[cid]
        if not (cid.startswith("L") and verdict == "use_prediction"):
            continue
        p = photo_of(cid)
        if p is None:
            continue
        i, v = p.match(box_of(cid))
        if i is None or v < MATCH_IOU or p.lines[i][2] != "keep":
            warn(f"{cid}: no untouched label line matches the candidate box in {p.key()} (best IoU {v:.2f}); not replaced")
            continue
        try:
            pb = box_of(cid, "p")
        except ValueError:
            warn(f"{cid}: no prediction box in candidates.csv; not replaced")
            continue
        old = p.lines[i][1]
        p.lines[i] = [p.fmt(pb), pb, "replaced"]
        change(cid, p, i, "replaced", "box (%s) -> prediction (%s); %s" % (" ".join(f"{x:.0f}" for x in old), " ".join(f"{x:.0f}" for x in pb), note))
    for p in photos:                                   # degenerate boxes
        for i, (raw, b, state) in enumerate(p.lines):
            if state != "removed" and min(b[2] - b[0], b[3] - b[1]) < MIN_PX:
                p.lines[i][2] = "removed"
                change("degenerate", p, i, "removed", f"degenerate box {b[2] - b[0]:.1f} x {b[3] - b[1]:.1f} px")
    skipped = Counter()
    for cid in order:                                  # missing: add
        verdict, note = verdicts[cid]
        if not (cid.startswith("M") and verdict == "real_sac"):
            continue
        m = REJECT_NOTE.search(note)
        if m:
            skipped["note mentions a group/partial/duplicate box"] += 1
            continue
        p = photo_of(cid)
        if p is None:
            continue
        b = box_of(cid)
        b = (max(0.0, b[0]), max(0.0, b[1]), min(p.w, b[2]), min(p.h, b[3]))
        if min(b[2] - b[0], b[3] - b[1]) < MIN_PX:
            skipped["box too small"] += 1
            continue
        if any(iou(b, o) > ADD_MAX_IOU for _, o, s in p.lines if s != "removed"):
            skipped[f"overlaps an existing label (IoU > {ADD_MAX_IOU})"] += 1
            continue
        p.lines.append([p.fmt(b), b, "added"])
        change(cid, p, len(p.lines) - 1, "added", "audit real_sac, box (%s); %s" % (" ".join(f"{x:.0f}" for x in b), note))
    apply_reviews.skipped_adds = skipped
    apply_reviews.verdict_counts = Counter((cid[0], v) for cid, (v, _) in verdicts.items())
    return drop_train


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--neg2", type=int, default=1500, help="how many new negatives (negatives_web2) to add")
    ap.add_argument("--pasted", type=int, default=2000, help="cap on copy-paste synthetic images")
    ap.add_argument("--field", type=int, default=None,
                    help="cap on full simulated drone-field frames (default: 0 when train_field_tiles.txt exists, else 1500)")
    ap.add_argument("--field-tiles", type=int, default=1500, help="cap on native-resolution tiles of the drone-field frames")
    ap.add_argument("--webcannabis", type=int, default=10 ** 9, help="cap on reviewed web cannabis photos")
    ap.add_argument("--leak-policy", choices=("keep-train", "drop-train"), default="keep-train",
                    help="what to do about valid/test photos that have a twin in train: keep-train (default) keeps the "
                         "train photos and evaluates on real/valid_clean.txt and real/test_clean.txt; drop-train "
                         "removes the train twins (label_audit/dupes/train_exclude.txt and byte-identical photos)")
    args = ap.parse_args()
    keep_train = args.leak_policy == "keep-train"
    if args.field is None:                              # tiles replace the full frames (which the trainer would shrink 3x)
        args.field = 0 if args.field_tiles > 0 and (V6 / "train_field_tiles.txt").exists() else 1500

    if not V5_LIST.exists():
        raise SystemExit(f"base training list not found: {V5_LIST}")
    V6.mkdir(exist_ok=True)
    for d in OWN_DIRS:                                  # only our own output folders are rebuilt
        if (V6 / d).exists():
            shutil.rmtree(V6 / d)

    # ---- names that must never be trained on
    def name_set(path):
        if not path.exists():
            warn(f"held-out list missing: {path}")
            return set()
        return {Path(l).name for l in read_lines(path)}
    held1, held2 = name_set(NEG1 / "held_out.txt"), name_set(NEG2 / "held_out.txt")
    webtest = {p.name for p in WEBTEST.iterdir() if p.suffix.lower() in IMG_EXT} if WEBTEST.is_dir() else set()
    protected_names = held1 | held2 | webtest
    protected_files = [NEG1 / n for n in held1 if (NEG1 / n).exists()] + [NEG2 / "images" / n for n in held2 if (NEG2 / "images" / n).exists()]
    protected_files += [WEBTEST / n for n in webtest]

    # ---- real photos, with corrections
    photos = [Photo(s, p) for s in ("train", "valid", "test") for p in sorted((V5 / s / "images").iterdir())
              if p.suffix.lower() in IMG_EXT and (s != "train" or is_real(p.name))]
    drop_train = apply_reviews(photos)

    def sha(p):
        h = hashlib.sha1()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # ---- leaks: valid/test photos that also sit in train (same or near-same photo)
    leaked = {"valid": {}, "test": {}}                  # file name -> why
    groups = defaultdict(set)                           # duplicate group id -> {(split, file name)}
    if keep_train:
        gf = AUDIT / "dupes" / "groups.csv"
        if gf.exists():
            for r in read_csv(gf):
                groups[r["group_id"]].add((r["split"], r["file"]))
        else:
            warn(f"input missing: {gf}; only byte-identical photos are treated as leaked")
        by_size = defaultdict(list)                     # byte-identical photos form groups too
        for q in photos:
            by_size[q.img.stat().st_size].append(q)
        for same in by_size.values():
            if len({q.split for q in same}) > 1:
                by_hash = defaultdict(list)
                for q in same:
                    by_hash[sha(q.img)].append(q)
                for h, qs in by_hash.items():
                    if len({q.split for q in qs}) > 1:
                        groups["bytes:" + h[:10]].update((q.split, q.img.name) for q in qs)
        for gid, members in groups.items():
            splits = {m[0] for m in members}
            for sp, name in members:
                if sp in leaked and "train" in splits:
                    leaked[sp].setdefault(name, f"duplicate group {gid} contains a train image")
        for gid, members in groups.items():             # same photo in valid and test only: valid keeps it
            if any(sp == "valid" and name not in leaked["valid"] for sp, name in members):
                for sp, name in members:
                    if sp == "test":
                        leaked["test"].setdefault(name, f"duplicate group {gid}: same photo is in valid")
        vt = AUDIT / "dupes" / "valid_test_overlap.csv"
        if vt.exists():
            for r in read_csv(vt):
                if r["valid_file"] not in leaked["valid"]:
                    leaked["test"].setdefault(r["test_file"], f"same photo as valid/{r['valid_file']} (valid_test_overlap.csv)")
        known = {(q.split, q.img.name) for q in photos}
        for sp in leaked:
            for name in [n for n in leaked[sp] if (sp, n) not in known]:
                warn(f"duplicate lists name {sp}/{name}, which is not in v5")
                del leaked[sp][name]
    protected_files += [q.img for q in photos if q.split != "train" and q.img.name not in leaked[q.split]]

    # ---- C: duplicates
    dup_f = AUDIT / "dupes" / "train_exclude.txt"
    if keep_train:
        print(f"leak policy keep-train: {dup_f.name} is not applied; valid/test are cleaned instead")
    elif dup_f.exists():
        train_names = {p.img.name: p for p in photos if p.split == "train"}
        stems = {p.img.stem: n for n, p in train_names.items()}
        for l in read_lines(dup_f):
            n = Path(l.split(",")[0].split("\t")[0].strip()).name
            n = n if n in train_names else stems.get(Path(n).stem, stems.get(n, n))
            if n in train_names:
                drop_train.setdefault(n, "duplicate (label_audit/dupes/train_exclude.txt)")
            elif not n.startswith(("far", "neg_")):
                warn(f"train_exclude.txt: {l!r} is not a v5 train photo")
            else:
                drop_train.setdefault(n, "duplicate (label_audit/dupes/train_exclude.txt)")
    else:
        warn(f"input missing, skipped: {dup_f} (no duplicate exclusions)")

    prot_by_size = defaultdict(list)
    for p in protected_files:
        prot_by_size[p.stat().st_size].append(p)
    prot_hash = {}

    def twin(img):
        """Protected files (valid / test / held-out) with exactly the same bytes as img."""
        same = prot_by_size.get(img.stat().st_size, [])
        if not same:
            return []
        for q in same:
            if q not in prot_hash:
                prot_hash[q] = sha(q)
        h = sha(img)
        return [q for q in same if prot_hash[q] == h]

    for p in photos:                                    # v5 train photos that also sit in valid / test
        if not keep_train and p.split == "train" and p.img.name not in drop_train:
            hit = twin(p.img)
            if hit:
                drop_train[p.img.name] = f"byte-identical to {hit[0].relative_to(REPO).as_posix()}"

    v5_listed = {Path(l).name for l in read_lines(V5_LIST)}
    train = []                    # (source, path relative to V6 with ./ prefix, absolute image, absolute label or None)
    stale_src = set()             # train photos whose far* composites must go
    for p in photos:
        base = V6 / "real" / p.split
        place(p.img, base / "images" / p.img.name)
        src_lab = V5 / p.split / "labels" / (p.img.stem + ".txt")
        if src_lab.exists() or p.lines:
            (base / "labels").mkdir(parents=True, exist_ok=True)
            (base / "labels" / (p.img.stem + ".txt")).write_text(p.text() if p.changed else src_lab.read_text())
        if p.split != "train":
            continue
        if p.changed:
            stale_src.add(p.img.stem)
        if p.img.name in drop_train:
            excluded.append((p.key(), drop_train[p.img.name]))
            stale_src.add(p.img.stem)
        elif p.img.name in v5_listed or p.n():
            if p.img.name not in v5_listed:
                warn(f"{p.key()} was not in v5's training list but has labels after the audit; added")
            train.append(("real", f"./real/train/images/{p.img.name}", base / "images" / p.img.name, base / "labels" / (p.img.stem + ".txt")))
    for s in ("valid", "test"):
        (V6 / "real" / s / "labels").mkdir(parents=True, exist_ok=True)

    # ---- far* composites and v5 neg_*
    stems = sorted((p.img.stem for p in photos if p.split == "train"), key=len, reverse=True)
    for name in sorted(v5_listed):
        src = V5 / "train" / "images" / name
        if is_real(name):
            continue
        if not src.exists():
            warn(f"listed in v5 but not found: {src}")
            continue
        if name.startswith("neg_"):
            if name[4:] in protected_names or name in drop_train:
                excluded.append((f"train/{name}", drop_train.get(name, "held-out name")))
                continue
            place(src, V6 / "neg2" / "images" / name)
            train.append(("neg_v5", f"./neg2/images/{name}", V6 / "neg2" / "images" / name, None))
            continue
        m = re.match(r"far\d+_(.+)$", Path(name).stem)
        source = m.group(1) if m else None
        if source not in stems:
            warn(f"cannot tell which photo {name} was made from; kept")
        elif source in stale_src:
            excluded.append((f"train/{name}", "far-away composite of a photo whose labels changed or that was excluded"))
            continue
        if name in drop_train:
            excluded.append((f"train/{name}", drop_train[name]))
            continue
        lab = V5 / "train" / "labels" / (Path(name).stem + ".txt")
        place(src, V6 / "far" / "images" / name)
        if lab.exists():
            place(lab, V6 / "far" / "labels" / lab.name)
        train.append(("far", f"./far/images/{name}", V6 / "far" / "images" / name, V6 / "far" / "labels" / lab.name))

    # ---- D: new negatives
    cand = NEG2 / "train_candidates.txt"
    if cand.exists():
        skip = set(read_lines(NEG2 / "exclude.txt")) if (NEG2 / "exclude.txt").exists() else set()
        skip = {Path(s).name for s in skip}
        n, seen = 0, set()
        (V6 / "neg2" / "labels").mkdir(parents=True, exist_ok=True)
        for l in read_lines(cand):
            if n >= args.neg2:
                break
            name = Path(l).name
            src = NEG2 / "images" / name
            if name in seen or name in skip:
                continue
            seen.add(name)
            if name in protected_names:
                warn(f"negatives_web2 candidate {name} is on a held-out list; skipped")
                continue
            if not src.exists():
                warn(f"negatives_web2 candidate not found: {src}")
                continue
            dst = V6 / "neg2" / "images" / f"neg2_{name}"
            place(src, dst)
            (V6 / "neg2" / "labels" / f"neg2_{Path(name).stem}.txt").write_text("")
            train.append(("neg2", f"./neg2/images/{dst.name}", dst, V6 / "neg2" / "labels" / f"neg2_{Path(name).stem}.txt"))
            n += 1
        if n < args.neg2:
            warn(f"only {n} new negatives available (asked for {args.neg2})")
    else:
        warn(f"input missing, skipped: {cand} (no new negatives)")

    # ---- E: synthetic sets (read in place; owned by another script)
    for source, cap in (("field", args.field), ("field_tiles", args.field_tiles), ("pasted", args.pasted)):
        lst = V6 / f"train_{source}.txt"
        if not lst.exists():
            warn(f"input missing, skipped: {lst}")
            continue
        n = bad = 0
        for l in read_lines(lst):
            if n >= cap:
                break
            rel = l.replace("\\", "/")
            img = (V6 / rel[2:]) if rel.startswith("./") else Path(rel)
            lab = Path(str(img.with_suffix(".txt")).replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))
            if os.sep + "images" + os.sep not in str(img) or not img.exists() or not lab.exists():
                bad += 1
                continue
            rel = "./" + (img.relative_to(V6).as_posix() if img.is_relative_to(V6) else Path(os.path.relpath(img, V6)).as_posix())
            train.append((source, rel, img, lab))
            n += 1
        if bad:
            warn(f"{lst.name}: {bad} entries skipped (image or label file missing, or not under an images/ folder)")
        folder = V6 / source / "images"
        on_disk = sum(1 for _ in folder.iterdir()) if folder.is_dir() else 0
        if on_disk > len(read_lines(lst)):
            warn(f"{lst.name} lists {len(read_lines(lst))} images but {folder.name}/ of {source} holds {on_disk}: the set looks unfinished; re-run when the list is complete")

    # ---- F: reviewed web cannabis photos
    # scripts/finalize_web_cannabis.py writes the training copies (uncertain areas greyed out) to
    # web_cannabis/final/images + final/labels and lists them in train_list.txt; its own held-out
    # photos (held_out.txt) are a test set and must never be trained on.
    wl = WEBC / "train_list.txt"
    if wl.exists() and (WEBC / "final" / "labels").is_dir():
        webc_held = {Path(l).name for l in read_lines(WEBC / "held_out.txt")} if (WEBC / "held_out.txt").exists() else set()
        n = 0
        for l in read_lines(wl):
            if n >= args.webcannabis:
                break
            name = Path(l).name
            src, lab = WEBC / "final" / "images" / name, WEBC / "final" / "labels" / (Path(name).stem + ".txt")
            if name in protected_names or name in webc_held:
                warn(f"web cannabis photo {name} is on a held-out / test list; skipped")
                continue
            if not src.exists() or not lab.exists():
                warn(f"web cannabis: image or reviewed label missing for {name}; skipped")
                continue
            dst = V6 / "real" / "web_cannabis" / "images" / name
            dlab = V6 / "real" / "web_cannabis" / "labels" / lab.name
            place(src, dst)
            dlab.parent.mkdir(parents=True, exist_ok=True)
            dlab.write_text(lab.read_text())
            train.append(("web_cannabis", f"./real/web_cannabis/images/{name}", dst, dlab))
            n += 1
    else:
        warn(f"input missing, skipped: {wl} / {WEBC / 'final' / 'labels'} (no web cannabis photos)")

    # ---- sanity checks (problems found here remove the image from training, or stop the build)
    final, stats, hist, seen_rel = [], defaultdict(Counter), defaultdict(Counter), set()
    errors = []
    for source, rel, img, lab in train:
        if rel in seen_rel:
            continue
        seen_rel.add(rel)
        if "/images/" not in rel:
            errors.append(f"{rel}: not under an images/ folder")
            continue
        try:
            w, h = img_size(img)
        except Exception as e:
            warn(f"{rel}: cannot be opened ({e}); left out")
            excluded.append((rel, "image cannot be opened"))
            continue
        hit = twin(img)
        if hit:
            warn(f"{rel} is byte-identical to {hit[0].relative_to(REPO)}; left out of training")
            excluded.append((rel, f"byte-identical to {hit[0].relative_to(REPO).as_posix()}"))
            continue
        base = img.name[5:] if source == "neg2" else img.name[4:] if source == "neg_v5" else img.name
        if base in protected_names:
            errors.append(f"{rel}: name is on a held-out / web test list")
            continue
        rows = parse_label(lab.read_text(), lab) if lab is not None and lab.exists() else []
        for raw, box in rows:
            vals = [float(x) for x in raw.split()[1:]]
            if raw.split()[0] != "0" or min(vals) < 0 or max(vals) > 1 or box[2] <= 0 or box[3] <= 0:
                errors.append(f"{lab}: bad label line {raw!r}")
            side = (box[2] * w * box[3] * h) ** 0.5
            hist[source][next(i for i, (a, b) in enumerate(BINS) if a <= side < b)] += 1
        stats[source]["images"] += 1
        stats[source]["with_sacs" if rows else "empty"] += 1
        stats[source]["boxes"] += len(rows)
        final.append(rel)
    if keep_train:                                      # no clean valid/test photo may share a group with training
        in_train = {Path(r).name for r in final}
        for gid, members in groups.items():
            used = [n for sp, n in members if sp == "train" and n in in_train]
            for sp, name in members:
                if sp != "train" and name not in leaked[sp] and used:
                    errors.append(f"{sp}/{name} is in the clean set but shares duplicate group {gid} with train/{used[0]}")
        clean_names = {sp: {q.img.name for q in photos if q.split == sp and q.img.name not in leaked[sp]} for sp in leaked}
        for gid, members in groups.items():
            if any(sp == "valid" and n in clean_names["valid"] for sp, n in members) and \
               any(sp == "test" and n in clean_names["test"] for sp, n in members):
                errors.append(f"duplicate group {gid} has photos in both valid_clean and test_clean")
    evalstats = defaultdict(Counter)
    for s in ("valid", "test"):                         # corrected valid/test: parse + count
        for p in photos:
            if p.split != s:
                continue
            lab = V6 / "real" / s / "labels" / (p.img.stem + ".txt")
            rows = parse_label(lab.read_text(), lab) if lab.exists() else []
            for raw, box in rows:
                vals = [float(x) for x in raw.split()[1:]]
                if min(vals) < 0 or max(vals) > 1:
                    errors.append(f"{lab}: bad label line {raw!r}")
                side = (box[2] * p.w * box[3] * p.h) ** 0.5
                hist[s][next(i for i, (a, b) in enumerate(BINS) if a <= side < b)] += 1
            for c in (stats[s], evalstats[(s, "leaked" if p.img.name in leaked[s] else "clean")]):
                c["images"] += 1
                c["with_sacs" if rows else "empty"] += 1
                c["boxes"] += len(rows)
    if errors:
        for e in errors[:50]:
            print("ERROR:", e)
        raise SystemExit(f"{len(errors)} sanity check failures; train_all.txt NOT written")

    # ---- outputs
    (V6 / "train_all.txt").write_text("\n".join(final) + "\n", encoding="utf-8")
    (V6 / "data_v6.yaml").write_text(
        "# For Ultralytics (YOLO11): paths are relative to this file.\n"
        "# v5 with audited labels, plus new negatives, synthetic field/pasted images and web cannabis photos (scripts/build_v6.py).\n"
        + ("# valid/test photos with a twin in train are left out of evaluation (real/valid_leaked.txt, real/test_leaked.txt).\n"
           "train: train_all.txt\nval: real/valid_clean.txt\ntest: real/test_clean.txt\n" if keep_train else
           "train: train_all.txt\nval: real/valid/images\ntest: real/test/images\n")
        + "\nnc: 1\nnames: ['pollen']\n", encoding="utf-8")
    if keep_train:
        for sp in ("valid", "test"):
            names = [q.img.name for q in photos if q.split == sp]
            for kind, pick in (("clean", [n for n in names if n not in leaked[sp]]), ("leaked", [n for n in names if n in leaked[sp]])):
                (V6 / "real" / f"{sp}_{kind}.txt").write_text("".join(f"./{sp}/images/{n}\n" for n in pick), encoding="utf-8")

    kinds = Counter((c[3], "audit" if c[0][0] in "SML" and c[0][1:].isdigit() else "degenerate" if c[0] == "degenerate" else "photo review", c[1].split("/")[0]) for c in changes)
    R = ["# pollen detection v6: build report", "",
         f"Built by `scripts/build_v6.py --neg2 {args.neg2} --pasted {args.pasted} --field {args.field} --field-tiles {args.field_tiles} --leak-policy {args.leak_policy}`. "
         f"{linked['linked']} files hard-linked, {linked['copied']} copied.", "",
         "## Images per source", "", "| source | images | with sacs | empty | boxes |", "|---|---:|---:|---:|---:|"]
    order = ["real", "far", "neg_v5", "neg2", "field", "field_tiles", "pasted", "web_cannabis"]
    tot = Counter()
    for s in order:
        c = stats[s]
        tot.update(c)
        R.append(f"| train: {s} | {c['images']} | {c['with_sacs']} | {c['empty']} | {c['boxes']} |")
    R.append(f"| **train total** | {tot['images']} | {tot['with_sacs']} | {tot['empty']} | {tot['boxes']} |")
    for s in ("valid", "test"):
        c = stats[s]
        R.append(f"| {s} | {c['images']} | {c['with_sacs']} | {c['empty']} | {c['boxes']} |")
    if keep_train:
        R += ["", "## Evaluation sets (leak policy keep-train)", "",
              "Train keeps its photos. A valid/test photo is *leaked* when it is in a duplicate group "
              "(label_audit/dupes/groups.csv, or byte-identical) with a train image, or, for test, when the same photo is in valid. "
              "`data_v6.yaml` evaluates on `real/valid_clean.txt` and `real/test_clean.txt`; the rest is listed in "
              "`real/valid_leaked.txt` and `real/test_leaked.txt` and is not used for training either.", "",
              "| set | photos | with sacs | empty | boxes |", "|---|---:|---:|---:|---:|"]
        for sp in ("valid", "test"):
            for kind in ("clean", "leaked"):
                c = evalstats[(sp, kind)]
                R.append(f"| {sp}_{kind} | {c['images']} | {c['with_sacs']} | {c['empty']} | {c['boxes']} |")
    else:
        R += ["", "Leak policy drop-train: train twins of valid/test photos were removed; valid and test are used whole."]
    R += ["", "Sources: real = corrected v5 photos; far = v5 far-away composites; neg_v5 = v5 look-alike negatives "
          "(linked into neg2/images under their old neg_ names); neg2 = negatives_web2; field / field_tiles / pasted = synthetic (field_tiles = 1280 px tiles of the field frames); "
          "web_cannabis = reviewed web photos (linked into real/web_cannabis).", "",
          "## Box sizes per source (square root of box area, pixels of the stored image)", "",
          "| source | " + " | ".join(f"{a}-{b}" if b < 10 ** 9 else f"{a}+" for a, b in BINS) + " |", "|---|" + "---:|" * len(BINS)]
    for s in order + ["valid", "test"]:
        if sum(hist[s].values()):
            R.append(f"| {s} | " + " | ".join(str(hist[s][i]) for i in range(len(BINS))) + " |")
    R += ["", "## Label changes", "", "| what | from | split | count |", "|---|---|---|---:|"]
    R += [f"| {w} | {src} | {sp} | {n} |" for (w, src, sp), n in sorted(kinds.items())] or ["| none | | | 0 |"]
    vc = getattr(apply_reviews, "verdict_counts", Counter())
    if vc:
        R += ["", "Audit verdicts read: " + ", ".join(f"{k}:{v} = {n}" for (k, v), n in sorted(vc.items())) + "."]
    sk = getattr(apply_reviews, "skipped_adds", Counter())
    if sk:
        R += ["", "`missing` candidates judged real_sac but not added: " + "; ".join(f"{n} {why}" for why, n in sk.most_common()) + "."]
    R += ["", "| id | file | line | what | why |", "|---|---|---:|---|---|"]
    R += [f"| {a} | {b} | {c} | {d} | {e.replace('|', '/')} |" for a, b, c, d, e in changes]
    R += ["", "## Excluded photos", "", "| photo | why |", "|---|---|"]
    R += [f"| {a} | {b} |" for a, b in excluded] or ["| none | |"]
    R += ["", "## Warnings", ""] + ([f"- {w}" for w in warnings] or ["- none"])
    R += ["", "## Sanity checks passed", "",
          f"- all {len(final)} training images exist and open; all labels parse with values in [0, 1]",
          f"- no training image is byte-identical to any of {len(protected_files)} protected files "
          f"({'valid_clean/test_clean' if keep_train else 'v5 valid/test'}, held-out negatives, web_test_images)",
          *(["- no photo in valid_clean/test_clean shares a duplicate group with a training image, or with the other clean set"] if keep_train else []),
          "- no training image carries a held-out or web test file name", ""]
    (V6 / "build_report.md").write_text("\n".join(R), encoding="utf-8")

    print()
    for s in order + ["valid", "test"]:
        c = stats[s]
        print(f"{s:13s} {c['images']:5d} images  {c['with_sacs']:5d} with sacs  {c['empty']:5d} empty  {c['boxes']:6d} boxes")
    print(f"train total   {tot['images']:5d} images -> {V6 / 'train_all.txt'}")
    for (sp, kind), c in sorted(evalstats.items()) if keep_train else ():
        print(f"{sp + '_' + kind:13s} {c['images']:5d} images  {c['with_sacs']:5d} with sacs  {c['empty']:5d} empty  {c['boxes']:6d} boxes")
    print("label changes:", ", ".join(f"{w} ({src}, {sp}) {n}" for (w, src, sp), n in sorted(kinds.items())) or "none")
    print(f"{len(excluded)} exclusion notes, {len(warnings)} warnings; see {V6 / 'build_report.md'}")


if __name__ == "__main__":
    sys.exit(main())
