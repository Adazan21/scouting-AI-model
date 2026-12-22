"""Find photos that appear in more than one split of "pollen detection v5".

Read-only on the dataset. Writes only under label_audit/dupes/ (see README.md there).
CPU only (OpenCV + numpy), one image in memory at a time, about 100 MB per worker.

Stages (each caches under label_audit/dupes/cache, so later stages rerun in seconds):
    feats     sha1, source name, 64x64 gray thumbnail and ORB descriptors of every real image
              (train files starting with far / neg_ are skipped)
    pairs     candidate pairs for (valid|test) x train and valid x test: byte hash, source name,
              dHash / pHash / thumbnail correlation over the 8 dihedral variants, and ORB on
              ALL pairs (plain and mirrored) followed by a strict RANSAC check. ~40 min.
    reverify  redo only the strict ORB check on the cached candidates
    decide    apply the thresholds, follow duplicates transitively inside train, map far*
              composites to their source / backdrop photo, write groups.csv, train_exclude.txt,
              valid_test_overlap.csv, session_siblings.csv, train_exclude_session_extra.txt
    sheets    side-by-side contact sheets for checking by eye (label_audit/dupes/sheets)

    .venv-rocm\\Scripts\\python.exe scripts\\find_split_duplicates.py [feats pairs decide sheets]
"""
import csv
import hashlib
import pickle
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "pollen detection v5"
OUT = REPO / "label_audit" / "dupes"
CACHE = OUT / "cache"
SPLITS = ("train", "valid", "test")

ORB_SIDE, ORB_N = 640, 800
RATIO = 0.75
MIN_SPREAD = 25  # px (on the 640-px ORB image): minimum std of inlier keypoints, both images

# ---- decision thresholds (tuned by eye on the contact sheets, see README) ----
T_INL = 8           # strict ORB inliers (RANSAC similarity transform, one-to-one, spread out)
T_CORR = 0.90       # thumbnail correlation alone (low-texture shots where ORB finds nothing)
T_HASH = 6          # dHash and pHash both <= this (of 64 bits)
SEQ_WINDOW = 15     # IMG_<n> camera-roll numbers this close count as the same shooting session
CANVAS_SAME = 0.60  # far* composite: share of pixels identical to a train photo => it is the backdrop
T_CORR_SESSION = 0.70  # optional "session sibling" tier: IMG_ neighbours with this correlation


def img_seq(src_a, src_b):
    """True for two camera-roll names IMG_<n> whose numbers are within SEQ_WINDOW."""
    a, b = re.match(r"IMG_(\d+)$", src_a), re.match(r"IMG_(\d+)$", src_b)
    return bool(a and b and 0 < abs(int(a.group(1)) - int(b.group(1))) <= SEQ_WINDOW)


def source_name(fn):
    """'<source>_jpg.rf.<hash>.jpg' -> '<source>' (lower-cased, extension tag stripped)."""
    stem = fn.rsplit(".", 1)[0]
    stem = re.sub(r"\.rf\.[0-9a-f]+$", "", stem)
    stem = re.sub(r"_(jpe?g|png|webp|bmp)$", "", stem, flags=re.I)
    return stem


def list_images():
    items = []
    for split in SPLITS:
        for p in sorted((DATA / split / "images").iterdir()):
            if split == "train" and (p.name.startswith("far") or p.name.startswith("neg_")):
                continue
            items.append((split, p.name))
    return items


def dihedral(a):
    """8 variants: 4 rotations, each optionally mirrored."""
    out = []
    for f in (a, a[:, ::-1]):
        for k in range(4):
            out.append(np.rot90(f, k))
    return out


def dhash(t64):
    s = cv2.resize(np.ascontiguousarray(t64), (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())


def phash(t64):
    s = cv2.resize(np.ascontiguousarray(t64), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].ravel()
    return np.packbits(d > np.median(d[1:]))


def norm_thumb(t64):
    s = cv2.resize(np.ascontiguousarray(t64), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    s -= s.mean()
    return s / (np.linalg.norm(s) + 1e-6)


def stage_feats():
    CACHE.mkdir(parents=True, exist_ok=True)
    items = list_images()
    orb = cv2.ORB_create(nfeatures=ORB_N)
    feats = []
    for n, (split, fn) in enumerate(items):
        raw = (DATA / split / "images" / fn).read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        s = ORB_SIDE / max(h, w)
        g = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        rec = dict(split=split, fn=fn, sha=hashlib.sha1(raw).hexdigest(), src=source_name(fn), w=w, h=h,
                   thumb=cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA))
        for tag, im in (("", g), ("f", np.ascontiguousarray(g[:, ::-1]))):
            if tag and split == "train":
                continue  # mirrored descriptors only needed on the query side
            kp, des = orb.detectAndCompute(im, None)
            rec["kp" + tag] = np.float32([k.pt for k in kp]).reshape(-1, 2)
            rec["des" + tag] = des if des is not None else np.zeros((0, 32), np.uint8)
        feats.append(rec)
        if n % 500 == 0:
            print("feats", n, len(items), flush=True)
    pickle.dump(feats, open(CACHE / "feats.pkl", "wb"), protocol=4)
    print("feats done", len(feats))


_F = None


def _init():
    global _F
    _F = pickle.load(open(CACHE / "feats.pkl", "rb"))


def orb_pair(a, b, strict=False):
    """Best (inliers, good, mirrored) between records a (query) and b.

    strict=False is the cheap all-pairs prefilter. strict=True is the verification used for
    decisions: matches are made one-to-one, the similarity transform must have a sane scale
    and the inliers must be spread over the picture. Without this, blurry low-detail photos
    (a handful of keypoints) "match" everything through a collapsed transform.
    """
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    best = (0, 0, 0)
    if len(b["des"]) < 2:
        return best
    for flip, tag in ((0, ""), (1, "f")):
        da = a.get("des" + tag)
        if da is None or len(da) < 2:
            continue
        knn = bf.knnMatch(da, b["des"], k=2)
        good = [m for m, n in knn if m.distance < RATIO * n.distance]
        if strict:
            one = {}
            for m in good:
                if m.trainIdx not in one or m.distance < one[m.trainIdx].distance:
                    one[m.trainIdx] = m
            good = list(one.values())
        inl = 0
        if len(good) >= 8:
            src = a["kp" + tag][[m.queryIdx for m in good]]
            dst = b["kp"][[m.trainIdx for m in good]]
            M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
            inl = int(mask.sum()) if mask is not None else 0
            if strict and inl:
                k = mask.ravel().astype(bool)
                scale = float(np.hypot(M[0, 0], M[0, 1]))
                spread = min(src[k].std(0).min(), dst[k].std(0).min())
                if not (0.4 <= scale <= 2.5) or spread < MIN_SPREAD:
                    inl = 0
        if (inl, len(good)) > best[:2]:
            best = (inl, len(good), flip)
    return best


def _mirror(a):
    """Train image used as a query (closure stage): compute mirrored descriptors on the fly."""
    if "desf" in a:
        return a
    img = cv2.imdecode(np.fromfile(str(DATA / a["split"] / "images" / a["fn"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    s = ORB_SIDE / max(img.shape)
    g = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    kp, des = cv2.ORB_create(nfeatures=ORB_N).detectAndCompute(np.ascontiguousarray(g[:, ::-1]), None)
    return dict(a, kpf=np.float32([k.pt for k in kp]).reshape(-1, 2), desf=des)


def _verify_task(args):
    i, targets = args
    a = _mirror(_F[i])
    return [(i, j) + orb_pair(a, _F[j], strict=True) for j in targets]


def strict_verify(P, pool):
    """Replace the prefilter inlier count of every ORB candidate by the strict one."""
    todo = defaultdict(list)
    for (i, j), m in P.items():
        if m.get("inl_loose", m.get("inl", 0)) >= 8:
            m.setdefault("inl_loose", m["inl"])
            todo[i].append(j)
    for res in pool.imap_unordered(_verify_task, list(todo.items()), chunksize=4):
        for i, j, inl, good, flip in res:
            P[(i, j)].update(inl=inl, good=good, flip=flip)


def _orb_task(args):
    i, targets = args
    a = _mirror(_F[i])
    out = []
    for j in targets:
        inl, good, flip = orb_pair(a, _F[j])
        if inl >= 8:
            out.append((i, j, inl, good, flip))
    return out


def global_metrics(F, qi, ti):
    """corr (max over 8 variants), min dHash and pHash distance for every (q, t)."""
    T = np.stack([norm_thumb(F[j]["thumb"]) for j in ti])
    Td = np.stack([dhash(F[j]["thumb"]) for j in ti])
    Tp = np.stack([phash(F[j]["thumb"]) for j in ti])
    Tdb, Tpb = np.unpackbits(Td, axis=1).astype(np.int16), np.unpackbits(Tp, axis=1).astype(np.int16)
    corr = np.full((len(qi), len(ti)), -1, np.float32)
    dh = np.full((len(qi), len(ti)), 64, np.int16)
    ph = np.full((len(qi), len(ti)), 64, np.int16)
    for r, i in enumerate(qi):
        for v in dihedral(F[i]["thumb"]):
            corr[r] = np.maximum(corr[r], T @ norm_thumb(v))
            a = np.unpackbits(dhash(v)).astype(np.int16)
            dh[r] = np.minimum(dh[r], (Tdb != a).sum(1))
            a = np.unpackbits(phash(v)).astype(np.int16)
            ph[r] = np.minimum(ph[r], (Tpb != a).sum(1))
    return corr, dh, ph


def family(src):
    """Leading letters of a source name: 'Swinecress_augmented_6_2' -> 'swinecress', 'IMG_1087' -> 'img'."""
    return re.match(r"[A-Za-z]*", src).group(0).lower()


def compare(F, qi, ti, pool, skip_same=False, same_family_only=False):
    """All metrics for query indices qi against target indices ti -> dict[(i,j)] = metrics.

    same_family_only (used for the train-train closure, to keep it cheap): ORB is run only
    against targets of the same name family or already flagged by the thumbnail/hash metrics.
    """
    P = {}
    corr, dh, ph = global_metrics(F, qi, ti)
    for r, c in zip(*np.nonzero((corr >= 0.5) | (dh <= 12) | (ph <= 12))):
        P[(qi[r], ti[c])] = dict(corr=float(corr[r, c]), dh=int(dh[r, c]), ph=int(ph[r, c]))
    tasks = [(i, ti) for i in qi]
    if same_family_only:
        fam = defaultdict(set)
        for j in ti:
            fam[family(F[j]["src"])].add(j)
        cand = defaultdict(set)
        for (i, j) in P:
            cand[i].add(j)
        tasks = [(i, sorted((fam[family(F[i]["src"])] | cand[i]) - {i})) for i in qi]
    for res in pool.imap_unordered(_orb_task, tasks, chunksize=4):
        for i, j, inl, good, flip in res:
            P.setdefault((i, j), {}).update(inl=inl, good=good, flip=flip)
    by_sha, by_src = defaultdict(list), defaultdict(list)
    for j in ti:
        by_sha[F[j]["sha"]].append(j)
        by_src[F[j]["src"]].append(j)
    pos = {i: r for r, i in enumerate(qi)}
    tpos = {j: c for c, j in enumerate(ti)}
    for i in qi:
        for j in by_sha[F[i]["sha"]]:
            P.setdefault((i, j), {})["sha"] = 1
        for j in by_src[F[i]["src"]]:
            P.setdefault((i, j), {})["name"] = 1
    for (i, j), m in P.items():
        m.setdefault("corr", float(corr[pos[i], tpos[j]]))
        m.setdefault("dh", int(dh[pos[i], tpos[j]]))
        m.setdefault("ph", int(ph[pos[i], tpos[j]]))
        for k in ("inl", "good", "flip", "sha", "name"):
            m.setdefault(k, 0)
    strict_verify(P, pool)
    if skip_same:
        P = {k: v for k, v in P.items() if k[0] != k[1]}
    return P


def stage_pairs():
    F = pickle.load(open(CACHE / "feats.pkl", "rb"))
    tr = [i for i, f in enumerate(F) if f["split"] == "train"]
    va = [i for i, f in enumerate(F) if f["split"] == "valid"]
    te = [i for i, f in enumerate(F) if f["split"] == "test"]
    with Pool(6, initializer=_init) as pool:
        P = compare(F, va + te, tr, pool)
        print("query x train candidates", len(P), flush=True)
        P.update(compare(F, va, te, pool))
        print("+ valid x test", len(P), flush=True)
    pickle.dump(P, open(CACHE / "pairs.pkl", "wb"))
    write_pairs_csv(F, P, CACHE / "pairs.csv")


def stage_reverify():
    """Re-run only the strict ORB verification on cached candidates (no all-pairs pass)."""
    for name in ("pairs.pkl", "closure.pkl"):
        if not (CACHE / name).exists():
            continue
        P = pickle.load(open(CACHE / name, "rb"))
        done = P.pop("_done", None)
        with Pool(6, initializer=_init) as pool:
            strict_verify(P, pool)
        if done is not None:
            P["_done"] = done
        pickle.dump(P, open(CACHE / name, "wb"))


def write_pairs_csv(F, P, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("split_a file_a split_b file_b sha name corr dhash phash orb_inliers orb_good mirrored methods".split())
        for (i, j), m in sorted(P.items(), key=lambda kv: -kv[1]["inl"]):
            w.writerow([F[i]["split"], F[i]["fn"], F[j]["split"], F[j]["fn"], m["sha"], m["name"], f"{m['corr']:.3f}",
                        m["dh"], m["ph"], m["inl"], m["good"], m["flip"], "+".join(methods(m))])


def methods(m):
    """Which methods call this pair a duplicate (empty list = not a duplicate)."""
    out = []
    if m["sha"]:
        out.append("bytes")
    if m["inl"] >= T_INL:
        out.append("orb")
    if m["corr"] >= T_CORR:
        out.append("thumb")
    if m["dh"] <= T_HASH and m["ph"] <= T_HASH:
        out.append("hash")
    # a shared Roboflow source name counts only when the pixels agree at least weakly
    # (different upstream datasets reuse names such as "1.jpg")
    if m["name"] and (out or m["inl"] >= 8 or m["corr"] >= 0.75):
        out.append("name")
    return out


def session_sibling(m):
    """Not a duplicate, but a neighbouring camera-roll shot of the same set-up (optional tier)."""
    return not methods(m) and m.get("seq") and m["corr"] >= T_CORR_SESSION


def load_pairs(F, name):
    P = pickle.load(open(CACHE / name, "rb"))
    for k, m in P.items():
        if k != "_done":
            m["seq"] = int(img_seq(F[k[0]]["src"], F[k[1]]["src"]))
    return P


def far_canvases(F):
    """Which train photo is the backdrop of each far* composite?

    make_distance_set.py pastes a shrunken labelled photo (4-25 % of the area) onto a
    pollen-free train photo of unchanged size, so the composite's thumbnail still correlates
    strongly with its backdrop. The best candidate is confirmed pixel-wise: outside the pasted
    rectangle the two files differ only by JPEG noise. Returns {far file: (train idx, corr, same)}.
    """
    path = CACHE / "far_canvas.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    tr = [i for i, f in enumerate(F) if f["split"] == "train"]
    T = np.stack([norm_thumb(F[j]["thumb"]) for j in tr])
    out = {}
    for p in sorted((DATA / "train" / "images").glob("far*.jpg")):
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        c = T @ norm_thumb(cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA))
        j = tr[int(c.argmax())]
        bg = cv2.imdecode(np.fromfile(str(DATA / "train" / "images" / F[j]["fn"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        same = float((cv2.absdiff(img, bg) < 16).mean()) if bg.shape == img.shape else 0.0
        out[p.name] = (j, float(c.max()), same)
    pickle.dump(out, open(path, "wb"))
    return out


def stage_decide():
    F = pickle.load(open(CACHE / "feats.pkl", "rb"))
    P = load_pairs(F, "pairs.pkl")
    tr = [i for i, f in enumerate(F) if f["split"] == "train"]
    dup = {k: v for k, v in P.items() if methods(v)}

    # transitive closure inside train: a train photo that duplicates an excluded train photo
    # is itself a (second-order) twin of the valid/test photo
    excl = {j for (i, j) in dup if F[j]["split"] == "train"}
    cl_path = CACHE / "closure.pkl"
    C = load_pairs(F, "closure.pkl") if cl_path.exists() else {}
    done_set = set(C.get("_done", []))
    while True:
        while True:  # follow cached train-train edges to a fixed point
            more = {k[1] for k, v in C.items() if k != "_done" and k[0] in excl and methods(v)} - excl
            if not more:
                break
            excl |= more
        todo = sorted(excl - done_set)
        if not todo:
            break
        print("closure round:", len(todo), "train photos vs train", flush=True)
        with Pool(6, initializer=_init) as pool:
            C.update(compare(F, todo, tr, pool, skip_same=True, same_family_only=True))
        for k, m in C.items():
            if k != "_done":
                m["seq"] = int(img_seq(F[k[0]]["src"], F[k[1]]["src"]))
        done_set |= set(todo)
        C["_done"] = sorted(done_set)
        pickle.dump(C, open(cl_path, "wb"))
    cdup = {k: v for k, v in C.items() if k != "_done" and k[0] in excl and methods(v)}
    write_pairs_csv(F, {k: v for k, v in C.items() if k != "_done"}, CACHE / "closure_pairs.csv")

    # union-find over all duplicate edges
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    meth = defaultdict(set)
    for (i, j), v in list(dup.items()) + list(cdup.items()):
        parent[find(i)] = find(j)
    for (i, j), v in list(dup.items()) + list(cdup.items()):
        meth[find(i)].update(methods(v))
    groups = defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)

    far = defaultdict(list)  # composites: far{k}_<train stem>.jpg, see scripts/make_distance_set.py
    for p in (DATA / "train" / "images").iterdir():
        m = re.match(r"far\d+_(.+)\.jpg$", p.name)
        if m:
            far[m.group(1)].append(p.name)

    canvas = defaultdict(list)  # composites whose backdrop is a given train photo
    for name, (j, c, same) in far_canvases(F).items():
        if same >= CANVAS_SAME:
            canvas[F[j]["fn"]].append(name)

    order = {"train": 0, "valid": 1, "test": 2}
    rows, real, comp = [], [], []
    glist = sorted(groups.items(), key=lambda kv: min(F[x]["fn"] for x in kv[1]))
    for gid, (root, members) in enumerate(glist, 1):
        for x in sorted(members, key=lambda x: (order[F[x]["split"]], F[x]["fn"])):
            rows.append([gid, "+".join(sorted(meth[root])), F[x]["fn"], F[x]["split"]])
            if F[x]["split"] == "train":
                real.append(F[x]["fn"])
                for c in far.get(F[x]["fn"].rsplit(".", 1)[0], []):
                    rows.append([gid, "composite-of:" + F[x]["fn"], c, "train"])
                    comp.append(c)
                for c in canvas.get(F[x]["fn"], []):
                    rows.append([gid, "composite-backdrop:" + F[x]["fn"], c, "train"])
                    comp.append(c)
    with open(OUT / "groups.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group_id", "methods", "file", "split"])
        w.writerows(rows)
    (OUT / "train_exclude.txt").write_text(
        "".join(f"train/images/{f}\n" for f in sorted(set(real)) + sorted(set(comp))))
    with open(OUT / "valid_test_overlap.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("valid_file test_file methods same_bytes same_name corr dhash phash orb_inliers direct".split())
        seen = set()
        for (i, j), v in sorted(dup.items(), key=lambda kv: F[kv[0][0]]["fn"]):
            if F[i]["split"] == "valid" and F[j]["split"] == "test":
                seen.add((i, j))
                w.writerow([F[i]["fn"], F[j]["fn"], "+".join(methods(v)), v["sha"], v["name"], f"{v['corr']:.3f}",
                            v["dh"], v["ph"], v["inl"], 1])
        for root, members in glist:  # same group via a shared train twin, not matched directly
            for i in members:
                for j in members:
                    if F[i]["split"] == "valid" and F[j]["split"] == "test" and (i, j) not in seen:
                        v = P.get((i, j), {})
                        w.writerow([F[i]["fn"], F[j]["fn"], "via-group", 0, 0, f"{v.get('corr', 0):.3f}",
                                    v.get("dh", ""), v.get("ph", ""), v.get("inl", 0), 0])

    # optional tier: neighbouring camera-roll shots of the same set-up that are not duplicates
    excl_names = set(real)
    extra, ecomp = set(), set()
    with open(OUT / "session_siblings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("split_a file_a split_b file_b corr orb_inliers train_file_already_excluded".split())
        for (i, j), v in sorted(P.items(), key=lambda kv: F[kv[0][0]]["fn"]):
            if session_sibling(v):
                w.writerow([F[i]["split"], F[i]["fn"], F[j]["split"], F[j]["fn"], f"{v['corr']:.3f}", v["inl"],
                            int(F[j]["fn"] in excl_names)])
                if F[j]["split"] == "train" and F[j]["fn"] not in excl_names:
                    extra.add(F[j]["fn"])
                    ecomp.update(far.get(F[j]["fn"].rsplit(".", 1)[0], []) + canvas.get(F[j]["fn"], []))
    (OUT / "train_exclude_session_extra.txt").write_text(
        "".join(f"train/images/{f}\n" for f in sorted(extra) + sorted(ecomp - set(comp))))
    print("optional session-sibling extra train files: real", len(extra), "composites", len(ecomp))

    # summary
    cnt = defaultdict(int)
    for (i, j), v in dup.items():
        if F[j]["split"] == "train":
            for m in methods(v):
                cnt[m] += 1
            cnt["only:" + "+".join(methods(v))] += 1
    qt = defaultdict(set)
    for (i, j) in dup:
        if F[j]["split"] == "train":
            qt[F[i]["split"]].add(i)
    print("groups", len(groups))
    print("pairs (valid|test)-train by method:", dict(cnt))
    print("valid photos with train twin", len(qt["valid"]), "of", sum(f["split"] == "valid" for f in F))
    print("test photos with train twin", len(qt["test"]), "of", sum(f["split"] == "test" for f in F))
    print("train excluded: real", len(set(real)), "(direct", len({j for (i, j) in dup if F[j]["split"] == "train"}),
          ") composites", len(set(comp)))
    print("valid-test direct pairs", sum(F[i]["split"] == "valid" and F[j]["split"] == "test" for (i, j) in dup))


def load_color(split, fn, size=320):
    img = cv2.imdecode(np.fromfile(str(DATA / split / "images" / fn), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def make_sheet(F, pairs, path, per=12):
    """pairs: list of ((i, j), metrics). 3 pairs per row, 4 rows."""
    cells = []
    for (i, j), m in pairs[:per]:
        a, b = load_color(F[i]["split"], F[i]["fn"]), load_color(F[j]["split"], F[j]["fn"])
        cell = np.full((320 + 44, 640 + 8, 3), 255, np.uint8)
        cell[44:, :320], cell[44:, 328:] = a, b
        cv2.putText(cell, f"{F[i]['split'][:2]}:{F[i]['src'][:26]} | {F[j]['split'][:2]}:{F[j]['src'][:26]}", (2, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.putText(cell, f"inl={m['inl']} corr={m['corr']:.2f} dh={m['dh']} ph={m['ph']} sha={m['sha']} name={m['name']}"
                    f" -> {'+'.join(methods(m)) or 'NO'}", (2, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        cells.append(cell)
    while len(cells) % 3:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.hstack(cells[k:k + 3]) for k in range(0, len(cells), 3)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def stage_sheets():
    import random
    F = pickle.load(open(CACHE / "feats.pkl", "rb"))
    P = load_pairs(F, "pairs.pkl")
    C = load_pairs(F, "closure.pkl") if (CACHE / "closure.pkl").exists() else {}
    C.pop("_done", None)
    rng = random.Random(0)
    S = OUT / "sheets"
    S.mkdir(parents=True, exist_ok=True)
    for old in S.glob("*.jpg"):
        old.unlink()  # our own previous output

    def pick(name, cond, pages=1, key=None, items=None):
        sel = [kv for kv in (items or list(P.items())) if cond(kv[1])]
        n = len(sel)
        sel = sorted(sel, key=key) if key else rng.sample(sel, min(12 * pages, n))
        print(f"{name}: {n} pairs, {min(n, 12 * pages)} shown")
        for k in range(0, min(n, 12 * pages), 12):
            make_sheet(F, sel[k:k + 12], S / f"{name}_{k // 12 + 1}.jpg")

    M = methods
    inl = lambda kv: kv[1]["inl"]
    pick("01_bytes", lambda m: m["sha"])
    pick("02_name_not_bytes", lambda m: m["name"] and not m["sha"])
    pick("03_orb_60plus", lambda m: m["inl"] >= 60 and not m["sha"], pages=2)
    pick("04_orb_25_59", lambda m: 25 <= m["inl"] < 60, pages=2)
    pick("05_orb_8_24_not_camera_roll", lambda m: 8 <= m["inl"] < 25 and not m["seq"], pages=4, key=inl)
    pick("06_orb_8_24_camera_roll", lambda m: 8 <= m["inl"] < 25 and m["seq"], pages=3, key=inl)
    pick("09_thumb_or_hash_without_orb", lambda m: M(m) and "orb" not in M(m), pages=3, key=lambda kv: kv[1]["corr"])
    pick("10_rejected_highest_corr", lambda m: not M(m) and not session_sibling(m), pages=2, key=lambda kv: -kv[1]["corr"])
    pick("11_session_siblings", session_sibling, pages=3)
    pick("12_closure_train_train", lambda m: M(m), pages=2, items=list(C.items()))
    pick("13_accepted_random", lambda m: M(m) and not m["sha"], pages=3)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for st in sys.argv[1:] or ["feats", "pairs", "decide", "sheets"]:
        {"feats": stage_feats, "pairs": stage_pairs, "reverify": stage_reverify, "decide": stage_decide, "sheets": stage_sheets}[st]()
