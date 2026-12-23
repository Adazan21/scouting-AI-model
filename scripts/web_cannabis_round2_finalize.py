"""Merge the round-1 and round-2 verdicts of the web cannabis male photos into one label set per photo.

Reads   web_cannabis/round2/manifest.csv          tiles, tile rectangles and yellow candidates (original px)
        web_cannabis/round2/verdicts/*.csv        photo_id,tile_id,kind,number,x1,y1,x2,y2,note
        round-1 verdicts and review manifest       via scripts/finalize_web_cannabis.py
Writes  web_cannabis/round2/combined.json         per photo: kept boxes, grey regions, status (read by
                                                  finalize_web_cannabis.py --round2)
        web_cannabis/round2/round2_report.md      counts and every parse problem
        web_cannabis/round2/preview/*.jpg         the training copy finalize --round2 would write (grey filled),
                                                  boxes drawn by origin, for a random 40 photos

Per photo (only photos with at least one round-2 verdict row are listed in combined.json; the others keep their
round-1 treatment):
  labels = round-1 real_sac + candidate_real + new_box + round-1 red boxes reported as round1_wrong (they are sacs),
           minus round-1 green boxes reported as round1_wrong (not sacs); duplicates (IoU > 0.6) merged, earlier
           source wins (round 1, then candidates, then new boxes). A label enclosing two or more other labels (a
           clump box) is greyed instead of kept; a label lying inside exactly one larger label is dropped.
  grey   = round-1 unclear / unreviewed boxes that no label now covers, candidate_unclear and unjudged yellow
           candidates, grey_region rectangles (all grown by 10 % per side as in round 1), clump boxes, and the whole
           own area ("core", dashed blue on the tile) of every tile that is not `tile_done complete` (incomplete or
           never finished). Labels are never greyed.
  status = full when every tile of the photo is `complete`, else partial.
finalize_web_cannabis.py --round2 then makes a full photo a FULL positive (skipped when > 45 % grey) and a partial
photo a positive with its unfinished tiles greyed, falling back to islands when that grey exceeds 45 %.

    .venv-rocm\\Scripts\\python.exe scripts\\web_cannabis_round2_finalize.py [--previews 40] [--seed 0]
CPU only.
"""
import argparse
import csv
import io
import json
import random
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import finalize_web_cannabis as fin  # noqa: E402

WEBC = REPO / "web_cannabis"
R2 = WEBC / "round2"
VERD2, PREV2 = R2 / "verdicts", R2 / "preview"
COMBINED = R2 / "combined.json"
DUP_IOU = 0.6
COVER_IOU = 0.3            # a round-1 unclear box with a label this close (or the label's centre inside) is re-judged
TILE_TOL = 40              # a new box / region may stick out of its tile by this many original px

KINDS = {
    "candidate_real": "candidate_real", "cand_real": "candidate_real", "real": "candidate_real", "real_sac": "candidate_real",
    "candidate_not": "candidate_not", "cand_not": "candidate_not", "not": "candidate_not", "not_sac": "candidate_not",
    "candidate_not_sac": "candidate_not",
    "candidate_unclear": "candidate_unclear", "cand_unclear": "candidate_unclear", "unclear": "candidate_unclear",
    "new_box": "new_box", "new": "new_box", "newbox": "new_box", "new_sac": "new_box",
    "grey_region": "grey_region", "gray_region": "grey_region", "grey": "grey_region", "gray": "grey_region",
    "round1_wrong": "round1_wrong", "round_1_wrong": "round1_wrong", "r1_wrong": "round1_wrong",
    "tile_done": "tile_done", "done": "tile_done",
}
CAND_KINDS = ("candidate_real", "candidate_not", "candidate_unclear")
RECT_KINDS = ("new_box", "grey_region", "round1_wrong")


# ============================================================================== parsing (pure)
def _num(s):
    s = (s or "").strip().strip("`'\"").replace("px", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_rows(text, fname, tiles, problems):
    """text of one verdict csv -> list of dicts {photo_id, tile_id, kind, number, box, note, file}.
    tiles: {tile_id: {"photo_id", "rect", "w", "h", "cands": {n: ...}}}. Bad rows are reported and skipped."""
    out = []
    for ln, row in enumerate(csv.reader(io.StringIO(text.replace("\x00", ""), newline="")), 1):
        row = [c.strip() for c in row]
        if not any(row) or row[0].startswith("```") or row[0].startswith("#"):
            continue
        if fin.norm(row[0]).lstrip("\ufeff") in ("photo_id", "photo"):
            continue
        row += [""] * (9 - len(row))
        pid, tid = row[0].strip("`'\" "), row[1].strip("`'\" ")
        where = f"{fname}:{ln}"
        if tid not in tiles:
            problems.append(f"{where}: unknown tile_id {tid!r}")
            continue
        t = tiles[tid]
        if pid != t["photo_id"]:
            if pid:
                problems.append(f"{where}: photo_id {pid!r} does not match tile {tid} (tile's photo used)")
            pid = t["photo_id"]
        kind = KINDS.get(fin.norm(row[2]))
        if kind is None:
            problems.append(f"{where}: kind {row[2]!r} not understood")
            continue
        note = ", ".join(c for c in row[8:] if c)
        r = {"photo_id": pid, "tile_id": tid, "kind": kind, "number": None, "box": None, "note": note, "file": fname}
        if kind in CAND_KINDS:
            m = re.fullmatch(r"#?(\d+)(?:\.0+)?", row[3])
            if not m or int(m.group(1)) not in t["cands"]:
                problems.append(f"{where}: {tid}: candidate number {row[3]!r} does not exist (tile has {len(t['cands'])})")
                continue
            r["number"] = int(m.group(1))
        elif kind in RECT_KINDS:
            v = [_num(x) for x in row[4:8]]
            if any(x is None for x in v):
                problems.append(f"{where}: {tid}: {kind} needs four numbers x1,y1,x2,y2, got {row[4:8]!r}")
                continue
            x1, y1, x2, y2 = min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])
            tx1, ty1, tx2, ty2 = t["rect"]
            if x2 - x1 < 2 or y2 - y1 < 2:
                problems.append(f"{where}: {tid}: {kind} {v} is empty")
                continue
            if x1 < tx1 - TILE_TOL or y1 < ty1 - TILE_TOL or x2 > tx2 + TILE_TOL or y2 > ty2 + TILE_TOL:
                problems.append(f"{where}: {tid}: {kind} {[round(a) for a in v]} lies outside the tile "
                                f"x {tx1}-{tx2} y {ty1}-{ty2} (review-image pixels instead of original?)")
                continue
            r["box"] = (max(0.0, x1), max(0.0, y1), min(float(t["w"]), x2), min(float(t["h"]), y2))
        elif kind == "tile_done":
            r["complete"] = bool(re.match(r"\s*complete\b", note, re.I)) and not re.match(r"\s*incomplete", note, re.I)
        out.append(r)
    return out


# ============================================================================== merging (pure)
def nesting(boxes, notes, area_ratio=fin.NEST_AREA, inside_share=fin.NEST_INSIDE):
    """-> (demoted, dropped) index sets, with round 1's rule: a box holding >= 2 others, or noted cluster/several and
    holding one, is a clump (demoted to grey); a box holding exactly one smaller box keeps itself, the inner is dropped."""
    area = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    inside = defaultdict(list)
    for a in range(len(boxes)):
        for b in range(len(boxes)):
            if a != b and area[a] >= area_ratio * area[b]:
                iw = min(boxes[a][2], boxes[b][2]) - max(boxes[a][0], boxes[b][0])
                ih = min(boxes[a][3], boxes[b][3]) - max(boxes[a][1], boxes[b][1])
                if iw > 0 and ih > 0 and iw * ih >= inside_share * area[b]:
                    inside[a].append(b)
    demoted = {a for a in inside if len(inside[a]) >= 2 or re.search(r"cluster|several|multiple|two|three|group", notes[a], re.I)}
    dropped = {inside[a][0] for a in inside if a not in demoted and len(inside[a]) == 1} - demoted
    return demoted, dropped


def combine_photo(w, h, r1, tiles, rows):
    """Merge one photo.
    r1:    [(xyxy, verdict, note)] round-1 boxes, verdict real_sac | not_sac | unclear (unreviewed = unclear)
    tiles: {tile_id: {"rect", "core", "cands": {n: {"xyxy": ..}}}} all tiles of the photo
    rows:  parsed round-2 rows of the photo (parse_rows)
    -> entry dict for combined.json"""
    cnt = Counter(r["kind"] for r in rows)
    probs = []
    # tile status
    done = {}
    for r in rows:
        if r["kind"] == "tile_done":
            done[r["tile_id"]] = done.get(r["tile_id"], True) and r["complete"]
    complete = [t for t in tiles if done.get(t) is True]
    incomplete = [t for t in tiles if done.get(t) is False]
    missing = [t for t in tiles if t not in done]

    # candidates: last verdict per (tile, number) wins
    cv = {}
    for r in rows:
        if r["kind"] in CAND_KINDS:
            cv[(r["tile_id"], r["number"])] = (r["kind"], r["note"])
    # round-1 corrections: match each round1_wrong rectangle to the closest round-1 green / red box
    wrong_green, wrong_red = set(), set()
    for r in rows:
        if r["kind"] != "round1_wrong":
            continue
        best, bi = 0.0, None
        for i, (b, v, _) in enumerate(r1):
            if v not in ("real_sac", "not_sac"):
                continue
            s = fin.iou(b, r["box"])
            cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                s = max(s, 0.25)
            if s > best:
                best, bi = s, i
        if bi is None or best < 0.2:
            probs.append(f"{r['tile_id']}: round1_wrong {[round(x) for x in r['box']]} matches no green/red round-1 box")
            continue
        (wrong_green if r1[bi][1] == "real_sac" else wrong_red).add(bi)

    # labels in priority order
    labels, notes, src = [], [], []
    for i, (b, v, note) in enumerate(r1):
        if (v == "real_sac" and i not in wrong_green) or (v == "not_sac" and i in wrong_red):
            labels.append(tuple(b)); notes.append(note or ""); src.append("round1" if v == "real_sac" else "round1_fixed")
    grey, gsrc = [], Counter()
    for tid, t in sorted(tiles.items()):
        for n, c in sorted(t["cands"].items()):
            k, note = cv.get((tid, n), ("unjudged", ""))
            if k == "candidate_real":
                labels.append(tuple(c["xyxy"])); notes.append(note); src.append("candidate")
            elif k in ("candidate_unclear", "unjudged"):
                grey.append(fin.padded(c["xyxy"], w, h)); gsrc["candidate " + k.replace("candidate_", "")] += 1
    for r in rows:
        if r["kind"] == "new_box":
            labels.append(r["box"]); notes.append(r["note"]); src.append("new_box")
    kept_i, merged = [], 0
    for i, b in enumerate(labels):
        if any(fin.iou(b, labels[k]) > DUP_IOU for k in kept_i):
            merged += 1
            continue
        kept_i.append(i)
    kb = [labels[i] for i in kept_i]
    demoted, dropped = nesting(kb, [notes[i] for i in kept_i])
    kept = [kb[j] for j in range(len(kb)) if j not in demoted and j not in dropped]
    kept_from = [src[kept_i[j]] for j in range(len(kb)) if j not in demoted and j not in dropped]
    kept_src = Counter(kept_from)
    n_cluster = sum(1 for j in range(len(kb)) if j not in demoted and j not in dropped
                    and re.search(r"cluster", notes[kept_i[j]], re.I))
    for j in demoted:
        grey.append(fin.padded(kb[j], w, h)); gsrc["clump box"] += 1
    # round-1 unclear boxes nobody re-judged
    for b, v, _ in r1:
        if v != "unclear":
            continue
        covered = any(fin.iou(b, k) > COVER_IOU or (b[0] <= (k[0] + k[2]) / 2 <= b[2] and b[1] <= (k[1] + k[3]) / 2 <= b[3])
                      for k in kept)
        if not covered:
            grey.append(fin.padded(b, w, h)); gsrc["round-1 unclear box"] += 1
    for r in rows:
        if r["kind"] == "grey_region":
            grey.append(fin.padded(r["box"], w, h)); gsrc["grey_region"] += 1
    for tid in incomplete + missing:
        grey.append(tuple(tiles[tid]["core"])); gsrc["unfinished tile"] += 1
    status = "full" if not incomplete and not missing else "partial"
    return {"status": status, "kept": [[round(v, 1) for v in b] for b in kept],
            "grey": [[round(v, 1) for v in b] for b in grey], "grey_src": dict(gsrc),
            "kept_from": kept_from, "kept_src": dict(kept_src), "n_cluster": n_cluster, "n_merged": merged, "n_container": len(demoted),
            "n_inner": len(dropped), "tiles_total": len(tiles), "tiles_complete": len(complete),
            "tiles_incomplete": sorted(incomplete), "tiles_missing": sorted(missing),
            "round1_wrong": {"green_not_sac": len(wrong_green), "red_is_sac": len(wrong_red)},
            "rows": dict(cnt), "problems": probs}


# ============================================================================== io
def load_tiles():
    tiles = {}
    for r in fin.read_csv(R2 / "manifest.csv"):
        tiles[r["tile_id"]] = {
            "photo_id": r["photo_id"], "batch": r["batch"], "w": int(r["orig_width"]), "h": int(r["orig_height"]),
            "rect": tuple(int(r[f"tile_{k}"]) for k in ("x1", "y1", "x2", "y2")),
            "core": tuple(int(r[f"core_{k}"]) for k in ("x1", "y1", "x2", "y2")),
            "cands": {c["n"]: c for c in json.loads(r["candidates"] or "[]")}}
    return tiles


def render_preview(src, man, d, entry, out):
    """Training copy as finalize would write it (grey filled, <= MAX_SIDE), boxes coloured by origin."""
    from PIL import Image, ImageDraw
    import numpy as np
    w, h = man["w"], man["h"]
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.size != (w, h):
            raise RuntimeError(f"{src}: size {im.size} differs from the manifest ({w}x{h})")
        if d["grey"] or d["windows"] is not None:
            arr = np.asarray(im).copy()
            arr[fin.grey_mask(w, h, d["grey"], d["kept"], d["windows"])] = fin.GREY
            im = Image.fromarray(arr)
    s = min(1.0, 1800 / max(w, h))
    im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    srcmap = entry.get("kept_from") or ["?"] * len(d["kept"])
    col = {"round1": (0, 255, 0), "round1_fixed": (0, 255, 0), "candidate": (0, 220, 255), "new_box": (255, 0, 255)}
    for b, o in zip(d["kept"], srcmap):
        dr.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=col.get(o, (255, 255, 255)), width=2)
    cap = (f"{man['id']}  {d['decision']} {d['coverage']}  labels {len(d['kept'])}  grey {d['grey_frac']:.0%}  "
           f"green=round 1, cyan=candidate_real, magenta=new_box")
    canvas = Image.new("RGB", (im.width, im.height + 24), (0, 0, 0))
    canvas.paste(im, (0, 0))
    ImageDraw.Draw(canvas).text((4, im.height + 4), cap, fill=(255, 255, 255))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, "JPEG", quality=85)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--previews", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", help="preview exactly these photo ids")
    args = ap.parse_args()

    if not (R2 / "manifest.csv").exists():
        raise SystemExit("web_cannabis/round2/manifest.csv missing: run scripts/web_cannabis_round2_prepare.py first")
    tiles = load_tiles()
    by_photo = defaultdict(dict)
    for tid, t in tiles.items():
        by_photo[t["photo_id"]][tid] = t
    sources, manifest = fin.load_inputs()
    problems = []
    photos, _ = fin.parse_verdicts(manifest, problems)
    problems = []          # round-1 parse problems are finalize's business

    files = sorted(VERD2.glob("*.csv")) if VERD2.is_dir() else []
    rows = defaultdict(list)
    for p in files:
        try:
            text = p.read_bytes().decode("utf-8-sig", errors="replace")
        except OSError as e:
            problems.append(f"{p.name}: cannot read ({e})")
            continue
        for r in parse_rows(text, p.name, tiles, problems):
            rows[r["photo_id"]].append(r)
    batches_expected = sorted({t["batch"] for t in tiles.values()})
    present = {p.stem for p in files}

    combined = {}
    for pid in sorted(rows):
        man = manifest[pid]
        rec = photos.get(pid, {"boxes": {}})
        r1 = []
        for n, b in sorted(man["boxes"].items()):
            v, note = rec["boxes"].get(n, ("unclear", "not reviewed"))
            r1.append((b, v, note))
        e = combine_photo(man["w"], man["h"], r1, by_photo[pid], rows[pid])
        problems += [f"{pid}: {x}" for x in e.pop("problems")]
        combined[pid] = e
    R2.mkdir(parents=True, exist_ok=True)
    COMBINED.write_text(json.dumps({"note": "written by scripts/web_cannabis_round2_finalize.py; boxes in ORIGINAL px",
                                    "photos": combined}, indent=1), encoding="utf-8")

    # decisions as finalize --round2 would take them, and previews
    dec = Counter()
    fracs = []
    for pid, e in combined.items():
        d = fin.decide_round2(e, manifest[pid])
        e["_decision"] = d["decision"] if d["decision"] == "skip" else ("islands" if d["windows"] is not None else "full positive")
        dec[e["_decision"]] += 1
        if d["decision"] == "positive":
            fracs.append(d["grey_frac"])
    if PREV2.is_dir():
        shutil.rmtree(PREV2)
    pool = [p for p in combined if combined[p]["_decision"] != "skip"]
    pick = [p for p in (args.only or []) if p in combined] or random.Random(args.seed).sample(pool, min(args.previews, len(pool)))
    for pid in pick:
        e = combined[pid]
        d = fin.decide_round2(e, manifest[pid])
        try:
            render_preview(WEBC / "images" / sources[pid]["file"], manifest[pid], d, e, PREV2 / f"{pid}.jpg")
        except (RuntimeError, OSError) as ex:
            problems.append(f"{pid}: preview failed: {ex}")

    # report
    tot = Counter()
    for e in combined.values():
        tot.update(e["rows"])
        tot["labels"] += len(e["kept"])
        for k, v in e["kept_src"].items():
            tot["labels from " + k] += v
        tot["tiles complete"] += e["tiles_complete"]
        tot["tiles incomplete"] += len(e["tiles_incomplete"])
        tot["tiles without tile_done"] += len(e["tiles_missing"])
        tot["duplicates merged"] += e["n_merged"]
        tot["clump boxes greyed"] += e["n_container"]
        tot["round1 green -> not sac"] += e["round1_wrong"]["green_not_sac"]
        tot["round1 red -> sac"] += e["round1_wrong"]["red_is_sac"]
    st = Counter(e["status"] for e in combined.values())
    R = ["# Web cannabis round 2: merged verdicts", "",
         f"Verdict files: {len(files)} of {len(batches_expected)} batches "
         f"(missing: {', '.join(b for b in batches_expected if b not in present)[:2000] or 'none'}).",
         f"Target photos in the round-2 manifest: {len(by_photo)}; photos with round-2 verdicts: {len(combined)} "
         f"(full {st['full']}, partial {st['partial']}).", "",
         "Decision finalize --round2 will take: " + (", ".join(f"{k} {v}" for k, v in dec.most_common()) or "none"), ""]
    if fracs:
        R += [f"Grey share of the positives: median {statistics.median(fracs):.1%}, max {max(fracs):.1%}", ""]
    R += ["## Counts", "", "| item | n |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(tot.items())]
    R += ["", "## Photos", "", "| photo | status | decision | tiles complete | labels | grey regions | rows |", "|---|---|---|---|---|---|---|"]
    for pid, e in sorted(combined.items()):
        R.append(f"| {pid} | {e['status']} | {e['_decision']} | {e['tiles_complete']}/{e['tiles_total']} | {len(e['kept'])} | "
                 f"{len(e['grey'])} | {', '.join(f'{k} {v}' for k, v in sorted(e['rows'].items()))} |")
    R += ["", f"## Problems ({len(problems)})", ""] + ([f"- {p}" for p in problems[:500]] or ["none"])
    R += ["", "Previews: " + ", ".join(sorted(pick))]
    (R2 / "round2_report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    for e in combined.values():
        e.pop("_decision", None)

    print(f"verdict files {len(files)}/{len(batches_expected)}; photos with round-2 rows {len(combined)} "
          f"(full {st['full']}, partial {st['partial']})")
    print("  decisions:", dict(dec))
    print("  rows:", {k: v for k, v in sorted(tot.items())})
    print(f"  problems {len(problems)}; previews {len(pick)} -> {PREV2}")
    for p in problems[:15]:
        print("   ", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
