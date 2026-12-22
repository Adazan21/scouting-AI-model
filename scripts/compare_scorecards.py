"""Side-by-side comparison of two scorecards made by scripts/evaluate.py.

    python scripts\\compare_scorecards.py runs\\scorecards\\far.json runs\\scorecards\\neg.json [--out file.md]

Prints a markdown table (A, B, B minus A). Percentages differ in points. The "better" column
says which card wins a row where one direction is clearly good (more found, fewer false alarms).
Without --out the table is also written to runs/scorecards/compare_<A>_vs_<B>.md.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def rows(c):
    """Flatten a scorecard into (section, label, value, kind, good) rows.
    kind: 'f3' three decimals, 'pct' share shown in percent, 'int' count; good: +1 higher is
    better, -1 lower is better, 0 no judgement."""
    out = []
    for s, v in c.get("val", {}).items():
        for k, lab in (("precision", "precision"), ("recall", "recall"), ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95")):
            out.append(("(a) val", f"{s} {lab}", v[k], "f3", 1))
    d = c.get("detection", {})
    for r in d.get("by_conf", []):
        out.append(("(b) sacs", f"conf {r['conf']}: sacs found (of {r['sacs_labelled']})", r["share_found"], "pct", 1))
        out.append(("(b) sacs", f"conf {r['conf']}: extra boxes", r["extra_boxes"], "int", -1))
        out.append(("(b) sacs", f"conf {r['conf']}: empty photos flagged (of {r['empty_photos']})", r["empty_photos_flagged"], "int", -1))
    v = d.get("verdicts")
    if v:
        n = v["labelled"]["photos"]
        out.append(("(b) verdict", f"photos with sacs: detected (of {n})", v["labelled"]["detected"], "int", 1))
        out.append(("(b) verdict", f"photos with sacs: possible (of {n})", v["labelled"]["possible"], "int", 0))
        out.append(("(b) verdict", f"photos with sacs: clear = missed (of {n})", v["labelled"]["clear"], "int", -1))
        n = v["empty"]["photos"]
        out.append(("(b) verdict", f"empty photos: detected (of {n})", v["empty"]["detected"], "int", -1))
        out.append(("(b) verdict", f"empty photos: possible (of {n})", v["empty"]["possible"], "int", -1))
    for r in c.get("size", {}).get("by_size", []):
        if r["sacs"] and not r["bin"].startswith("0-"):
            out.append(("(c) size", f"{r['bin']} found (of {r['sacs']})", r["share_found"], "pct", 1))
    for s in c.get("photo_sets", []):
        good = {"clear": -1, "detected": 1}.get(s["expect"], 0)
        out.append(("(d) photos", f"{s['title']}: detected (of {s['photos']})", s["detected"], "int", good))
        out.append(("(d) photos", f"{s['title']}: possible (of {s['photos']})", s["possible"], "int", -1 if s["expect"] == "clear" else 0))
    e = c.get("clusters")
    if e:
        def cl(title, t):
            n = t["clusters"]
            if not n:
                return
            out.append(("(e) clusters", f"{title}: found by a detected group (of {n})", t["found_detected"], "int", 1))
            out.append(("(e) clusters", f"{title}: found only by a possible group (of {n})", t["found_possible"], "int", 0))
            out.append(("(e) clusters", f"{title}: missed (of {n})", t["missed"], "int", -1))
        cl("truth clusters", e)
        for k in ("detected", "possible"):
            out.append(("(e) clusters", f"false-alarm {k} groups", e["groups"][k]["false_alarm"], "int", -1))
        for r in e["by_sacs"]:
            cl(f"clusters of {r['bin']} sac(s)", r)
        for r in e["by_pixels"]:
            cl(f"clusters with long side {r['bin']}", r)
    w = c.get("web_truth")
    if w:
        good = {"male_sacs_visible": (1, 0, -1), "no_male_sacs": (-1, -1, 1), "unclear": (0, 0, 0)}
        for t, v in w["by_truth"].items():
            for k, g in zip(("detected", "possible", "clear"), good.get(t, (0, 0, 0))):
                out.append(("(f) web truth", f"truth {t}: {k} (of {v['photos']})", v[k], "int", g))
    g = c.get("web_clusters")
    if g:
        sec = "(g) outside clusters"

        def wc(title, t):
            n = t["clusters"]
            if not n:
                return
            out.append((sec, f"{title}: found by a detected group (of {n})", t["found_detected"], "int", 1))
            out.append((sec, f"{title}: found only by a possible group (of {n})", t["found_possible"], "int", 0))
            out.append((sec, f"{title}: missed (of {n})", t["missed"], "int", -1))
            for lvl in g.get("raw_conf_levels", []):
                out.append((sec, f"{title}: raw box at conf >= {lvl} inside (of {n})", t[f"raw_{lvl}"], "int", 1))
        wc("labelled clusters", g)
        for r in g["by_pixels"]:
            wc(f"clusters with long side {r['bin']}", r)
        for r in g["by_confidence"]:
            wc(f"annotator confidence {r['bin']}", r)
        for k in ("detected", "possible"):
            out.append((sec, f"{k} groups touching no labelled cluster (may be real)", g["groups"][k]["false_alarm"], "int", 0))
        n = g.get("no_male_sacs")
        if n:
            for k in ("detected", "possible"):
                out.append((sec, f"{k} groups on photos with no male sacs (of {n['photos']} photos)", n[f"{k}_groups"], "int", -1))
    return out


def fmt(v, kind):
    if v is None:
        return "-"
    return f"{v:.3f}" if kind == "f3" else f"{100 * v:.0f}%" if kind == "pct" else str(v)


def fmt_diff(a, b, kind):
    if a is None or b is None:
        return "-"
    d = b - a
    if kind == "f3":
        return f"{d:+.3f}"
    if kind == "pct":
        return f"{100 * d:+.0f} pt"
    return f"{d:+d}"


def compare(A, B):
    na, nb = A["meta"]["name"], B["meta"]["name"]
    if na == nb:
        na, nb = na + " (A)", nb + " (B)"
    ra = {(s, l): (v, k, g) for s, l, v, k, g in rows(A)}
    rb = {(s, l): (v, k, g) for s, l, v, k, g in rows(B)}
    keys = list(ra) + [k for k in rb if k not in ra]
    L = [f"# Scorecards: {na} (A) vs {nb} (B)", ""]
    for tag, c in (("A", A), ("B", B)):
        m = c["meta"]
        L.append(f"- {tag} = **{m['name']}**: `{m['weights']}` ({m['date']})" + (" QUICK subset" if m["quick"] else ""))
    if A["meta"]["quick"] != B["meta"]["quick"]:
        L.append("- WARNING: one card is a --quick subset, the numbers are not comparable")
    L += ["", f"| section | measure | {na} | {nb} | B - A | better |", "|---|---|---|---|---|---|"]
    wins = {na: 0, nb: 0}
    for key in keys:
        va, kind, good = ra.get(key, (None, None, 0))
        vb, kind_b, good_b = rb.get(key, (None, None, 0))
        kind, good = kind or kind_b, good or good_b
        better = ""
        if va is not None and vb is not None and good and va != vb:
            # ignore differences too small to show
            if not (kind == "f3" and abs(vb - va) < 0.0005) and not (kind == "pct" and abs(vb - va) < 0.005):
                better = nb if (vb - va) * good > 0 else na
                wins[better] += 1
        L.append(f"| {key[0]} | {key[1]} | {fmt(va, kind)} | {fmt(vb, kind)} | {fmt_diff(va, vb, kind)} | {better} |")
    L += ["", f"Rows won: {na} {wins[na]}, {nb} {wins[nb]} (rows are not equally important; read the table)."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out")
    args = ap.parse_args()
    A, B = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    md = compare(A, B)
    out = Path(args.out) if args.out else REPO / "runs" / "scorecards" / f"compare_{A['meta']['name']}_vs_{B['meta']['name']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
