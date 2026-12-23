"""Tests for the round-2 web cannabis tools (pure logic only: tiling, tile <-> original coordinates, candidate
filtering, batching, verdict parsing and merging, finalize's round-2 decision).
Run:  python tests/test_web_cannabis_round2.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import finalize_web_cannabis as fin  # noqa: E402
import web_cannabis_round2_finalize as r2f  # noqa: E402
import web_cannabis_round2_prepare as prep  # noqa: E402


# ------------------------------------------------------------------------------------------ tiling / mapping
def test_axis_tiles_cover_and_overlap():
    for length in (300, 800, 801, 1536, 2048, 3264, 4000):
        t = prep.axis_tiles(length)
        assert t[0][0] == 0 and t[-1][1] == length
        assert all(b - a <= prep.TILE_MAX for a, b, _, _ in t)
        # cores partition [0, length) and lie inside their tile
        assert t[0][2] == 0 and t[-1][3] == length
        for (a, b, ca, cb), nxt in zip(t, t[1:] + [None]):
            assert a <= ca < cb <= b
            if nxt:
                assert cb == nxt[2]
                overlap = b - nxt[0]
                assert 0.07 * (b - a) <= overlap <= 0.13 * (b - a), (length, overlap, b - a)


def test_small_photo_is_one_tile():
    assert prep.photo_tiles(640, 480) == [{"row": 0, "col": 0, "rect": (0, 0, 640, 480), "core": (0, 0, 640, 480)}]


def test_smaller_tiles_for_small_sacs():
    assert prep.tile_size_for(12) < prep.tile_size_for(25) < prep.tile_size_for(60)
    assert prep.tile_size_for(None) == prep.TILE_SIZES[1]
    assert all(t["rect"][2] - t["rect"][0] <= 540 for t in prep.photo_tiles(2048, 1536, 450))


def test_tile_original_round_trip():
    rect, zoom = (658, 494, 1390, 1042), 1.9126
    for x, y in ((658, 494), (700.5, 812.25), (1390, 1042)):
        px, py = prep.to_tile(x, y, rect, zoom)
        bx, by = prep.to_orig(px, py, rect, zoom)
        assert abs(bx - x) < 1e-9 and abs(by - y) < 1e-9
    assert prep.to_tile(658, 494, rect, zoom) == (prep.MARGIN, prep.MARGIN)
    # 100 original px are 100 * zoom rendered px
    assert abs(prep.to_tile(758, 494, rect, zoom)[0] - prep.MARGIN - 100 * zoom) < 1e-9


# ------------------------------------------------------------------------------------------ candidates
def test_new_candidates_merge_and_skip_round1():
    dets = [((100, 100, 120, 120), 0.3, "v6"), ((101, 101, 121, 121), 0.2, "far"),   # same sac, both models
            ((300, 300, 320, 320), 0.1, "far"),                                      # centre inside a round-1 box
            ((500, 500, 530, 530), 0.07, "v6")]
    out = prep.new_candidates(dets, [(290, 290, 340, 340)])
    assert [c["xyxy"] for c in out] == [[100, 100, 120, 120], [500, 500, 530, 530]]
    assert out[0]["model"] == "far+v6" and out[0]["conf"] == 0.3


def test_candidates_belong_to_one_tile_and_are_capped():
    tiles = prep.photo_tiles(1600, 700)
    cands = [{"xyxy": [x, 10, x + 10, 20], "conf": x / 10000} for x in range(0, 1590, 5)]
    per = prep.assign_to_tiles(cands, tiles, cap=50)
    assert all(len(v) <= 50 for v in per.values())
    seen = [tuple(c["xyxy"]) for v in per.values() for c in v]
    assert len(seen) == len(set(seen))
    for i, v in per.items():
        assert [c["n"] for c in v] == list(range(1, len(v) + 1))
        assert all(prep.inside(prep.centre(c["xyxy"]), tiles[i]["core"]) for c in v)


def test_batches_keep_photos_together():
    photos = [(f"p{i}", [f"p{i}_{k}" for k in range(n)]) for i, n in enumerate([9, 9, 6, 6, 2, 24, 3, 12])]
    b = prep.make_batches(photos)
    flat = [t for x in b for t in x]
    assert flat == [t for _, ts in photos for t in ts]
    for _, ts in photos:
        if len(ts) <= prep.BATCH_MAX:
            assert sum(1 for x in b if set(ts) & set(x)) == 1
    assert all(len(x) <= prep.BATCH_MAX for x in b)


# ------------------------------------------------------------------------------------------ verdicts
def _tiles():
    return {"p_r0c0": {"photo_id": "p", "rect": (0, 0, 600, 600), "core": (0, 0, 570, 600), "w": 1140, "h": 600,
                       "cands": {1: {"xyxy": [100, 100, 120, 120]}, 2: {"xyxy": [200, 200, 220, 220]},
                                 3: {"xyxy": [300, 300, 320, 320]}}},
            "p_r0c1": {"photo_id": "p", "rect": (540, 0, 1140, 600), "core": (570, 0, 1140, 600), "w": 1140, "h": 600,
                       "cands": {1: {"xyxy": [800, 100, 820, 120]}}}}


def test_parse_rows_checks_and_tolerates():
    text = ("photo_id,tile_id,kind,number,x1,y1,x2,y2,note\n"
            "p,p_r0c0,candidate_real,1,,,,,\n"
            "p,p_r0c0,candidate_not,9,,,,,no such number\n"
            "p,p_r0c0,new_box,,410,50,380,80,swapped corners, unquoted comma\n"
            "p,p_r0c0,new_box,,2000,50,2030,80,review px by mistake\n"
            "p,p_r0c0,Grey Region,,10,10,60,60,\n"
            "p,nope,tile_done,,,,,,complete\n"
            "p,p_r0c0,tile_done,,,,,,incomplete: too dense\n")
    probs = []
    rows = r2f.parse_rows(text, "b.csv", _tiles(), probs)
    assert [r["kind"] for r in rows] == ["candidate_real", "new_box", "grey_region", "tile_done"]
    assert rows[1]["box"] == (380, 50, 410, 80) and rows[1]["note"] == "swapped corners, unquoted comma"
    assert rows[3]["complete"] is False
    assert len(probs) == 3


def _row(tid, kind, number=None, box=None, note="", complete=None):
    r = {"photo_id": "p", "tile_id": tid, "kind": kind, "number": number, "box": box, "note": note, "file": "t"}
    if kind == "tile_done":
        r["complete"] = complete
    return r


def test_combine_full_photo():
    r1 = [((10, 10, 30, 30), "real_sac", ""), ((50, 50, 70, 70), "real_sac", ""),      # 2nd: reported wrong
          ((90, 90, 110, 110), "not_sac", ""),                                         # reported as a sac
          ((400, 400, 420, 420), "unclear", ""), ((450, 450, 470, 470), "unclear", "")]  # 1st re-boxed below
    rows = [_row("p_r0c0", "candidate_real", 1), _row("p_r0c0", "candidate_unclear", 2),   # 3 left unjudged
            _row("p_r0c0", "new_box", box=(11, 11, 31, 31)),                                # duplicate of round 1
            _row("p_r0c0", "new_box", box=(401, 401, 419, 421)),
            _row("p_r0c0", "round1_wrong", box=(52, 49, 69, 71), note="green: not a sac"),
            _row("p_r0c0", "round1_wrong", box=(90, 92, 108, 110), note="red: is a sac"),
            _row("p_r0c0", "grey_region", box=(500, 100, 560, 160)),
            _row("p_r0c1", "candidate_real", 1),
            _row("p_r0c0", "tile_done", complete=True), _row("p_r0c1", "tile_done", complete=True)]
    e = r2f.combine_photo(1140, 600, r1, _tiles(), rows)
    assert e["status"] == "full" and e["n_merged"] == 1
    kept = [tuple(b) for b in e["kept"]]
    assert (10, 10, 30, 30) in kept and (50, 50, 70, 70) not in kept and (90, 90, 110, 110) in kept
    assert (100, 100, 120, 120) in kept and (800, 100, 820, 120) in kept and (401, 401, 419, 421) in kept
    assert len(kept) == 5
    assert e["grey_src"] == {"candidate unclear": 1, "candidate unjudged": 1, "round-1 unclear box": 1, "grey_region": 1}
    assert e["round1_wrong"] == {"green_not_sac": 1, "red_is_sac": 1}


def test_combine_incomplete_tile_greys_its_core():
    rows = [_row("p_r0c0", "candidate_real", 1), _row("p_r0c0", "tile_done", complete=True),
            _row("p_r0c1", "tile_done", complete=False)]
    e = r2f.combine_photo(1140, 600, [], _tiles(), rows)
    assert e["status"] == "partial" and e["tiles_incomplete"] == ["p_r0c1"]
    assert [570, 0, 1140, 600] in e["grey"]
    # a tile without any tile_done row counts as unfinished too
    e = r2f.combine_photo(1140, 600, [], _tiles(), rows[:2])
    assert e["tiles_missing"] == ["p_r0c1"] and e["status"] == "partial"


def test_clump_box_is_greyed():
    rows = [_row("p_r0c0", "new_box", box=(100, 300, 200, 400)), _row("p_r0c0", "new_box", box=(110, 310, 130, 330)),
            _row("p_r0c0", "new_box", box=(150, 350, 170, 370)), _row("p_r0c0", "tile_done", complete=True),
            _row("p_r0c1", "tile_done", complete=True)]
    t = _tiles()
    for v in t.values():
        v["cands"] = {}
    e = r2f.combine_photo(1140, 600, [], t, rows)
    assert e["n_container"] == 1 and len(e["kept"]) == 2


def test_decide_round2():
    man = {"w": 1000, "h": 1000}
    d = fin.decide_round2({"status": "full", "kept": [[10, 10, 30, 30]], "grey": [[500, 500, 700, 700]]}, man)
    assert d["decision"] == "positive" and d["windows"] is None and abs(d["grey_frac"] - 0.04) < 1e-6
    d = fin.decide_round2({"status": "full", "kept": [[10, 10, 30, 30]], "grey": [[0, 0, 1000, 500]]}, man)
    assert d["decision"] == "skip"                                          # 50 % grey > 45 %
    d = fin.decide_round2({"status": "partial", "kept": [[100, 100, 200, 200]], "grey": [[0, 0, 1000, 500]]}, man)
    assert d["decision"] == "positive" and d["windows"] is not None        # falls back to islands
    d = fin.decide_round2({"status": "full", "kept": [], "grey": []}, man)
    assert d["decision"] == "skip"


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
