"""Tests for the cluster-level and web-truth scoring in scripts/evaluate.py.
Run:  python tests/test_cluster_scoring.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evaluate as ev  # noqa: E402


def box(x, y, s=10):
    return (x, y, x + s, y + s)


def group(x0, y0, x1, y1, strong=True):
    return {"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1, "strong": strong, "count": 3, "top": 0.7}


# ---- truth clusters
def test_no_labels_no_clusters():
    assert ev.truth_clusters([]) == []


def test_truth_cluster_reach_is_one_box_width():
    c = ev.truth_clusters([box(0, 0), box(29, 0)])            # gap 19 < 20
    assert len(c) == 1 and c[0]["count"] == 2 and (c[0]["xmin"], c[0]["xmax"]) == (0, 39)
    c = ev.truth_clusters([box(0, 0), box(30, 0)])            # gap 20: grown boxes only touch
    assert len(c) == 2 and all(x["count"] == 1 for x in c)


def test_truth_clusters_are_transitive_and_keep_every_label():
    labels = [box(0, 0), box(25, 0), box(50, 0), box(300, 300), (1, 1, 9, 9)]   # last is a duplicate of the first
    c = sorted(ev.truth_clusters(labels), key=lambda x: -x["count"])
    assert [x["count"] for x in c] == [4, 1]                   # duplicates and lone labels are kept
    assert sorted(c[0]["members"]) == [0, 1, 2, 4] and c[1]["members"] == [3]
    assert (c[0]["xmin"], c[0]["ymin"], c[0]["xmax"], c[0]["ymax"]) == (0, 0, 60, 10)


# ---- matching
def test_cover_threshold_is_30_percent_of_truth_area():
    labels = [box(0, 0, 100)]                                  # one 100 x 100 label, centre (50, 50)
    c = ev.truth_clusters(labels)
    assert ev.group_finds_cluster(group(0, 0, 30, 100), c[0], labels)          # covers exactly 30%
    assert not ev.group_finds_cluster(group(0, 0, 29, 100), c[0], labels)      # 29%, centre outside
    assert not ev.group_finds_cluster(group(200, 200, 300, 300), c[0], labels)


def test_centre_of_one_member_label_is_enough():
    # sac-style labels spread over a wide cluster; the model boxed one sac only
    labels = [box(0, 0), box(25, 0), box(50, 0), box(75, 0), box(100, 0)]
    c = ev.truth_clusters(labels)
    assert len(c) == 1
    g = group(48, -2, 62, 12)                                  # covers ~9% of the cluster, holds one centre
    assert ev.group_finds_cluster(g, c[0], labels)
    assert not ev.group_finds_cluster(group(36, 0, 49, 10), c[0], labels)      # between two sacs, 12%


def test_cluster_box_over_sac_labels_and_sac_boxes_inside_cluster_label():
    # labeller boxed sacs, model boxed the cluster
    labels = [box(0, 0), box(25, 0), box(0, 25)]
    cs, gs = ev.match_clusters(ev.truth_clusters(labels), [group(-5, -5, 40, 40)], labels)
    assert cs == ["detected"] and gs == ["match"]
    # labeller boxed the cluster, model boxed two small sacs inside it (5% of the area, no centre)
    labels = [(0, 0, 200, 200)]
    cs, gs = ev.match_clusters(ev.truth_clusters(labels), [group(10, 10, 55, 55, strong=False)], labels)
    assert cs == ["missed"] and gs == ["touch"]                # overlaps the label: not a false alarm
    cs, gs = ev.match_clusters(ev.truth_clusters(labels), [group(10, 10, 130, 130, strong=False)], labels)
    assert cs == ["possible"] and gs == ["match"]              # 36% of the area


def test_detected_beats_possible_and_missed():
    labels = [box(0, 0), box(500, 500), box(900, 0)]
    clusters = ev.truth_clusters(labels)
    groups = [group(0, 0, 10, 10, strong=False), group(-2, -2, 12, 12, strong=True),
              group(498, 498, 512, 512, strong=False), group(700, 700, 720, 720, strong=True)]
    cs, gs = ev.match_clusters(clusters, groups, labels)
    assert cs == ["detected", "possible", "missed"]
    assert gs == ["match", "match", "match", "false_alarm"]


def test_one_group_can_find_two_clusters():
    labels = [box(0, 0), box(100, 0)]
    clusters = ev.truth_clusters(labels)
    assert len(clusters) == 2
    cs, gs = ev.match_clusters(clusters, [group(0, 0, 110, 10)], labels)
    assert cs == ["detected", "detected"] and gs == ["match"]


def test_false_alarm_only_when_no_label_is_touched():
    labels = [box(0, 0, 100)]
    clusters = ev.truth_clusters(labels)
    assert ev.match_clusters(clusters, [group(100, 0, 150, 50)], labels)[1] == ["false_alarm"]   # edges touch only
    assert ev.match_clusters(clusters, [group(95, 0, 150, 20)], labels)[1] == ["touch"]
    assert ev.match_clusters([], [group(0, 0, 5, 5)], []) == ([], ["false_alarm"])


def test_bins():
    assert [ev.cluster_sac_bin(n) for n in (1, 2, 3, 4, 9, 10, 500)] == ["1", "2-3", "2-3", "4-9", "4-9", "10+", "10+"]
    px = lambda w, h: ev.cluster_px_bin({"xmin": 0, "ymin": 0, "xmax": w, "ymax": h})
    assert [px(10, 31.9), px(32, 5), px(63.9, 10), px(64, 64), px(10, 127), px(128, 1), px(4000, 3000)] == \
        ["< 32 px", "32-64 px", "32-64 px", "64-128 px", "64-128 px", "128+ px", "128+ px"]


# ---- whole section on made-up photos
def test_score_clusters_totals():
    W = H = 1000
    norm = lambda b: ((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H)
    gts = {
        "a.jpg": [norm(b) for b in (box(0, 0, 20), box(50, 0, 20), box(0, 50, 20), box(600, 600, 200))],
        "b.jpg": [norm(box(100, 100, 20))],
        "empty.jpg": [],
    }
    preds = {
        # three boxes on the 3-sac cluster (detected group); a lone 0.55 box far from any label (possible, false alarm)
        "a.jpg": {"w": W, "h": H, "boxes": [box(0, 0, 20), box(50, 0, 20), box(0, 50, 20), box(400, 100, 20)],
                  "confs": [0.4, 0.4, 0.4, 0.55]},
        # one lone box at 0.55 on the label: possible
        "b.jpg": {"w": W, "h": H, "boxes": [box(101, 101, 20)], "confs": [0.55]},
        # a confident box on an empty photo: detected false alarm
        "empty.jpg": {"w": W, "h": H, "boxes": [box(10, 10, 20)], "confs": [0.9]},
    }
    r = ev.score_clusters(preds, gts)
    assert (r["clusters"], r["found_detected"], r["found_possible"], r["missed"]) == (3, 1, 1, 1)
    sacs = {x["bin"]: x for x in r["by_sacs"]}
    assert sacs["2-3"]["found_detected"] == 1 and sacs["1"]["found_possible"] == 1 and sacs["1"]["missed"] == 1
    assert sacs["4-9"]["clusters"] == 0 and sacs["4-9"]["share_found"] is None
    px = {x["bin"]: x for x in r["by_pixels"]}
    assert px["64-128 px"]["found_detected"] == 1      # 3-sac cluster spans 70 px
    assert px["< 32 px"]["found_possible"] == 1 and px["128+ px"]["missed"] == 1
    assert sum(x["clusters"] for x in r["by_sacs"]) == sum(x["clusters"] for x in r["by_pixels"]) == 3
    d, p = r["groups"]["detected"], r["groups"]["possible"]
    assert (d["groups"], d["match"], d["false_alarm"], d["false_alarm_on_empty_photos"]) == (2, 1, 1, 1)
    assert (p["groups"], p["match"], p["false_alarm"], p["false_alarm_on_empty_photos"]) == (2, 1, 1, 0)
    assert d["false_alarm_files"] == ["empty.jpg"] and p["false_alarm_files"] == ["a.jpg"]
    assert r["share_found"] == round(2 / 3, 4)


# ---- web truth
def test_web_truth_partial_and_messy_files():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "part1.csv").write_text(
            "file,verdict,sac_count,largest_sac_px,note\n"
            "a.jpg,male_sacs_visible,12,40,\"clear, many sacs\"\n"
            "b.jpg,no_male_sacs,0,,\n"
            "c.jpg,unclear,,,blurry\n"
            "d.jpg,maybe,,,\n"                       # unknown verdict: skipped
            "e.jpg,male_sac", encoding="utf-8")      # half-written last row: skipped
        (d / "part2.csv").write_text(
            "\ufefffile,verdict,sac_count,largest_sac_px,note\n"
            "sub/F.JPG, No_Male_Sacs ,0,,\n"
            "a.jpg,no_male_sacs,0,,\n"               # conflicts with part1: first kept
            "ghost.jpg,male_sacs_visible,3,20,\n", encoding="utf-8")
        (d / "part3.csv").write_text("", encoding="utf-8")
        files = [d / "part1.csv", d / "part2.csv", d / "part3.csv", d / "part4.csv"]   # part4 does not exist
        truth, notes = ev.load_web_truth(files)
    assert {k: v["verdict"] for k, v in truth.items()} == {
        "a.jpg": "male_sacs_visible", "b.jpg": "no_male_sacs", "c.jpg": "unclear",
        "F.JPG": "no_male_sacs", "ghost.jpg": "male_sacs_visible"}
    assert truth["a.jpg"]["sac_count"] == "12"
    assert any("part1.csv: 2 row" in n for n in notes) and any("conflicting" in n for n in notes)
    assert any("part4.csv: unreadable" in n for n in notes)

    model = {"a.jpg": "detected", "b.jpg": "possible", "c.jpg": "clear", "f.jpg": "clear", "z.jpg": "clear"}
    w = ev.score_web_truth(model, truth, notes, files)
    t = w["by_truth"]
    assert (t["male_sacs_visible"]["photos"], t["male_sacs_visible"]["detected"]) == (1, 1)
    assert (t["no_male_sacs"]["photos"], t["no_male_sacs"]["possible"], t["no_male_sacs"]["clear"]) == (2, 1, 1)
    assert t["no_male_sacs"]["clear_files"] == ["f.jpg"]       # matched ignoring case
    assert t["unclear"]["clear"] == 1
    assert (w["photos_in_set"], w["photos_with_truth"], w["photos_without_truth"]) == (5, 4, 1)
    assert w["truth_rows_not_in_set"] == ["ghost.jpg"]


def test_web_truth_empty():
    truth, notes = ev.load_web_truth([])
    w = ev.score_web_truth({"a.jpg": "clear"}, truth, notes, [])
    assert truth == {} and w["photos_with_truth"] == 0 and w["photos_without_truth"] == 1


# ---- outside photos, cluster level (section g)
def test_cluster_label_and_note_files_tolerate_mess():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        assert ev.load_cluster_labels(d / "missing") == {}
        (d / "A.txt").write_text("0 0.5 0.5 0.2 0.1\n\nnot a row\n0 0.1 0.1 0 0.1\n0 0.2 0.2 0.1\n0 0.3 0.3 0.1 0.1 extra\n")
        (d / "empty.txt").write_text("")
        (d / "notes_part1.csv").write_text(
            "file,n_clusters,confidence(high/medium/low),note\n"
            "A.jpg,2,High,\"a, b\"\n"
            "b.jpg,1,sure,\n"                        # unknown rating: skipped
            "c.jpg,3", encoding="utf-8")             # half-written row: skipped
        (d / "notes_part2.csv").write_text("\ufefffile,n_clusters,confidence,note\nsub/C.JPG,3,low,\na.jpg,2,low,\n", encoding="utf-8")
        labels = ev.load_cluster_labels(d)
        conf, notes = ev.load_cluster_notes([d / "notes_part1.csv", d / "notes_part2.csv", d / "notes_part9.csv"])
    assert labels == {"a": [(0.5, 0.5, 0.2, 0.1), (0.3, 0.3, 0.1, 0.1)], "empty": []}
    assert conf == {"a": "high", "c": "low"}                   # first rating kept
    assert any("notes_part1.csv: 2 row" in n for n in notes) and any("notes_part9.csv: unreadable" in n for n in notes)


def test_cluster_boxes_are_not_regrouped():
    boxes = [box(0, 0), box(12, 0)]                            # close enough to merge under the proximity rule
    assert len(ev.truth_clusters(boxes)) == 1
    c = ev.box_clusters(boxes)
    assert [(x["xmin"], x["xmax"], x["members"]) for x in c] == [(0, 10, [0]), (12, 22, [1])]


def test_raw_cover_uses_prediction_centres_and_confidence():
    clusters = [(0, 0, 100, 100), (200, 200, 300, 300)]
    boxes = [(90, 90, 120, 120), (40, 40, 60, 60), (290, 290, 320, 320)]   # centres (105,105), (50,50), (305,305)
    confs = [0.9, 0.25, 0.9]
    assert ev.raw_covered(clusters, boxes, confs, 0.2) == [True, False]
    assert ev.raw_covered(clusters, boxes, confs, 0.35) == [False, False]
    assert ev.raw_covered(clusters, [], [], 0.2) == [False, False]


def test_score_web_clusters():
    W = H = 1000
    norm = lambda b: ((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H)
    labels = {
        "a": [norm((0, 0, 100, 100)), norm((110, 0, 140, 30)), norm((600, 600, 800, 800))],
        "b": [norm((100, 100, 150, 150))],
        "ghost": [norm((0, 0, 10, 10))],                       # label file without a photo
    }
    preds = {
        # a detected group of three boxes inside the first cluster; a weak lone box (no group) in the third;
        # a lone 0.7 box far from every label
        "A.JPG": {"w": W, "h": H, "boxes": [box(20, 20, 20), box(50, 20, 20), box(20, 50, 20), box(690, 690, 20), box(400, 100, 20)],
                  "confs": [0.4, 0.4, 0.4, 0.25, 0.7]},
        "b.jpg": {"w": W, "h": H, "boxes": [box(115, 115, 20)], "confs": [0.55]},       # possible
        "clean.jpg": {"w": W, "h": H, "boxes": [box(10, 10, 20)], "confs": [0.9]},      # true false alarm
        "clean2.jpg": {"w": W, "h": H, "boxes": [], "confs": []},
        "nolabel.jpg": {"w": W, "h": H, "boxes": [box(10, 10, 20)], "confs": [0.9]},    # male in truth, never labelled
    }
    truth = {"a.jpg": {"verdict": "male_sacs_visible"}, "b.jpg": {"verdict": "unclear"},
             "clean.jpg": {"verdict": "no_male_sacs"}, "clean2.jpg": {"verdict": "no_male_sacs"},
             "nolabel.jpg": {"verdict": "male_sacs_visible"}}
    g = ev.score_web_clusters(preds, labels, {"a": "high", "b": "low"}, truth, ["a note"])
    assert (g["photos"], g["clusters"], g["found_detected"], g["found_possible"], g["missed"]) == (2, 4, 1, 1, 2)
    assert (g["raw_0.2"], g["raw_0.35"]) == (3, 2) and g["share_raw_0.2"] == 0.75
    px = {x["bin"]: x for x in g["by_pixels"]}
    assert px["64-128 px"]["found_detected"] == 1 and px["< 32 px"]["missed"] == 1
    assert px["32-64 px"]["found_possible"] == 1 and (px["128+ px"]["missed"], px["128+ px"]["raw_0.2"], px["128+ px"]["raw_0.35"]) == (1, 1, 0)
    conf = {x["bin"]: x for x in g["by_confidence"]}
    assert set(conf) == {"high", "medium", "low"}             # "unrated" only appears when used
    assert (conf["high"]["photos"], conf["high"]["clusters"], conf["high"]["missed"]) == (1, 3, 2)
    assert (conf["low"]["photos"], conf["low"]["found_possible"]) == (1, 1) and conf["medium"]["share_found"] is None
    d, p = g["groups"]["detected"], g["groups"]["possible"]
    assert (d["groups"], d["match"], d["false_alarm"], d["false_alarm_files"]) == (2, 1, 1, ["A.JPG"])
    assert (p["groups"], p["match"], p["false_alarm"]) == (1, 1, 0)
    assert g["verdicts"] == {"photos": 2, "detected": 1, "possible": 1, "clear": 0}
    n = g["no_male_sacs"]
    assert (n["photos"], n["detected_groups"], n["possible_groups"], n["photos_with_groups"], n["files"]) == (2, 1, 0, 1, ["clean.jpg"])
    assert g["label_files_not_in_set"] == ["ghost"] and g["male_photos_without_labels"] == ["nolabel.jpg"]
    assert g["labelled_photos_not_male_in_truth"] == ["b.jpg"] and g["notes"] == ["a note"]
    rows = {r["file"]: r for r in g["per_photo"]}
    assert (rows["A.JPG"]["clusters"], rows["A.JPG"]["missed"], rows["A.JPG"]["false_alarm_groups"]) == (3, 2, 1)


def test_score_web_clusters_without_labels_notes_or_truth():
    pr = {"a.jpg": {"w": 100, "h": 100, "boxes": [], "confs": []}}
    assert ev.score_web_clusters(pr, {}) is None               # no label files at all
    assert ev.score_web_clusters(pr, {"other": [(0.5, 0.5, 0.1, 0.1)]}) is None
    g = ev.score_web_clusters(pr, {"a": [(0.5, 0.5, 0.5, 0.5)]})
    assert (g["clusters"], g["missed"], g["no_male_sacs"]) == (1, 1, None)
    assert [(x["bin"], x["photos"]) for x in g["by_confidence"] if x["photos"]] == [("unrated", 1)]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
