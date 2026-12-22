"""Tests for server/grouping.py. Run:  python tests/test_grouping.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from grouping import group_detections, photo_verdict  # noqa: E402


def box(x, y, s=10):
    return (x, y, x + s, y + s)


def test_empty():
    v, g = photo_verdict([], [])
    assert v == "clear" and g == []


def test_lone_box_below_half_is_dropped():
    assert photo_verdict([box(0, 0)], [0.49])[0] == "clear"
    assert photo_verdict([box(0, 0)], [0.36])[0] == "clear"


def test_lone_box_half_to_point_six_is_possible():
    v, g = photo_verdict([box(0, 0)], [0.5])
    assert v == "possible" and len(g) == 1 and g[0]["count"] == 1 and not g[0]["strong"]
    assert photo_verdict([box(0, 0)], [0.59])[0] == "possible"


def test_lone_box_point_six_is_detected():
    v, g = photo_verdict([box(0, 0)], [0.6])
    assert v == "detected" and g[0]["strong"]


def test_below_core_conf_never_starts_a_group():
    assert photo_verdict([box(0, 0), box(15, 0), box(30, 0)], [0.34, 0.34, 0.3])[0] == "clear"


def test_grouping_reach_is_one_box_width():
    # 10 px boxes grown by 10 px each: grown boxes intersect when the gap is under 20 px.
    g = group_detections([box(0, 0), box(29, 0)], [0.4, 0.4])   # gap 19
    assert len(g) == 1 and g[0]["count"] == 2
    g = group_detections([box(0, 0), box(30, 0)], [0.4, 0.4])   # gap 20: only touching edges
    assert g == []  # two lone boxes under 0.5, both dropped


def test_grouping_uses_longer_side():
    # 10 x 30 box grows by 30 in every direction.
    g = group_detections([(0, 0, 10, 30), (45, 0, 55, 10)], [0.4, 0.4])  # gap 35 < 30 + 10
    assert len(g) == 1


def test_grouping_is_transitive():
    g = group_detections([box(0, 0), box(25, 0), box(50, 0)], [0.4, 0.4, 0.4])
    assert len(g) == 1 and g[0]["count"] == 3 and g[0]["strong"]
    assert (g[0]["xmin"], g[0]["xmax"]) == (0, 60)


def test_pair_is_possible_unless_confident():
    assert photo_verdict([box(0, 0), box(25, 0)], [0.4, 0.45])[0] == "possible"
    v, g = photo_verdict([box(0, 0), box(25, 0)], [0.4, 0.61])
    assert v == "detected" and abs(g[0]["top"] - 0.61) < 1e-9


def test_three_boxes_is_detected():
    assert photo_verdict([box(0, 0), box(25, 0), box(0, 25)], [0.36, 0.36, 0.36])[0] == "detected"


def test_weak_box_joins_confirmed_cluster():
    # Two core boxes form a confirmed cluster; an adjacent weak box makes it three -> detected.
    v, g = photo_verdict([box(0, 0), box(25, 0), box(50, 0)], [0.4, 0.4, 0.25])
    assert v == "detected" and g[0]["count"] == 3
    assert abs(g[0]["top"] - 0.4) < 1e-9          # weak boxes never raise the top confidence
    assert g[0]["xmax"] == 60                      # but they do stretch the outline


def test_weak_box_does_not_join_single_core_box():
    v, g = photo_verdict([box(0, 0), box(25, 0)], [0.55, 0.3])
    assert v == "possible" and g[0]["count"] == 1
    assert photo_verdict([box(0, 0), box(25, 0)], [0.45, 0.3])[0] == "clear"


def test_weak_box_far_away_or_too_weak_is_ignored():
    assert photo_verdict([box(0, 0), box(25, 0), box(200, 0)], [0.4, 0.4, 0.25])[0] == "possible"
    assert photo_verdict([box(0, 0), box(25, 0), box(50, 0)], [0.4, 0.4, 0.19])[0] == "possible"


def test_weak_box_must_touch_a_core_member_not_another_weak_box():
    # weak box at x=75 is only next to the weak box at x=50, not to a core box
    g = group_detections([box(0, 0), box(25, 0), box(50, 0), box(75, 0)], [0.4, 0.4, 0.3, 0.3])
    assert g[0]["count"] == 3


def test_weak_box_joins_only_first_matching_cluster():
    # Two confirmed clusters far apart in y, a big weak box near both: joins the first only.
    b = [box(0, 0), box(25, 0), box(0, 200), box(25, 200), (0, 60, 100, 160)]
    g = group_detections(b, [0.4, 0.4, 0.4, 0.4, 0.3])
    assert sorted(x["count"] for x in g) == [2, 3] and g[0]["count"] == 3


def test_duplicates_counted_once():
    # Third box lies mostly inside the first: same sac, so the cluster stays at two.
    v, g = photo_verdict([(0, 0, 10, 10), (25, 0, 35, 10), (1, 1, 9, 9)], [0.45, 0.4, 0.4])
    assert v == "possible" and g[0]["count"] == 2
    assert g[0]["members"] == [0, 1]              # most confident first, duplicate removed


def test_duplicate_threshold_is_over_half_of_smaller_box():
    # overlap 5 x 10 = 50 = exactly half the smaller box: not a duplicate
    g = group_detections([(0, 0, 10, 10), (5, 0, 15, 10), (30, 0, 40, 10)], [0.4, 0.4, 0.4])
    assert g[0]["count"] == 3
    # overlap 6 x 10 = 60 > half: duplicate
    g = group_detections([(0, 0, 10, 10), (4, 0, 14, 10), (30, 0, 40, 10)], [0.4, 0.4, 0.4])
    assert g[0]["count"] == 2


def test_duplicate_pair_collapses_to_lone_box_and_is_dropped():
    assert photo_verdict([(0, 0, 10, 10), (1, 1, 9, 9)], [0.45, 0.4])[0] == "clear"
    assert photo_verdict([(0, 0, 10, 10), (1, 1, 9, 9)], [0.55, 0.4])[0] == "possible"


def test_weak_duplicate_does_not_add_to_count():
    v, g = photo_verdict([box(0, 0), box(25, 0), (1, 1, 9, 9)], [0.4, 0.4, 0.3])
    assert v == "possible" and g[0]["count"] == 2


def test_separate_groups_and_verdict_priority():
    b = [box(0, 0), box(500, 500), box(1000, 0), box(1025, 0)]
    v, g = photo_verdict(b, [0.55, 0.4, 0.4, 0.4])
    assert v == "possible" and len(g) == 2        # lone 0.4 at (500, 500) dropped
    v, g = photo_verdict(b + [box(1050, 0)], [0.55, 0.4, 0.4, 0.4, 0.4])
    assert v == "detected" and [x["strong"] for x in g] == [False, True]


def test_input_order_does_not_change_verdict():
    b = [box(0, 0), box(25, 0), box(50, 0), box(300, 300)]
    c = [0.4, 0.45, 0.25, 0.7]
    a = photo_verdict(b, c)
    r = photo_verdict(b[::-1], c[::-1])
    assert a[0] == r[0] == "detected"
    assert sorted(g["count"] for g in a[1]) == sorted(g["count"] for g in r[1]) == [1, 3]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
