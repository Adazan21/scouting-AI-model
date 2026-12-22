"""Tests for the pure tracking / sighting logic in scripts/scan_video.py (no model, no GPU).

Run:  python tests/test_video_tracking.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from scan_video import (SightingMerger, clock, default_every, frame_record, headline, new_state,  # noqa: E402
                        plain_duration, track_frame)

LONG = 1000


def grp(x, y, s=50, strong=True, top=0.8, count=3):
    return {"xmin": x, "ymin": y, "xmax": x + s, "ymax": y + s, "count": count, "top": top,
            "strong": strong, "members": []}


def run(frames, dt=1 / 3, shifts=None, resets=()):
    """Feed lists of groups; returns [(level, shown, record)] per frame."""
    state, out = new_state(), []
    for i, groups in enumerate(frames):
        shift = shifts[i] if shifts else (0, 0)
        state, level, shown = track_frame(state, groups, LONG, shift, i * dt, reset=i in resets)
        out.append((level, shown, frame_record(i, i * dt, shown)))
    return out


def levels(frames, **kw):
    return [r[0] for r in run(frames, **kw)]


def test_empty_is_clear():
    assert levels([[], [], []]) == ["clear"] * 3


def test_single_frame_flash_is_never_found():
    out = run([[], [grp(100, 100)], [], [], []])
    assert [r[0] for r in out] == ["clear", "confirming", "clear", "clear", "clear"]
    assert all(r[2] is None for r in out)


def test_two_frames_in_a_row_confirm():
    out = run([[grp(100, 100)], [grp(110, 105)], [grp(120, 110)]])
    assert [r[0] for r in out] == ["confirming", "found", "found"]
    assert out[0][2] is None and out[1][2] is not None


def test_two_of_three_confirms_across_one_miss():
    assert levels([[grp(100, 100)], [], [grp(100, 100)]]) == ["confirming", "clear", "found"]


def test_two_misses_drop_an_unconfirmed_track():
    assert levels([[grp(100, 100)], [], [], [grp(100, 100)]]) == ["confirming", "clear", "clear", "confirming"]


def test_far_apart_flashes_do_not_confirm_each_other():
    assert levels([[grp(100, 100)], [grp(800, 800)], [grp(100, 800)]]) == ["confirming"] * 3


def test_confirmed_is_held_one_frame_then_dropped():
    out = run([[grp(100, 100)], [grp(100, 100)], [], []])
    assert [r[0] for r in out] == ["confirming", "found", "found", "clear"]
    # The held frame is drawn but is not counted as a frame in which pollen was seen.
    assert out[2][1][0]["strong"] and out[2][1][0]["seen"] is False
    assert out[2][2] is None


def test_weak_groups_only_is_possible_and_never_found():
    weak = grp(100, 100, strong=False, top=0.5, count=1)
    out = run([[weak]] * 5)
    assert [r[0] for r in out] == ["possible"] * 5
    assert all(r[2] is None for r in out)


def test_weak_spot_under_a_held_cluster_is_hidden():
    weak = grp(105, 105, strong=False, top=0.5, count=1)
    out = run([[grp(100, 100)], [grp(100, 100)], [weak]])
    assert out[2][0] == "found" and len(out[2][1]) == 1


def test_camera_motion_needs_the_shift():
    # The cluster moves 300 px per checked frame: far more than the grown boxes reach.
    frames = [[grp(100 + 300 * i, 100)] for i in range(3)]
    assert levels(frames) == ["confirming"] * 3
    assert levels(frames, shifts=[(0, 0), (300, 0), (300, 0)]) == ["confirming", "found", "found"]


def test_held_cluster_moves_with_the_camera():
    frames = [[grp(100, 100)], [grp(100, 100)], [], [grp(500, 100)]]
    shifts = [(0, 0), (0, 0), (200, 0), (200, 0)]
    out = run(frames, shifts=shifts)
    assert [r[0] for r in out] == ["confirming", "found", "found", "found"]
    assert out[2][1][0]["xmin"] == 300  # held position moved by the shift
    assert len(out[3][1]) == 1          # re-found as the same cluster, not a new one


def test_scene_cut_resets_tracks():
    frames = [[grp(100, 100)], [grp(100, 100)], [grp(100, 100)], [grp(100, 100)]]
    assert levels(frames, resets={2}) == ["confirming", "found", "confirming", "found"]


def test_inputs_are_not_changed():
    g = grp(100, 100)
    state = new_state()
    s1, _, shown = track_frame(state, [g], LONG, (5, 5), 0.0)
    assert state == {"tracks": []} and g == grp(100, 100)
    before = repr(s1)
    track_frame(s1, [grp(100, 100)], LONG, (50, 50), 1.0)
    assert repr(s1) == before


def test_record_values_and_backdated_start():
    out = run([[], [grp(100, 100, top=0.7, count=3)], [grp(100, 100, top=0.9, count=5), grp(700, 700)],
               [grp(100, 100, top=0.65, count=4), grp(700, 700, top=0.95, count=2)]], dt=0.5)
    rec = out[2][2]
    assert rec["t"] == 1.0 and rec["start_t"] == 0.5        # first seen one frame before confirmation
    assert rec["top"] == 0.9 and rec["sacs"] == 5 and rec["clusters"] == 1   # the new cluster is still pending
    rec = out[3][2]
    assert rec["top"] == 0.95 and rec["sacs"] == 4 and rec["clusters"] == 2


def rec(i, t, top=0.8, sacs=3, start_t=None):
    return {"index": i, "t": t, "start_t": t if start_t is None else start_t, "top": top, "sacs": sacs, "clusters": 1}


def test_merger_merges_close_frames_and_splits_far_ones():
    m = SightingMerger(max_gap=2.0)
    for i, t in enumerate([1.0, 1.33, 1.67, 3.5, 10.0, 10.33]):
        m.add(rec(i, t))
    assert [(s["start"], s["end"], s["frames"]) for s in m.sightings] == [(1.0, 3.5, 4), (10.0, 10.33, 2)]
    assert [s["id"] for s in m.sightings] == [1, 2]


def test_merger_best_frame_and_peaks():
    m = SightingMerger(max_gap=2.0)
    flags = [m.add(r)[1] for r in [rec(10, 1.0, 0.7, 3), rec(20, 1.3, 0.9, 2), rec(30, 1.6, 0.9, 6), rec(40, 1.9, 0.8, 9)]]
    assert flags == [True, True, True, False]
    s = m.sightings[0]
    assert s["peak_conf"] == 0.9 and s["max_sacs"] == 9 and s["best_index"] == 30 and s["best_t"] == 1.6


def test_merger_start_is_backdated_but_never_into_the_previous_sighting():
    m = SightingMerger(max_gap=1.0)
    m.add(rec(0, 5.0, start_t=4.67))
    m.add(rec(1, 5.33, start_t=4.67))
    m.add(rec(2, 8.0, start_t=5.2))   # a track that began before the first sighting ended
    assert m.sightings[0]["start"] == 4.67 and m.sightings[0]["end"] == 5.33
    assert m.sightings[1]["start"] == 5.33 and m.sightings[1]["end"] == 8.0


def test_end_to_end_pollen_segment_between_clear_segments():
    # 3 checked frames/s: clear 0-2 s, pollen 2-4 s, clear 4-6 s, a one-frame flash at 5 s.
    frames = []
    for i in range(18):
        t = i / 3
        frames.append([grp(400 + 5 * i, 300)] if 2 <= t < 4 or i == 15 else [])
    m = SightingMerger(2.0)
    for _, _, r in run(frames):
        if r:
            m.add(r)
    assert len(m.sightings) == 1
    s = m.sightings[0]
    assert abs(s["start"] - 2.0) < 1e-9 and abs(s["end"] - 11 / 3) < 1e-9 and s["frames"] == 5


def test_default_every():
    assert default_every(30) == 10 and default_every(29.97) == 10 and default_every(60) == 20
    assert default_every(24) == 8 and default_every(2) == 1
    assert default_every(0) == 10 and default_every(float("nan")) == 10 and default_every(None) == 10


def test_wording():
    assert clock(0) == "0:00" and clock(72.9) == "1:12" and clock(3725) == "1:02:05"
    assert plain_duration(0.4) == "under a second" and plain_duration(1) == "1 second"
    assert plain_duration(45.2) == "45 seconds" and plain_duration(120) == "2 min" and plain_duration(135) == "2 min 15 s"
    assert headline(0, 30) == "No pollen sightings in 30 seconds of video"
    assert headline(1, 30) == "1 pollen sighting in 30 seconds of video"
    assert headline(3, 600) == "3 pollen sightings in 10 min of video"


def test_motion_estimator_direction():
    # Not model-dependent: checks that the measured shift has the sign track_frame expects
    # (content moving right/down between frames gives positive dx/dy).
    import numpy as np
    from scan_video import MotionEstimator
    rng = np.random.default_rng(0)
    import cv2
    big = cv2.GaussianBlur(rng.integers(0, 255, (1400, 2200, 3), dtype=np.uint8), (0, 0), 6)
    me = MotionEstimator()
    assert me.update(big[200:1280, 200:2120]) == ((0.0, 0.0), False)
    (dx, dy), cut = me.update(big[160:1240, 100:2020])   # window moved left/up: content moves right/down
    assert not cut and abs(dx - 100) < 12 and abs(dy - 40) < 12, (dx, dy)


def test_gpu_lock_takes_and_releases_only_its_own():
    import tempfile
    from scan_video import GpuLock
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "runs" / "gpu.lock"
        with GpuLock(path, owner="scan-video") as lock:
            assert lock.mine and (path / "owner.txt").read_text() == "scan-video"
        assert not path.exists()
        try:  # released even when the work fails
            with GpuLock(path):
                raise ValueError("boom")
        except ValueError:
            pass
        assert not path.exists()
        # Somebody else's lock: wait, give up, and leave it alone.
        path.mkdir()
        (path / "owner.txt").write_text("someone-else")
        try:
            with GpuLock(path, wait_s=0.01, max_wait_s=0.03):
                raise AssertionError("took a lock that was held")
        except SystemExit:
            pass
        assert (path / "owner.txt").read_text() == "someone-else"
        with GpuLock(path, enabled=False) as lock:  # --no-gpu-lock
            assert not lock.mine
        assert path.exists()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
