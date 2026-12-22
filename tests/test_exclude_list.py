"""Tests for --exclude-list in scripts/evaluate.py (dropping listed valid/test photos).
Run:  python tests/test_exclude_list.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evaluate as ev  # noqa: E402


def test_lists_are_read_as_file_names():
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.txt", Path(d) / "b.txt"
        a.write_text("# leaked photos\n./valid/images/one.jpg\n\nC:\\data\\valid\\images\\two.jpg\n", encoding="utf-8")
        b.write_text("three.jpg\n./valid/images/one.jpg\n", encoding="utf-8")
        names, info = ev.load_exclude_lists([a, b])
    assert names == {"one.jpg", "two.jpg", "three.jpg"}
    assert [i["names"] for i in info] == [2, 2] and info[0]["file"] == str(a)


def test_drop_excluded_matches_by_name_and_keeps_order():
    files = [Path("x/valid/images/one.jpg"), Path("x/valid/images/keep.jpg"), Path("x/test/images/three.jpg"),
             Path("x/test/images/ONE.jpg")]
    kept, dropped = ev.drop_excluded(files, {"one.jpg", "three.jpg", "absent.jpg"})
    assert kept == [files[1], files[3]]                        # exact file name, case-sensitive
    assert dropped == [files[0], files[2]]
    assert ev.drop_excluded(files, set()) == (files, [])


def test_header_line_names_the_lists():
    meta = {"name": "x", "quick": False, "weights": "w.pt", "weights_sha1": "0" * 40, "date": "d", "ultralytics": "u",
            "seconds": 1, "gpu_seconds": 0, "lock_wait_seconds": 0, "dataset": "ds", "imgsz": 1280,
            "excluded": {"lists": [{"file": "leak.txt", "names": 5}], "photos_dropped": 4,
                         "dropped_per_split": {"valid": 3, "test": 1}, "labelled_photos_dropped": 2, "names_not_found": 1}}
    card = {"meta": meta, "val": {}, "photo_sets": [], "photo_sets_skipped": [],
            "detection": {"photos": 0, "labelled_photos": 0, "empty_photos": 0, "by_conf": [],
                          "verdicts": {k: {"photos": 0, "detected": 0, "possible": 0, "clear": 0} for k in ("labelled", "empty")}},
            "size": {"by_size": []}}
    md = ev.to_markdown(card)
    line = next(l for l in md.splitlines() if "EXCLUDED" in l)
    assert "4 valid/test photos" in line and "valid 3, test 1" in line and "`leak.txt` (5 names)" in line
    assert "1 listed names are not in valid/test" in line
    meta["excluded"] = None
    assert "EXCLUDED" not in ev.to_markdown(card)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
