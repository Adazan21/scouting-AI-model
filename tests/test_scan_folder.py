"""Tests for the pure parts of scripts/scan_folder.py (no model). Run:  python tests/test_scan_folder.py"""
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import scan_folder as sf  # noqa: E402


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def rec(file, verdict, lat=None, lon=None, top=0.0, **kw):
    r = {"file": file, "verdict": verdict, "clusters": 1 if verdict in sf.FLAGGED else 0,
         "sacs": 3 if verdict in sf.FLAGGED else 0, "top_confidence": top, "lat": lat, "lon": lon,
         "altitude": None, "time": "", "width": 4000, "height": 3000, "seconds": 1.0,
         "annotated": f"annotated/{Path(file).stem}.jpg" if verdict in sf.FLAGGED else "", "error": "", "groups": []}
    r.update(kw)
    return r


# ---------------------------------------------------------------- EXIF GPS
def test_dms_to_degrees():
    assert close(sf.dms_to_degrees(((44, 1), (57, 1), (0, 1)), "N"), 44.95)
    assert close(sf.dms_to_degrees(((123, 1), (3, 1), (3600, 100)), b"W"), -(123 + 3 / 60 + 36 / 3600))
    assert close(sf.dms_to_degrees((33.5, 0, 0), "S"), -33.5)
    assert close(sf.dms_to_degrees((Fraction(10), Fraction(30), Fraction(0)), "E"), 10.5)
    assert close(sf.dms_to_degrees(((10, 1), (3000, 100)), "E"), 10.5)  # degrees + decimal minutes only


def test_dms_malformed_is_none():
    assert sf.dms_to_degrees(((44, 0), (0, 1), (0, 1)), "N") is None  # zero denominator
    assert sf.dms_to_degrees(None, "N") is None
    assert sf.dms_to_degrees("44.95", "N") is None
    assert sf.dms_to_degrees((), "N") is None
    assert sf.dms_to_degrees(((1, 1), (2, 1), (3, 1), (4, 1)), "N") is None
    assert sf.dms_to_degrees((float("nan"), 0, 0), "N") is None
    assert sf.dms_to_degrees(((1, 2, 3), 0, 0), "N") is None


def test_parse_gps_full():
    g = sf.parse_gps({1: "N", 2: ((44, 1), (57, 1), (0, 1)), 3: "W", 4: ((123, 1), (3, 1), (0, 1)),
                      5: 0, 6: (8520, 100)})
    assert close(g["lat"], 44.95) and close(g["lon"], -123.05) and close(g["altitude"], 85.2)


def test_parse_gps_below_sea_level_and_bytes_ref():
    g = sf.parse_gps({1: b"S", 2: (10, 0, 0), 3: b"E", 4: (20, 0, 0), 5: b"\x01", 6: 12.5})
    assert g == {"lat": -10.0, "lon": 20.0, "altitude": -12.5}


def test_parse_gps_missing_or_bad():
    none = {"lat": None, "lon": None, "altitude": None}
    assert sf.parse_gps({}) == none
    assert sf.parse_gps(None) == none
    assert sf.parse_gps({1: "N", 2: ((44, 0), (0, 0), (0, 0)), 3: "W", 4: ((123, 1), (3, 1))}) == none
    assert sf.parse_gps({1: "N", 2: (44, 0, 0)}) == none  # latitude without longitude
    assert sf.parse_gps({1: "N", 2: (0, 0, 0), 3: "E", 4: (0, 0, 0)}) == none  # 0,0 = no fix
    assert sf.parse_gps({1: "N", 2: (95, 0, 0), 3: "E", 4: (10, 0, 0)}) == none  # out of range
    # a bad altitude does not lose a good position
    g = sf.parse_gps({1: "N", 2: (44, 0, 0), 3: "E", 4: (10, 0, 0), 6: (1, 0)})
    assert g["lat"] == 44.0 and g["lon"] == 10.0 and g["altitude"] is None


def test_parse_exif_time():
    assert sf.parse_exif_time("2026:08:14 10:32:05") == "2026-08-14T10:32:05"
    assert sf.parse_exif_time(b"2026:08:14 10:32:05\x00") == "2026-08-14T10:32:05"
    assert sf.parse_exif_time("0000:00:00 00:00:00") == ""
    assert sf.parse_exif_time("yesterday") == ""
    assert sf.parse_exif_time(None) == ""


def test_parse_dji_xmp():
    attr = b'junk <rdf:Description drone-dji:RelativeAltitude="+12.30" drone-dji:GimbalPitchDegree="-89.90"/> junk \xff\xfe'
    x = sf.parse_dji_xmp(attr)
    assert close(x["relative_altitude"], 12.3) and close(x["gimbal_pitch"], -89.9)
    elem = "<drone-dji:RelativeAltitude>-3.5</drone-dji:RelativeAltitude>"
    assert close(sf.parse_dji_xmp(elem)["relative_altitude"], -3.5)
    assert sf.parse_dji_xmp(b"no xmp here") == {}
    assert sf.parse_dji_xmp('drone-dji:RelativeAltitude="high"') == {}


def test_read_metadata_never_raises():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.jpg"
        p.write_bytes(b"not an image")
        m = sf.read_metadata(p)
        assert m["lat"] is None and m["time"] == ""
        assert sf.read_metadata(Path(d) / "missing.jpg")["lon"] is None


def test_exif_round_trip_through_a_real_jpeg():
    try:
        import piexif
        from PIL import Image
    except ImportError:
        print("   (skipped: piexif / Pillow not installed)")
        return
    gps = {piexif.GPSIFD.GPSLatitudeRef: b"S", piexif.GPSIFD.GPSLatitude: ((33, 1), (52, 1), (123456, 10000)),
           piexif.GPSIFD.GPSLongitudeRef: b"E", piexif.GPSIFD.GPSLongitude: ((151, 1), (12, 1), (345678, 10000)),
           piexif.GPSIFD.GPSAltitudeRef: 0, piexif.GPSIFD.GPSAltitude: (4275, 100)}
    exif = piexif.dump({"0th": {}, "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2026:08:14 10:32:05"}, "GPS": gps})
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.jpg"
        Image.new("RGB", (32, 24), (10, 120, 30)).save(p, exif=exif)
        m = sf.read_metadata(p)
    assert close(m["lat"], -(33 + 52 / 60 + 12.3456 / 3600), 1e-9)
    assert close(m["lon"], 151 + 12 / 60 + 34.5678 / 3600, 1e-9)
    assert close(m["altitude"], 42.75) and m["time"] == "2026-08-14T10:32:05"


# ---------------------------------------------------------------- map
def test_local_metres():
    e, n = sf.local_metres(45.001, 10.0, 45.0, 10.0)
    assert close(e, 0) and close(n, 111.32, 0.01)
    e, n = sf.local_metres(60.0, 10.001, 60.0, 10.0)
    assert close(e, 111.32 * 0.5, 0.01) and close(n, 0)  # a degree of longitude is half as long at 60 N


def test_projection_north_up_east_right_same_scale():
    # 100 m square at 45 N: corners SW, NW, NE, SE
    dlat = 100 / sf.M_PER_DEG_LAT
    dlon = 100 / (sf.M_PER_DEG_LAT * math.cos(math.radians(45 + dlat / 2)))
    pts = [(45, 10), (45 + dlat, 10), (45 + dlat, 10 + dlon), (45, 10 + dlon)]
    xy, mpp = sf.project_points(pts, width=640, height=420, pad=36)
    (xsw, ysw), (xnw, ynw), (xne, yne), (xse, yse) = xy
    assert ynw < ysw and yne < yse  # north is up
    assert xne > xnw and xse > xsw  # east is right
    assert close(xnw, xsw, 1e-6) and close(ynw, yne, 1e-6)
    assert close(ysw - ynw, xse - xsw, 0.01)  # square stays square
    assert close((ysw - ynw) * mpp, 100, 0.01)  # and its side is 100 m
    assert close(mpp, 100 / (420 - 72), 1e-3)  # height is the tighter side
    for x, y in xy:
        assert 36 - 1e-6 <= x <= 640 - 36 + 1e-6 and 36 - 1e-6 <= y <= 420 - 36 + 1e-6
    assert close((xsw + xse) / 2, 320, 1e-6) and close((ysw + ynw) / 2, 210, 1e-6)  # centred


def test_projection_degenerate():
    assert sf.project_points([]) == ([], 1.0)
    xy, mpp = sf.project_points([(45.0, 10.0)], width=640, height=420, pad=36)
    assert xy == [(320.0, 210.0)] and mpp > 0
    xy, mpp = sf.project_points([(45.0, 10.0), (45.0, 10.0)])
    assert xy[0] == xy[1] and math.isfinite(mpp)


def test_scale_bar_is_round_and_fits():
    for mpp in (0.013, 0.05, 0.2, 0.31, 1.0, 2.7, 49.0, 400.0):
        metres, px = sf.scale_bar(mpp, max_px=160)
        assert px <= 160 + 1e-6 and px >= 160 * 0.39, (mpp, metres, px)
        assert close(px * mpp, metres, 1e-6)
        lead = metres / 10 ** math.floor(math.log10(metres) + 1e-9)
        assert any(close(lead, k, 1e-6) for k in (1, 2, 5)), (mpp, metres)
    assert sf.scale_bar(0.25, 160) == (20.0, 80.0)
    assert sf.scale_bar(1.0, 100) == (100.0, 100.0)
    assert sf.format_metres(20.0) == "20 m" and sf.format_metres(2000.0) == "2 km" and sf.format_metres(0.5) == "0.5 m"


def test_map_svg():
    rs = [rec("a.jpg", "clear", 45.0, 10.0), rec("b.jpg", "detected", 45.0005, 10.0, 0.9),
          rec("c.jpg", "possible", 45.0, 10.0005, 0.5), rec("d.jpg", "detected", None, None, 0.8)]
    for i, r in enumerate(rs):
        r["anchor"] = f"p{i}"
    svg = sf.build_map_svg(rs)
    root = ET.fromstring(svg)  # well formed
    assert root.tag == "svg"
    assert svg.count("<circle") == 3  # the one without GPS is not drawn
    assert 'href="#p1"' in svg and 'href="#p2"' in svg and 'href="#p0"' not in svg and 'href="#p3"' not in svg
    assert "dot detected" in svg and "dot possible" in svg and "dot none" in svg
    assert ">N<" in svg and " m</text>" in svg
    assert sf.build_map_svg([rec("d.jpg", "detected")]) == ""


# ---------------------------------------------------------------- KML / GeoJSON
RECORDS = [
    rec("row1/DJI_0001.JPG", "clear", 44.95, -123.05),
    rec("row1/DJI_0002 & <odd>.JPG", "detected", 44.9501, -123.0502, 0.91, altitude=85.0, time="2026-08-14T10:32:05"),
    rec("DJI_0003.JPG", "possible", -33.5, 151.25, 0.52),
    rec("DJI_0004.JPG", "detected", None, None, 0.7),  # flagged but no GPS: cannot be mapped
    rec("DJI_0005.JPG", "error", error="not a readable image"),
]


def test_kml():
    kml = sf.build_kml(RECORDS, "Field & test")
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    root = ET.fromstring(kml)  # must be well-formed XML even with & and < in names
    marks = root.findall(".//k:Placemark", ns)
    assert len(marks) == 2
    assert marks[0].find("k:name", ns).text == "DJI_0002 & <odd>.JPG"
    assert marks[0].find("k:styleUrl", ns).text == "#detected" and marks[1].find("k:styleUrl", ns).text == "#possible"
    lon, lat = (float(v) for v in marks[0].find("k:Point/k:coordinates", ns).text.split(","))
    assert close(lon, -123.0502) and close(lat, 44.9501)  # KML order is lon,lat
    lon, lat = (float(v) for v in marks[1].find("k:Point/k:coordinates", ns).text.split(","))
    assert close(lon, 151.25) and close(lat, -33.5)
    desc = marks[0].find("k:description", ns).text
    assert "Pollen detected" in desc and "91%" in desc and 'href="annotated/DJI_0002%20%26%20%3Codd%3E.jpg"' in desc
    data = {d.get("name"): d.find("k:value", ns).text for d in marks[0].findall(".//k:Data", ns)}
    assert data["verdict"] == "detected" and data["confidence"] == "0.910"
    assert data["image"] == "annotated/DJI_0002 & <odd>.jpg"
    assert {s.get("id") for s in root.findall(".//k:Style", ns)} == {"detected", "possible"}


def test_kml_empty_is_still_valid():
    root = ET.fromstring(sf.build_kml([rec("a.jpg", "clear", 1.0, 2.0)]))
    assert root.findall(".//{http://www.opengis.net/kml/2.2}Placemark") == []


def test_geojson():
    gj = json.loads(json.dumps(sf.build_geojson(RECORDS)))  # serialisable
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 2
    f = gj["features"][0]
    assert f["type"] == "Feature" and f["geometry"] == {"type": "Point", "coordinates": [-123.0502, 44.9501]}
    p = f["properties"]
    assert p["name"] == "DJI_0002 & <odd>.JPG" and p["verdict"] == "detected" and p["confidence"] == 0.91
    assert p["image"] == "annotated/DJI_0002 & <odd>.jpg" and p["altitude"] == 85.0 and p["time"] == "2026-08-14T10:32:05"
    assert gj["features"][1]["properties"]["verdict"] == "possible"
    assert gj["features"][1]["geometry"]["coordinates"] == [151.25, -33.5]
    for f in gj["features"]:
        lon, lat = f["geometry"]["coordinates"]
        assert -180 <= lon <= 180 and -90 <= lat <= 90


# ---------------------------------------------------------------- report / files
def test_report():
    page = sf.build_report(RECORDS, source="C:/photos")
    assert "4 photos checked" in page and "<b>3</b> need a look" in page
    assert "can miss pollen sacs" in page and "Do not rely on it alone" in page
    assert "https://www.google.com/maps?q=44.950100,-123.050200" in page
    assert "https://www.google.com/maps?q=-33.500000,151.250000" in page
    assert "no GPS position in this photo" in page  # DJI_0004
    assert "DJI_0002 &amp; &lt;odd&gt;.JPG" in page and "<odd>" not in page  # names are escaped
    assert "annotated/DJI_0002%20%26%20%3Codd%3E.jpg" in page
    assert "not a readable image" in page
    # nothing is fetched from the network: the only absolute URLs are the click-only map links
    import re
    urls = set(re.findall(r"https?://[^\s\"'<>]+", page))
    assert all(u.startswith("https://www.google.com/maps?q=") for u in urls), urls
    for attr in re.findall(r"(?:src|href)=\"([^\"]+)\"", page):
        assert attr.startswith(("#", "annotated/", "crops/", "https://www.google.com/maps?q=")), attr
    assert "<link" not in page and "@import" not in page and "url(" not in page and "<script src" not in page
    # every map dot points at an entry that exists
    for target in re.findall(r'data-target="(p\d+)"', page):
        assert f'id="{target}"' in page
    # detected come before possible
    assert page.index("DJI_0002") < page.index("DJI_0003.JPG</h3>")


def test_report_without_gps_or_flags():
    page = sf.build_report([rec("a.jpg", "clear"), rec("b.jpg", "clear")])
    assert "No pollen sacs were found" in page and "there is no map" in page and "<svg" not in page
    assert "can miss pollen sacs" in page  # the caution is shown even when nothing was found
    assert "interrupted" in sf.build_report([rec("a.jpg", "clear")], finished=False)


def test_csv_and_resume_files():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        sf.write_outputs(d, RECORDS, source="x")
        rows = list(__import__("csv").DictReader(open(d / "results.csv", newline="", encoding="utf-8")))
        assert [r["file"] for r in rows] == [r["file"] for r in RECORDS]
        assert list(rows[0])[:12] == ["file", "verdict", "clusters", "sacs", "top_confidence", "lat", "lon",
                                      "altitude", "time", "width", "height", "seconds"]
        assert rows[1]["verdict"] == "detected" and float(rows[1]["lat"]) == 44.9501 and rows[1]["top_confidence"] == "0.9100"
        assert rows[0]["top_confidence"] == "" and rows[3]["lat"] == "" and rows[4]["error"] == "not a readable image"
        for name in ("flagged.kml", "flagged.geojson", "report.html"):
            assert (d / name).stat().st_size > 0
        # resume from the CSV alone
        prev = sf.load_previous(d)
        assert set(prev) == {r["file"] for r in RECORDS}
        assert prev["DJI_0003.JPG"]["verdict"] == "possible" and close(prev["DJI_0003.JPG"]["lat"], -33.5)
        # jsonl wins, and a half-written last line is ignored
        with open(d / "results.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps(rec("DJI_0003.JPG", "detected", -33.5, 151.25, 0.8)) + "\n")
            f.write('{"file": "DJI_0099.JPG", "verd')
        prev = sf.load_previous(d)
        assert prev["DJI_0003.JPG"]["verdict"] == "detected" and "DJI_0099.JPG" not in prev


def test_safe_name_and_find_photos():
    assert sf.safe_name("DJI_0001.JPG") == "DJI_0001"
    assert sf.safe_name("flight 2/DJI_0001.JPG") == "flight_2__DJI_0001"
    assert sf.safe_name("a/b.png") == "a__b_png"
    assert sf.safe_name("a.jpg") != sf.safe_name("a.png")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "sub").mkdir(); (d / "out").mkdir()
        for n in ("b.JPG", "a.jpg", "notes.txt", "sub/c.png", "out/annot.jpg", "raw.DNG"):
            (d / n).write_bytes(b"x")
        photos, skipped = sf.find_photos(d, exclude=d / "out")
        assert [p.relative_to(d).as_posix() for p in photos] == ["a.jpg", "b.JPG", "sub/c.png"] and skipped == 2


def test_cluster_crop_box_stays_inside():
    g = {"xmin": 5, "ymin": 5, "xmax": 25, "ymax": 30}
    assert sf.cluster_crop_box(g, 100, 60) == (0, 0, 73, 60)
    g = {"xmin": 1000, "ymin": 1000, "xmax": 1400, "ymax": 1200}
    assert sf.cluster_crop_box(g, 8000, 6000) == (860, 860, 1540, 1340)


def test_gpu_lock():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gpu.lock"
        lock = sf.GpuLock(path, log=lambda *_: None)
        with lock:
            assert (path / "owner.txt").read_text() == "scan-folder"
            other = sf.GpuLock(path, wait=0.01, timeout=0.05, log=lambda *_: None)
            try:
                other.acquire()
                raise AssertionError("second lock should not be granted")
            except TimeoutError:
                pass
            other.release()  # releasing a lock we never got must not remove the holder's
            assert path.is_dir()
        assert not path.exists()
        # someone else's lock is never removed
        path.mkdir(); (path / "owner.txt").write_text("someone-else")
        sf.GpuLock(path, log=lambda *_: None).release()
        assert (path / "owner.txt").read_text() == "someone-else"


def test_run_with_stand_in_detector():
    """The whole pipeline without the model: fake boxes, real files, resume."""
    try:
        import cv2  # noqa: F401
        import numpy as np  # noqa: F401
        from PIL import Image
    except ImportError:
        print("   (skipped: OpenCV / Pillow not installed)")
        return
    calls = []

    def detect(image):
        calls.append(image.shape)
        if image.shape[1] == 300:  # only the 300 px wide photo "has sacs"
            return [[50, 50, 70, 70], [75, 50, 95, 70], [100, 55, 120, 75]], [0.8, 0.6, 0.5]
        return [], []

    quiet = lambda *_: None  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src, out = d / "in", d / "in" / "out"
        src.mkdir()
        Image.new("RGB", (300, 200), (20, 90, 30)).save(src / "a.jpg")
        Image.new("RGB", (200, 200), (20, 90, 30)).save(src / "b.jpg")
        (src / "bad.jpg").write_bytes(b"nope")
        (src / "notes.txt").write_text("x")
        rs = sf.run(src, out, detect=detect, log=quiet)
        by = {r["file"]: r for r in rs}
        assert by["a.jpg"]["verdict"] == "detected" and by["a.jpg"]["sacs"] == 3 and by["a.jpg"]["clusters"] == 1
        assert by["b.jpg"]["verdict"] == "clear" and by["bad.jpg"]["verdict"] == "error" and len(rs) == 3
        assert (out / "annotated" / "a.jpg").is_file() and (out / "crops" / "a_c1.jpg").is_file()
        assert not (out / "annotated" / "b.jpg").exists()
        assert len(calls) == 2
        # resume: finished photos are not detected again, the broken one is retried, a new one is picked up
        Image.new("RGB", (300, 100), (20, 90, 30)).save(src / "c.jpg")
        rs2 = sf.run(src, out, detect=detect, resume=True, log=quiet)
        assert len(calls) == 3 and calls[-1] == (100, 300, 3)
        assert [r["file"] for r in rs2] == ["a.jpg", "b.jpg", "bad.jpg", "c.jpg"]
        assert {r["file"]: r["verdict"] for r in rs2}["a.jpg"] == "detected"
        assert next(r for r in rs2 if r["file"] == "a.jpg")["groups"][0]["crop"] == "crops/a_c1.jpg"
        # the out dir inside the photo folder is not scanned
        assert not any(r["file"].startswith("out/") for r in rs2)
        # --limit
        rs3 = sf.run(src, d / "out3", detect=detect, limit=1, log=quiet)
        assert len(rs3) == 1
        assert "interrupted" in (d / "out3" / "report.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
