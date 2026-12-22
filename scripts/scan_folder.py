"""Check a whole folder of drone photos for pollen sacs and show where in the field to look.

Fly a grid, take high-resolution stills, then run:

    python scripts/scan_folder.py PHOTO_FOLDER --out scan_out

Every photo is checked tile by tile at full detail, the boxes are grouped and judged with the
same rules as the web page (server/grouping.py), and the out dir gets:

    results.csv        one row per photo
    results.jsonl      the same plus cluster details (what --resume and the report read)
    annotated/         marked-up JPEG (max 2000 px) for every detected / possible photo
    crops/             full-resolution crop of every cluster
    flagged.kml        one point per flagged photo with GPS (Google Earth)
    flagged.geojson    the same for mapping apps
    report.html        summary, map and list; no network needed to view it

The tool makes no network requests. The report's "open in maps" links are plain links.
"""
import argparse
import csv
import html
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
SERVER_DIR = REPO_DIR / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from grouping import photo_verdict  # noqa: E402  (pure Python)

# This tool must work, and stay, offline. Ultralytics otherwise probes for a connection when it is
# imported and may try to pip-install extras (it did so for a file that was not an image).
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

DEFAULT_WEIGHTS = REPO_DIR / "models" / "pollen_yolo11s_1280.pt"
GPU_LOCK_DIR = REPO_DIR / "runs" / "gpu.lock"
GPU_LOCK_OWNER = "scan-folder"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
TILE = 1280
ANNOTATED_MAX_SIDE = 2000
MAX_MEGAPIXELS = 150  # a decoded 150 MP photo is 450 MB (twice that while converting); anything larger is refused
FLAGGED = ("detected", "possible")
CAUTION = ("This check can miss pollen sacs, and it can mark things that are not sacs. "
           "Do not rely on it alone: a photo marked clear is not proof that the plants in it are clear. "
           "Keep walking the field and checking plants by eye.")

CSV_FIELDS = ["file", "verdict", "clusters", "sacs", "top_confidence", "lat", "lon", "altitude", "time",
              "width", "height", "seconds", "relative_altitude", "gimbal_pitch", "annotated", "error"]


# ----------------------------------------------------------------------------------------------
# EXIF / XMP (pure: no model, no numpy)
# ----------------------------------------------------------------------------------------------
def _number(v):
    """A float from an EXIF value (rational object, (num, den) pair, number or numeric text)."""
    if v is None:
        return None
    try:
        if isinstance(v, (tuple, list)):
            if len(v) != 2:
                return None
            den = float(v[1])
            if den == 0:
                return None
            f = float(v[0]) / den
        elif isinstance(v, bytes):
            f = float(v.decode("ascii", "ignore").strip("\x00 "))
        else:
            f = float(v)  # int, float, Fraction, PIL IFDRational, str
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return f if math.isfinite(f) else None


def _text(v):
    if isinstance(v, bytes):
        v = v.decode("ascii", "ignore")
    return str(v).strip("\x00 ") if v is not None else ""


def dms_to_degrees(value, ref):
    """EXIF (degrees, minutes, seconds) + hemisphere letter -> signed decimal degrees, or None."""
    if not isinstance(value, (tuple, list)) or not 1 <= len(value) <= 3:
        return None
    parts = [_number(p) for p in value]
    if any(p is None or p < 0 for p in parts):
        return None
    parts += [0.0] * (3 - len(parts))
    deg = parts[0] + parts[1] / 60.0 + parts[2] / 3600.0
    if _text(ref).upper()[:1] in ("S", "W"):
        deg = -deg
    return deg


def parse_gps(gps):
    """EXIF GPS IFD (dict keyed by tag number) -> {"lat", "lon", "altitude"}; values None if absent/bad."""
    out = {"lat": None, "lon": None, "altitude": None}
    if not isinstance(gps, dict) and not hasattr(gps, "get"):
        return out
    try:
        lat = dms_to_degrees(gps.get(2), gps.get(1))
        lon = dms_to_degrees(gps.get(4), gps.get(3))
    except Exception:
        lat = lon = None
    ok = (lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180
          and not (lat == 0 and lon == 0))  # 0,0 is what cameras write when they had no fix
    if ok:
        out["lat"], out["lon"] = lat, lon
    try:
        alt = _number(gps.get(6))
        if alt is not None:
            ref = gps.get(5)
            if isinstance(ref, bytes):
                ref = ref[0] if ref else 0
            if _number(ref) == 1:
                alt = -alt
            out["altitude"] = alt
    except Exception:
        pass
    return out


def parse_exif_time(value):
    """'2026:08:14 10:32:05' -> '2026-08-14T10:32:05'; '' when missing or malformed."""
    m = re.match(r"^(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})", _text(value))
    if not m:
        return ""
    y, mo, d, h, mi, s = (int(g) for g in m.groups())
    if not (1 <= mo <= 12 and 1 <= d <= 31 and h < 24 and mi < 60 and s < 61 and y > 0):
        return ""
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}"


_XMP_TAGS = {"relative_altitude": "RelativeAltitude", "gimbal_pitch": "GimbalPitchDegree",
             "absolute_altitude": "AbsoluteAltitude", "flight_yaw": "FlightYawDegree"}


def parse_dji_xmp(data):
    """Pull the DJI XMP numbers out of the head of a file (bytes or str). Missing tags are left out."""
    if isinstance(data, bytes):
        data = data.decode("latin-1")
    out = {}
    for key, tag in _XMP_TAGS.items():
        m = re.search(r"drone-dji:%s\s*(?:=\s*[\"']|>)\s*([+\-]?\d+(?:\.\d+)?)" % tag, data)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out


def _pil_open(path):
    """PIL's own Image.open. Ultralytics replaces it with a version that tries to install a HEIF plugin
    from the internet when a file is not an image; go around that."""
    from PIL import Image
    patches = sys.modules.get("ultralytics.utils.patches")
    return getattr(patches, "_image_open", Image.open)(path)


def read_metadata(path, pil_image=None):
    """GPS, capture time and DJI extras for a photo. Never raises: bad metadata just comes back empty."""
    meta = {"lat": None, "lon": None, "altitude": None, "time": "", "relative_altitude": None, "gimbal_pitch": None}
    try:
        im = pil_image or _pil_open(path)
        try:
            exif = im.getexif()
            try:
                meta.update(parse_gps(dict(exif.get_ifd(0x8825))))
            except Exception:
                pass
            when = ""
            try:
                sub = exif.get_ifd(0x8769)
                when = parse_exif_time(sub.get(36867)) or parse_exif_time(sub.get(36868))
            except Exception:
                pass
            meta["time"] = when or parse_exif_time(exif.get(306))
        finally:
            if pil_image is None:
                im.close()
    except Exception:
        pass
    try:
        with open(path, "rb") as f:
            head = f.read(256 * 1024)
        if b"drone-dji:" in head:
            xmp = parse_dji_xmp(head)
            meta["relative_altitude"] = xmp.get("relative_altitude")
            meta["gimbal_pitch"] = xmp.get("gimbal_pitch")
    except Exception:
        pass
    return meta


# ----------------------------------------------------------------------------------------------
# Map maths (pure)
# ----------------------------------------------------------------------------------------------
M_PER_DEG_LAT = 111_320.0


def local_metres(lat, lon, lat0, lon0):
    """(east, north) in metres of a point from (lat0, lon0). Flat-earth; fine over one field."""
    return ((lon - lon0) * M_PER_DEG_LAT * math.cos(math.radians(lat0)), (lat - lat0) * M_PER_DEG_LAT)


def project_points(latlons, width=640, height=420, pad=36, min_span_m=10.0):
    """Fit GPS points into a width x height box, north up, same scale both ways.

    Returns (xy, metres_per_pixel): xy is a list of (x, y) pixel positions, y growing downwards.
    """
    if not latlons:
        return [], 1.0
    lat0 = (min(p[0] for p in latlons) + max(p[0] for p in latlons)) / 2
    lon0 = (min(p[1] for p in latlons) + max(p[1] for p in latlons)) / 2
    en = [local_metres(lat, lon, lat0, lon0) for lat, lon in latlons]
    span_e = max(max(e for e, _ in en) - min(e for e, _ in en), min_span_m)
    span_n = max(max(n for _, n in en) - min(n for _, n in en), min_span_m)
    m_per_px = max(span_e / (width - 2 * pad), span_n / (height - 2 * pad))
    return [(width / 2 + e / m_per_px, height / 2 - n / m_per_px) for e, n in en], m_per_px


def scale_bar(m_per_px, max_px=160):
    """Longest round length (1, 2 or 5 x 10^n metres) that fits in max_px. Returns (metres, pixels)."""
    max_m = m_per_px * max_px
    exp = math.floor(math.log10(max_m))
    best = 10.0 ** exp
    for mult in (2, 5, 10):
        if mult * 10.0 ** exp <= max_m * (1 + 1e-9):
            best = mult * 10.0 ** exp
    return best, best / m_per_px


def format_metres(m):
    if m >= 1000:
        return f"{m / 1000:g} km"
    return f"{m:g} m"


# ----------------------------------------------------------------------------------------------
# KML / GeoJSON (pure)
# ----------------------------------------------------------------------------------------------
def _has_gps(r):
    return r.get("lat") is not None and r.get("lon") is not None


def flagged_with_gps(records):
    return [r for r in records if r.get("verdict") in FLAGGED and _has_gps(r)]


def _percent(conf):
    return int(math.floor((conf or 0) * 100 + 0.5))


def _describe(r):
    return (f"{'Pollen detected' if r['verdict'] == 'detected' else 'Possible pollen, look closer'}: "
            f"{r.get('sacs', 0)} sac{'' if r.get('sacs') == 1 else 's'} in {r.get('clusters', 0)} "
            f"cluster{'' if r.get('clusters') == 1 else 's'}, most confident {_percent(r.get('top_confidence'))}%")


def build_kml(records, title="Flagged photos"):
    """KML text with one placemark per flagged photo that has GPS."""
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<kml xmlns="http://www.opengis.net/kml/2.2">', "<Document>",
           f"<name>{xml_escape(title)}</name>",
           # KML colours are aabbggrr
           '<Style id="detected"><IconStyle><color>ff2020e0</color><scale>1.2</scale></IconStyle></Style>',
           '<Style id="possible"><IconStyle><color>ff00a5ff</color><scale>1.0</scale></IconStyle></Style>']
    for r in flagged_with_gps(records):
        img = r.get("annotated") or ""
        desc = html.escape(_describe(r))  # the description is HTML, carried as escaped text in the XML
        if img:
            desc += f'<br/><a href="{_url(img)}">{html.escape(img)}</a><br/><img src="{_url(img)}" width="400"/>'
        desc = xml_escape(desc)
        coords = f"{r['lon']:.7f},{r['lat']:.7f}"
        out += ["<Placemark>",
                f"<name>{xml_escape(Path(r['file']).name)}</name>",
                f"<styleUrl>#{r['verdict']}</styleUrl>",
                f"<description>{desc}</description>",
                "<ExtendedData>",
                f'<Data name="verdict"><value>{r["verdict"]}</value></Data>',
                f'<Data name="confidence"><value>{(r.get("top_confidence") or 0):.3f}</value></Data>',
                f'<Data name="file"><value>{xml_escape(r["file"])}</value></Data>',
                f'<Data name="image"><value>{xml_escape(img)}</value></Data>',
                "</ExtendedData>",
                f"<Point><coordinates>{coords}</coordinates></Point>",
                "</Placemark>"]
    out += ["</Document>", "</kml>", ""]
    return "\n".join(out)


def build_geojson(records):
    """GeoJSON FeatureCollection (a dict) with one point per flagged photo that has GPS."""
    features = []
    for r in flagged_with_gps(records):
        coords = [round(r["lon"], 7), round(r["lat"], 7)]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": coords},
            "properties": {
                "name": Path(r["file"]).name, "file": r["file"], "verdict": r["verdict"],
                "confidence": round(r.get("top_confidence") or 0, 3),
                "clusters": r.get("clusters", 0), "sacs": r.get("sacs", 0),
                "altitude": r.get("altitude"), "time": r.get("time") or None,
                "image": r.get("annotated") or None,
                "marker-color": "#e02020" if r["verdict"] == "detected" else "#ffa500",
            },
        })
    return {"type": "FeatureCollection", "features": features}


# ----------------------------------------------------------------------------------------------
# Report (pure)
# ----------------------------------------------------------------------------------------------
def maps_link(lat, lon):
    return f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"


def build_map_svg(records, width=640, height=420):
    """SVG scatter of every photo with GPS: grey = clear, red = detected, amber = possible. '' if no GPS."""
    pts = [r for r in records if _has_gps(r)]
    if not pts:
        return ""
    xy, m_per_px = project_points([(r["lat"], r["lon"]) for r in pts], width, height)
    bar_m, bar_px = scale_bar(m_per_px)
    s = [f'<svg id="map" viewBox="0 0 {width} {height}" role="img" aria-label="Map of photo positions">',
         f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" class="mapbg"/>']
    order = {"clear": 0, "error": 0, "possible": 1, "detected": 2}
    for r, (x, y) in sorted(zip(pts, xy), key=lambda t: order.get(t[0]["verdict"], 0)):  # flagged drawn on top
        name = html.escape(Path(r["file"]).name)
        if r["verdict"] in FLAGGED:
            s.append(f'<a href="#{r["anchor"]}" data-target="{r["anchor"]}"><circle cx="{x:.1f}" cy="{y:.1f}" r="7" '
                     f'class="dot {r["verdict"]}"><title>{name}: {r["verdict"]}</title></circle></a>')
        else:
            s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="dot none"><title>{name}: {r["verdict"]}</title></circle>')
    # north arrow
    s.append(f'<g class="north"><path d="M {width - 24} 14 l 7 20 l -7 -5 l -7 5 z"/>'
             f'<text x="{width - 24}" y="48" text-anchor="middle">N</text></g>')
    # scale bar
    bx, by = 16, height - 16
    s.append(f'<g class="scale"><path d="M {bx} {by - 5} v 5 h {bar_px:.1f} v -5"/>'
             f'<text x="{bx + bar_px / 2:.1f}" y="{by - 8}" text-anchor="middle">{format_metres(bar_m)}</text></g>')
    s.append("</svg>")
    return "\n".join(s)


_CSS = """
body{font:16px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f2;color:#1c1f1a}
main{max-width:980px;margin:0 auto;padding:20px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:28px 0 10px}
.sub{color:#5b6157;margin:0 0 16px}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
.card{background:#fff;border:1px solid #d9dcd4;border-radius:8px;padding:10px 16px;min-width:120px}
.card b{display:block;font-size:26px}
.card.detected b{color:#c21c1c}.card.possible b{color:#b56a00}
.caution{background:#fff6d8;border:1px solid #e3c555;border-radius:8px;padding:12px 16px}
#map{width:100%;max-width:760px;height:auto;display:block;background:#fff}
.mapbg{fill:#fbfcf9;stroke:#b9beb2}
.dot.none{fill:#9aa096;opacity:.75}
.dot.detected{fill:#e02020;stroke:#fff;stroke-width:1.5;cursor:pointer}
.dot.possible{fill:#ffa500;stroke:#fff;stroke-width:1.5;cursor:pointer}
.north path{fill:#333}.north text,.scale text{font:12px system-ui,Arial,sans-serif;fill:#333}
.scale path{fill:none;stroke:#333;stroke-width:2}
.legend{color:#5b6157;font-size:14px;margin:6px 0}
.legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin:0 4px 0 12px;vertical-align:-1px}
.entry{background:#fff;border:1px solid #d9dcd4;border-left:8px solid #ffa500;border-radius:8px;padding:12px 16px;margin:12px 0}
.entry.detected{border-left-color:#e02020}
.entry.hl{box-shadow:0 0 0 3px #2a6fdb}
.entry h3{margin:0 0 4px;font-size:17px;word-break:break-all}
.tag{display:inline-block;padding:1px 9px;border-radius:10px;color:#fff;font-size:13px;background:#b56a00;margin-right:6px}
.tag.detected{background:#c21c1c}
.meta{color:#44493f;font-size:14px;margin:4px 0 8px}
.pics{display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start}
.pics img{border:1px solid #c9cdc3;border-radius:4px;background:#eee}
.pics img.thumb{max-width:420px;max-height:320px}
.pics img.crop{max-width:200px;max-height:200px}
table{border-collapse:collapse;font-size:14px;background:#fff}
td,th{border:1px solid #d9dcd4;padding:3px 8px;text-align:left}
"""

_JS = """
document.querySelectorAll('#map a[data-target]').forEach(function(a){
  a.addEventListener('click',function(ev){
    var el=document.getElementById(a.getAttribute('data-target'));
    if(!el)return;
    ev.preventDefault();
    el.scrollIntoView({behavior:'smooth',block:'center'});
    document.querySelectorAll('.entry.hl').forEach(function(e){e.classList.remove('hl')});
    el.classList.add('hl');
  });
});
"""


def _url(rel):
    """A relative file path as a URL usable in href/src."""
    from urllib.parse import quote
    return html.escape(quote(rel.replace("\\", "/")), quote=True)


def build_report(records, title="Pollen sac check", source="", finished=True):
    """The whole report.html as text. `records` are result dicts (see scan_photo)."""
    records = [dict(r) for r in records]
    for i, r in enumerate(records):
        r["anchor"] = f"p{i}"
    checked = [r for r in records if r["verdict"] != "error"]
    errors = [r for r in records if r["verdict"] == "error"]
    detected = [r for r in records if r["verdict"] == "detected"]
    possible = [r for r in records if r["verdict"] == "possible"]
    flagged = sorted(detected + possible,
                     key=lambda r: (r["verdict"] != "detected", -(r.get("top_confidence") or 0)))
    with_gps = [r for r in records if _has_gps(r)]
    e = html.escape

    h = ["<!doctype html>", '<html lang="en"><head><meta charset="utf-8">',
         '<meta name="viewport" content="width=device-width, initial-scale=1">',
         f"<title>{e(title)}</title>", f"<style>{_CSS}</style></head><body><main>",
         f"<h1>{e(title)}</h1>"]
    if source:
        h.append(f'<p class="sub">Folder: {e(source)}</p>')
    if not finished:
        h.append('<p class="caution"><b>The scan was interrupted.</b> This report covers only the photos checked so far. '
                 "Run the same command again with --resume to finish.</p>")
    n = len(checked)
    if flagged:
        line = (f"{n} photo{'' if n == 1 else 's'} checked. <b>{len(flagged)}</b> "
                f"{'needs' if len(flagged) == 1 else 'need'} a look in the field: "
                f"{len(detected)} with pollen sacs detected and {len(possible)} with possible sacs.")
    else:
        line = f"{n} photo{'' if n == 1 else 's'} checked. No pollen sacs were found in any of them."
    h.append(f"<p>{line}</p>")
    h.append('<div class="cards">'
             f'<div class="card"><b>{n}</b>photos checked</div>'
             f'<div class="card detected"><b>{len(detected)}</b>pollen detected</div>'
             f'<div class="card possible"><b>{len(possible)}</b>possible, look closer</div>'
             f'<div class="card"><b>{n - len(flagged)}</b>nothing found</div>'
             + (f'<div class="card"><b>{len(errors)}</b>could not be read</div>' if errors else "")
             + "</div>")
    h.append(f'<p class="caution"><b>Caution.</b> {e(CAUTION)}</p>')

    h.append("<h2>Where to look</h2>")
    if with_gps:
        h.append(build_map_svg(records))
        h.append('<p class="legend">North is up.<i style="background:#e02020"></i>pollen detected'
                 '<i style="background:#ffa500"></i>possible<i style="background:#9aa096"></i>nothing found. '
                 "Click a red or amber dot to jump to that photo.</p>")
        no_gps = len(records) - len(with_gps)
        if no_gps:
            h.append(f'<p class="legend">{no_gps} photo{"" if no_gps == 1 else "s"} had no GPS position and '
                     f'{"is" if no_gps == 1 else "are"} not on the map.</p>')
    else:
        h.append("<p>None of the photos carried a GPS position, so there is no map. "
                 "Use the file names below to work out where each photo was taken.</p>")

    h.append(f"<h2>Flagged photos ({len(flagged)})</h2>")
    if not flagged:
        h.append("<p>None.</p>")
    for r in flagged:
        v = r["verdict"]
        h.append(f'<div class="entry {v}" id="{r["anchor"]}">')
        h.append(f'<h3><span class="tag {v}">{"Pollen detected" if v == "detected" else "Possible"}</span>{e(r["file"])}</h3>')
        bits = [f"{r.get('sacs', 0)} sac{'' if r.get('sacs') == 1 else 's'} in {r.get('clusters', 0)} "
                f"cluster{'' if r.get('clusters') == 1 else 's'}",
                f"most confident {_percent(r.get('top_confidence'))}%"]
        if _has_gps(r):
            bits.append(f'{r["lat"]:.6f}, {r["lon"]:.6f} '
                        f'(<a href="{maps_link(r["lat"], r["lon"])}" target="_blank" rel="noopener noreferrer">open in maps</a>)')
        else:
            bits.append("no GPS position in this photo")
        if r.get("altitude") is not None:
            bits.append(f"altitude {r['altitude']:.1f} m")
        if r.get("relative_altitude") is not None:
            bits.append(f"{r['relative_altitude']:.1f} m above take-off")
        if r.get("time"):
            bits.append(e(r["time"].replace("T", " ")))
        h.append(f'<p class="meta">{" &middot; ".join(bits)}</p>')
        h.append('<div class="pics">')
        if r.get("annotated"):
            h.append(f'<a href="{_url(r["annotated"])}"><img class="thumb" loading="lazy" src="{_url(r["annotated"])}" alt="marked photo"></a>')
        for g in r.get("groups") or []:
            if g.get("crop"):
                cap = f"{g['count']} sac{'' if g['count'] == 1 else 's'}, {_percent(g['top'])}%"
                h.append(f'<a href="{_url(g["crop"])}"><img class="crop" loading="lazy" src="{_url(g["crop"])}" alt="{cap}" title="{cap}"></a>')
        h.append("</div></div>")

    if errors:
        h.append(f"<h2>Files that could not be read ({len(errors)})</h2><table><tr><th>File</th><th>Problem</th></tr>")
        for r in errors:
            h.append(f"<tr><td>{e(r['file'])}</td><td>{e(r.get('error') or '')}</td></tr>")
        h.append("</table>")
    h.append(f"<script>{_JS}</script></main></body></html>")
    return "\n".join(h)


# ----------------------------------------------------------------------------------------------
# Results files
# ----------------------------------------------------------------------------------------------
def csv_row(r):
    def f(v, fmt):
        return "" if v is None else format(v, fmt)
    return {
        "file": r["file"], "verdict": r["verdict"], "clusters": r.get("clusters", 0), "sacs": r.get("sacs", 0),
        "top_confidence": f(r.get("top_confidence"), ".4f") if r.get("clusters") else "",
        "lat": f(r.get("lat"), ".7f"), "lon": f(r.get("lon"), ".7f"), "altitude": f(r.get("altitude"), ".2f"),
        "time": r.get("time") or "", "width": r.get("width") or "", "height": r.get("height") or "",
        "seconds": f(r.get("seconds"), ".2f"), "relative_altitude": f(r.get("relative_altitude"), ".2f"),
        "gimbal_pitch": f(r.get("gimbal_pitch"), ".2f"), "annotated": r.get("annotated") or "",
        "error": r.get("error") or "",
    }


def write_csv(path, records):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in records:
            w.writerow(csv_row(r))
    os.replace(tmp, path)


def _num(s, kind=float):
    try:
        return kind(s) if s not in ("", None) else None
    except ValueError:
        return None


def load_previous(out_dir):
    """Results of an earlier run, keyed by file. results.jsonl is preferred (it has the clusters);
    rows only in results.csv are used too. A half-written last line is ignored."""
    done = {}
    csv_path, jsonl_path = Path(out_dir) / "results.csv", Path(out_dir) / "results.jsonl"
    if csv_path.is_file():
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if not row.get("file") or row.get("verdict") not in ("detected", "possible", "clear", "error"):
                        continue
                    done[row["file"]] = {
                        "file": row["file"], "verdict": row["verdict"],
                        "clusters": _num(row.get("clusters"), int) or 0, "sacs": _num(row.get("sacs"), int) or 0,
                        "top_confidence": _num(row.get("top_confidence")) or 0.0,
                        "lat": _num(row.get("lat")), "lon": _num(row.get("lon")), "altitude": _num(row.get("altitude")),
                        "time": row.get("time") or "", "width": _num(row.get("width"), int),
                        "height": _num(row.get("height"), int), "seconds": _num(row.get("seconds")),
                        "relative_altitude": _num(row.get("relative_altitude")),
                        "gimbal_pitch": _num(row.get("gimbal_pitch")),
                        "annotated": row.get("annotated") or "", "error": row.get("error") or "", "groups": [],
                    }
        except (OSError, csv.Error):
            pass
    if jsonl_path.is_file():
        with open(jsonl_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("file") and r.get("verdict"):
                    done[r["file"]] = r
    return done


def write_outputs(out_dir, records, source="", finished=True):
    out_dir = Path(out_dir)
    write_csv(out_dir / "results.csv", records)
    (out_dir / "flagged.kml").write_text(build_kml(records, f"Flagged photos: {Path(source).name}" if source else "Flagged photos"),
                                         encoding="utf-8")
    (out_dir / "flagged.geojson").write_text(json.dumps(build_geojson(records), indent=1), encoding="utf-8")
    (out_dir / "report.html").write_text(build_report(records, source=source, finished=finished), encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# GPU lock
# ----------------------------------------------------------------------------------------------
class GpuLock:
    """The shared GPU runs one job at a time: whoever creates the lock directory owns it."""

    def __init__(self, path=GPU_LOCK_DIR, owner=GPU_LOCK_OWNER, wait=60, timeout=3 * 3600, log=print):
        self.path, self.owner, self.wait, self.timeout, self.log = Path(path), owner, wait, timeout, log
        self.held = False

    def acquire(self):
        start = time.time()
        while True:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                os.mkdir(self.path)  # atomic: fails if someone else holds it
            except FileExistsError:
                waited = time.time() - start
                if waited + self.wait > self.timeout:
                    raise TimeoutError(f"GPU still locked after {waited / 60:.0f} min ({self.path})")
                try:
                    who = (self.path / "owner.txt").read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    who = "unknown"
                self.log(f"GPU is in use by '{who}'; waiting {self.wait} s (waited {waited / 60:.0f} min so far)")
                time.sleep(self.wait)
                continue
            self.held = True
            try:
                (self.path / "owner.txt").write_text(self.owner, encoding="utf-8")
            except OSError:
                pass
            return self

    def release(self):
        if not self.held:  # never remove a lock we did not create
            return
        self.held = False
        try:
            try:
                (self.path / "owner.txt").unlink()
            except FileNotFoundError:
                pass
            os.rmdir(self.path)
        except OSError as err:
            self.log(f"Could not remove GPU lock {self.path}: {err}")

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


# ----------------------------------------------------------------------------------------------
# Scanning
# ----------------------------------------------------------------------------------------------
def find_photos(folder, exclude=None):
    """(photos, skipped): image files under folder in name order; other files are counted, not opened."""
    folder = Path(folder)
    exclude = Path(exclude).resolve() if exclude else None
    photos, skipped = [], 0
    for root, dirs, files in os.walk(folder):
        rootp = Path(root)
        dirs[:] = sorted(d for d in dirs if exclude is None or (rootp / d).resolve() != exclude)
        for name in sorted(files):
            if Path(name).suffix.lower() in IMAGE_EXTENSIONS:
                photos.append(rootp / name)
            else:
                skipped += 1
    return photos, skipped


def safe_name(rel):
    """A flat, filesystem-safe name for outputs made from the photo at relative path `rel`."""
    p = Path(rel)
    flat = "__".join(p.with_suffix("").parts)
    if p.suffix.lower() not in (".jpg", ".jpeg"):
        flat += "_" + p.suffix.lower().lstrip(".")
    return re.sub(r"[^A-Za-z0-9._\-]+", "_", flat)[:150]


def load_photo(path, max_side=None):
    """Open a photo upright as a BGR array. Returns (array, metadata). Raises ValueError if unusable."""
    import numpy as np
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None  # the size is checked below, before any pixels are decoded
    try:
        im = _pil_open(path)
    except Exception as err:
        raise ValueError(f"not a readable image ({type(err).__name__})")
    with im:
        w, h = im.size
        if w * h > MAX_MEGAPIXELS * 1_000_000:
            raise ValueError(f"image too large: {w} x {h} (limit {MAX_MEGAPIXELS} megapixels)")
        meta = read_metadata(path, im)
        try:
            import cv2
            im.load()
            up = ImageOps.exif_transpose(im) if im.getexif().get(0x0112, 1) not in (1, None) else im  # turn it upright
            if up.mode != "RGB":
                up = up.convert("RGB")
            if max_side and max(up.size) > max_side:
                k = max_side / max(up.size)
                up = up.resize((max(1, round(up.width * k)), max(1, round(up.height * k))), Image.LANCZOS)
            arr = cv2.cvtColor(np.asarray(up), cv2.COLOR_RGB2BGR)  # BGR is what Ultralytics expects for arrays
            del up
        except MemoryError:
            raise ValueError("not enough memory to open this photo")
        except Exception as err:
            raise ValueError(f"damaged image ({type(err).__name__}: {str(err)[:80]})")
    return arr, meta


def cluster_crop_box(g, w, h):
    """Pixel box (x1, y1, x2, y2) of a cluster plus some surroundings, inside the image."""
    gw, gh = g["xmax"] - g["xmin"], g["ymax"] - g["ymin"]
    m = max(48, 0.35 * max(gw, gh))
    return (max(0, int(g["xmin"] - m)), max(0, int(g["ymin"] - m)),
            min(w, int(math.ceil(g["xmax"] + m))), min(h, int(math.ceil(g["ymax"] + m))))


def save_evidence(image, groups, boxes, confs, out_dir, name):
    """Write the annotated JPEG and one crop per cluster. Returns (annotated rel path, [crop rel paths])."""
    import cv2

    h, w = image.shape[:2]
    crops = []
    for k, g in enumerate(groups, 1):
        x1, y1, x2, y2 = cluster_crop_box(g, w, h)
        rel = f"crops/{name}_c{k}.jpg"
        cv2.imwrite(str(Path(out_dir) / rel), image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 92])
        crops.append(rel)

    k = min(1.0, ANNOTATED_MAX_SIDE / max(w, h))
    small = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else image.copy()
    sh, sw = small.shape[:2]
    lw = max(2, round(max(sw, sh) / 500))
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, max(sw, sh) / 1600)
    for n, g in enumerate(groups, 1):
        colour = (32, 32, 224) if g["strong"] else (0, 165, 255)  # BGR red / amber
        for i in g["members"]:
            b = boxes[i]
            cv2.rectangle(small, (int(b[0] * k), int(b[1] * k)), (int(b[2] * k), int(b[3] * k)), colour, 1)
        # outline with a margin and a minimum size, so a tiny cluster is still easy to see
        pad = max(6, 12 - int((g["xmax"] - g["xmin"]) * k / 2))
        x1, y1 = max(0, int(g["xmin"] * k) - pad), max(0, int(g["ymin"] * k) - pad)
        x2, y2 = min(sw - 1, int(g["xmax"] * k) + pad), min(sh - 1, int(g["ymax"] * k) + pad)
        cv2.rectangle(small, (x1, y1), (x2, y2), colour, lw)
        label = f"{n}: {g['count']} sac{'' if g['count'] == 1 else 's'} {_percent(g['top'])}%"
        (tw, th), base = cv2.getTextSize(label, font, fs, 2)
        ty = y1 - 6 if y1 - th - 10 > 0 else min(sh - 4, y2 + th + 8)
        tx = min(max(0, x1), max(0, sw - tw - 4))
        cv2.rectangle(small, (tx, ty - th - 4), (tx + tw + 4, ty + base), colour, -1)
        cv2.putText(small, label, (tx + 2, ty), font, fs, (255, 255, 255), 2, cv2.LINE_AA)
    rel = f"annotated/{name}.jpg"
    cv2.imwrite(str(Path(out_dir) / rel), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return rel, crops


def scan_photo(path, rel, detect, out_dir, max_side=None):
    """Check one photo. Returns its result dict; any failure becomes verdict "error" (never raises)."""
    t0 = time.time()
    r = {"file": rel, "verdict": "error", "clusters": 0, "sacs": 0, "top_confidence": 0.0,
         "lat": None, "lon": None, "altitude": None, "time": "", "relative_altitude": None, "gimbal_pitch": None,
         "width": None, "height": None, "seconds": None, "annotated": "", "error": "", "groups": []}
    image = None
    try:
        image, meta = load_photo(path, max_side)
        r.update(meta)
        r["height"], r["width"] = image.shape[:2]
        boxes, confs = detect(image)
        verdict, groups = photo_verdict(boxes, confs)
        r["verdict"] = verdict
        r["clusters"] = len(groups)
        r["sacs"] = sum(g["count"] for g in groups)
        r["top_confidence"] = max((g["top"] for g in groups), default=0.0)
        r["boxes"] = len(boxes)
        if verdict in FLAGGED:
            r["annotated"], crops = save_evidence(image, groups, boxes, confs, out_dir, safe_name(rel))
            r["groups"] = [{"xmin": round(g["xmin"], 1), "ymin": round(g["ymin"], 1), "xmax": round(g["xmax"], 1),
                            "ymax": round(g["ymax"], 1), "count": g["count"], "top": round(g["top"], 4),
                            "strong": g["strong"], "crop": c,
                            "members": [[round(v, 1) for v in boxes[i]] + [round(confs[i], 4)] for i in g["members"]]}
                           for g, c in zip(groups, crops)]
    except KeyboardInterrupt:
        raise
    except ValueError as err:
        r["error"] = str(err)
    except Exception as err:  # one bad photo must not stop the scan
        r["verdict"] = "error"
        r["error"] = f"{type(err).__name__}: {str(err)[:200]}"
    finally:
        del image
    r["seconds"] = round(time.time() - t0, 3)
    return r


def make_detector(weights, device, conf):
    """Load the YOLO weights; returns (detect(image) -> (boxes, confs), device used)."""
    import numpy as np
    import torch
    from ultralytics import YOLO

    from tiling import detect_tiled

    model = YOLO(str(weights))
    model.predict(np.zeros((TILE, TILE, 3), np.uint8), imgsz=TILE, device=device, verbose=False)  # warm up

    def detect(image):
        boxes, confs, _ = detect_tiled(model, image, tile=TILE, overlap=0.2, conf=conf, device=device, merge_iou=0.5)
        return boxes, confs

    return detect


def resolve_device(device):
    """'cpu', or a GPU index. None/'' picks the GPU when there is one."""
    if device in (None, "", "auto"):
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    if str(device).lower() == "cpu":
        return "cpu"
    return int(device) if str(device).isdigit() else device


def _eta(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def run(folder, out_dir, weights=DEFAULT_WEIGHTS, conf=0.2, device=None, max_side=None, resume=False, limit=None,
        gpu_lock=True, detect=None, log=print):
    """Scan `folder`. `detect` can be supplied (tests); otherwise the model is loaded. Returns the records."""
    folder, out_dir = Path(folder), Path(out_dir)
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "annotated").mkdir(exist_ok=True)
    (out_dir / "crops").mkdir(exist_ok=True)

    photos, skipped = find_photos(folder, exclude=out_dir)
    rels = [p.relative_to(folder).as_posix() for p in photos]
    previous = load_previous(out_dir) if resume else {}
    # A photo that failed last time is tried again; the rest are kept as they are.
    done = {rel: r for rel, r in previous.items() if r["verdict"] != "error"}
    todo = [(p, rel) for p, rel in zip(photos, rels) if rel not in done]
    if limit is not None:
        todo = todo[:max(0, limit)]
    log(f"{len(photos)} photos in {folder}" + (f" ({skipped} other files ignored)" if skipped else "")
        + (f"; {len(done)} already checked, {len(todo)} to do" if resume else f"; checking {len(todo)}"))

    results = dict(done)  # keyed by file; includes earlier photos no longer in the folder
    jsonl_path = out_dir / "results.jsonl"
    if not resume:
        for old in (jsonl_path, out_dir / "results.csv"):
            if old.exists():
                old.unlink()

    lock = None
    finished = False
    try:
        if todo and detect is None:
            if not Path(weights).is_file():
                raise SystemExit(f"Model weights not found: {weights}")
            device = resolve_device(device)
            if gpu_lock and device != "cpu":
                lock = GpuLock(log=log).acquire()
            log(f"Loading model {Path(weights).name} on {'GPU ' + str(device) if device != 'cpu' else 'CPU'}")
            detect = make_detector(weights, device, conf)

        t_start, mp_done = time.time(), 0.0
        with open(jsonl_path, "a", encoding="utf-8") as jf:
            for i, (path, rel) in enumerate(todo, 1):
                r = scan_photo(path, rel, detect, out_dir, max_side)
                results[rel] = r
                jf.write(json.dumps(r) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
                elapsed = time.time() - t_start
                eta = elapsed / i * (len(todo) - i)
                mp = (r["width"] or 0) * (r["height"] or 0) / 1e6
                what = r["verdict"].upper() if r["verdict"] in FLAGGED else r["verdict"]
                extra = (f" {r['sacs']} sacs in {r['clusters']} clusters, top {_percent(r['top_confidence'])}%"
                         if r["verdict"] in FLAGGED else (f" ({r['error']})" if r["error"] else ""))
                log(f"[{i}/{len(todo)}] {rel}: {what}{extra}  {mp:.1f} MP {r['seconds']:.1f}s  ETA {_eta(eta)}")
        finished = True
    except KeyboardInterrupt:
        log("Interrupted: writing the report for the photos checked so far. Run again with --resume to finish.")
    finally:
        if lock is not None:
            lock.release()
        # in folder order, then anything from an earlier run that is no longer in the folder
        order = {rel: k for k, rel in enumerate(rels)}
        records = sorted(results.values(), key=lambda r: (order.get(r["file"], len(order)), r["file"]))
        complete = finished and all(rel in results for rel in rels)
        write_outputs(out_dir, records, source=str(folder), finished=complete)

    flagged = [r for r in records if r["verdict"] in FLAGGED]
    errors = [r for r in records if r["verdict"] == "error"]
    log(f"Done: {len(records) - len(errors)} photos checked, {len(flagged)} flagged "
        f"({sum(r['verdict'] == 'detected' for r in records)} detected, {sum(r['verdict'] == 'possible' for r in records)} possible)"
        + (f", {len(errors)} could not be read" if errors else ""))
    log(f"Report: {out_dir / 'report.html'}")
    log(CAUTION)
    return records


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Check a folder of drone photos for pollen sacs and map the flagged ones.")
    ap.add_argument("folder", help="folder of photos (searched recursively)")
    ap.add_argument("--out", required=True, metavar="DIR", help="where to write results, images and the report")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="model weights (.pt)")
    ap.add_argument("--conf", type=float, default=0.2, help="minimum box confidence passed to the grouping rules (default 0.2)")
    ap.add_argument("--device", default=None, help="'cpu' or a GPU index; default: GPU when available")
    ap.add_argument("--max-side", type=int, default=None,
                    help="shrink photos so the longer side is at most this many pixels (default: full resolution; "
                         "shrinking is faster but small sacs can be lost)")
    ap.add_argument("--resume", action="store_true", help="skip photos already in the results file of --out")
    ap.add_argument("--limit", type=int, default=None, help="check at most this many photos in this run")
    ap.add_argument("--no-gpu-lock", action="store_true", help="do not take the shared GPU lock (runs/gpu.lock)")
    a = ap.parse_args(argv)
    run(a.folder, a.out, weights=a.weights, conf=a.conf, device=a.device, max_side=a.max_side, resume=a.resume,
        limit=a.limit, gpu_lock=not a.no_gpu_lock)


if __name__ == "__main__":
    main()
