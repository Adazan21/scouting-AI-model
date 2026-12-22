"""Download openly licensed overhead / aerial photos of fields, crop rows, soil and grass.

They are the backgrounds for the simulated drone frames built by scripts/make_field_set.py.
Source: Wikimedia Commons API (category listings, then text search). Only CC0 / public domain / CC BY / CC BY-SA files are
kept, photos under 1600 px on the long side are rejected, and photos whose top strip looks
like sky (oblique shots with a horizon) are rejected too. Everything is saved to
backgrounds_web/ (long side capped at 3840 px) with sources.csv recording page URL, licence
and author. Re-running skips files that are already there.

    python scripts/collect_backgrounds.py            # ~300 photos
    python scripts/collect_backgrounds.py --target 400
"""
import argparse
import csv
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "backgrounds_web"
API = "https://commons.wikimedia.org/w/api.php"
UA = "dataset-builder/1.0"
MIN_LONG, MAX_LONG = 1600, 3840
THUMB_WIDTHS = (3840, 1920, 1280)  # scaled-copy widths the Commons image servers allow
OK_LICENCE = re.compile(r"^(cc0|public domain|pd|cc[ -]by([ -]sa)?([ -]\d\.\d)?( [a-z-]+)?)$", re.I)

# (Commons category or search text, max photos to take from it) - spread widely for variety.
# Categories come first: listing them is reliable, while the search API is often "too busy".
QUERIES = [
    ("Category:Soil textures", 45),
    ("Category:Grass textures", 35),
    ("Category:Ground textures", 25),
    ("Category:Earth textures", 13),
    ("Category:Lawn textures", 6),
    ("Category:Straw textures", 10),
    ("Category:Hay textures", 6),
    ("Category:Natural textures", 25),
    ("Category:Dry grass", 30),
    ("Category:Forest floors", 30),
    ("Category:Trifolium repens (habitat)", 15),
    ("Category:Loam", 20),
    ("Category:Chernozem", 15),
    ("Category:Tillage", 15),
    ("Category:Plant textures", 20),
    ("Category:Aerial photographs of fields", 45),
    ("Category:Ploughed fields", 25),
    ("Category:Furrows", 20),
    ("Category:Mulch", 25),
    ("Category:Stubble fields", 20),
    ("Category:Seedbeds", 15),
    ("Category:Hemp fields", 13),
    ("Category:Lawns", 25),
    ("Category:Soils", 30),
    ("Category:Dirt", 10),
    ("Category:Gravel textures", 12),
    ("Category:Sand textures", 10),
    ("Category:Lettuce fields", 15),
    ("Category:Cabbage fields", 15),
    ("Category:Potato fields", 15),
    ("Category:Vegetable fields", 15),
    ("Category:Soybean fields", 10),
    ("Category:Aerial photographs of farms", 10),
    ("Category:Aerial photographs of vineyards", 8),
    ("Category:Maize fields", 15),
    ("Category:Grass", 40),
    ("Category:Leaf litter", 15),
    ("Category:Straw", 15),
    ("Category:Clover fields", 10),
    ("Category:Meadows", 20),
    ("aerial photograph farmland", 30),
    ("drone photo field top-down", 30),
    ("bare soil field", 25),
]

# Photos that passed the automatic tests but are no use as a plain view of the ground (people,
# machinery, buildings, posters, close-up objects, horizons): found by looking at contact sheets.
REJECT = {f"commons_{i}.jpg" for i in """
    101281658 105184558 106071234 109607832 113566560 113948366 11631630 117840401 118055921 118056380
    118056423 118057250 11933023 122096718 125752010 129406512 132723760 132723808 13278833 13572081
    13575281 13704835 149423574 15490264 15564368 155724753 155724771 155724792 16077126 163202370
    10859166 14588541 16913016 17124437 17327427 175982368 17639728 177450080 180421599 185212624
    188690265 199965739 23355927 23356128 23462957 24336678 24336845 2456076 26204085 22847912
    192788815 19901418 26302831 2827736 2833603 3208628 3228880 3178057 33180904 37638153
    38608708 3866086 39293257 40101669 401550 40575263 41962615 42605842 42623395 43355510
    43609252 44468733 44472722 44479195 45413171 4595953 4595970 4596026 4596038 47294023
    48447745 49396079 4956607 53160293 53310025 54892225 55651972 59478470 61804698 63333436
    66549037 66549042 66549269 7842848 7912705 79640184 84117027 85004773 87531281 87531283
    91441702 91441773 91494685 92740348 972945 97363759 98637140 98637141 98637143 9978132
    31328722 31328750 44475904 94368867 44977480 45122131 63225364 159279010 159279095 159279274
    159279278 62518609 162871766 24754442 121612141 121647585 127370200 121612143 122946652 160613616
    1357405 6200496 10588977 21150665 45153662 31879202 45351307 61603184 69525690 81515564
    81515718 81520196 81520210 81520229 81529798 112354200 121315197 130414074 130414076 142986192
    147735546 147735547 32988509 33603640 35723571 50828604 7111967 22453735 22453746 22453748
    22453754 22453758 76481417 69717267 122659993 122672197 24550054 64708683 69842367 17318830
    25403892 45320472 68776442 94917329 117466995 7538238 24920342 32213192 61231792 69589917
    69589918 69589919
""".split()}


def get(url, tries=2):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network errors of any kind: back off and retry
            err = e
            time.sleep(20 if getattr(e, "code", 0) == 429 else 3 * (k + 1))
    raise err


def search(text, cont):
    """One page of results for a search text or a "Category:..." name. Returns (files, next token or None)."""
    params = {
        "action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
        "iiextmetadatafilter": "LicenseShortName|Artist|LicenseUrl",
    }
    if text.startswith("Category:"):
        key = "gcmcontinue"
        params.update({"generator": "categorymembers", "gcmtitle": text, "gcmtype": "file", "gcmlimit": 50})
    else:
        key = "gsroffset"
        params.update({"generator": "search", "gsrnamespace": 6, "gsrsearch": text, "gsrlimit": 50})
    if cont:
        params[key] = cont
    for k in range(4):
        data = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
        if "error" not in data:
            break
        time.sleep(10)  # "search is too busy": wait and ask again
    else:
        raise RuntimeError(data["error"].get("code", "api error"))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: (p.get("index", 0), p["pageid"]))
    return pages, data.get("continue", {}).get(key)


def strip_html(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()[:200]


def looks_like_sky(img):
    """True if the photo shows sky, haze, water or big pale objects - i.e. it is not a plain view of the ground."""
    small = np.asarray(img.resize((160, 100)).convert("RGB"), dtype=np.int16)
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    blue = (b > r + 10) & (b >= g) & (b > 100)
    pale = (small.min(axis=2) > 185) & (small.max(axis=2) - small.min(axis=2) < 30)
    return blue.mean() > 0.03 or pale.mean() > 0.2 or (blue | pale)[:20].mean() > 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    csv_path = OUT / "sources.csv"
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (OUT / r["file"]).exists()]
    rows = [r for r in rows if r["file"] not in REJECT]
    seen = {r["file"] for r in rows} | REJECT
    rejected = {"licence": 0, "small": 0, "sky": 0, "error": 0}

    def save_csv():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "source_url", "licence", "licence_url", "attribution", "title", "query", "width", "height"])
            w.writeheader()
            w.writerows(rows)

    for text, quota in QUERIES:
        if len(rows) >= args.target:
            break
        took, cont, asked = 0, None, 0
        while took < quota and asked < 6 and len(rows) < args.target:
            time.sleep(1.0)
            try:
                pages, cont = search(text, cont)
            except Exception as e:  # noqa: BLE001
                print("search failed:", text, e, flush=True)
                break
            asked += 1
            for p in pages:
                if took >= quota or len(rows) >= args.target:
                    break
                name = f"commons_{p['pageid']}.jpg"
                if name in seen or not p.get("imageinfo"):
                    continue
                ii = p["imageinfo"][0]
                meta = ii.get("extmetadata", {})
                lic = meta.get("LicenseShortName", {}).get("value", "")
                if ii.get("mime") != "image/jpeg" or not OK_LICENCE.match(lic.strip()):
                    rejected["licence"] += 1
                    continue
                w, h = ii["width"], ii["height"]
                if max(w, h) < MIN_LONG or min(w, h) < 900 or max(w, h) / min(w, h) > 2.2:
                    rejected["small"] += 1
                    continue
                # Commons refuses bulk downloads of originals (HTTP 429) but its thumbnail host serves scaled
                # copies in a few standard widths, so take the widest of those that the original covers
                step = next((t for t in THUMB_WIDTHS if w >= t), None)
                if step is None or step * max(w, h) / w < MIN_LONG:
                    rejected["small"] += 1
                    continue
                base = ii["url"].split("?")[0]
                url = base.replace("//upload.wikimedia.org/wikipedia/commons/", "//thumb.wikimedia.org/wikipedia/commons/thumb/", 1) + f"/{step}px-" + base.rsplit("/", 1)[1]
                time.sleep(1.0)
                try:
                    # look at a small copy first, so that a photo with sky in it costs one tiny download
                    tiny = Image.open(io.BytesIO(get(url.replace(f"/{step}px-", "/250px-")))).convert("RGB")
                    if looks_like_sky(tiny):
                        rejected["sky"] += 1
                        continue
                    time.sleep(1.0)
                    img = Image.open(io.BytesIO(get(url))).convert("RGB")
                except Exception as e:  # noqa: BLE001
                    rejected["error"] += 1
                    print("  download failed:", p["title"], e)
                    continue
                if max(img.size) < MIN_LONG:
                    rejected["small"] += 1
                    continue
                if looks_like_sky(img):
                    rejected["sky"] += 1
                    continue
                if max(img.size) > MAX_LONG:
                    s = MAX_LONG / max(img.size)
                    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
                img.save(OUT / name, quality=92)
                seen.add(name)
                rows.append({
                    "file": name, "source_url": ii.get("descriptionurl", ""), "licence": lic,
                    "licence_url": meta.get("LicenseUrl", {}).get("value", ""),
                    "attribution": strip_html(meta.get("Artist", {}).get("value", "")),
                    "title": p["title"], "query": text, "width": img.width, "height": img.height,
                })
                took += 1
                if len(rows) % 10 == 0:
                    save_csv()
                    print(f"{len(rows)} saved (query: {text})", flush=True)
            if not cont:
                break
        save_csv()
        print(f"{text}: took {took}, total {len(rows)}", flush=True)
    save_csv()
    print(f"{len(rows)} backgrounds in {OUT}; rejected: {rejected}")


if __name__ == "__main__":
    main()
