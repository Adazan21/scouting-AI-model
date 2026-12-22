"""Download openly licensed photos of Cannabis plants from other cameras and places.

All current training photos come from one dataset. This collects new real photos
(iNaturalist observations of genus Cannabis with Creative Commons photo licences, plus a
few Wikimedia Commons categories) into web_cannabis/images/ and records the page URL,
licence and attribution of every photo in web_cannabis/sources.csv.

Order of preference (the "tier" column):
  1 male        - observation annotated Sex = Male
  2 flowering   - observation annotated Flowers and Fruits = Flowers
  3 budding     - observation annotated Flowers and Fruits = Flower Buds
  4 other       - any other Cannabis observation (newest first)
  commons       - Wikimedia Commons category members

The 90 photos in web_test_images/ are a held-out test set: their photo ids, observation
ids and image content (perceptual hash) are excluded. The script can be re-run; it keeps
what is already downloaded and continues.

    python scripts/collect_cannabis_photos.py [--target 1500]
"""
import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web_cannabis"
IMAGES = OUT / "images"
TEST = ROOT / "web_test_images"
UA = {"User-Agent": "dataset-builder/1.0"}
LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"
TAXON_ID = 72032  # genus Cannabis (includes Cannabis sativa and its subtaxa)
MIN_LONG_SIDE = 800
FIELDS = ["photo_id", "file", "source", "tier", "obs_id", "page_url", "license", "attribution",
          "image_url", "width", "height", "observed_on", "place", "md5", "dhash"]
# (tier name, extra API parameters, max photos per observation)
TIERS = [("male", {"term_id": 9, "term_value_id": 11}, 4),
         ("flowering", {"term_id": 12, "term_value_id": 13}, 3),
         ("budding", {"term_id": 12, "term_value_id": 15}, 2),
         ("other", {}, 2)]
COMMONS_CATEGORIES = ["Male cannabis plants", "Cannabis sativa (male)", "Male flowers of Cannabis",
                      "Cannabis sativa - flowers", "Cannabis flowers", "Hemp flowers",
                      "Flowers of Cannabis sativa", "Cannabis sativa inflorescences"]
OPEN_LICENCE = re.compile(r"^(cc0|cc[ -]by|public domain|pd)", re.I)

_last_api = [0.0]


def get(url, binary=False, api=True, tries=4):
    """HTTP GET. API requests are spaced at least 1.1 s apart."""
    for attempt in range(tries):
        if api:
            wait = 1.1 - (time.time() - _last_api[0])
            if wait > 0:
                time.sleep(wait)
            _last_api[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                data = r.read()
            return data if binary else json.loads(data)
        except Exception as e:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1) * (4 if "429" in str(e) else 1))


def dhash(img):
    """64-bit difference hash: the same picture at another size or quality gives (almost) the same value."""
    g = img.convert("L").resize((9, 8), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (px[y * 9 + x] > px[y * 9 + x + 1])
    return bits


def near(h, hashes, max_bits):
    return any(bin(h ^ o).count("1") <= max_bits for o in hashes)


def test_set_exclusions():
    photo_ids, obs_ids, hashes = set(), set(), []
    with open(TEST / "sources.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            photo_ids.add((row["source"], row["id"]))
            m = re.search(r"observations/(\d+)", row["page_url"])
            if m:
                obs_ids.add(m.group(1))
    for p in TEST.iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            try:
                with Image.open(p) as im:
                    hashes.append(dhash(im))
            except Exception:
                pass
    return photo_ids, obs_ids, hashes


def inat_candidates(extra, per_obs, skip_obs):
    """Yield photo candidates for one tier, newest observations first."""
    id_below = None
    while True:
        params = {"taxon_id": TAXON_ID, "photos": "true", "photo_license": LICENSES,
                  "quality_grade": "research,needs_id", "per_page": 200,
                  "order_by": "id", "order": "desc", **extra}
        if id_below:
            params["id_below"] = id_below
        results = get("https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)).get("results", [])
        if not results:
            return
        for obs in results:
            if str(obs["id"]) in skip_obs:
                continue
            n = 0
            for photo in obs.get("photos", []):
                lic = photo.get("license_code")
                dims = photo.get("original_dimensions") or {}
                if not lic or not photo.get("url") or n >= per_obs:
                    continue
                if dims and max(dims.get("width") or 0, dims.get("height") or 0) < MIN_LONG_SIDE:
                    continue
                n += 1
                yield {"photo_id": f"inat_{photo['id']}", "source": "inaturalist", "obs_id": str(obs["id"]),
                       "page_url": obs.get("uri") or f"https://www.inaturalist.org/observations/{obs['id']}",
                       "license": lic, "attribution": (photo.get("attribution") or "")[:200],
                       "image_url": re.sub(r"/square\.", "/original.", photo["url"]),
                       "fallback_url": re.sub(r"/square\.", "/large.", photo["url"]),
                       "observed_on": obs.get("observed_on") or "", "place": (obs.get("place_guess") or "")[:120]}
        id_below = results[-1]["id"]


def commons_candidates():
    seen_cats, queue = set(), [(c, 0) for c in COMMONS_CATEGORIES]
    while queue:
        cat, depth = queue.pop(0)
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        cont = {}
        while True:
            params = {"action": "query", "format": "json", "generator": "categorymembers",
                      "gcmtitle": "Category:" + cat, "gcmtype": "file|subcat", "gcmlimit": 100,
                      "prop": "imageinfo", "iiprop": "url|extmetadata|mime|size", "iiurlwidth": 2048, **cont}
            try:
                time.sleep(2)  # Commons asks for a slow rate
                data = get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params))
            except Exception as e:
                print("commons category skipped:", cat, e, flush=True)
                break
            for page in data.get("query", {}).get("pages", {}).values():
                if page.get("ns") == 14:
                    if depth < 1:
                        queue.append((page["title"].split(":", 1)[1], depth + 1))
                    continue
                info = (page.get("imageinfo") or [{}])[0]
                meta = info.get("extmetadata", {})
                lic = meta.get("LicenseShortName", {}).get("value", "")
                if info.get("mime") != "image/jpeg" or not OPEN_LICENCE.match(lic):
                    continue
                if max(info.get("width", 0), info.get("height", 0)) < MIN_LONG_SIDE:
                    continue
                author = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
                yield {"photo_id": f"commons_{page['pageid']}", "source": "commons", "obs_id": "",
                       "page_url": info.get("descriptionurl", ""), "license": lic, "attribution": author[:200],
                       "image_url": info.get("thumburl") or info["url"], "fallback_url": "",
                       "observed_on": "", "place": page["title"][:120]}
            cont = data.get("continue") or {}
            if not cont:
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1500)
    ap.add_argument("--no-commons", action="store_true")
    args = ap.parse_args()
    IMAGES.mkdir(parents=True, exist_ok=True)
    test_photos, test_obs, test_hashes = test_set_exclusions()
    print(f"held-out test set: {len(test_photos)} photo ids, {len(test_obs)} observations, {len(test_hashes)} hashes", flush=True)

    rows = []
    csv_path = OUT / "sources.csv"
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (IMAGES / r["file"]).exists()]
    have = {r["photo_id"] for r in rows}
    md5s = {r["md5"] for r in rows}
    hashes = [int(r["dhash"], 16) for r in rows]
    f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    f.flush()
    stats = {"small": 0, "duplicate": 0, "test_duplicate": 0, "failed": 0}

    def take(c, tier):
        """Download one candidate; return True if it was kept."""
        if c["photo_id"] in have:
            return False
        src_id = c["photo_id"].split("_", 1)[1]
        if (c["source"], src_id) in test_photos or c["obs_id"] in test_obs:
            stats["test_duplicate"] += 1
            return False
        data = None
        for url in (c["image_url"], c["fallback_url"]):
            if not url:
                continue
            try:
                data = get(url, binary=True, api=False, tries=2)
                c["image_url"] = url
                break
            except Exception:
                data = None
        time.sleep(0.25)
        if data is None:
            stats["failed"] += 1
            return False
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                w, h = im.size
                fmt = im.format
                dh = dhash(im)
        except Exception:
            stats["failed"] += 1
            return False
        if fmt not in ("JPEG", "PNG") or max(w, h) < MIN_LONG_SIDE:
            stats["small"] += 1
            return False
        md5 = hashlib.md5(data).hexdigest()
        if near(dh, test_hashes, 4):
            stats["test_duplicate"] += 1
            return False
        if md5 in md5s or near(dh, hashes, 2):
            stats["duplicate"] += 1
            return False
        name = c["photo_id"] + (".png" if fmt == "PNG" else ".jpg")
        (IMAGES / name).write_bytes(data)
        row = {k: c.get(k, "") for k in FIELDS}
        row.update(file=name, tier=tier, width=w, height=h, md5=md5, dhash=f"{dh:016x}")
        writer.writerow(row)
        f.flush()
        rows.append(row)
        have.add(c["photo_id"]); md5s.add(md5); hashes.append(dh)
        if len(rows) % 50 == 0:
            print(len(rows), "photos", stats, flush=True)
        return True

    try:
        if not args.no_commons:
            for c in commons_candidates():
                if len(rows) >= args.target:
                    break
                take(c, "commons")
            print("after commons:", len(rows), flush=True)
        seen_obs = {r["obs_id"] for r in rows if r["obs_id"]}
        for tier, extra, per_obs in TIERS:
            if len(rows) >= args.target:
                break
            # an observation taken in an earlier tier is not revisited
            for c in inat_candidates(extra, per_obs, set(seen_obs)):
                if len(rows) >= args.target:
                    break
                if take(c, tier):
                    seen_obs.add(c["obs_id"])
            seen_obs = {r["obs_id"] for r in rows if r["obs_id"]}
            print("after tier", tier, ":", len(rows), flush=True)
    finally:
        f.close()
    print(len(rows), "photos in", IMAGES, stats)


if __name__ == "__main__":
    main()
