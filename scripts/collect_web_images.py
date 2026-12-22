"""Download openly licensed cannabis flower photos for testing the detector.

Sources: Wikimedia Commons (file search) and iNaturalist (flowering Cannabis sativa
observations with Creative Commons photo licenses). Writes images to web_test_images/
and a sources.csv with the page URL, author and license of every photo.

    python scripts/collect_web_images.py
"""
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "web_test_images"
UA = {"User-Agent": "pollen-detector-test/1.0 (image collection script)"}


def get(url, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read()
    return data if binary else json.loads(data)


def commons(queries, per_query=25):
    seen = set()
    for q in queries:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "format": "json", "generator": "search", "gsrsearch": q,
            "gsrnamespace": 6, "gsrlimit": per_query, "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime", "iiurlwidth": 1280})
        for page in get(url).get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ("image/jpeg", "image/png") or page["title"] in seen:
                continue
            seen.add(page["title"])
            meta = info.get("extmetadata", {})
            yield {"source": "commons", "id": str(page["pageid"]), "image_url": info.get("thumburl") or info["url"],
                   "page_url": info.get("descriptionurl", ""), "license": meta.get("LicenseShortName", {}).get("value", ""),
                   "author": meta.get("Artist", {}).get("value", "")[:120], "title": page["title"]}


def inaturalist(pages=2, per_page=30):
    for page in range(1, pages + 1):
        url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode({
            "taxon_name": "Cannabis sativa", "term_id": 12, "term_value_id": 13,  # annotated as flowering
            "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa", "quality_grade": "research",
            "per_page": per_page, "page": page, "order_by": "votes"})
        for obs in get(url).get("results", []):
            for photo in obs.get("photos", [])[:2]:
                yield {"source": "inaturalist", "id": str(photo["id"]),
                       "image_url": photo["url"].replace("square", "large"),
                       "page_url": obs.get("uri", ""), "license": photo.get("license_code", ""),
                       "author": photo.get("attribution", "")[:120], "title": f"observation {obs['id']}"}


def main():
    OUT.mkdir(exist_ok=True)
    items = list(commons(["cannabis male flowers", "male cannabis plant pollen", "hemp male inflorescence",
                          "cannabis staminate flowers", "cannabis female flower pistils"])) + list(inaturalist())
    rows = []
    for it in items:
        ext = ".png" if ".png" in it["image_url"].lower() else ".jpg"
        path = OUT / f"{it['source']}_{it['id']}{ext}"
        try:
            if not path.exists():
                path.write_bytes(get(it["image_url"], binary=True))
                time.sleep(0.3)
            rows.append({"file": path.name, **it})
        except Exception as e:  # skip anything that fails to download
            print("skipped", it["image_url"], e)
    with open(OUT / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "title", "page_url", "license", "author", "image_url", "id"])
        w.writeheader(); w.writerows(rows)
    print(len(rows), "images saved to", OUT)


if __name__ == "__main__":
    main()
