"""Download openly licensed photos of plants that are NOT flowering male cannabis.

The detector raised false alarms on ferns, ivy and other greenery it had never seen.
These photos are used as "no pollen here" training and test examples. Source: iNaturalist
research-grade observations with Creative Commons photo licenses. Writes negatives_web/
and a sources.csv with the page URL, author and license of every photo.

    python scripts/collect_negatives.py
"""
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "negatives_web"
UA = {"User-Agent": "pollen-detector-test/1.0 (image collection script)"}
# Look-alike leaves, plants with small green flower clusters, and common field/garden greenery.
TAXA = ["Humulus lupulus", "Parthenocissus quinquefolia", "Hedera helix", "Urtica dioica",
        "Ambrosia artemisiifolia", "Ambrosia trifida", "Chenopodium album", "Amaranthus retroflexus",
        "Artemisia vulgaris", "Rumex crispus", "Vitis vinifera", "Solanum lycopersicum",
        "Ricinus communis", "Acer palmatum", "Hibiscus cannabinus", "Vitex agnus-castus",
        "Pteridium aquilinum", "Dryopteris filix-mas", "Zea mays", "Helianthus annuus",
        "Plantago major", "Datura stramonium", "Manihot esculenta", "Potentilla recta"]
PER_TAXON = 36


def get(url, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read()
    return data if binary else json.loads(data)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for taxon in TAXA:
        url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode({
            "taxon_name": taxon, "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa",
            "quality_grade": "research", "per_page": PER_TAXON, "page": 1, "order_by": "votes"})
        try:
            results = get(url).get("results", [])
        except Exception as e:
            print("skipped taxon", taxon, e)
            continue
        n = 0
        for obs in results:
            for photo in obs.get("photos", [])[:1]:
                path = OUT / f"inaturalist_{photo['id']}.jpg"
                image_url = photo["url"].replace("square", "large")
                try:
                    if not path.exists():
                        path.write_bytes(get(image_url, binary=True))
                        time.sleep(0.3)
                except Exception as e:
                    print("skipped", image_url, e)
                    continue
                n += 1
                rows.append({"file": path.name, "taxon": taxon, "page_url": obs.get("uri", ""),
                             "license": photo.get("license_code", ""), "author": photo.get("attribution", "")[:120],
                             "image_url": image_url})
        print(taxon, n, flush=True)
        time.sleep(1)
    with open(OUT / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "taxon", "page_url", "license", "author", "image_url"])
        w.writeheader(); w.writerows(rows)
    print(len(rows), "images saved to", OUT)


if __name__ == "__main__":
    main()
