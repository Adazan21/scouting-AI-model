"""Second, much wider round of "no pollen here" photos, to find what still fools the detector.

Downloads about 45 openly licensed photos for each of ~75 taxa / scene types that were NOT in
the first round (scripts/collect_negatives.py): plants with small green bud clusters or
catkins, hemp look-alikes, field crops, unripe berry clusters, and non-plant things seen
around a field (insects, snails, fungi, lichen, galls). Source: iNaturalist research-grade
observations with Creative Commons photo licences. Cannabis is excluded.

Writes negatives_web2/images/ and negatives_web2/sources.csv (file, taxon, group, observed
taxon, page URL, licence, attribution, image URL). Safe to re-run: existing files are kept.

    python scripts/collect_negatives2.py
"""
import csv
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "negatives_web2"
IMG = OUT / "images"
FIRST_ROUND = REPO / "negatives_web"
UA = {"User-Agent": "dataset-builder/1.0"}
LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"
PER_TAXON = 45

TAXA = {
    "bud_clusters": [
        "Chenopodium quinoa", "Amaranthus hybridus", "Amaranthus palmeri", "Amaranthus tuberculatus",
        "Amaranthus viridis", "Rumex obtusifolius", "Rumex acetosa", "Rumex acetosella",
        "Mercurialis annua", "Mercurialis perennis", "Urtica urens", "Parietaria judaica",
        "Boehmeria cylindrica", "Laportea canadensis", "Spinacia oleracea", "Beta vulgaris",
        "Atriplex patula", "Atriplex prostrata", "Bassia scoparia", "Dysphania ambrosioides",
        "Iva annua", "Iva frutescens", "Xanthium strumarium", "Solidago canadensis",
        "Artemisia absinthium", "Artemisia annua", "Artemisia tridentata", "Artemisia ludoviciana",
        "Ambrosia psilostachya", "Dioscorea villosa", "Dioscorea polystachya", "Smilax rotundifolia",
        "Smilax aspera", "Clematis vitalba", "Clematis virginiana", "Vitis riparia",
        "Humulus japonicus", "Thalictrum dioicum", "Acalypha rhomboidea", "Reseda lutea"],
    "catkins_tree_flowers": [
        "Celtis occidentalis", "Morus alba", "Morus rubra", "Alnus glutinosa", "Betula pendula",
        "Quercus robur", "Quercus rubra", "Corylus avellana", "Fraxinus excelsior",
        "Fraxinus pennsylvanica", "Pistacia lentiscus", "Pistacia terebinthus", "Salix caprea",
        "Populus tremuloides", "Carpinus betulus", "Acer negundo", "Juglans nigra", "Ulmus americana"],
    "hemp_lookalikes": [
        "Datisca cannabina", "Datisca glomerata", "Hibiscus coccineus", "Tagetes minuta",
        "Cleome hassleriana", "Abelmoschus esculentus", "Eupatorium cannabinum", "Althaea cannabina",
        "Leonurus cardiaca", "Aesculus hippocastanum", "Schefflera actinophylla", "Lupinus polyphyllus",
        "Cnidoscolus aconitifolius", "Jatropha multifida", "Potentilla norvegica"],
    "field_crops": [
        "Glycine max", "Solanum tuberosum", "Capsicum annuum", "Gossypium hirsutum",
        "Sesamum indicum", "Nicotiana tabacum", "Fagopyrum esculentum", "Brassica napus",
        "Medicago sativa", "Sorghum bicolor"],
    "berries_unripe_fruit": [
        "Sambucus nigra", "Sambucus canadensis", "Phytolacca americana", "Ligustrum vulgare",
        "Ligustrum sinense", "Physalis philadelphica", "Solanum nigrum", "Solanum dulcamara",
        "Rhus typhina", "Viburnum opulus", "Cornus sericea", "Toxicodendron radicans",
        "Aralia spinosa", "Rubus fruticosus"],
    "non_plant_field_scenes": [
        "Aphididae", "Coccinella septempunctata", "Apis mellifera", "Pentatomidae", "Araneus diadematus",
        "Cornu aspersum", "Popillia japonica", "Tettigoniidae", "Xanthoria parietina", "Cynipidae",
        "Lycoperdon perlatum", "Fuligo septica", "Eriophyidae", "Pieris rapae", "Bryum argenteum"],
}
FIRST_TAXA = {"Humulus lupulus", "Parthenocissus quinquefolia", "Hedera helix", "Urtica dioica",
              "Ambrosia artemisiifolia", "Ambrosia trifida", "Chenopodium album", "Amaranthus retroflexus",
              "Artemisia vulgaris", "Rumex crispus", "Vitis vinifera", "Solanum lycopersicum",
              "Ricinus communis", "Acer palmatum", "Hibiscus cannabinus", "Vitex agnus-castus",
              "Pteridium aquilinum", "Dryopteris filix-mas", "Zea mays", "Helianthus annuus",
              "Plantago major", "Datura stramonium", "Manihot esculenta", "Potentilla recta"}
FIELDS = ["file", "taxon", "group", "observed_taxon", "page_url", "license", "author", "image_url"]


def get(url, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read()
    return data if binary else json.loads(data)


def fetch(row):
    """Download one photo; True if a JPEG file is on disk afterwards."""
    path = IMG / row["file"]
    if path.exists():
        return True
    try:
        data = get(row["image_url"], binary=True)
    except Exception as e:
        print("skipped", row["image_url"], e, flush=True)
        return False
    if data[:2] != b"\xff\xd8":       # keep JPEG files only
        return False
    path.write_bytes(data)
    return True


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "sources.csv"
    rows, done = [], {}
    if csv_path.exists():                       # resume: keep rows whose file is still there
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (IMG / r["file"]).exists():
                    rows.append(r)
                    done[r["taxon"]] = done.get(r["taxon"], 0) + 1
    seen = {r["file"] for r in rows}
    for group, taxa in TAXA.items():
        for taxon in taxa:
            assert taxon not in FIRST_TAXA and "cannabis" not in taxon.lower().split()[0]
            n = done.get(taxon, 0)
            if n >= PER_TAXON:
                continue
            for page in (1, 2):
                if n >= PER_TAXON:
                    break
                url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode({
                    "taxon_name": taxon, "photo_license": LICENSES, "quality_grade": "research",
                    "per_page": 60, "page": page, "order_by": "votes"})
                try:
                    results = get(url).get("results", [])
                except Exception as e:
                    print("skipped taxon page", taxon, page, e, flush=True)
                    time.sleep(5)
                    continue
                time.sleep(1.1)
                todo = []
                for obs in results:
                    observed = (obs.get("taxon") or {}).get("name", "")
                    if observed.lower().startswith("cannabis") or observed in FIRST_TAXA:
                        continue
                    for photo in obs.get("photos", [])[:1]:
                        lic = photo.get("license_code") or ""
                        name = f"inaturalist_{photo['id']}.jpg"
                        if lic not in LICENSES.split(",") or name in seen or (FIRST_ROUND / name).exists():
                            continue
                        if len(todo) >= PER_TAXON - n:
                            break
                        seen.add(name)
                        todo.append({"file": name, "taxon": taxon, "group": group, "observed_taxon": observed,
                                     "page_url": obs.get("uri", ""), "license": lic,
                                     "author": (photo.get("attribution") or "")[:160],
                                     "image_url": photo["url"].replace("square", "large")})
                with ThreadPoolExecutor(4) as pool:          # image files come from a static file host
                    ok = list(pool.map(fetch, todo))
                for row, good in zip(todo, ok):
                    if good:
                        rows.append(row)
                        n += 1
            print(group, taxon, n, flush=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader(); w.writerows(rows)
    print(len(rows), "images from", len({r["taxon"] for r in rows}), "taxa saved to", IMG)


if __name__ == "__main__":
    main()
