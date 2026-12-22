# Public data survey: male cannabis / hemp flower detection

Survey date: 2026-12-22. Nothing was downloaded, no accounts were created.

## How to read this

- **Verified** means the page or its public metadata API was opened and the facts below were read from it.
- **Not opened** means the site refused automated access; the facts come only from search-engine snippets and must be checked by hand before use.
- Roboflow Universe blocks automated fetches with a bot check (HTTP 403), so **every Roboflow entry below is "not opened"**: class names and image counts are from search snippets, and **no Roboflow licence could be confirmed**.

## Headline

**No openly downloadable, labelled dataset of male cannabis flowers / pollen sacs was found** on Kaggle, Hugging Face, Zenodo, Mendeley Data, Figshare, Dryad or GitHub. The only labelled male-flower data that could be confirmed to exist are:

1. a 2026 University of Illinois drone dataset (5,462 boxes, 2,324 of them male flowers) that is "available upon request" only, and
2. a handful of small Roboflow Universe projects that could not be opened or licence-checked.

Everything else public is either the wrong label (strain, seed, disease, whole plant) or unlabelled.

## 1. Datasets, ranked by usefulness

| # | Name | URL | What is labelled | Size | Licence | Download / account | Status | Usefulness |
|---|------|-----|------------------|------|---------|--------------------|--------|-----------|
| 1 | Arshad et al. 2026 hemp male-flower UAV dataset (Univ. of Illinois) | Paper: https://doi.org/10.1186/s42238-026-00507-8 (open full text: https://europepmc.org/articles/PMC13842945) | YOLO boxes, 2 classes: `male` flower (2,324) and `other` (3,138); 5,462 boxes total. Image count not stated in the text read. Drone RGB, 5-15 m, early/mid/late flowering, many cultivars | 5,462 boxes | Data: none stated ("The data will be available upon request"). Paper: CC BY 4.0 | Email the corresponding author (address is in the paper). No public link | Verified (full text read) | **Highest.** Exactly the target task and viewpoint. Not downloadable, so it needs a data request. Paper figures are CC BY but only a few images |
| 2 | Roboflow `cannabis-5jdhs` workspace: "Sex-male-female-Hermaphrodite" (142 imgs), "sex-of-cannabis" (358; other versions 181 and 79), "male" (300), "female" (235), "SM" (178) | https://universe.roboflow.com/cannabis-5jdhs/1-idtbp and https://universe.roboflow.com/cannabis-5jdhs/female-3ktgp | Snippets suggest male / female / hermaphrodite classes; box vs classification unknown | about 140-360 images per project, likely overlapping | **Not confirmed** | Roboflow download needs a free account / API key | Not opened | Potentially the best public labelled source, but small and unverified. Open by hand, check licence, check for overlap with the project's existing Roboflow dataset |
| 3 | Roboflow "Hermaphrodites" (rajabathburiram) | https://universe.roboflow.com/rajabathburiram/hermaphrodites | Unknown; title suggests hermaphrodite flowers ("bananas") | Unknown | **Not confirmed** | Roboflow account / API key | Not opened | Worth a manual look: hermaphrodite examples are rare everywhere else |
| 4 | Roboflow "Cannabis" (byron-wade-aatcj) | https://universe.roboflow.com/byron-wade-aatcj/cannabis-eph09 | 9 classes incl. `male`, `female`, `bud`, `young`, `healthy`, Indica/sativa/hybrid | Unknown | **Not confirmed** | Roboflow account / API key | Not opened | Mixed-purpose labels; `male` class may be useful if it boxes flowers |
| 5 | AMS-YOLO cannabis UAV sample images | https://github.com/lx0106/AMS-YOLO | Paper dataset: 1 class (`cannabis` plant), 1,972 tiles of 640x640. **The repo holds only 11 PNG sample images and 2 model files; no label files, no full dataset** | 11 images in repo | No licence file in repo. Paper is CC BY 4.0 | Public GitHub, no account | Verified (repo tree listed) | Low today: a few high-altitude (120 m) aerial cannabis tiles for viewpoint reference or negatives. No sex labels. Could ask authors for the full set |
| 6 | Cannabis sativa 8000 images (iNaturalist research-grade) | Kaggle: https://www.kaggle.com/datasets/srishtichakraborty02/cannabis-sativa-classification-efficientnetb3 ; mirror: https://huggingface.co/datasets/InriaXagriscienceFM/hemp_cannabis_cannabis_sativa_8000_unlabeled | No useful labels: one label per image = country of observation (80 classes) | 8,000 images, about 880 MB | Kaggle: "Unknown"; HF: `license: unknown` (underlying iNaturalist photos carry mixed per-photo licences) | HF: open parquet, no account, not gated. Kaggle: account | Verified (HF card and Kaggle metadata) | Unlabelled pool of wild/field cannabis photos. **Overlaps with iNaturalist**, which the project already uses, and the licence is unresolved. Convenient for pseudo-labelling experiments only |
| 7 | Dataset of well-known Thai cannabis plants | Zenodo: https://zenodo.org/records/10635922 ; Kaggle mirror: https://www.kaggle.com/datasets/warcoder/thai-cannabis-plants-image-dataset ; paper: https://doi.org/10.1016/j.dib.2024.110292 | Image-level class = one of 8 Thai strains; dried and live sets. The data paper does not mention sex or male plants | 14,094 images; 4.8 GB dried + 7.2 GB live | CC BY 4.0 | Zenodo: direct, no account | Verified (Zenodo record and data paper) | Hard-negative / background source: female and vegetative cannabis that must NOT trigger the detector. No male labels |
| 8 | Leaf Manifestation Diseases of Cannabis | https://www.kaggle.com/datasets/engineeringubu/leaf-manifestation-diseases-of-cannabis | Leaf disease classes (page not read in detail) | 17.9 GB | CC BY-NC-SA 4.0 | Kaggle account | Listing metadata only | Negatives only (leaves). Non-commercial licence |
| 9 | Cannabis seed datasets | https://data.mendeley.com/datasets/dscww8w8zt/2 ; https://www.kaggle.com/datasets/junpr9/cannabis-seed-dataset ; https://data.mendeley.com/datasets/kyhrbg8mft (seed "gender", **files not available**) | Seed variety (17 classes, 3,434 images); seed sex set has no files | 3,434 images | Kaggle mirror: CC BY-SA 4.0 | Mixed | Search snippets + Kaggle listing | Not useful: seeds, not flowers |

### Looked for and not found

- **Hugging Face**: the public dataset search for "cannabis", "hemp", "marijuana" returns text/tabular sets plus item 6 and a trichome microscopy set (`siccan/tricomas-semillero-cannabis`, CC BY 4.0, under 1K images, irrelevant). No sex or male-flower data.
- **Zenodo**: no cannabis/hemp flower-sex image data and no hemp UAV imagery. Closest are a Raman-spectra file for male/female/hermaphrodite plants (https://zenodo.org/records/18881885, CC BY 4.0, spectra not images) and hemp root/shoot phenotyping images (https://zenodo.org/records/17783092, CC BY 4.0, greenhouse shoots, no sex labels).
- **Kaggle**: public search for cannabis / hemp / marijuana / cannabis flower / cannabis detection returns nothing with sex labels.
- **Figshare, Dryad, DataCite (covers Mendeley Data)**: nothing relevant.
- **Aerial hemp with male plants annotated**: nothing public. Two groups have such data privately (Illinois, item 1; InnoTech Alberta, section 2).

## 2. Papers

| Paper | Platform and sensor | Flight height | Ground resolution | Target and labels | Reported accuracy | Data available? |
|-------|--------------------|---------------|-------------------|-------------------|-------------------|-----------------|
| Arshad et al. 2026, "UAV-based YOLOv11 system for automated detection and counting of male hemp plants bearing staminate flowers", J. Cannabis Research 8:138. https://doi.org/10.1186/s42238-026-00507-8 | DJI Mini 3, stock RGB camera. Urbana, Illinois, 2025 season, 2 ha of variety trials | **5-15 m** | **about 0.93-2.79 mm/pixel** | Boxes on male floral structures vs `other`; 5,462 boxes; 70/20/10 split; trained at 960x960; all Ultralytics families v3u-v11 compared, YOLO11s chosen | Precision 76.5%, recall 78%, mAP@0.5 80%, F1 77%; counts vs manual R2 = 0.95 | On request only. Web demo link printed in the paper (bit.ly/4lrakhi; not opened) |
| Li et al. 2025, "AMS-YOLO: Asymmetric Multi-Scale Fusion Network for Cannabis Detection in UAV Imagery", Drones 9(9):629. https://www.mdpi.com/2504-446X/9/9/629 | DJI Matrice 300 + Share6100 camera | **120 m** | **0.8 cm/pixel** | Whole cannabis plants / patches, 1 class, 1,972 tiles of 640x640. No sex | Precision 87.6%, recall 79.8%, mAP@0.5 90.7%, mAP@0.5:0.95 49.2% | Paper says data and code are on GitHub; the repo has only 11 sample images |
| Wu, Miao, Sun 2025, "Hemp Plant Counting from UAV Images via Detection Transformer by Introducing Query DeNoising". https://link.springer.com/article/10.1007/s40030-025-00894-w | UAV RGB (details not readable: page refused access) | Not obtained | Not obtained | Whole-plant counting, no sex | mAP 94.3%, test accuracy 96.3% (from search snippet) | Own dataset; no public link found |
| Matros et al. 2023, "Non-invasive assessment of cultivar and sex of Cannabis sativa L. by means of hyperspectral measurement", Plant-Environment Interactions. https://pmc.ncbi.nlm.nih.gov/articles/PMC10564378/ | Hand-held leaf-clip spectroradiometer (ASD FieldSpec3, 350-2500 nm). Not a camera, not a drone | n/a | n/a | Sex from leaf reflectance | All spectra correct at early flowering (10 plants); only **60-87% before flowering** (240 field plants) | Raw spectra CSV in supplementary file |
| InnoTech Alberta / J. Slaski (trade press 2025-2026, not peer reviewed). https://www.seedworld.com/canada/2025/07/04/seed-certification-is-ripe-for-disruption-and-jan-slaski-is-leading-the-charge/ | DJI drones, standard RGB, orthomosaic then segmentation models for male / off-type plants in certified hemp seed fields | Not stated | Not stated | Male and off-type plants | No figures published | Not public. Conference slides exist (seedtest.org) but are image-only and could not be read |

Not opened: the RealAgriculture article on the Alberta project (403).

### Lessons from the papers

- **Resolution needed**: the only published male-flower detector worked at about **1-3 mm per pixel, flown at 5-15 m** with a small consumer drone, and still only reached about 80% mAP@0.5. At 120 m and 8 mm/pixel (AMS-YOLO) only whole plants are detectable, not sex.
- At 1-3 mm/pixel a single pollen sac (a few mm) is 1-5 pixels, so what the drone model detects is the **cluster / male inflorescence**, not individual sacs. Close-up pollen-sac labels and drone-height labels are effectively different object scales; training tiles should be rescaled to match the expected flight GSD.
- The Illinois authors did **not** measure accuracy per altitude, so no one has published where between 5 and 15 m performance falls off.
- Males are only visible once they flower. Before flowering even hyperspectral leaf measurements get 60-87%, so RGB drone detection before flowering is unrealistic.
- Label ambiguity matters: early in flowering, "not male" plants may be late males. The Illinois set uses `other` rather than `female` for this reason.
- Reported difficulties: wind blur, uneven light, canopy motion, occlusion at plot edges.

## 3. Unlabelled, openly licensed image sources (beyond iNaturalist)

| Source | URL | What is there | Licence | Access | Usefulness |
|--------|-----|---------------|---------|--------|-----------|
| GBIF occurrence media, genus *Cannabis* | https://www.gbif.org/occurrence/gallery?taxon_key=2984538&media_type=StillImage | 17,245 records with images (API count today). 10,131 are iNaturalist research-grade (already covered); **about 6,100 are herbarium sheets** (NY Botanical Garden 467, Indiana Univ. 418, Naturalis 366, USF 316, Paris MNHN 306, Moscow 238, Meise 220, Missouri/Tropicos 213, Zurich 198, Edinburgh 189, ...); Observation.org 812; naturgucker 73. No record has the `sex` field set to male | Per record: CC0 2,239; CC BY 4,038; CC BY-NC 10,968 | Search API needs no account. Bulk download needs a free GBIF account | Observation.org photos (about 800) are the only genuinely new field photos. Herbarium sheets are pressed, brown specimens: many are male plants in flower but look nothing like live plants, so low value except as an oddity class |
| Wikimedia Commons | https://commons.wikimedia.org/wiki/Category:Male_cannabis_plants , https://commons.wikimedia.org/wiki/Category:Male_cannabis_sativa_plants , https://commons.wikimedia.org/wiki/Category:Cannabis_sativa , https://commons.wikimedia.org/wiki/Category:Hemp_fields | Tiny: Male cannabis plants 5 files, Male cannabis sativa plants 6, Female 9 + 10, Cannabis sativa 177 (14 subcategories), Cannabis plants 166, Hemp fields 13 (6 subcategories), Hemp plants 23, Hemp harvest 16 | Per file, mostly CC BY / CC BY-SA / public domain | Open API, no account | About 10 confirmed male images: good as a clean hand-checked test set, not as training volume. Hemp-field photos are useful backgrounds |
| Openverse (indexes Flickr CC + Wikimedia) | https://openverse.org/search/image?q=male%20cannabis%20plant | API result counts: "male cannabis plant" 19, "male hemp flowers" 6, "cannabis staminate" 2, "hemp field aerial" 11 (those are CC BY-NC-ND), "cannabis pollen sacs" 0 | Per image; mix of BY, BY-SA, BY-NC-SA, BY-ND, BY-NC-ND | Open API, no account for light use | Confirms that openly licensed male-cannabis photos on Flickr number in the tens, not thousands |
| Flickr CC search directly | https://www.flickr.com/search/?text=male%20cannabis&license=1%2C2%2C3%2C4%2C5%2C6%2C9%2C10 | Not checked directly (API needs a key) | Per image | API key needed | Expect little beyond what Openverse shows |
| Thai cannabis plants (item 7 above) | https://zenodo.org/records/10635922 | 14,094 live and dried plant photos, 8 strains | CC BY 4.0 | Direct | Best large, clearly licensed source of non-male cannabis for hard negatives |

## 4. Recommendations

1. **Email the Illinois group** (corresponding author listed in the open-access paper) and ask for the 5,462-box drone dataset or a data-sharing arrangement. It is the only dataset anywhere that matches the end goal.
2. **Open the Roboflow projects in section 1 by hand** (items 2-4), read the licence shown on each page, and check for duplicates against the existing 3,000-photo set before merging.
3. Treat everything else as **negatives / backgrounds** (Thai cannabis set, Commons hemp fields) or as a **small clean test set** (Commons male categories).
4. Since public male-flower data is this scarce, the project's own collection and labelling (and its own low-altitude drone flights at 1-3 mm/pixel) will remain the main source of real data.
