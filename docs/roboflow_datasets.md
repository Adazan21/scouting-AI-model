# Roboflow Universe datasets: what is really there

Inspected 2026-12-22 in the in-app browser, read-only. Nothing was downloaded, forked, cloned or starred, and no account action was taken. This follows up `docs/dataset_survey.md`, which could not open these pages.

## How the facts were gathered

- Each project's overview page was read (type, licence, image count, classes, last updated), then its image browser was opened and the file names and thumbnails with annotations were looked at.
- Per-class numbers are **images carrying that class**, taken from the image browser's `class:<name>` filter. Roboflow's public pages do not show per-class box counts, so **box counts are not known** for any project.
- Overlap with local data was judged two ways: file-name stems compared against all 3,731 distinct stems in `pollen detection v5` (train + valid + test), and three photos compared by eye (`IMG_3588`, `IMG_3623`, `IMG_3575`: identical to the local copies).
- "Updated" is the relative age shown on the page.
- Licence is the one printed on the page. It is whatever the uploader selected; Roboflow does not verify it.

## Headline

1. **The `cannabis-5jdhs` workspace is the same photo shoot the project already has.** Of the first 100 file names in its 300-image `male` project, 87 are already in v5, and the photos match by eye. It adds no new images. What it does add is an image-level sex label for photos already held (see below).
2. **A second workspace by the same grower, `rajabathburiram`, holds photos v5 does not have**, including the only public project found with boxes on male flowers: `Sex-Cannabis` (90 images with `male` boxes, about 82 of them not in v5).
3. Universe's own search returns nothing else with sex labels. Every other cannabis project is leaves, disease, whole plants, strain, or drug-seizure photos.
4. Realistic total of **genuinely new male-flower data: about 82 boxed images, plus roughly 230 unboxed hermaphrodite photos and about 17 unboxed web photos of males** that would need labelling.

## Ranked table

| # | Project and URL | Type | Images | Classes (images with class) | Licence shown | Updated | What the images look like | Overlap with v5 |
|---|-----------------|------|--------|-----------------------------|---------------|---------|---------------------------|-----------------|
| 1 | Sex-Cannabis — https://universe.roboflow.com/rajabathburiram/sex-cannabis | Object detection | 142 | `male` 90, `female` 46, `Hermaphrodite` 7 | CC BY 4.0 | 4 years ago | Phone photos in a greenhouse. `male` images (`20220810_07xxxx_iOS`) are taken from about arm's length to a metre, looking across a branch; 1-4 fairly tight boxes per image around **male flower clusters at the nodes**, not single sacs and not whole plants. A few frames have no box. `female` images (`IMG_2034`-`IMG_2090.jpg`) are hand-held stem close-ups with one box on the node. Labels look careful | 8 of the 90 male images are in v5; about 82 are new. Female images: stems not in v5 under these names |
| 2 | Hermaphrodites — https://universe.roboflow.com/rajabathburiram/hermaphrodites | Classification | 343 | `Hermaphrodites`, `Unlabeled` (split not read) | CC BY 4.0 | 3 years ago | Three series: `IMG_1995`-`IMG_2112-HEIC` (stringy male flowers on leafy shoots), `IMG_2124`-`IMG_2283.jpg` (same style), `IMG_6269`-`IMG_6364` (close-ups of female buds held in a hand, with yellow male parts in the bud). No boxes | The `-HEIC` series is the same shoot as v5's `IMG_20xx` photos (85 local). Of the other two series v5 has only 8 photos, so roughly 230 are new |
| 3 | female cannabis — https://universe.roboflow.com/rajabathburiram/female-cannabis | Classification | 358 | `female`, `Unlabeled` | CC BY 4.0 | 3 years ago | Hand-held close-ups of female nodes and young female flowers, same greenhouse; series `IMG_3688`-`IMG_3777`, `IMG_6484`-`IMG_6584`, `IMG_2031`-`IMG_2205.jpg`. No boxes | `IMG_36xx/37xx` series is already in v5 as empty-label negatives (93 files). `IMG_64xx/65xx` (about 100) and the `.jpg` series (about 170) are mostly new |
| 4 | UAV Cannabis Detection — https://universe.roboflow.com/cannabis-proj/uav-cannabis-detection | Object detection | 2,074 | `Cannabis`, `Suspected Zone` | CC BY 4.0 | 2 years ago | Straight-down frames from DJI video (`DJI_0610/0611/0612_MP4-nnnn`), bare-soil plots, a box on every whole plant (5-60 per frame) and a large box on dense patches. Consecutive video frames, so highly repetitive. No sex labels. Model on page: mAP@50 98.1% | None |
| 5 | Cannabis — https://universe.roboflow.com/byron-wade-aatcj/cannabis-eph09 | Classification (multi-label) | 387 | 9 tags: `male` **21 images (about 17 distinct, some uploaded twice)**, `female`, `bud`, `young`, `healthy`, `Indica`, `sativa`, `hybrid`, `Unlabeled` | CC BY 4.0 | a year ago | Photos scraped from the web: seed-bank and blog pictures, stock photos (file names carry Dreamstime/Alamy ids), "male vs female" graphics with text. The `male` set is whole male tops and branch close-ups with clear pollen-sac clusters. No boxes | None by name. Different cameras and settings from v5 |
| 6 | male — https://universe.roboflow.com/cannabis-5jdhs/male-z6qkq | Classification | 300 | `male` 100 (`IMG_3183`-`IMG_3632`), `hermine` 100 (`IMG_1996`-`IMG_2132`), `female` about 100 (`IMG_3664`-`IMG_3763`; filter page not loaded, inferred), `Unlabeled` | CC BY 4.0 | 3 years ago | The same hand-held greenhouse close-ups as v5 | **Same photos as v5** (87 of first 100 names match; 3 checked by eye are identical) |
| 7 | Other `cannabis-5jdhs` projects: `1` (100, class `Hermaphroditism`, `IMG_2011`-`IMG_2124`), `3` (100, `male`), `2` (97, `female`), `female` (79, all `IMG_3673`-`IMG_3760`), `her80` (80, unlabelled), `ken` (3) — https://universe.roboflow.com/cannabis-5jdhs | Classification | 3-100 each | as listed | CC BY 4.0 | 3 years ago | Subsets of the same 300 photos | Same photos as v5 |
| 8 | male — https://universe.roboflow.com/rajabathburiram/male-okxmx | Classification | 181 | `male` 181 | CC BY 4.0 | 3 years ago | `IMG_3557`-`IMG_3661`, `1.jpg`-`55.jpg`, 23 `20220810_*_iOS` photos | **All already in v5** (every name range matches, including exactly the 23 `20220810` files v5 holds) |
| 9 | PWD_A — https://universe.roboflow.com/pwd/pwd_a-hr3ip | Object detection | 994 | 13 weed species; `W11-Cannabis` 27 images | CC BY 4.0 | 5 years ago | Top-down field photos of wild weeds on bare ground, boxes on whole plants. Description says 1,952 tagged regions, annotated in VoTT | None |
| 10 | cannabis plants — https://universe.roboflow.com/leroy-widmann-gmail-com/cannabis-plants | Object detection | 213 | `cannabis` | CC BY 4.0 | 5 years ago | Web image-search thumbnails (`images-nnn.jpeg`): female colas, leaves, grow rooms. Boxes are loose and cover most of the frame | None |
| 11 | marijuana-and-hemp-200-data-detect — https://universe.roboflow.com/ku-wzehx/marijuana-and-hemp-200-data-detect | Object detection | 384 | `hemp`, `marijuana` | CC BY 4.0 | 4 years ago | Single leaves on plain backgrounds and stock photos; box on the leaf | None |
| 12 | Powdery Mildew and Leaf — https://universe.roboflow.com/gentle/powdery-mildew-and-leaf | Object detection | 536 | `cannabis leaf`, `powdery mildew on cannabis leaf` | **Public Domain** | 3 years ago | Image browser not opened (overview only) | Not checked |
| 13 | Cannabis Species — https://universe.roboflow.com/leaf-cannabis/cannabis-species-apfin | Object detection | 600 | Aphid, Black Rot, Disease-Free Leaves, Powdery Mildew, Rust Fungi, Spider Mite | CC BY 4.0 | 2 years ago | Overview only | Not checked |
| 14 | cannabis-diseases — https://universe.roboflow.com/yellow-leaveswithered-jfia5/cannabis-diseases-lgeaj (200) and https://universe.roboflow.com/yellow-leaveswithered-jfia5/cannabis-diseases (120) | Object detection | 200 / 120 | Caterpillar, Mealybug, Normal cannabis leaves, Yellow leaves wither | CC BY 4.0 | 3 years ago | Overview only | Not checked |
| 15 | Canabis-Weeds — https://universe.roboflow.com/project-wwfca/canabis-weeds | Object detection | 272 | Nutrient classes (`Complete`, `Not_Enough_N/P/K`, `Over_N/P/K`) | CC BY 4.0 | 4 years ago | Overview only | Not checked |
| 16 | drug — https://universe.roboflow.com/aliakbar-hamzeh-vin9i/drug-uayrp | Object detection | 3,493 | 22 classes incl. `Buds`, `Cannabis-Leaf`, `rawcannabis`, cocaine, pills, person | CC BY 4.0 | 2 years ago | Overview only; a merge of drug-seizure sets | Not checked |
| 17 | marijuana and Hemp2 — https://universe.roboflow.com/kasetsart-university-cm2ql/marijuana-and-hemp2 | Classification | 198 | `hemp`, `marijuana` | CC BY 4.0 | 4 years ago | Overview only | Not checked |

Not cannabis at all, despite the workspace name: `cannabis-5jdhs/projectambella` and `cannabis-5jdhs/test-c86ef` (1,433 images each, classes `motobike`, `car`, `person`). `cannabis-5jdhs/male-pzu8t` (object detection) and three "new model" projects are empty. `rajabathburiram/female-mqkbl` is empty.

## The top five in detail

**1. rajabathburiram / Sex-Cannabis (142 images, detection, CC BY 4.0).** This is the only public project found with boxes on male cannabis flowers. About 82 of its 90 `male` images are not in v5. They are shot from further back than v5's finger-held close-ups, so each box holds a whole cluster of sacs at a node, which is closer to what a drone sees than a single sac. Use: convert `male` boxes to the `pollen` class as "cluster" examples (decide first whether cluster boxes and single-sac boxes should share a class, since v5 boxes individual sacs); keep the 46 `female` and 7 `Hermaphrodite` images as labelled non-male nodes. Same greenhouse, phone and date as 23 photos already in v5, so it adds scale variety, not camera or site variety. Any of these put in train must not have near-duplicates in the test split.

**2. rajabathburiram / Hermaphrodites (343 images, classification, CC BY 4.0).** About 230 photos not in v5 that show male flower parts: stringy male flowers on leafy shoots, and yellow "banana" stamens inside female buds held in a hand. There are no boxes, so the value depends on labelling them. The bud close-ups (`IMG_62xx`-`IMG_63xx`, about 96, of which v5 has 5) are the rarest material: male parts growing out of a female bud, which v5 barely covers. A pass with the current model plus hand correction would be the way to add them.

**3. rajabathburiram / female cannabis (358 images, classification, CC BY 4.0).** Around 270 female close-ups not in v5, same style as the female photos v5 already uses as empty-label negatives. Use: more hard negatives (female pre-flowers and calyxes are the main thing mistaken for sacs). Check by eye before adding; "female" is the uploader's image label and a few frames may still show a stray sac.

**4. cannabis-proj / UAV Cannabis Detection (2,074 images, detection, CC BY 4.0).** Real nadir drone frames of cannabis plants with a box on each plant. No sex information, so it does nothing for sac detection directly. Use: a first-stage "find the plant" detector for drone footage, real aerial backgrounds for the pasted/synthetic sets (`scripts/make_field_set.py`, `scripts/make_pasted_set.py`), and negatives at drone scale. Sample sparsely: the frames are consecutive video frames from three clips.

**5. byron-wade / Cannabis (387 images, classification, CC BY 4.0 as shown).** About 17 distinct photos tagged `male`, from many different cameras, strains and lighting; no boxes. Use: a small, varied out-of-distribution test set for the male class, plus female/bud/leaf photos as varied negatives. **Licence caution:** the page says CC BY 4.0, but the images are scraped from seed-bank sites and stock agencies (Dreamstime and Alamy ids in file names). The uploader very likely does not own them, so the CC BY label cannot be relied on. Fine for private evaluation; do not redistribute or commit them to the public repo.

### What CC BY 4.0 allows

Copying, modifying, training on and redistributing, including commercially, provided credit is given (Roboflow prints a BibTeX citation on each page), the licence is linked, and changes are indicated. It is compatible with this repo's AGPL-3.0 code licence as long as the data keeps its own CC BY notice. This holds only where the uploader owns the photos: true by appearance for items 1-4 and 6-8 (original phone and drone photos), doubtful for items 5, 10 and 11 (web-scraped).

## Bonus: sex labels for photos already in v5

The `cannabis-5jdhs` and `rajabathburiram` projects label, by file-number range, photos v5 already holds:

| Local name range | Uploader's label | Local label state (train+valid+test) |
|------------------|------------------|--------------------------------------|
| `IMG_3183`-`IMG_3661` | male | 174 files, 23 empty, 558 boxes |
| `IMG_1996`-`IMG_2132` | hermaphrodite ("hermine", "Hermaphroditism") | 86 files, 28 empty, 125 boxes |
| `IMG_3664`-`IMG_3777` | female | 93 files, 91 empty, 7 boxes |

Two things worth a look in the label audit: the **7 boxes on 2 "female" photos** (either a real stray sac or a labelling error), and the **28 hermaphrodite and 23 male photos with no boxes** (possible missed sacs). Caution: phone numbering restarts between devices, so `IMG_20xx.jpg` (female, in `Sex-Cannabis` and `female cannabis`) and `IMG_20xx-HEIC.jpeg` / `IMG_20xx.jpeg` (hermaphrodite) are different photos; match on the full name including extension, not the number alone.

## Pages that could not be opened, and limits

- **No CAPTCHA or bot check appeared** in the browser; all the listed project pages loaded.
- The site returned **HTTP 429 (rate limit)** twice. Lost as a result: Universe searches for "hemp plant", "marijuana plant detection" and "male flower staminate", and the `class:female` filter page of `cannabis-5jdhs/male-z6qkq`. They were not retried.
- Universe searches that did run: male cannabis, cannabis male, hemp male, pollen sac, cannabis hermaphrodite, cannabis sex, hemp flower, cannabis banana nanner, marijuana male female plant, cannabis flower bud. They all return the same dozen cannabis projects; "pollen sac" returns only bee, airborne-pollen and microscope projects. **Universe search does not surface the `rajabathburiram` or `cannabis-5jdhs` projects at all**; those were found only through their workspace pages, so other unindexed sex-labelled projects may exist.
- The workspace page `https://universe.roboflow.com/cannabis-5jdhs` shows "0 projects" for a few seconds before its 14 projects load.
- Survey snippets that did not match reality: "Sex-male-female-Hermaphrodite (142 imgs)" and "sex-of-cannabis (358; 181; 79)" are not project names in `cannabis-5jdhs`; the 142/358/181 counts belong to `rajabathburiram` (`Sex-Cannabis`, `female cannabis`, `male`). "SM (178)" was not found.
- Image browsers were not opened for items 12-17 (overview facts only).
- Box counts per class are not available without downloading, which was not done.
