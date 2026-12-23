# Scorecard: main model

Written by `scripts/evaluate.py` for `models/pollen_yolo11s_1280.pt` (the run was called v8 during development; `runs/` is not in the repository). Of the 509 empty photos in sections (a), (b) and (e), 435 are field weeds and 74 are cannabis, so the "empty photos flagged" figures are an easy test.

- weights: `runs/yolo11s_1280_v8/weights/best.pt` (sha1 4a7d336893)
- date: 2026-12-23 02:45, ultralytics 8.4.251, run time 24 s (of which GPU work 22 s, waiting for GPU lock 0 s)
- dataset: `pollen detection v5`; detection at 1280 px, tiled for larger photos
- EXCLUDED from (a), (b), (c), (e): 354 valid/test photos (valid 221, test 133; 119 of them with labelled sacs) listed in `pollen detection v6/real/valid_leaked.txt` (221 names), `pollen detection v6/real/test_leaked.txt` (133 names)

## (a) Ultralytics val

| split | photos | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| valid | 380 | 0.580 | 0.448 | 0.478 | 0.264 |
| test | 191 | 0.611 | 0.537 | 0.545 | 0.282 |

## (b) Labelled sacs found and extra boxes (valid + test, tiled detection)

571 photos, 62 with labelled sacs, 509 empty. A sac counts as found when a box overlaps it with IoU >= 0.3.

| confidence | sacs found | extra boxes | empty photos flagged |
|---|---|---|---|
| 0.3 | 145/253 (57%) | 80 | 0/509 |
| 0.4 | 125/253 (49%) | 54 | 0/509 |
| 0.5 | 100/253 (40%) | 31 | 0/509 |
| 0.6 | 72/253 (28%) | 15 | 0/509 |

Photo verdict by the web page's rules on the same photos:

| photos | count | detected | possible | clear |
|---|---|---|---|---|
| with labelled sacs | 62 | 43 | 5 | 14 |
| empty (no sacs) | 509 | 0 | 0 | 509 |

## (c) Share of sacs found by sac size

Labelled photos shrunk by 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08; size is the sac's shorter side after shrinking; confidence >= 0.25.

| sac size | found | share |
|---|---|---|
| 0-4 px | 0/199 | 0% |
| 4-6 px | 0/173 | 0% |
| 6-8 px | 0/144 | 0% |
| 8-12 px | 5/249 | 2% |
| 12-16 px | 34/199 | 17% |
| 16-24 px | 98/287 | 34% |
| 24-40 px | 168/323 | 52% |
| 40-80 px | 170/288 | 59% |
| 80+ px | 110/162 | 68% |

## (d) Photo-level verdict on unlabelled sets

| set | photos | detected | possible | clear |
|---|---|---|---|---|
| Held-out look-alike plants (no pollen) | 173 | 0 | 0 | 173 |
| Flowering cannabis photos from the web (unlabelled) | 90 | 11 | 1 | 78 |
| Held-out look-alike plants, set 2 (no pollen) | 962 | 6 | 2 | 954 |
| Held-out look-alike plants, set 3 (no pollen) | not present | | | |
| Held-out male plant photos (pollen present) | not present | | | |

False alarms in *Held-out look-alike plants, set 2 (no pollen)*: detected: inaturalist_148032924.jpg, inaturalist_203606226.jpg, inaturalist_459085129.jpg, inaturalist_523103211.jpg, inaturalist_730117598.jpg, inaturalist_92084204.jpg; possible: inaturalist_121415111.jpg, inaturalist_574757544.jpg

## (e) Cluster level (valid + test, same detections as b)

Labels are grouped into truth clusters with the page's proximity rule (boxes grown by their longer side that intersect). A truth cluster is found when a group the page would show covers at least 30% of its area or contains the centre of one of its labels; a group is a false alarm when it overlaps no label at all.

| truth clusters | count | found by a detected group | found only by a possible group | missed |
|---|---|---|---|---|
| all | 80 | 48 (60%) | 5 (6%) | 27 (34%) |
| 1 sac | 33 | 13 (39%) | 2 (6%) | 18 (55%) |
| 2-3 sacs | 24 | 18 (75%) | 1 (4%) | 5 (21%) |
| 4-9 sacs | 20 | 14 (70%) | 2 (10%) | 4 (20%) |
| 10+ sacs | 3 | 3 (100%) | 0 (0%) | 0 (0%) |
| long side < 32 px | 7 | 0 (0%) | 0 (0%) | 7 (100%) |
| long side 32-64 px | 14 | 6 (43%) | 2 (14%) | 6 (43%) |
| long side 64-128 px | 18 | 9 (50%) | 1 (6%) | 8 (44%) |
| long side 128+ px | 41 | 33 (80%) | 2 (5%) | 6 (15%) |

| groups shown by the page | count | find a truth cluster | overlap a label only | false alarm | of which on empty photos |
|---|---|---|---|---|---|
| detected | 52 | 49 | 0 | 3 | 0 |
| possible | 6 | 5 | 0 | 1 | 0 |

Photos with a false-alarm detected group: 18_jpg.rf.10b2f5fc587a36297a2917d9ce446104.jpg, 20220810_071148418_iOS_jpg.rf.853218d62fd0263d87459e4f55e4a176.jpg, IMG_0778_jpeg.rf.c903f9239ac824fbfe1ddf5b373ee608.jpg

Photos with a false-alarm possible group: 20220810_070938711_iOS_jpg.rf.382a047e5bd619856abf38cd9727345c.jpg

## (f) Photo verdict on the web cannabis photos against hand-made truth

Truth from part1.csv, part2.csv, part3.csv, part4.csv, part5.csv: 90 of 90 photos have a truth verdict.

| truth | photos | detected | possible | clear |
|---|---|---|---|---|
| male_sacs_visible | 39 | 11 | 1 | 27 |
| no_male_sacs | 32 | 0 | 0 | 32 |
| unclear | 19 | 0 | 0 | 19 |

Missed (truth male_sacs_visible, page says clear): inaturalist_142325975.jpg, inaturalist_142325981.jpg, inaturalist_15239174.jpg, inaturalist_158314355.jpg, inaturalist_162410319.jpg, inaturalist_186334689.jpg, inaturalist_21713834.jpg, inaturalist_225151297.jpg, inaturalist_250230482.jpg, inaturalist_256299186.jpg, inaturalist_303155445.jpg, inaturalist_306369363.jpg, inaturalist_310228638.jpg, inaturalist_310228641.jpg, inaturalist_390782167.jpg, inaturalist_521868755.jpg, inaturalist_536467271.jpg, inaturalist_536467273.jpg, inaturalist_565970021.jpg, inaturalist_655183471.jpg, inaturalist_685242039.jpg, inaturalist_722926783.jpg, inaturalist_744557262.jpg, inaturalist_89439137.jpg, inaturalist_89439171.jpg, inaturalist_90286539.jpg, inaturalist_90286559.jpg

## (g) Outside photos, cluster level (web photos from other cameras)

39 web photos with male sacs, 566 cluster boxes drawn by annotators (one box per bunch of sacs; the boxes are used as drawn, not re-grouped). A cluster is found when a group the page would show covers at least 30% of its box or contains its centre. "Raw box" columns: the cluster box contains the centre of at least one raw model box at that confidence, before the page's rules are applied.

Photo verdict on these 39 photos: 11 detected, 1 possible, 27 clear.

| labelled clusters | count | found by a detected group | found only by a possible group | missed | raw box >= 0.2 | raw box >= 0.35 |
|---|---|---|---|---|---|---|
| all | 566 | 83 (15%) | 1 (0%) | 482 (85%) | 84 (15%) | 66 (12%) |
| long side < 32 px | 109 | 0 (0%) | 0 (0%) | 109 (100%) | 0 (0%) | 0 (0%) |
| long side 32-64 px | 229 | 16 (7%) | 1 (0%) | 212 (93%) | 18 (8%) | 10 (4%) |
| long side 64-128 px | 170 | 48 (28%) | 0 (0%) | 122 (72%) | 43 (25%) | 35 (21%) |
| long side 128+ px | 58 | 19 (33%) | 0 (0%) | 39 (67%) | 23 (40%) | 21 (36%) |
| annotator confidence high (14 photos) | 117 | 47 (40%) | 1 (1%) | 69 (59%) | 55 (47%) | 44 (38%) |
| annotator confidence medium (19 photos) | 355 | 36 (10%) | 0 (0%) | 319 (90%) | 28 (8%) | 22 (6%) |
| annotator confidence low (6 photos) | 94 | 0 (0%) | 0 (0%) | 94 (100%) | 1 (1%) | 0 (0%) |

| groups shown on the labelled photos | count | find a labelled cluster | overlap a cluster only | touch no labelled cluster |
|---|---|---|---|---|
| detected | 14 | 14 | 0 | 0 |
| possible | 3 | 1 | 2 | 0 |

Caveat: the annotators say some clusters were left unboxed (blurred, tiny or hidden ones), so a group that touches no labelled cluster on these photos may still be on real sacs.

True false alarms: on the 32 web photos with no male sacs the page shows 0 detected and 0 possible group(s), on 0 photo(s).

