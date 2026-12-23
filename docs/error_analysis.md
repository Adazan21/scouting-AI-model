# Error analysis: why the model misses photos with labelled sacs

> Note: this analysis was made with the first main model, now `models/pollen_yolo11s_1280_v1.pt`. Wherever it says `models/pollen_yolo11s_1280.pt`, read that file. Current results are in [scorecard_main_model.md](scorecard_main_model.md).

Model `models/pollen_yolo11s_1280.pt` (scorecard `neg`), dataset `pollen detection v5`, valid + test.
Of the 181 photos with labelled sacs the page says **detected** on 110, **possible** on 16 and
**clear** (missed) on 55. All 71 non-detected photos were rendered and looked at one by one.

- Script: `scripts/analyse_misses.py` (CPU only, uses the cached predictions in
  `runs/scorecards/cache/pollen_yolo11s_1280_c1b5deb4c5/`; `--zoom` writes the viewing sheets)
- Per-photo numbers for all 181 photos: `runs/analysis/misses.csv`
- Cause per missed/possible photo, with a note: `runs/analysis/miss_causes.csv`
- Renders (labels green, predictions red): `runs/analysis/missed/`; zoomed sheets: `runs/analysis/missed_zoom/NNN.jpg`
- Numbers quoted below: `runs/analysis/summary.json`

Limit: the cache only keeps predictions with confidence >= 0.20, so "nothing predicted" means
"nothing at or above 0.20", and the renders show boxes from 0.20, not 0.15.

## Causes (one main cause per photo)

| cause | missed | possible | total | what it looks like | examples (id in `missed_zoom/`) |
|---|---|---|---|---|---|
| near_miss_lone_box | 18 | 13 | 31 | The sac is clear and the model's box is on it, but it is the only box in its group and scores 0.35-0.50 (dropped) or 0.50-0.60 (possible). Mostly photos of ONE sac: held on a palm, against a wall, one nanner on a female flower | 009 `IMG_1144`, 021 `IMG_3615`, 039 `IMG_2048`, 052 `IMG_3616`, 058 `IMG_1140` |
| merged_cluster_box | 9 | 3 | 12 | The model draws one or two big low-confidence boxes round a whole cluster instead of one box per sac (7 of the 12 also have cluster-style labels), so the group never reaches 3 boxes | 020/051 `IMG_3602`, 031 `4_jpg`, 047 `IMG_3533`, 049 `IMG_3571`, 070 `IMG_3546` |
| small_sacs | 10 | 0 | 10 | Whole-plant field photos where sacs are 13-25 px; nothing or one box below 0.35 | 003 `39_jpg`, 016 `IMG_2096`, 017 `IMG_2110`, 026 `20220810_065415963` |
| immature_preflower | 6 | 0 | 6 | Round preflower ball or tight immature bud cluster, not yet a typical sac | 010 `IMG_1185`, 029 `22_jpg`, 036 `IMG_1188`, 055 `a5_jpeg` |
| colour_cast | 4 | 0 | 4 | Orange/yellow HPS grow light | 032 `IMG_0787`, 033 `IMG_0795`, 053 `IMG_6408`, 054 `IMG_6419` |
| herm_on_female | 2 | 0 | 2 | Sac among pistils on a cut female branch, soft focus, nothing predicted | 006 `IMG_1062`, 007 `IMG_1063` |
| dark_backlit_occluded | 2 | 0 | 2 | Sacs in deep shade against a bright background, partly hidden | 019 `IMG_3583`, 048 `IMG_3550` |
| open_flower | 1 | 0 | 1 | Opened male flowers, anthers hanging | 005 `IMG_0970` |
| unusual_view | 1 | 0 | 1 | Loupe macro with vignette | 012 `IMG_1286` |
| blurred_lowres | 1 | 0 | 1 | Tiny web image, upscaled | 024 `images-2023-07-06T043752` |
| label_problem | 1 | 0 | 1 | Label is on an immature tip; the model's only box is on real, unlabelled sacs | 014 `IMG_2044` |
| **total** | **55** | **16** | **71** | | |

Two mechanisms explain 43 of the 71 photos (27 of the 55 misses): the model **does** put a box
on the sacs, but ends up with fewer than 3 boxes and a top score under the page's lone-box
thresholds. Only 14 of the 55 misses had no prediction at all at 0.20 or above.

## Missed vs detected photos in numbers

Medians unless stated (from `misses.csv`).

| | missed (55) | possible (16) | detected (110) |
|---|---|---|---|
| labels per photo (mean) | 2.25 | 1.56 | 4.08 |
| photos with exactly 1 label | 45% | 69% | 13% |
| label short side, photo median (px) | 30.5 | 30.4 | 68.8 |
| photos whose median sac is < 25 px | 23 (42%) | 4 | 5 (5%) |
| label area as share of photo | 0.3% | 0.1% | 1.8% |
| best confidence anywhere | 0.35 | 0.56 | 0.67 |
| best IoU of a prediction with a label | 0.52 | 0.77 | 0.77 |
| whole-image sharpness (Laplacian variance) | 142 | 51 | 56 |
| sharpness inside label boxes | 281 | 395 | 160 |
| brightness (0-255) | 140 | 122 | 124 |
| R/G channel ratio | 0.95 | 1.05 | 0.97 |
| photos with R/G > 1.3 (orange light) | 4 | 0 | 2 |

Photo verdict by number of labels and by sac size:

| | missed | possible | detected | share detected |
|---|---|---|---|---|
| 1 label | 25 | 11 | 14 | 28% |
| 2-3 labels | 18 | 4 | 52 | 70% |
| 4-9 labels | 12 | 1 | 37 | 74% |
| 10+ labels | 0 | 0 | 7 | 100% |
| median sac 12-24 px | 21 | 2 | 3 | 12% |
| median sac 24-40 px | 13 | 9 | 30 | 58% |
| median sac 40-80 px | 13 | 5 | 33 | 65% |
| median sac 80+ px | 8 | 0 | 44 | 85% |

By photo series (file-name prefix): the greenhouse field-hemp series (`NN_jpg`, `IMG_20xx-21xx`,
whole plant in frame, sacs ~20 px) is detected on only **10 of 37** photos (24 missed, 3 possible).
The outdoor close-up series `IMG_35xx-36xx` is detected on 46 of 58.

What this says:

- **Sac count and sac size separate missed from detected; blur and brightness do not.** Missed
  photos are on average sharper and brighter than detected ones (they are well-lit whole-plant
  shots). Blur was the main cause in 1 photo and a side factor in about 6.
- A photo with a single sac can at best be "possible" under the current rules unless that one
  box reaches 0.60, and the model rarely scores a lone sac that high.
- Orange grow light is rare (6 photos) but bad: 4 of the 6 are missed.

## Near-misses: what other page rules or thresholds would catch

Of the 55 missed photos:

- 14 have no prediction at or above 0.20; 5 more only have boxes that are not on a label
- 36 have a box on a labelled sac at >= 0.20, and **25 at >= 0.35**
- with the lowest possible thresholds (core 0.20, lone box 0.20) 41 would be flagged (4 detected,
  37 possible); 14 stay clear whatever the rules

Effect of changing only the page rules (`summary.json` -> `rules`). False alarms are counted on
the 173 held-out look-alike photos; the 744 empty valid/test photos and the 32 web photos with
truth "no male sacs" stay at 0 flags under every rule below.

| rule | labelled photos: detected / possible / missed | misses recovered | look-alikes flagged (of 173) |
|---|---|---|---|
| current (core 0.35, lone box needs 0.50) | 110 / 16 / 55 | - | 2 |
| lone box needs 0.45 | 110 / 26 / 45 | 10 | 2 |
| lone box needs 0.40 | 110 / 34 / 37 | 18 | 3 |
| lone box needs 0.35 | 110 / 43 / 28 | 27 | 5 |
| core 0.25, lone box needs 0.35 | 114 / 41 / 26 | 29 | 6 |
| current + "possible" when >= 2 boxes >= 0.35 anywhere in the photo | 110 / 20 / 51 | 4 | 3 |

No rule change moves photos into "detected" in any number: the recovered photos become
"possible". Lowering the lone-box threshold to 0.45 is free on every negative set available;
0.40 costs one extra "possible" on the look-alikes.

## Probable label errors and other data problems

- **4 of the 55 misses are probably label errors**: 014 `IMG_2044` (label on an immature tip,
  real sacs unlabelled), 045 `IMG_2105` (indistinct bump), 053 `IMG_6408` (unrecognisable blur),
  055 `a5_jpeg` (preflower bump, not a sac). Without them the miss count is 51.
- **2 of the 55 misses are repeats of another missed photo**: `IMG_3615` is in test twice
  (021, 022) and `IMG_3602` is in both test and valid with different labels (020 has 1 label,
  051 has 3). So the misses are 53 distinct photos, about 49 after removing the label errors.
  `IMG_3602` is also a split leak.
- **10 photos have cluster-style labels** (one box round many sacs) while the rest of the set is
  labelled per sac: 004, 020, 024, 029, 032, 047, 049, 051, 060, 070 (plus one such box in 018).
- **4 photos have real sacs with no label** that the model found: 014, 026, 050, 059. In box
  metrics these count as extra boxes.
- 2 photos have one doubtful label among good ones (012, 057).

## Recommendations, in priority order

1. **Single-sac photos (31 photos: 18 missed, 13 possible).** Change the page rule now: lone box
   needs 0.45 instead of 0.50 (10 misses become "possible", no new false alarm on any negative
   set), or 0.40 (18 misses, 1 new "possible" among 173 look-alikes). For training, add photos
   with one or two sacs: single-label photos are 45% of misses but 13% of detections, and only
   29% of the labelled training photos. Crops round single sacs from existing multi-sac photos
   and copy-paste of single sacs onto stems are cheap ways to get them.
2. **Small sacs in whole-plant field photos (10 photos as main cause; 23 of 55 misses have a
   median sac under 25 px; the field-hemp series is detected on 10 of 37).** These photos are
   960x1280 exports with ~20 px sacs. Train with tiles cut at 2x upscale round the labels (and
   keep `scale` augmentation wide), and at inference run photos of 1280 px or less a second time
   at 2x upscale in tiles. The scorecard's size table says 16-24 px sacs are found 50% of the
   time and 40-80 px sacs 79%, so the upscale alone should help. If the original full-size
   photos of the `NN_jpg` / `IMG_20xx` series exist, re-export them at full size.
3. **Make labels per sac everywhere (12 merged-box photos, 10 photos with cluster labels).**
   Re-label cluster boxes as individual sacs in train, valid and test. The model has learned both
   styles and answers dense clusters with one or two big boxes at 0.3-0.45, which the page counts
   as 1-2 sacs. Until re-training, a page rule could count a core box that is several times
   larger than the other boxes in the photo as a cluster.
4. **Colour and stage variety (colour cast 4, immature preflowers 6, sacs on female flowers 2,
   dark/backlit 2, open flowers 1, loupe 1, low-res 1 = 17 photos).** Add white-balance / hue
   augmentation strong enough to reach orange HPS light (channel-gain or colour-temperature
   jitter; raise `hsv_h` and `hsv_s`), and collect grow-light photos: 4 of the 6 orange photos
   are missed. Collect preflower-ball and nanner-on-female-flower examples; decide whether
   preflower bumps are in the class at all and label accordingly.
5. **Clean the evaluation set (4 probable label errors, 2 repeated photos, 4 photos with
   unlabelled sacs, 1 split leak).** Fix the labels listed above, drop the duplicate `IMG_3615`
   copy, keep `IMG_3602` in one split only, and label the missed sacs. That moves the miss count
   from 55/181 to about 49/175 before any model change, and stops the scorecard punishing
   correct boxes.

With recommendation 1 (0.40) and 5 applied and no retraining, misses would be roughly 33 of 175
photos; the remaining ones are what recommendations 2-4 are for.
