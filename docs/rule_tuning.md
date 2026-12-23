# Tuning the photo-verdict rules

> Note: this analysis was made with the first main model, now `models/pollen_yolo11s_1280_v1.pt`. Wherever it says `models/pollen_yolo11s_1280.pt`, read that file. Current results are in [scorecard_main_model.md](scorecard_main_model.md).

Written by `scripts/tune_rules.py` on 2026-12-22 01:55. No model was run: the script uses the cached predictions of `models/pollen_yolo11s_1280.pt` (`runs/scorecards/cache/pollen_yolo11s_1280_c1b5deb4c5`). Nothing in the web pages or in `server/grouping.py` was changed; this page only recommends.

## Recommendation

**Keep the current rules.**

The balanced setting (core confidence 0.35 -> 0.2, weak-box floor 0.2 -> none, lone-box minimum 0.5 -> 0.2, strong: top confidence 0.6 -> 0.2) is not recommended because it went over its false-alarm limits on the final check set (7 false detected, 0 false possible of 340).

The strict setting (core confidence 0.35 -> 0.4, weak-box floor 0.2 -> 0.3, min core boxes for weak joining 2 -> 1, lone-box minimum 0.5 -> 0.45, strong: min boxes 3 -> 2, strong: top confidence 0.6 -> 0.45) is not recommended because it went over its false-alarm limits on the final check set (2 false detected, 0 false possible of 340).

The sensitive setting is the same as the balanced one: the tuning set has too few false alarms for the looser limits to make a difference.

Final check set, current: 41/70 detected (58.6%), 5 possible, 24 missed; pollen-free photos: 1 false detected and 1 false possible of 340.

Final check set, strict: 49/70 detected (70.0%), 0 possible, 21 missed; pollen-free photos: 2 false detected and 0 false possible of 340.

Final check set, balanced: 60/70 detected (85.7%), 0 possible, 10 missed; pollen-free photos: 7 false detected and 0 false possible of 340.

Final check set, sensitive: 60/70 detected (85.7%), 0 possible, 10 missed; pollen-free photos: 7 false detected and 0 false possible of 340.

Web cannabis photos, current: with male sacs 12 detected, 1 possible, 26 missed of 39; without male sacs 0 false detected, 0 false possible of 32.

Web cannabis photos, strict: with male sacs 13 detected, 0 possible, 26 missed of 39; without male sacs 0 false detected, 0 false possible of 32.

Web cannabis photos, balanced: with male sacs 15 detected, 0 possible, 24 missed of 39; without male sacs 0 false detected, 0 false possible of 32.

Web cannabis photos, sensitive: with male sacs 15 detected, 0 possible, 24 missed of 39; without male sacs 0 false detected, 0 false possible of 32.

The checks were fixed before the final check set and the web photos were scored. A setting is adopted only if it differs from the current rules, raises the detected share on the final check set without lowering the detected-or-possible share, stays within its false-alarm limits there (or is no worse than the current rules), has a gain on the tuning set whose 95% interval is clear of zero, and, on the web cannabis photos, does not add more false "detected" on photos without male sacs than it adds "detected" on photos with male sacs. The balanced setting is tried first, then the strict one.

Note written after the final check: the strict setting is a trade, not a free gain. On the final check set it moves +8 of 70 sac photos to "detected" and +3 to "detected or possible", and changes the pollen-free photos with a false "detected" from 1 to 2 of 340 (any false alarm: 2 to 2).

Note written after the final check: the balanced setting is a trade, not a free gain. On the final check set it moves +19 of 70 sac photos to "detected" and +14 to "detected or possible", and changes the pollen-free photos with a false "detected" from 1 to 7 of 340 (any false alarm: 2 to 7).

## Data and method

- Tuning set: 111 v5 valid photos with labelled sacs; 577 pollen-free photos (490 empty v5 valid photos + 87 of the 173 held-out look-alike plants).
- Final check set: 70 v5 test photos with labelled sacs; 340 pollen-free photos (254 empty v5 test photos + the other 86 look-alike plants). It was scored only for the settings chosen on the tuning set.
- The look-alike plants were split by ordering the file names by their SHA-1 and alternating.
- Lowest confidence stored in the cache: 0.2003 (the cache keeps boxes from 0.2 up). A weak-box floor or core confidence under 0.2 could therefore not be tried.
- The grouping code in the script is a copy of `server/grouping.py` with the constants as arguments. At the current constants it gives the same verdict as `server/grouping.py` on all 1188 cached photos.
- 89490 settings were tried (every combination of the values below).

| constant | values tried |
|---|---|
| core confidence | 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5 |
| weak-box floor | 0.2, 0.25, 0.3, none |
| grow factor (box widths) | 0.5, 0.75, 1, 1.5, 2, 3 |
| min core boxes for weak joining | 1, 2, 3 |
| lone-box minimum | 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8 |
| strong: min boxes | 2, 3, 4, 5, 6 |
| strong: top confidence | 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85 |

How a setting is picked for an operating point: it must keep false alarms on pollen-free tuning photos within the limits; among those, settings whose share of sac photos judged "detected" is within 1% of the best are treated as equal; of these the script takes the one whose neighbours (one constant moved one step) most often also stay within the limits, then the one that changes the fewest constants, then the highest "detected" and "detected or possible" share.

| operating point | false "detected" limit | false "detected or possible" limit |
|---|---|---|
| strict | 0.0% | 0.0% |
| balanced | 1.0% | 3.0% |
| sensitive | 2.0% | 6.0% |

## Constants

| constant | current | strict | balanced | sensitive |
|---|---|---|---|---|
| core confidence | 0.35 | 0.4 | 0.2 | 0.2 |
| weak-box floor | 0.2 | 0.3 | none | none |
| grow factor (box widths) | 1 | 1 | 1 | 1 |
| min core boxes for weak joining | 2 | 1 | 2 | 2 |
| lone-box minimum | 0.5 | 0.45 | 0.2 | 0.2 |
| strong: min boxes | 3 | 2 | 3 | 3 |
| strong: top confidence | 0.6 | 0.45 | 0.2 | 0.2 |

## Results

Photos with sacs: detected / possible / missed. Pollen-free photos: false "detected" / false "possible".

| setting | set | photos with sacs | detected | possible | missed | pollen-free photos | false detected | false possible |
|---|---|---|---|---|---|---|---|---|
| current | tuning | 111 | 69 (62.2%) | 11 (9.9%) | 31 (27.9%) | 577 | 0 (0.0%) | 0 (0.0%) |
| current | final check | 70 | 41 (58.6%) | 5 (7.1%) | 24 (34.3%) | 340 | 1 (0.3%) | 1 (0.3%) |
| strict | tuning | 111 | 89 (80.2%) | 0 (0.0%) | 22 (19.8%) | 577 | 0 (0.0%) | 0 (0.0%) |
| strict | final check | 70 | 49 (70.0%) | 0 (0.0%) | 21 (30.0%) | 340 | 2 (0.6%) | 0 (0.0%) |
| balanced | tuning | 111 | 107 (96.4%) | 0 (0.0%) | 4 (3.6%) | 577 | 3 (0.5%) | 0 (0.0%) |
| balanced | final check | 70 | 60 (85.7%) | 0 (0.0%) | 10 (14.3%) | 340 | 7 (2.1%) | 0 (0.0%) |
| sensitive | tuning | 111 | 107 (96.4%) | 0 (0.0%) | 4 (3.6%) | 577 | 3 (0.5%) | 0 (0.0%) |
| sensitive | final check | 70 | 60 (85.7%) | 0 (0.0%) | 10 (14.3%) | 340 | 7 (2.1%) | 0 (0.0%) |

### Uncertainty on the tuning set

95% intervals from 2000 resamples of the tuning photos. "Change" is the difference against the current rules on the same resample.

| setting | detected | detected or possible | false detected | false detected or possible | change in detected | change in detected or possible |
|---|---|---|---|---|---|---|
| current | 53.1% to 71.2% | 64.0% to 80.2% | 0.0% to 0.0% | 0.0% to 0.0% | 0.0% to 0.0% | 0.0% to 0.0% |
| strict | 72.1% to 87.4% | 72.1% to 87.4% | 0.0% to 0.0% | 0.0% to 0.0% | 11.7% to 26.1% | 3.6% to 13.5% |
| balanced | 92.8% to 99.1% | 92.8% to 99.1% | 0.0% to 1.2% | 0.0% to 1.2% | 25.2% to 43.2% | 16.2% to 32.4% |
| sensitive | 92.8% to 99.1% | 92.8% to 99.1% | 0.0% to 1.2% | 0.0% to 1.2% | 25.2% to 43.2% | 16.2% to 32.4% |

The whole selection was also repeated on 300 resamples and each pick scored on the tuning photos left out of that resample. This shows how much of the gain is left once the search no longer sees the photos it is scored on.

| operating point | change in detected | change in detected or possible | change in false detected | change in false detected or possible | picks that did worse than current on detected | distinct settings picked |
|---|---|---|---|---|---|---|
| strict | +21.1 pts | +11.2 pts | +0.2 pts | +0.2 pts | 0% | 16 |
| balanced | +33.1 pts | +23.2 pts | +0.5 pts | +0.5 pts | 0% | 9 |
| sensitive | +33.3 pts | +23.3 pts | +0.5 pts | +0.5 pts | 0% | 2 |

## Trade-off curve (tuning set)

Setting picked when at most k of the 577 pollen-free tuning photos may get a verdict other than "clear". Only 3 of them have any cached box at all (confidence 0.2 or more), so the curve has only these points and the limits of the balanced and sensitive operating points are never reached.

| false-alarm photos allowed (k) | detected | detected or possible | false detected | false detected or possible | constants (core, weak, grow, join, lone, count, top) |
|---|---|---|---|---|---|
| 0 | 80.2% | 80.2% | 0.0% | 0.0% | 0.4, 0.3, 1, 1, 0.45, 2, 0.45 |
| 1 | 89.2% | 89.2% | 0.2% | 0.2% | 0.25, none, 2, 2, 0.35, 2, 0.35 |
| 2 | 90.1% | 90.1% | 0.4% | 0.4% | 0.3, 0.2, 1, 2, 0.3, 3, 0.3 |
| 3 | 96.4% | 96.4% | 0.5% | 0.5% | 0.2, none, 1, 2, 0.2, 3, 0.2 |

## Sensitivity (tuning set)

One constant moved one grid step, the others kept. "pts" are percentage points against the setting itself.

### Around the current setting

| constant | value | detected | detected or possible | false detected | false detected or possible |
|---|---|---|---|---|---|
| core confidence | 0.35 -> 0.3 | +0.9 pts | +0.9 pts | +0.2 pts | +0.2 pts |
| core confidence | 0.35 -> 0.4 | -1.8 pts | -0.9 pts | +0.0 pts | +0.0 pts |
| weak-box floor | 0.2 -> 0.25 | -0.9 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| grow factor (box widths) | 1 -> 0.75 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| grow factor (box widths) | 1 -> 1.5 | +1.8 pts | +0.9 pts | +0.0 pts | +0.0 pts |
| min core boxes for weak joining | 2 -> 1 | +0.9 pts | +5.4 pts | +0.2 pts | +0.2 pts |
| min core boxes for weak joining | 2 -> 3 | -3.6 pts | -0.9 pts | +0.0 pts | +0.0 pts |
| lone-box minimum | 0.5 -> 0.45 | +0.0 pts | +7.2 pts | +0.0 pts | +0.0 pts |
| lone-box minimum | 0.5 -> 0.55 | +0.0 pts | -2.7 pts | +0.0 pts | +0.0 pts |
| strong: min boxes | 3 -> 2 | +2.7 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: min boxes | 3 -> 4 | -5.4 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: top confidence | 0.6 -> 0.55 | +4.5 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: top confidence | 0.6 -> 0.65 | -9.9 pts | +0.0 pts | +0.0 pts | +0.0 pts |

### Around the balanced setting

| constant | value | detected | detected or possible | false detected | false detected or possible |
|---|---|---|---|---|---|
| grow factor (box widths) | 1 -> 0.75 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| grow factor (box widths) | 1 -> 1.5 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: min boxes | 3 -> 2 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: min boxes | 3 -> 4 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: top confidence | 0.2 -> 0.25 | -3.6 pts | +0.0 pts | +0.0 pts | +0.0 pts |

### Around the sensitive setting

| constant | value | detected | detected or possible | false detected | false detected or possible |
|---|---|---|---|---|---|
| grow factor (box widths) | 1 -> 0.75 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| grow factor (box widths) | 1 -> 1.5 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: min boxes | 3 -> 2 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: min boxes | 3 -> 4 | +0.0 pts | +0.0 pts | +0.0 pts | +0.0 pts |
| strong: top confidence | 0.2 -> 0.25 | -3.6 pts | +0.0 pts | +0.0 pts | +0.0 pts |

## Web cannabis photos (not used for tuning)

90 of 90 photos have a hand-made truth verdict (part1.csv, part2.csv, part3.csv, part4.csv, part5.csv). These photos played no part in choosing anything.

| setting | truth | photos | detected | possible | clear |
|---|---|---|---|---|---|
| current | male_sacs_visible | 39 | 12 | 1 | 26 |
| current | no_male_sacs | 32 | 0 | 0 | 32 |
| current | unclear | 19 | 0 | 0 | 19 |
| strict | male_sacs_visible | 39 | 13 | 0 | 26 |
| strict | no_male_sacs | 32 | 0 | 0 | 32 |
| strict | unclear | 19 | 0 | 0 | 19 |
| balanced | male_sacs_visible | 39 | 15 | 0 | 24 |
| balanced | no_male_sacs | 32 | 0 | 0 | 32 |
| balanced | unclear | 19 | 2 | 0 | 17 |
| sensitive | male_sacs_visible | 39 | 15 | 0 | 24 |
| sensitive | no_male_sacs | 32 | 0 | 0 | 32 |
| sensitive | unclear | 19 | 2 | 0 | 17 |

## Limits of this analysis

- "Detected" on a photo with sacs is counted at photo level: the script does not check that the group sits on the labelled sacs.
- The v5 valid and test photos come from the same source as the training photos, so both sets are easier than photos from the field.
- One false alarm is a large step at these sizes: 0.17% of the pollen-free tuning photos and 0.29% of the final check ones.
- The cached boxes stop at confidence 0.2, and the duplicate rule (0.5 cover) was not tuned. The balanced setting sits on that floor, so the search might have gone lower still had lower boxes been stored.
- The sensitivity tables leave out moves that are not valid settings (a weak-box floor at or above the core confidence, a lone-box minimum below the core confidence or above the strong top confidence).
