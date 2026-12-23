# Can the `far` and `neg` models be combined?

> Note: this analysis was made with the first main model, now `models/pollen_yolo11s_1280_v1.pt`. Wherever it says `models/pollen_yolo11s_1280.pt`, read that file. Current results are in [scorecard_main_model.md](scorecard_main_model.md).

Short answer: **no, not usefully.** Every combination that keeps false alarms near `neg`'s level
also keeps `neg`'s finding power on real-world photos (14-15 of 39 male web photos, against 12 for
`neg` and 25 for `far`). The reason is structural, not a matter of tuning: on 24 of the 39 male
web photos `neg` produces **no box at all** at confidence 0.2 or above, so there is nothing for a
combination to use. Fix this by retraining, not by shipping two models.

Reproduce: `.venv-rocm\Scripts\python.exe scripts\combine_models.py` (about 10 s, numpy only, no
model is run; it reads the cached detections in `runs/scorecards/cache/`). Numbers:
`runs/analysis/combine_models.json`.

## Method

- Inputs: cached tiled detections (confidence >= 0.2) of both models on every evaluation set.
  The script first reproduces both scorecards (photo verdicts, clusters, look-alike set, web
  truth) and stops if anything differs from `runs/scorecards/far.json` / `neg.json`. It matched.
- **Selection data** (all parameters chosen here): v5 valid (601 photos, 111 with sacs) + half A
  of the held-out look-alike plants (87 photos; even positions of the sorted file list).
- **Check data** (looked at once, with the chosen settings): v5 test (324 photos, 70 with sacs),
  look-alike half B (86 photos), 90 web cannabis photos with truth (39 male / 32 no male / 19 unclear).
- Selection rule, fixed in advance: among settings that flag at most N look-alike photos of half A
  (N = 1 "tight", N = 4 "loose") and no empty valid photo, take the one with most valid
  sac-photos detected; ties go to more clusters found, then fewer false alarms, then the more
  permissive setting. Both budgets picked the same setting in every combination family.
- In every combination `neg`'s own groups are always shown (it is the trusted model), so a
  combination can never find less than `neg`.

Families tested

| family | rule | chosen setting |
|---|---|---|
| veto | a `far` group is kept only if `neg` has a box of confidence >= t at or beside it | t = 0.35, beside counts, 1 box enough |
| asymmetric | veto, but a `far` group with top confidence >= T and >= N sacs needs no support | t = 0.35, T = 0.8, N = 1 |
| photo gate | `far`'s verdict is trusted only if `neg`'s highest confidence (or sum, or box count) in the photo reaches a threshold | highest confidence >= 0.35 |
| score fusion | boxes of both models merged (IoU >= 0.5); combined confidence max/mean/geometric/min; `far`-only boxes multiplied by a penalty; then the normal rules | max, `far`-only x 0.4 |
| control: `far` stricter | `far` alone with higher thresholds | no setting met either false-alarm budget |
| control: `neg` looser | `neg` alone with lower thresholds | core 0.35 (tight) / 0.2 (loose), lone box 0.3, strong at 2 sacs or 0.4 |

## Results on the check sets

Photo verdicts. "flagged" = detected or possible.

| candidate | web male (39): detected / possible / missed | web no-male (32) flagged | look-alike B (86): detected / possible | test photos with sacs (70): detected / possible / missed | test clusters (88): detected / possible / missed | test empty (254) flagged | test false-alarm groups: detected / possible |
|---|---|---|---|---|---|---|---|
| **far** alone | 25 / 2 / 12 | 2 | 32 / 8 | 41 / 7 / 22 | 47 / 8 / 33 | 1 | 1 / 1 |
| **neg** alone | 12 / 1 / 26 | 0 | 1 / 1 | 41 / 5 / 24 | 47 / 6 / 35 | 0 | 2 / 0 |
| veto | 14 / 0 / 25 | 0 | 2 / 0 | 45 / 4 / 21 | 51 / 5 / 32 | 0 | 2 / 0 |
| asymmetric | 14 / 0 / 25 | 0 | 4 / 0 | 45 / 4 / 21 | 51 / 5 / 32 | 0 | 2 / 0 |
| photo gate | 14 / 0 / 25 | 0 | 3 / 1 | 45 / 4 / 21 | 51 / 5 / 32 | 0 | 3 / 0 |
| score fusion | 13 / 2 / 24 | 0 | 2 / 1 | 45 / 5 / 20 | 51 / 6 / 31 | 0 | 3 / 0 |
| control: neg looser (tight) | 13 / 1 / 25 | 0 | 2 / 2 | 52 / 4 / 14 | 59 / 4 / 25 | 0 | 3 / 3 |
| control: neg looser (loose) | 14 / 1 / 24 | 0 | 2 / 3 | 54 / 4 / 12 | 61 / 3 / 24 | 1 | 3 / 6 |

Bootstrap (4000 photo resamples), best combination (veto) against each single model:

| measure | far | neg | veto | veto minus far [95%] | veto minus neg [95%] |
|---|---|---|---|---|---|
| web male detected | 25/39 = 64% [49, 79] | 12/39 = 31% [15, 46] | 14/39 = 36% [21, 51] | -11 photos, -28 pt [-44, -15] | +2 photos, +5 pt [0, +13] |
| web male detected or possible | 27/39 = 69% [54, 82] | 13/39 = 33% [18, 49] | 14/39 = 36% [21, 51] | -13 photos, -33 pt [-49, -18] | +1 photo, +3 pt [0, +8] |
| look-alike B flagged | 40/86 = 47% [36, 57] | 2/86 = 2% [0, 6] | 2/86 = 2% [0, 6] | -38 photos, -44 pt [-55, -34] | 0 |
| test sac-photos detected | 41/70 = 59% [47, 70] | 41/70 = 59% [47, 70] | 45/70 = 64% [53, 76] | +4 photos, +6 pt [+1, +11] | +4 photos, +6 pt [+1, +11] |
| test sac-photos detected or possible | 48/70 = 69% [57, 79] | 46/70 = 66% [54, 77] | 49/70 = 70% [59, 80] | +1 photo, +1 pt [-3, +6] | +3 photos, +4 pt [0, +10] |

Reading it plainly:

- **False alarms:** all combinations stay at `neg`'s level (2-4 of 86, intervals overlap `neg`'s).
- **Finding power on real-world photos:** all combinations stay at `neg`'s level too. +1 to +2
  photos of 39 over `neg` is within noise; the gap to `far` (-11 photos) is large and clearly real.
  The hoped-for "far's recall with neg's false alarms" does not exist in these predictions.
- **v5 test photos:** veto gains 4 "detected" photos over both models (small but outside noise),
  mostly by upgrading "possible" to "detected"; photos found at all barely change (+1 / +3).
- Even picking settings with hindsight on the check sets (not allowed, shown only as a ceiling)
  the best low-false-alarm point is 15-16 of 39 male web photos. Between that and plain `far`
  (25 of 39 with 40 of 86 look-alikes flagged) there is no useful middle ground: letting
  unsupported `far` groups through brings the look-alike false alarms straight back
  (e.g. 16 of 39 at 9 of 86 flagged).
- `far` alone with stricter thresholds is worse than anything else: at 10 of 86 look-alikes
  flagged it is already down to 14 of 39 web male and 27 of 70 test photos. `far`'s false alarms
  are confident, so `far`'s own confidence cannot separate them.

## Why it cannot work: what `neg` sees

Highest `neg` confidence anywhere in the photo (photos reaching each level):

| photos | count | >= 0.2 | >= 0.35 | >= 0.5 | >= 0.6 |
|---|---|---|---|---|---|
| web male | 39 | 15 | 14 | 12 | 10 |
| web no-male | 32 | 0 | 0 | 0 | 0 |
| look-alike plants | 173 | 8 | 5 | 2 | 1 |
| v5 valid + test with sacs | 181 | 167 | 153 | 121 | 92 |
| v5 valid + test empty | 744 | 2 | 0 | 0 | 0 |

`far` groups that have a `neg` box of at least this confidence at or beside them:

| far groups | count | >= 0.2 | >= 0.35 | >= 0.5 |
|---|---|---|---|---|
| on male web photos | 44 | 21 | 18 | 15 |
| on look-alike photos | 128 | 6 | 4 | 3 |
| matching a labelled cluster (v5) | 154 | 154 | 152 | 130 |
| false alarms (v5) | 5 | 4 | 1 | 0 |

- `neg` is an excellent *veto* (it supports only 6 of 128 false `far` groups on look-alikes), but
  it also has nothing on 23 of the 44 `far` groups on male web photos. Of the 14 male web photos
  that `far` flags and `neg` calls clear, 12 have **zero** `neg` boxes >= 0.2 although `far` has
  up to 10 boxes >= 0.35 there; the other two top out at 0.34 and 0.35.
- So `neg`'s suppression is not "a bit too strong, real sacs still sit at 0.2-0.35". On real-world
  photos the sacs are gone below 0.2 (the cache floor). Lowering `neg`'s threshold to 0.2 recovers
  1-2 web photos, no more.
- On v5 photos nothing was lost: of 362 labelled sacs `far` finds at 0.35, `neg` has 322 at
  >= 0.35, 26 at 0.2-0.35 and only 14 below 0.2. `neg` kept the v5 look and lost the web look.
- Likely cause (a hypothesis, consistent with all rows above): in `neg`'s fine-tuning data every
  iNaturalist-style photo was a negative and every positive came from the v5 set, so the model
  partly learned "this kind of photo has no sacs" instead of "this plant is not cannabis".

## Cost

A combination needs both models on every photo: twice the detection time on the server, and in
the browser demo two 38 MB model files and twice the inference time and memory. For +2 photos of
39 (within noise) on the photos that matter, that is not worth it.

## Recommendation

1. **Do not ship a two-model combination.** No real gain over `neg` on real-world photos, double
   the cost.
2. **Retrain one model** from `far` with the same look-alike negatives **plus real-world positives**:
   label male web/iNaturalist photos (not the 39 held-out ones) and include them so that web-style
   photos appear on both sides. `far`'s own confident boxes on known-male photos are a quick
   pre-label to correct by hand. Also worth trying: fewer negatives per positive, or a lower
   learning rate / fewer epochs for the fine-tune, checked against the 39 + 173 photos after each run.
   Target: `far`'s 25 of 39 with `neg`'s 2 of 173.
3. **Cheap win to check now, one model, no retraining:** loosening `neg`'s page rules (lone box
   0.3 instead of 0.5, group "strong" at 2 sacs or top confidence 0.4) raised v5 test sac-photos
   detected from 41 to 52 of 70 (+16 pt [+7, +24]) and clusters found by a detected group from 47
   to 59 of 88. Cost on the check sets: look-alike photos flagged 2 -> 4 of 86 (within noise) and
   test false-alarm groups 2 -> 6. It does not help the web photos (12 -> 13 of 39). Worth a
   closer look by whoever owns `server/grouping.py`.
4. Useful follow-up measurement (needs the GPU, minutes): re-run `neg` on the 90 web photos with
   confidence floor 0.01 to see whether the lost sacs are at 0.05-0.2 or truly absent. If they are
   at 0.05-0.2, a veto at that level might work; the cached data cannot answer this.

## Caveats

- Small sets: 39 male web photos, 86 look-alike photos in the check half. Intervals are wide, but
  the main conclusion (combinations are about 11 photos of 39 below `far`) is far outside them.
- Web truth is one person's hand verdict per photo, no boxes, so the web results are photo-level
  only; cluster-level results exist only for v5.
- v5 valid and test come from the same source as the training photos, so gains there (items 3 and
  the +4 for veto) say less about field use than the web set does.
- The two false-alarm budgets picked identical combination settings, so the tight/loose rows are
  merged in the tables above.
