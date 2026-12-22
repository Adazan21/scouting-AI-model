# Split duplicates in "pollen detection v5"

Produced by `scripts/find_split_duplicates.py`. Nothing in the dataset was changed.

## Result

| | count |
|---|---|
| valid photos with a twin in train | 221 of 601 (69 of the 111 that have pollen labels) |
| test photos with a twin in train | 114 of 324 (46 of the 70 that have pollen labels) |
| duplicate groups | 287 (167 train+valid, 83 train+test, 20 all three, 17 valid+test only) |
| real train photos to exclude | 462 of 2,221 (165 of the 459 labelled ones, 297 backgrounds) |
| `far*` composites to exclude | 428 of 905 |
| lines in `train_exclude.txt` | 890 |
| valid/test pairs (report only) | 49 direct, 36 more through a shared train twin |

Roughly two thirds of the labelled valid and test photos have a twin in train, so the
existing validation and test scores are optimistic.

## Files

- `groups.csv`: group id, methods that linked the group, file, split. Composites are listed
  in the group of the train photo they come from, with method `composite-of:<photo>` or
  `composite-backdrop:<photo>`.
- `train_exclude.txt`: train images to drop, relative to `pollen detection v5/`. Real photos
  first, then composites.
- `valid_test_overlap.csv`: same photo in valid and test. `direct=1` means the pair matched
  itself; `direct=0` means both match the same train photo.
- `session_siblings.csv`, `train_exclude_session_extra.txt`: optional stricter tier, see below.
- `sheets/`: contact sheets (valid/test photo on the left, its match on the right, metrics
  and decision in red).
- `cache/`: features and pair metrics (144 MB). Safe to delete; `feats` + `pairs` rebuild it
  in about 45 minutes.

## Method

Train files starting with `far` or `neg_` are not searched. Every valid and test photo is
compared with every real train photo, and every valid photo with every test photo.

| method | rule | (valid or test)-train pairs |
|---|---|---|
| `bytes` | identical SHA-1 | 46 |
| `name` | same Roboflow `<source>` and some pixel agreement | 46 (the same 46) |
| `orb` | ORB features, at least 8 inliers of a RANSAC similarity transform | 582 |
| `thumb` | 32x32 gray thumbnail correlation at least 0.90, best of 8 flips/rotations | 110 |
| `hash` | dHash and pHash both within 6 of 64 bits, best of 8 flips/rotations | 86 |

593 pairs in total; 480 are found by ORB alone, 11 by thumbnail or hash without ORB.

ORB details: 800 features on the photo scaled to 640 px, plain and mirrored (ORB itself
handles rotation), ratio test 0.75, matches made one-to-one, transform scale between 0.4
and 2.5, inlier keypoints spread by at least 25 px in both photos. The spread and
one-to-one checks matter: without them the blurry low-detail weed photos matched everything
(2,714 false "strong" matches in the first run).

Source names alone are not trusted: `a5` exists in train and valid as two different photos
and is correctly not grouped. Every other shared name is also byte-identical.

Train photos that duplicate an excluded train photo are excluded too (followed to a fixed
point; this adds 20 photos to the 442 matched directly). For speed this step runs ORB only
within the same name family (for example `IMG_`, `Swinecress`) or where thumbnails agree.

Composites: `make_distance_set.py` names them `far<k>_<train stem>.jpg`, so the pasted photo
is known exactly (327 composites of excluded photos). The backdrop is picked at random and
not recorded, so it was recovered by matching each composite against all train photos and
confirming that at least 60 % of pixels are identical: 157 composites sit on an excluded
backdrop (101 of them are not already listed for their pasted photo). For 6 of the 905
composites no backdrop was found among the real train photos, so those 6 could not be
checked for backdrop.

## Checked by eye

- 24 random accepted pairs (`13_accepted_random_1`, `_2`): all 24 are the same scene.
- ORB 60+ and 25-59 inliers (`03`, `04`): all same scene. Typical cases are Roboflow
  augmentations of weed photos, crops and zooms, mirrored copies, renamed copies
  (`Cannabis-Pollen2` = `a8`, `20220810_070938711_iOS` = `8` mirrored), and consecutive
  camera shots of one sprig in one hand.
- ORB 8-24 inliers (`05`, `06`): about 50 pairs viewed, one clear false match
  (`images-58-` against `images-2023-07-06T043736-3`, two different leaf cut-outs on white)
  and two or three I could not decide. This costs at most a few train photos.
- Thumbnail or hash without ORB (`09`): all 13 are consecutive shots of low-texture scenes.
- Rejected pairs with the highest thumbnail correlation (`10`): same bench or wall but a
  different sprig or plant, correctly rejected.
- Train-train closure (`12`): 12 pairs viewed, all same scene.
- The examples given in the task are all found: `36`/`35`/`38`, `Cannabis-Pollen2`/`a8`,
  `IMG_0970`/`IMG_0971` (27 inliers).

## Known limits

- The camera-roll photos (`IMG_<n>`) were taken in sessions: the same sprig is turned in the
  hand and photographed many times. Shots that differ too much in pose share no measurable
  pixels and are not listed, although they show the same pollen sacs. The largest group
  (IMG_1083 to IMG_1109) already chains 29 train, 8 valid and 4 test files.
- Optional tier for this: `session_siblings.csv` lists 76 pairs of `IMG_` photos numbered
  within 15 of each other with thumbnail correlation of at least 0.70 that are not
  duplicates (same set-up, often but not always the same sprig).
  `train_exclude_session_extra.txt` holds the 11 train photos and 13 composites this would
  add. It is not part of `train_exclude.txt`.
- Excluding train files does not fix the 17 groups shared only by valid and test, and it
  leaves valid/test small in independent content. A cleaner fix is to re-split by group
  (and by camera session) rather than only dropping train files.
