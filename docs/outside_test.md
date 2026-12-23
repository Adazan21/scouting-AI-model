# Outside photos: what the models find and miss

> Note: this analysis was made with the first main model, now `models/pollen_yolo11s_1280_v1.pt`. Wherever it says `models/pollen_yolo11s_1280.pt`, read that file. Current results are in [scorecard_main_model.md](scorecard_main_model.md).

Date: 2026-12-22. Numbers come from section (g) of the scorecards
(`runs/scorecards/neg.md`, `runs/scorecards/far.md`, side by side in
`runs/scorecards/compare_far_vs_neg.md`). Pictures are in `runs/analysis/web_clusters/`.

## What was tested

90 flowering-cannabis photos from the web (iNaturalist), taken by other people with other
cameras. None of them was used for training. People sorted them into 39 photos that show male
sacs, 32 that show none and 19 unclear ones. On the 39 male photos annotators drew one box
around every bunch of sacs they could make out: 566 cluster boxes. Each photo also has a
rating of how sure the annotator was (14 high, 19 medium, 6 low).

Two models were scored on cached predictions (no new inference):

- **neg** = `models/pollen_yolo11s_1280.pt`
- **far** = `models/pollen_yolo11s_1280_far.pt`

A labelled cluster counts as found when a group the web page would show covers at least 30%
of its box or contains its centre. "Raw box" means the model put at least one box (centre
inside the cluster) at that confidence, before the page's grouping rules decide what to show.

## Results

Photo level, the 39 photos with male sacs:

| model | detected | possible | clear (missed) |
|---|---|---|---|
| neg | 12 | 1 | 26 |
| far | 25 | 2 | 12 |

Cluster level, model **neg**:

| labelled clusters | count | found by a detected group | found only by a possible group | missed | raw box >= 0.2 | raw box >= 0.35 |
|---|---|---|---|---|---|---|
| all | 566 | 92 (16%) | 2 (0%) | 472 (83%) | 94 (17%) | 78 (14%) |
| long side < 32 px | 109 | 0 (0%) | 0 (0%) | 109 (100%) | 0 (0%) | 0 (0%) |
| long side 32-64 px | 229 | 14 (6%) | 2 (1%) | 213 (93%) | 13 (6%) | 9 (4%) |
| long side 64-128 px | 170 | 46 (27%) | 0 (0%) | 124 (73%) | 45 (26%) | 37 (22%) |
| long side 128+ px | 58 | 32 (55%) | 0 (0%) | 26 (45%) | 36 (62%) | 32 (55%) |
| annotator confidence high (14 photos) | 117 | 57 (49%) | 2 (2%) | 58 (50%) | 63 (54%) | 53 (45%) |
| annotator confidence medium (19 photos) | 355 | 24 (7%) | 0 (0%) | 331 (93%) | 20 (6%) | 15 (4%) |
| annotator confidence low (6 photos) | 94 | 11 (12%) | 0 (0%) | 83 (88%) | 11 (12%) | 10 (11%) |

Cluster level, model **far**:

| labelled clusters | count | found by a detected group | found only by a possible group | missed | raw box >= 0.2 | raw box >= 0.35 |
|---|---|---|---|---|---|---|
| all | 566 | 142 (25%) | 4 (1%) | 420 (74%) | 183 (32%) | 138 (24%) |
| long side < 32 px | 109 | 4 (4%) | 3 (3%) | 102 (94%) | 13 (12%) | 9 (8%) |
| long side 32-64 px | 229 | 35 (15%) | 1 (0%) | 193 (84%) | 51 (22%) | 29 (13%) |
| long side 64-128 px | 170 | 66 (39%) | 0 (0%) | 104 (61%) | 76 (45%) | 60 (35%) |
| long side 128+ px | 58 | 37 (64%) | 0 (0%) | 21 (36%) | 43 (74%) | 40 (69%) |
| annotator confidence high (14 photos) | 117 | 83 (71%) | 0 (0%) | 34 (29%) | 84 (72%) | 77 (66%) |
| annotator confidence medium (19 photos) | 355 | 46 (13%) | 4 (1%) | 305 (86%) | 75 (21%) | 42 (12%) |
| annotator confidence low (6 photos) | 94 | 13 (14%) | 0 (0%) | 81 (86%) | 24 (26%) | 19 (20%) |

Groups the page would show, and false alarms:

| | neg | far |
|---|---|---|
| groups shown on the 39 labelled photos (detected + possible) | 18 + 3 | 36 + 8 |
| ... that find a labelled cluster | 17 + 1 | 29 + 3 |
| ... that overlap a cluster without finding it | 1 + 2 | 4 + 3 |
| ... that touch no labelled cluster | 0 + 0 | 3 + 2 |
| groups on the 32 photos with no male sacs (true false alarms) | 0 | 1 detected + 1 possible, on 2 photos |

Caveat for the "touch no labelled cluster" row: annotators say they left some blurred, tiny
or hidden clusters unboxed, so such a group can still be on real sacs. Only one of the three
photos involved was checked by eye (`inaturalist_685242039`, 3 of the 5 groups): those three
are on hedge leaves, not on unlabelled sacs. The groups on `inaturalist_186334689` and
`inaturalist_225151297` were not checked.

## What this means in plain language

1. **Outside photos are much harder than our own.** On the project's own valid+test photos
   model neg finds 65% of clusters (section e). On outside photos it finds 17%, and far 26%.
   Two out of three male photos (26 of 39) get "clear" from neg; far still misses 12 of 39.

2. **Both models work on close-ups and fail on whole-plant shots.** Clusters 128 px or
   larger: 55% (neg) and 64% (far) found. Clusters under 64 px (338 of the 566): 5% and 13%.
   The split by annotator confidence says the same thing, because "high" photos are mostly
   sharp close-ups (far 71%, neg 50% found) and "medium"/"low" photos are plants seen from a
   few metres with many small bunches (7-15% found).

3. **The misses are the model's, not the page rules'.** For neg, 17% of clusters have a raw
   box at confidence 0.2 and 17% end up shown: the rules lose nothing, the model simply sees
   nothing in the other 83%. For far the rules do hide something: 183 clusters (32%) have a
   raw box, 146 (26%) are shown, 47 clusters have a raw box inside but no group over them.
   Loosening the rules could at best lift far from 26% to about 32%, and would also let
   more leaf false alarms through. The other two thirds need a better model.

4. **far finds more, and pays with the first false alarms.** far beats neg in every size and
   confidence row (+52 clusters, 14 more photos flagged). But it shows a detected group on a
   photo of young plants on stony ground (`inaturalist_676213515.jpg`) and a possible group
   on a female flower top (`inaturalist_89439095.jpg`); neg is clean on all 32 no-male
   photos. 2 of 32 is a small sample, so the true rate is uncertain, but it is not zero.

5. **The "found" share is slightly generous.** A group is a rectangle around all its boxes,
   so a big group can cover a labelled cluster where the model put no box at all. This
   accounts for 9 (neg) and 10 (far) of the found clusters. The raw-box columns do not have
   this effect.

## Six photos looked at

Each file in `runs/analysis/web_clusters/` has three panels: annotator boxes (green), model
neg, model far. Yellow = raw box 0.2-0.35, orange = raw box >= 0.35, red = detected group,
magenta = possible group. The annotator previews are in
`web_test_images/cluster_labels/preview/`.

| photo | what it shows | neg | far |
|---|---|---|---|
| `inaturalist_303155479` (high) | sharp sunlit macro, sacs roughly 40-80 px, 13 clusters | 13/13, 70 raw boxes | 13/13; one group spans almost the whole photo |
| `inaturalist_255243632` (high) | one stem at arm's length, sacs roughly 15-25 px, 17 clusters | 6/17, only the middle of the stem (13 raw boxes) | 14/17 (67 raw boxes); misses a thin bud spike and two blurred lower clusters |
| `inaturalist_310228641` (high) | dark close-up of one flower spike, 11 clusters | 0/11, not a single raw box | 7/11; the out-of-focus lower clusters are missed |
| `inaturalist_536467271` (high) | black silhouette of a plant against grey sky, 18 clusters | 0/18, no boxes | 0/18, no boxes |
| `inaturalist_521868755` (medium) | several plants in full bloom from a few metres, pale feathery spikes, 37 clusters | 0/37, no boxes | 0/37, one stray raw box |
| `inaturalist_685242039` (low) | plant in a hedge, tiny sacs (roughly 5-10 px), 28 clusters | 0/28, no boxes | 0/28, and 3 groups on plain hedge leaves (real false alarms) |

What the pictures add to the tables:

- When sacs are big, sharp and green-yellow like the training photos, both models box nearly
  every sac. The training look is learned well.
- neg gives up quickly once sacs get smaller or the light is unusual (dark background
  close-up: nothing at all). far was trained for small sacs and holds on about one size step
  longer.
- Neither model has any idea about a **silhouette** (sacs are clearly visible as shapes to a
  person, but there is no colour or texture) or about **open-flower spikes seen from a
  distance** (a pale feathery mass, individual sacs not resolvable). These are the views a
  drone or a person walking past a field would get, and nothing like them is in the
  training set.
- far's extra sensitivity fires on sunlit leaves in busy foliage. On the hedge photo it
  flags leaves while missing all 28 real clusters, so "detected" on that photo is right for
  the wrong reason. Photo-level scores (section f) count it as a success; the cluster-level
  view shows it is not.

## What to do with it

- Use section (g) as the main yardstick for new models; it is the only test with other
  cameras. Watch the 32-64 px and 64-128 px rows and the false alarms on the 32 no-male
  photos together.
- The biggest gap is training data, not thresholds: distant whole-plant views, open-flower
  spikes, backlit/silhouette and dark-background photos.
- The 566 boxes are one box per bunch, with some bunches left unboxed, on only 39 photos.
  The size rows have 58 to 229 clusters each, so differences of a few clusters between
  models mean nothing.
