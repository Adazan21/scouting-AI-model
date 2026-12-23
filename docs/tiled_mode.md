# Whole photo at 1280 px against full-resolution tiles

Weights: `pollen_yolo11s_1280.pt`. Written by `scripts/tiling_score.py`.

Three ways to check a photo larger than 1280 px. `whole` shrinks it to 1280 px on its long side and
checks it once (the browser page with its full-resolution box unticked). `tiled` keeps the photo's
own size (up to 16 megapixels) and checks it in 1280 px tiles with 20% overlap (the server and the
scanners). `both` merges the boxes of the two with NMS at IoU 0.5 (the page with the box ticked).

The web photos are held out and larger than 1280 px. The close-ups are the labelled validation and
test photos enlarged three times, a stand-in for full-size phone originals. Brackets are 95% Wilson
intervals.

| Photos | Count | Mode | Detected | Possible | Clear | Flagged |
|---|---:|---|---:|---:|---:|---|
| Close-up photos with sacs, enlarged 3x | 62 | whole | 43 | 5 | 14 | 77% [66, 86] |
| Close-up photos with sacs, enlarged 3x | 62 | tiled | 30 | 7 | 25 | 60% [47, 71] |
| Close-up photos with sacs, enlarged 3x | 62 | both | 46 | 4 | 12 | 81% [69, 89] |
| Photos without sacs from the same set, every third, enlarged 3x | 170 | whole | 0 | 0 | 170 | 0% [0, 2] |
| Photos without sacs from the same set, every third, enlarged 3x | 170 | tiled | 0 | 0 | 170 | 0% [0, 2] |
| Photos without sacs from the same set, every third, enlarged 3x | 170 | both | 0 | 0 | 170 | 0% [0, 2] |
| Web cannabis photos with labelled male sacs | 26 | whole | 8 | 2 | 16 | 38% [22, 57] |
| Web cannabis photos with labelled male sacs | 26 | tiled | 15 | 1 | 10 | 62% [43, 78] |
| Web cannabis photos with labelled male sacs | 26 | both | 15 | 1 | 10 | 62% [43, 78] |
| Web cannabis photos without male sacs | 126 | whole | 0 | 0 | 126 | 0% [0, 3] |
| Web cannabis photos without male sacs | 126 | tiled | 0 | 0 | 126 | 0% [0, 3] |
| Web cannabis photos without male sacs | 126 | both | 0 | 0 | 126 | 0% [0, 3] |
| Cannabis photos without male sacs, second source | 292 | whole | 0 | 0 | 292 | 0% [0, 1] |
| Cannabis photos without male sacs, second source | 292 | tiled | 1 | 1 | 290 | 1% [0, 2] |
| Cannabis photos without male sacs, second source | 292 | both | 1 | 1 | 290 | 1% [0, 2] |

Labelled sacs found on the photos with male sacs (a box at confidence 0.25 or more overlapping the
label with IoU 0.3 or more):

- whole: 66 of 834 (8% [6, 10])
- tiled: 165 of 834 (20% [17, 23])
- both: 182 of 834 (22% [19, 25])

The labels on 16 of the 26 photos with sacs are partial (not every sac is boxed), so the share of
sacs found is a comparison between the modes, not an absolute recall figure.
