# Rules parity findings

> Note: Finding 1 has been fixed. Both pages now ignore boxes under 0.2, as `server/grouping.py` does. The text below describes the code before the fix.

From `tests/test_rules_parity.py` (run: `python tests/test_rules_parity.py`), which runs
`groupDetections` from `demo/index.html` and `server/index.html` in Node.js against
`server/grouping.py` on the same detection sets.

## Summary

- In the range the detector actually produces (confidence >= 0.2): **no disagreement** in
  6,811 photo cases. Verdicts, group counts, members and group boxes are identical.
- The two pages' `groupDetections`, `drawGroups`, `trackLive` and their constants are
  textually identical.
- `track_frame` in `scripts/scan_video.py` matches the pages' `trackLive` on 300 random
  sequences (2,331 frames) when called with its default `shift`, `t` and `reset`.
- One latent disagreement, below: boxes **under 0.2 confidence**.

## Finding 1: boxes under 0.2 confidence join clusters on the page but not in grouping.py

Status: latent. It cannot happen with today's defaults; it happens as soon as anything
feeds the rules a box below 0.2.

### Minimal failing case

Boxes are `(xmin, ymin, xmax, ymax, confidence)`:

```
(15, 0, 25, 10, 0.40)
(30, 0, 40, 10, 0.35)
( 0, 0, 10, 10, 0.00)     <- any confidence below 0.2
```

| | verdict | groups |
|---|---|---|
| `demo/index.html`, `server/index.html` | **detected** | 1 group, 3 sacs, box (0, 0, 40, 10), strong |
| `server/grouping.py` | **possible** | 1 group, 2 sacs, box (15, 0, 40, 10), not strong |

The third box turns a two-sac "possible" into a three-sac "Pollen detected" on the page only.
In 600 generated cases with some confidences under 0.2, 208 differed (member counts and
group boxes; the verdict itself whenever the extra box is the third sac).

### Cause

The page treats everything below `CORE_CONF` as a weak box, with no lower bound:

```js
const weak = all.filter(d => d.confidence < CORE_CONF);
```

`grouping.py` has a floor:

```python
weak = [i for i, c in enumerate(confs) if weak_conf <= c < core_conf]   # weak_conf = 0.2
```

The page relies on its input having been cut at 0.2 already: `CONF = 0.2` in the demo page's
decoder, and `CONF_THRESHOLD` (default `"0.2"`) in `server/server.py`.

### When it matters

- `server/server.py` reads `CONF_THRESHOLD` from the environment. Started with a lower value
  (say `CONF_THRESHOLD=0.1`), the server sends boxes under 0.2 to `server/index.html`, which
  groups them, while the server's own verdict in the API reply (from `grouping.py`) ignores
  them. The page and the API would then disagree about the same photo.
- Any scoring tool that predicts at a low confidence and passes everything to
  `photo_verdict` is scored with the 0.2 floor, which is the documented rule, so the scores
  are right; it is the page that would differ if it ever saw such boxes.

### Which side is wrong

The page. The documented rule (grouping.py docstring, and the comment on `CONF` in the demo
page: "lowest confidence kept") is that nothing under 0.2 counts. `grouping.py` enforces
it; the page only inherits it from its caller.

### Fix I would make

In `groupDetections`, in **both** `demo/index.html` and `server/index.html` (they must stay
identical), give the rule its own floor:

```js
const CORE_CONF = 0.35;   // a detection this confident can start or form a cluster
const WEAK_CONF = 0.2;    // below this a detection is ignored altogether
function groupDetections(all) {
  const detections = all.filter(d => d.confidence >= CORE_CONF);
  const weak = all.filter(d => d.confidence >= WEAK_CONF && d.confidence < CORE_CONF);
```

Then in `tests/test_rules_parity.py` add `"WEAK_CONF"` to
`REQUIRED_CONSTANTS["groupDetections"]` and make the "boxes under 0.2" bucket strict
(`check_photos(..., strict=True)` and append to `failures`). No change to `grouping.py`.

A smaller alternative that leaves the pages alone: clamp in `server/server.py`,
`CONF_THRESHOLD = max(0.2, float(os.getenv("CONF_THRESHOLD", "0.2")))`. That closes the only
route by which the page can see such boxes today, but leaves the rule itself unstated on the
page.

## Not findings (checked, agree)

- Confidences exactly at and one floating-point step either side of 0.2, 0.35, 0.5 and 0.6.
- Grown boxes that share only an edge or a corner (not grouped: the test is strict `<`).
- Overlap of exactly half the smaller box (not a duplicate: the test is strict `> 0.5`).
- Equal confidences inside a group (both sorts are stable, so the same box is kept).
- Zero-width, zero-height and inside-out boxes; identical boxes; empty input.
- A weak box within reach of two confirmed clusters (both pick the first cluster formed).
