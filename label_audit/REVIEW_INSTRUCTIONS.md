# Label audit: instructions for reviewers

You are given one review sheet from `label_audit/sheets/` (for example `missing_003.jpg`).
Look at each crop, decide, and write one CSV. Do not change any dataset file, label or script.

## What is on a sheet

A sheet is a 4 x 3 grid of up to 12 crops, read row by row, left to right. Each crop is centred on
one candidate box, enlarged, with about one box-size of surroundings on each side (grey = outside
the photo). Under each crop: the candidate **id**, then the model confidence (not on suspect
sheets), the split, and the box size in pixels of the original photo.

`label_audit/sheets.csv` lists the ids of every sheet in the same order (column `ids`, space
separated). Take the ids from there and use the printed ids only as a cross-check.
`label_audit/candidates.csv` has the photo path (relative to `pollen detection v5/`) and the box
(`x1,y1,x2,y2` in pixels) for each id. If a crop is too tight or too blurry to decide, open the
full photo and look at the box in context before answering `unclear`.

Outline colours (thin, drawn just outside the box):

| Colour  | Meaning |
|---------|---------|
| red     | candidate on a `missing_*` sheet: the model detected something here and there is no label |
| yellow  | candidate on a `suspect_*` or `loose_*` sheet: an existing human label |
| magenta | on `loose_*` sheets only: the model's box for the same object |
| green   | other existing labels in the photo (context, not what you are judging) |

## The question per sheet kind

- **`missing_*`** (id `M....`): is the thing inside the red box a male pollen sac that should have
  a label? Verdict: `real_sac`, `not_sac` or `unclear`.
  If the red box sits inside a much larger green box (a label drawn round a whole cluster), still
  judge the object in the red box, and write `inside cluster label` in the note.
  If the red box covers several sacs rather than one, say so in the note.
- **`suspect_*`** (id `S....`): the model sees nothing at this label. Is the thing inside the
  yellow box really a male pollen sac? Verdict: `real_sac`, `not_sac` or `unclear`.
  Tiny, blurred or half-hidden sacs are still `real_sac` if you can tell what they are; use the
  note for `tiny`, `blurred`, `box off target`, `box is a sliver`, and so on.
- **`loose_*`** (id `L....`): label (yellow) and model (magenta) roughly agree that something is
  there but drew quite different boxes. Which box fits the pollen sac (or the group the labeller
  clearly meant) better? Verdict: `keep_label`, `use_prediction` or `unclear`.
  Use `unclear` when neither fits, when the two boxes are about different objects, or when the
  object is not a pollen sac at all (say which in the note).

Be conservative: `unclear` is a good answer whenever you would be guessing. Wrong "fixes" hurt the
dataset more than leaving a doubtful label alone.

## What a male pollen sac looks like

- Small, smooth, oval to teardrop shaped bud, a few millimetres long, pale green to yellow-green
  (sometimes purple-tinged, yellow when mature), often with faint lengthwise ridges like a tiny
  closed tulip or a small banana bunch.
- Hangs on a short thin stalk, usually in clusters ("bunches of grapes") at the nodes where a
  branch or leaf stalk meets the stem.
- No hairs coming out of the tip. Mature sacs split open into five pale sepals like a small star,
  with five yellow-cream stamens (anthers) dangling from the centre; open flowers count as pollen sacs.

Look-alikes that are **not** pollen sacs:

- Female calyx / bract: a pointed green teardrop sitting tight against the stem with one or two
  white (later orange/brown) hairs (pistils) sticking out of the tip. Hairs out of the tip = female.
- Female buds: dense frosty clumps of calyxes with many hairs and sugar leaves.
- New leaf buds and shoot tips: flat, pointed, serrated, layered leaflets rather than a round body.
- Stipules: thin pointed green spikes at each node, no round body.
- Seeds: hard, brown, striped/mottled, sitting inside a bract.
- Anything else: stems, leaf tips, water drops, fingers, text, out-of-focus highlights.

## Output

Write exactly one file per sheet: `label_audit/verdicts/<sheet name without .jpg>.csv`
(for example `label_audit/verdicts/missing_003.csv`), UTF-8, with this header and one row per
candidate on the sheet, in sheet order, every id present exactly once:

```
id,verdict,note
M0025,real_sac,
M0026,not_sac,female calyx with white pistils
M0027,unclear,too blurred
```

- `verdict` for `M` and `S` ids: `real_sac`, `not_sac` or `unclear`.
- `verdict` for `L` ids: `keep_label`, `use_prediction` or `unclear`.
- `note`: short free text, may be empty; no commas (or quote the field).
- Nothing else in the file. Do not write to any other location.
