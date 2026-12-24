# Scouting AI Model

This project detects male cannabis pollen in photos, by finding the pollen sacs on male plants, so that male plants can be found and removed before they pollinate a crop. The detector is a single-class YOLO11s model trained at 1280 px with [Ultralytics](https://github.com/ultralytics/ultralytics). The server and the scanners check large photos in overlapping tiles, and a small set of rules turns the boxes into clusters and a photo-level verdict: detected, possible or clear. The repository holds the trained weights, a page that runs the model in the browser, a FastAPI server, scanners for photo folders and video, and the scripts used to build the datasets, train and evaluate. It is a research prototype: it works best on sharp close-ups and misses most sacs that are small in the picture.

**Live demo:** https://adazan21.github.io/scouting-AI-model/ (runs in the browser; photos are not uploaded; the first visit downloads a 38 MB model)

## Results

All figures are for `models/pollen_yolo11s_1280.pt` (SHA-1 starts `4a7d336893`), scored with `scripts/evaluate.py`; the full scorecard is in [docs/scorecard_main_model.md](docs/scorecard_main_model.md). Please read the caveats below the tables with them.

### Photo-level verdict

This is the verdict a user sees, after the cluster rules in `server/grouping.py`. Intervals are 95% Wilson intervals.

| Photos | Count | Detected | Possible | Clear | Rate |
|---|---:|---:|---:|---:|---|
| Held-out close-up photos with labelled sacs, mostly phone photos | 62 | 43 | 5 | 14 | 69% detected (57 to 79) |
| Held-out photos without sacs, from the same dataset: 435 of field weeds, 74 of cannabis | 509 | 0 | 0 | 509 | 0% flagged (0 to 0.75) |
| Held-out web photos of other species: look-alikes, crops, trees, and 81 of insects, fungi and similar | 1,135 | 6 | 2 | 1,127 | 0.7% flagged (0.4 to 1.4) |
| Held-out web photos of male plants from other cameras, mostly whole plants | 39 | 11 | 1 | 27 | 31% flagged (19 to 46) |
| Held-out web photos of flowering cannabis without male sacs | 32 | 0 | 0 | 32 | 0% flagged (0 to 11) |

"Flagged" means detected or possible. The last two rows come from a set of 90 web photos; reviewers could not decide on the other 19, and the model called all 19 clear.

### Box-level

Ultralytics `val` at 1280 px:

| Split | Photos | With sacs | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 380 | 42 | 0.580 | 0.448 | 0.478 | 0.264 |
| Test | 191 | 20 | 0.611 | 0.537 | 0.545 | 0.282 |

### Recall by sac size

The 62 labelled photos were shrunk in eight steps, and each sac is counted at its shorter side in pixels after shrinking. A sac counts as found when a box with confidence 0.25 or more overlaps it with IoU of at least 0.3.

| Shorter side | Found | Recall |
|---|---:|---:|
| under 12 px | 5 / 765 | 1% |
| 12 to 16 px | 34 / 199 | 17% |
| 16 to 24 px | 98 / 287 | 34% |
| 24 to 40 px | 168 / 323 | 52% |
| 40 to 80 px | 170 / 288 | 59% |
| 80 px and over | 110 / 162 | 68% |

### Caveats

- **These are development-set numbers.** The validation split chose the checkpoint, and several model versions were compared on all of these sets. There is no untouched test set.
- **Duplicate removal is incomplete.** 354 validation and test photos were removed before scoring because an automatic check matched them to training photos (or, for test, to validation photos). The check misses some pairs: 45 of the 62 close-up photos with sacs have a training photo within two frames on the same camera roll, and some show the same sprig seconds apart. Treat the close-up results as same-session performance; the web photos are the independent test.
- **The evaluation sets are small.** Only 62 close-up photos and 39 web photos contain sacs, so the intervals are wide.
- **The 509 photos without sacs are mostly easy negatives.** 435 show field weeds. The look-alike plants and the flowering cannabis photos are the harder false-alarm tests.
- **Tiling is scored separately.** Every photo in the tables above is at most 1280 px on its long side, so each was checked as a single tile. On 26 held-out web photos with male sacs that are larger than 1280 px, full-resolution tiles flag 16 (62%, 95% interval 43 to 78) against 10 (38%, 22 to 57) when the photo is shrunk to 1280 px first. On close-ups enlarged three times, tiles alone do worse (37 of 62 against 48), and merging the whole-photo pass with the tile pass does best on both sets (16 of 26 and 50 of 62), with 2 false alarms on 418 cannabis photos without male sacs. The demo page's full-resolution option uses that merged check. See [docs/tiled_mode.md](docs/tiled_mode.md) (`scripts/tiling_score.py`).
- **Scored in PyTorch.** The scorecard runs the `.pt` weights through the Python rules. Re-running the 62 close-up photos with sacs through the ONNX file, with the demo page's preprocessing reproduced in Python, gave 44 detected, 5 possible and 13 clear (PyTorch: 43, 5, 14); the 90 web photos gave 12, 0 and 78 (PyTorch: 11, 1, 78). The other sets were not re-run in ONNX. `tests/test_rules_parity.py` checks that the JavaScript and Python rules agree.
- **Thresholds were not re-tuned.** The decision-rule thresholds were chosen on an earlier model's predictions (`docs/rule_tuning.md`).
- **Labels.** One box can be a single sac or a whole bunch. Labels were corrected with model-assisted review, and the boxes on the web training photos started from this project's own model predictions.
- **The scores cannot be reproduced from a clone alone.** The photos are not in the repository, only their labels, file lists and source lists.

### Training data

| Source | Images |
|---|---:|
| Photos from the Roboflow dataset: 449 close-ups with sacs, 1,002 without (mostly field weeds) | 1,451 |
| "Far" composites: labelled photos shrunk and placed on another photo | 853 |
| Pasted composites: sacs cut out of training photos and pasted into other photos | 1,000 |
| Reviewed web photos of cannabis, 327 with male sacs (those are cut into 1280 px tiles for training) | 1,024 |
| Look-alike plants without sacs | 2,191 |
| Live cannabis plants from an open Thai dataset, used as negatives | 300 |

Counts and label changes for everything except the Thai photos are in [`pollen detection v6/build_report.md`](pollen%20detection%20v6/build_report.md).

## Known limitations

- **Distance and small sacs.** A sac needs roughly 25 px on its shorter side to be found about half the time. Under 12 px it is almost never found. On whole-plant web photos the model flags fewer than one male plant in three.
- **Single sacs.** On the close-up set, 55% of clusters made of one sac are missed, against about 20% of clusters of two or more. Early males with one or two sacs are the hard case.
- **Narrow source of positives.** Most close-ups with sacs come from one grower's phones. Other cultivars, lighting and cameras are under-represented.
- **No aerial test.** No aerial imagery has been tested, although the folder scanner accepts drone photos.
- **Hermaphrodite plants** are not a separate class. Some of the labelled photos appear to come from hermaphrodite plants, so a detection means pollen sacs, not a male plant.
- A "clear" verdict is not evidence that a plant is female or free of sacs. Check plants by eye.

## How it works

1. **Tiling** (`server/tiling.py`). In the server and the scanners, a photo larger than 1280 px is cut into 1280 px tiles with 20% overlap, at full resolution, so small sacs keep their pixels.
2. **Detection.** YOLO11s runs on each tile. Boxes at confidence 0.2 or more are kept.
3. **Merging.** Boxes from all tiles are merged with non-maximum suppression at IoU 0.5.
4. **Clusters** (`server/grouping.py`). Each box at confidence 0.35 or more is grown by its longer side in every direction, and boxes whose grown outlines intersect form one cluster. Boxes from 0.2 to 0.35 count only when they touch a cluster of two or more in the same way. Within a cluster, a box is dropped as a duplicate when more than half of the smaller box is covered by a more confident one.
5. **Verdict.** A cluster left with a single box under 0.5 is dropped. A cluster with three or more sacs, or a best confidence of 0.6 or more, makes the photo *detected*. Any other remaining cluster makes it *possible*. Otherwise the photo is *clear*.

The browser pages carry their own JavaScript version of the cluster rules, and `tests/test_rules_parity.py` checks that they agree with the Python code. The demo page always checks the whole photo once at 1280 px. When its full-resolution box is ticked, which is the starting state on WebGPU, a larger photo is also checked in tiles at its own size (up to 16 megapixels) and the two sets of boxes are merged. The server and the scanners tile photos larger than 1280 px without the whole-photo pass. The modes are compared in [docs/tiled_mode.md](docs/tiled_mode.md).

## Repository layout

| Path | Contents |
|---|---|
| `server/` | FastAPI server, camera page, tiling and cluster rules |
| `demo/` | Browser demo and the ONNX model |
| `models/` | Trained weights |
| `scripts/` | Training, evaluation, scanning, data collection, label review and dataset building |
| `tests/` | Tests that need no GPU and no model |
| `docs/` | User guide for the scanner, data survey and dated analysis notes. The analysis notes were written about the first model (`_v1`) and the far variant. |
| `pollen detection v2/` to `pollen detection v6/` | Successive dataset versions: labels, split lists and training configuration. v6 is the current one. |
| `label_audit/` | Label audit verdicts and the duplicate search across splits |
| `web_cannabis/`, `web_test_images/` | Sources, review verdicts and labels for the web cannabis photos (training and evaluation) |
| `negatives_web/`, `negatives_web2/`, `negatives_thai/`, `backgrounds_web/` | Source and licence lists for the photos without sacs and for backgrounds |

The main scripts, each described at the top of its file:

- `scripts/train.py` trains a model with Ultralytics.
- `scripts/evaluate.py` writes the scorecard behind the results above, and `scripts/compare_scorecards.py` compares two of them.
- `scripts/build_v6.py` assembles the current training set; `scripts/tile_web_positives.py` cuts its web positives into tiles.
- `scripts/find_split_duplicates.py` finds photos shared between splits.
- `scripts/scan_folder.py` checks a folder of photos and writes a report with a map; `scripts/scan_video.py` does the same for a video, without a map.
- `scripts/scan_gui.py` is a small Windows window for the two scanners and the server: `python scripts/scan_gui.py`. (`Pollen Scanner.bat` starts the same window, but expects a virtual environment in `.venv-rocm`.) See [the user guide](docs/using_the_scanner.md).

## Installing dependencies

To run the server, the scanners or the model:

```bash
pip install -r requirements.txt
```

Ultralytics installs PyTorch. For a GPU, install the PyTorch build that matches it first. The commands below assume the repository root as the working directory.

## Running the detection server

```bash
python -m server.server
```

The server loads the model at startup and exposes four endpoints:

- `GET /` - the camera page (`server/index.html`).
- `POST /frame` - upload an image file (multipart field `file`) and receive the result in JSON.
- `WebSocket /ws` - send image bytes as binary messages and receive one JSON result per frame.
- `GET /health` - what the server is running, without running the model.

It has no authentication and listens on all network interfaces by default, so run it on a trusted network or set `HOST=127.0.0.1`.

### Result format

`POST /frame` and each `/ws` reply return the raw boxes plus the same grouping and verdict the camera page shows for a photo:

```json
{
  "detections": [
    {"xmin": 25.0, "ymin": 0.0, "xmax": 35.0, "ymax": 10.0, "confidence": 0.62, "class": 0, "name": "pollen"}
  ],
  "width": 4032,
  "height": 3024,
  "verdict": "detected",
  "message": "Pollen detected: 1 sac in 1 cluster (most confident 62%)",
  "groups": [
    {
      "xmin": 25.0, "ymin": 0.0, "xmax": 35.0, "ymax": 10.0,
      "count": 1, "top_confidence": 0.62, "strong": true,
      "members": [{"xmin": 25.0, "ymin": 0.0, "xmax": 35.0, "ymax": 10.0, "confidence": 0.62}]
    }
  ]
}
```

- `detections` - every box the model returned at or above `CONF_THRESHOLD`, in image pixels.
- `width`, `height` - size of the image as the server decoded it; all boxes are in these pixels.
- `verdict` - `"detected"` (at least one strong cluster), `"possible"` (only weak clusters: look closer) or `"clear"`.
- `message` - the verdict in plain words: `Pollen detected: N sacs in M clusters (most confident X%)`, `Possible pollen, look closer: N spots marked` or `No pollen sacs found`.
- `groups` - the clusters: outline box, `count` (distinct sacs), `top_confidence`, `strong` (this cluster alone means "detected") and `members` (the sacs counted, most confident first). Boxes in `detections` that belong to no group were either duplicates or too weak to report.

Each `/ws` reply is judged on that frame alone; the camera page additionally waits for a cluster to appear in several frames before announcing it in live mode.

Errors: `POST /frame` answers `400` when the upload is not an image and `413` when it is over 25 MB or over 40 megapixels (`MAX_UPLOAD_MB`, `MAX_MEGAPIXELS`), each with a JSON `detail` text. Over `/ws` a bad frame gets `{"error": "...", "detections": []}` and the connection stays open.

`GET /health` returns, for example (`model_path` is an absolute path by default):

```json
{"status": "ok", "version": "1.1.0", "model_path": "models/pollen_yolo11s_1280.pt", "model_loaded": true,
 "image_size": 1280, "device": "0", "conf_threshold": 0.2, "max_upload_bytes": 26214400, "max_pixels": 40000000}
```

### Environment variables

- `MODEL_PATH` - path to the YOLO11 `.pt` weights (default `models/pollen_yolo11s_1280.pt`, included in this repository).
- `IMAGE_SIZE` - tile size in pixels (default `1280`, what the model was trained at). Larger photos are checked in overlapping tiles of this size.
- `DEVICE` - `0` for the first GPU, `cpu` for the processor (default: GPU when available).
- `CONF_THRESHOLD` - lowest confidence the server returns (default `0.2`; boxes under 0.35 only count beside a cluster of two or more).
- `MAX_UPLOAD_MB`, `MAX_MEGAPIXELS` - largest upload accepted (default `25` and `40`).
- `HOST` and `PORT` - server network settings (default `0.0.0.0` and `8000`).

### Streaming from a phone or another program

Any program that can send HTTP POST or WebSocket messages can stream frames. For example, in Python:

```python
import cv2
import requests

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    _, data = cv2.imencode('.jpg', frame)
    r = requests.post('http://<server-ip>:8000/frame', files={'file': ('frame.jpg', data.tobytes(), 'image/jpeg')})
    print(r.json()["message"])
```

Replace `<server-ip>` with the address of the machine running the server.

## Browser demo (no server)

`demo/` is a page that runs the detector inside the visitor's web browser with ONNX Runtime Web 1.31.1 (MIT), a copy of which is in `demo/vendor/`, so the page loads nothing from any other site. It uses WebGPU when available and WebAssembly otherwise. Photos never leave the device. The folder has to be served over http(s):

```bash
python -m http.server 8766 --directory demo
```

Then open http://localhost:8766. To rebuild the ONNX file after retraining (needs `pip install onnx onnxslim`):

```bash
python -c "from ultralytics import YOLO; YOLO('models/pollen_yolo11s_1280.pt').export(format='onnx', imgsz=1280, opset=17, device='cpu')"
```

and move the resulting `.onnx` file to `demo/pollen.onnx`. Then update `MODEL_URL` (its `?v=` value), `MODEL_BYTES` and `MODEL_ID` in `demo/src/classic.html` and run `python scripts/build_test_site.py`, so returning visitors do not keep the old cached model. `demo/index.html` is built from the files in `demo/src/`: edit those, not the built page. `demo/v1/` and `demo/v2/` are earlier designs kept for reference.

## Trained models

| File | What it is |
|---|---|
| `models/pollen_yolo11s_1280.pt` | Main model, December 2026 retrain. Adds reviewed web photos of cannabis and many more look-alike plants. Used by the server, the scanners and the demo. |
| `models/pollen_yolo11s_1280_v1.pt` | The first main model, kept for comparison. |
| `models/pollen_yolo11s_1280_far.pt` | Earlier variant that finds more small and distant sacs but raises many more false alarms on other plants. The main model was fine-tuned from it. |
| `demo/pollen.onnx` | The main model exported to ONNX for the browser demo. |

Load a `.pt` file with Ultralytics:

```python
from ultralytics import YOLO
model = YOLO("models/pollen_yolo11s_1280.pt")
results = model.predict("photo.jpg", imgsz=1280, conf=0.35)
```

This runs on the whole photo without the tiling and the cluster rules. Use the server or `scripts/scan_folder.py` for those.

### Training

The main model was trained for 30 epochs with this command, which needs a GPU and the training photos:

```bash
python scripts/train.py --model models/pollen_yolo11s_1280_far.pt --dataset "pollen detection v6" --data data_v6_tiled.yaml --name yolo11s_1280_v8 --imgsz 1280 --batch 8 --epochs 30 --patience 15
```

### Dataset

The base dataset is [male-cannabis-detection](https://universe.roboflow.com/male-and-female-cannabis-plants/male-cannabis-detection) on Roboflow.

## Licence

The code and trained models in this repository are released under the [GNU AGPL-3.0](LICENSE), the licence of Ultralytics YOLO.

The training data has its own licences. The Roboflow dataset is CC BY 4.0. The Thai cannabis photos are CC BY 4.0 (Chumchu and Patil, 2024, https://doi.org/10.17632/rd8c7fjrs8.3). The web photos of cannabis and look-alike plants come mainly from iNaturalist under various Creative Commons licences, many of them non-commercial (CC BY-NC). The source, author and licence of each are listed in the `sources.csv` files.

## Running the tests

The tests in `tests/` check the grouping rules, the scoring, the server's API, the folder and video scanners, and that the two web pages apply the same rules as the Python code. They use a stand-in detector, so they need no GPU, no PyTorch and no trained model.

```bash
pip install -r requirements-test.txt
python tests/run_all.py
```

`run_all.py` runs every `tests/test_*.py` and prints one `PASS`, `FAIL` or `SKIP` line per file; it exits with a non-zero code if any file fails. Add part of a file name to run only some of them, e.g. `python tests/run_all.py grouping`. Each file can also be run on its own: `python tests/test_grouping.py`.

`tests/test_rules_parity.py` needs [Node.js](https://nodejs.org) (`node` on PATH) and is skipped without it. A test file that cannot run because something it needs is missing exits with code 77, which `run_all.py` reports as `SKIP` rather than as a failure.

The same tests run on GitHub for every push and pull request to `main` (`.github/workflows/tests.yml`).
