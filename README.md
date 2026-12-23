# Scouting AI Model

This repository contains scripts for running a YOLOv5 model and tools for collecting pollen detection data. A lightweight API server is provided to run inference on image frames.

## Installing Dependencies

```bash
pip install -r requirements.txt
```

## Running the Detection Server

The server loads a YOLO11 model at startup and exposes four endpoints:

- `GET /` - the camera page (`server/index.html`).
- `POST /frame` - upload an image file (multipart field `file`) and receive the result in JSON.
- `WebSocket /ws` - send image bytes as binary messages and receive one JSON result per frame.
- `GET /health` - what the server is running, without running the model.

### Result format

`POST /frame` and each `/ws` reply return the raw boxes plus the same grouping and verdict the
camera page shows for a photo (the rules are in `server/grouping.py`):

```json
{
  "detections": [
    {"xmin": 25.0, "ymin": 0.0, "xmax": 35.0, "ymax": 10.0, "confidence": 0.62, "class": 0, "name": "pollen-sac"}
  ],
  "width": 4032,
  "height": 3024,
  "verdict": "detected",
  "message": "Pollen detected: 3 sacs in 1 cluster (most confident 62%)",
  "groups": [
    {
      "xmin": 0.0, "ymin": 0.0, "xmax": 60.0, "ymax": 10.0,
      "count": 3, "top_confidence": 0.62, "strong": true,
      "members": [{"xmin": 25.0, "ymin": 0.0, "xmax": 35.0, "ymax": 10.0, "confidence": 0.62}]
    }
  ]
}
```

- `detections` - every box the model returned at or above `CONF_THRESHOLD`, in image pixels (unchanged from earlier versions).
- `width`, `height` - size of the image as the server decoded it; all boxes are in these pixels.
- `verdict` - `"detected"` (at least one strong cluster), `"possible"` (only weak clusters: look closer) or `"clear"`.
- `message` - the verdict in plain words: `Pollen detected: N sacs in M clusters (most confident X%)`, `Possible pollen, look closer: N spots marked` or `No pollen sacs found`.
- `groups` - the clusters: outline box, `count` (distinct sacs), `top_confidence`, `strong` (this cluster alone means "detected") and `members` (the sacs counted, most confident first). Boxes in `detections` that belong to no group were judged too weak to report.

Each `/ws` reply is judged on that frame alone; the camera page additionally waits for a
cluster to appear in several frames before announcing it in live mode.

Errors: `POST /frame` answers `400` when the upload is not an image, `413` when it is over
25 MB or over 40 megapixels (`MAX_UPLOAD_MB`, `MAX_MEGAPIXELS`), each with a JSON `detail`
text. Over `/ws` a bad frame gets `{"error": "...", "detections": []}` and the connection
stays open.

`GET /health` returns:

```json
{"status": "ok", "version": "1.1.0", "model_path": "models/pollen_yolo11s_1280.pt", "model_loaded": true,
 "image_size": 1280, "device": "0", "conf_threshold": 0.2, "max_upload_bytes": 26214400, "max_pixels": 40000000}
```

The API tests use a stand-in detector, so they need no GPU or model file:

```bash
.venv-rocm\Scripts\python.exe tests/test_server_api.py
```

Start the server from the repository root with either:

```bash
python -m server.server
.venv-rocm\Scripts\python.exe server/server.py
```

Environment variables can be used to customise the model:

- `MODEL_PATH` - path to the YOLO11 `.pt` weights (default `models/pollen_yolo11s_1280.pt`, included in this repository).
- `IMAGE_SIZE` - tile size in pixels (default `1280`, what the model was trained at). Larger photos are checked in overlapping tiles of this size so small sacs keep their detail.
- `DEVICE` - `0` for the GPU, `cpu` for the processor (default: GPU when available).
- `CONF_THRESHOLD` - lowest confidence the server returns (default `0.2`; the page only shows boxes under 0.35 when they sit beside a confirmed cluster).
- `MAX_UPLOAD_MB`, `MAX_MEGAPIXELS` - largest upload accepted (default `25` and `40`).
- `HOST` and `PORT` - server network settings (default `0.0.0.0:8000`).

## Downloading the Dataset

`scripts/something.py` downloads the dataset from Roboflow. It reads your API key from the `ROBOFLOW_API_KEY` environment variable; never commit the key itself.

## Streaming From a Phone

Any app capable of sending HTTP POST or WebSocket messages can stream camera frames. A simple option is to use a small Python script on the phone (via apps like [Pydroid](https://play.google.com/store/apps/details?id=ru.iiec.pydroid3)) or a mobile WebSocket client.

Example Python snippet:

```python
import cv2
import requests

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    _, data = cv2.imencode('.jpg', frame)
    r = requests.post('http://<server-ip>:8000/frame', files={'file': ('frame.jpg', data.tobytes(), 'image/jpeg')})
    print(r.json())
```

Replace `<server-ip>` with the address of the machine running the server. The same idea can be applied in a mobile app or through tools such as "HTTP Request Shortcuts".

## Browser demo (no server)

`demo/` is a self-contained page that runs the detector inside the visitor's web browser
(ONNX Runtime Web; it uses the device's graphics chip when available). Photos never leave the device.
It needs `demo/index.html` and `demo/pollen.onnx` served from the same folder over http(s):

```
.venv-rocm\Scripts\python.exe -m http.server 8766 --directory demo
```

then open http://localhost:8766. To rebuild `pollen.onnx` after retraining:

```
.venv-rocm\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('models/pollen_yolo11s_1280.pt').export(format='onnx', imgsz=1280, opset=17, device='cpu')"
```

and move the resulting `.onnx` file to `demo/pollen.onnx`.

## Trained models

The trained models are in this repository for anyone to use:

| File | What it is |
|---|---|
| `models/pollen_yolo11s_1280.pt` | Main model (YOLO11s, 1280 px tiles), December 2026 retrain: adds reviewed web photos of male plants and many more look-alike plants. Finds sacs on more photos and raises far fewer false alarms than the first version. Used by the server, the scanners and the demo. |
| `models/pollen_yolo11s_1280_v1.pt` | The first main model, kept for comparison. |
| `models/pollen_yolo11s_1280_far.pt` | Earlier variant that finds more small / far-away sacs but raises many more false alarms on other plants. |
| `demo/pollen.onnx` | The main model exported to ONNX for the browser demo. |

Load a `.pt` file with Ultralytics:

```python
from ultralytics import YOLO
model = YOLO("models/pollen_yolo11s_1280.pt")
results = model.predict("photo.jpg", imgsz=1280, conf=0.35)
```

The models were trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed AGPL-3.0; the training data comes from a Roboflow dataset licensed CC BY 4.0.

## Licence

The code and trained models in this repository are released under the [GNU AGPL-3.0](LICENSE). The dataset labels come from a Roboflow dataset licensed CC BY 4.0.

## Running the tests

The tests in `tests/` check the grouping rules, the scoring, the server's API, the folder and video scanners, and that the two web pages apply the same rules as the Python code. They use a stand-in detector, so they need no GPU, no PyTorch and no trained model.

```
pip install -r requirements-test.txt
python tests/run_all.py
```

On the development machine, where the packages are already installed: `.venv-rocm\Scripts\python.exe tests\run_all.py`.

`run_all.py` runs every `tests/test_*.py` and prints one `PASS`, `FAIL` or `SKIP` line per file; it exits with a non-zero code if any file fails. Add part of a file name to run only some of them, e.g. `python tests/run_all.py grouping`. Each file can also be run on its own: `python tests/test_grouping.py`.

`tests/test_rules_parity.py` needs [Node.js](https://nodejs.org) (`node` on PATH) and is skipped without it. A test file that cannot run because something it needs is missing exits with code 77, which `run_all.py` reports as `SKIP` rather than as a failure.

The same tests run automatically on GitHub for every push and pull request to `main` (`.github/workflows/tests.yml`).
