# Scouting AI Model

This repository contains scripts for running a YOLOv5 model and tools for collecting pollen detection data. A lightweight API server is provided to run inference on image frames.

## Installing Dependencies

```bash
pip install -r requirements.txt
```

## Running the Detection Server

The server loads a YOLOv5 model at startup and exposes three endpoints:

- `GET /` - the camera page (`server/index.html`).
- `POST /frame` - upload an image file and receive detections in JSON.
- `WebSocket /ws` - stream image bytes to receive JSON detections for each frame.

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
| `models/pollen_yolo11s_1280.pt` | Main model (YOLO11s, 1280 px tiles). Trained with look-alike plants as negatives, so it rarely fires on other plants. Used by the server and the demo. |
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
