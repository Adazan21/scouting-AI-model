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
python server/server.py
```

Environment variables can be used to customise the model:

- `MODEL_PATH` - path to the `.pt` weights (default `yolov5/runs/train/exp5/weights/best.pt`).
- `YOLO_REPO` - YOLOv5 code to load the model with: a local folder or a GitHub repo name. Defaults to the local `yolov5/` folder, falling back to `ultralytics/yolov5`.
- `CONF_THRESHOLD` - minimum detection confidence (default `0.1`).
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
