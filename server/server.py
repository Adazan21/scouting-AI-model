import io
import math
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

# torch, ultralytics and the tiling helper are imported in load_model(), not here, so this
# module can be imported (and its endpoints tested with a stand-in detector) without a GPU.

# Windows consoles and log files may not be UTF-8; don't crash on the emoji in log lines.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

# --- Paths (relative to the repo, so this runs on any machine) ---
SERVER_DIR = Path(__file__).resolve().parent
REPO_DIR = SERVER_DIR.parent
if str(SERVER_DIR) not in sys.path:  # so `grouping` and `tiling` import however the server is started
    sys.path.insert(0, str(SERVER_DIR))

from grouping import photo_verdict  # noqa: E402  (pure Python, no torch)

SERVER_VERSION = "1.1.0"

# --- Configuration (override with environment variables) ---
MODEL_PATH = os.getenv("MODEL_PATH", str(REPO_DIR / "models" / "pollen_yolo11s_1280.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.2"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "1280"))
DEVICE = os.getenv("DEVICE") or None  # None: decided when the model loads (GPU when available)

# --- Upload limits ---
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
MAX_PIXELS = int(os.getenv("MAX_MEGAPIXELS", "40")) * 1_000_000

# --- The detector ---
# A function taking a BGR image array and returning a list of
# {"xmin", "ymin", "xmax", "ymax", "confidence", "class", "name"} dicts.
# load_model() installs the real YOLO one; tests install a fake with set_detector().
_detector = None


def set_detector(fn):
    """Use `fn(image) -> list of detection dicts` instead of the YOLO model (None to clear)."""
    global _detector
    _detector = fn


def load_model():
    """Load the YOLO11 weights and install the real detector. Slow; needs torch."""
    global DEVICE
    import torch
    from ultralytics import YOLO

    from tiling import detect_tiled

    if not Path(MODEL_PATH).is_file():
        raise SystemExit(f"Model weights not found: {MODEL_PATH} (set MODEL_PATH to your .pt file)")
    if DEVICE is None:
        DEVICE = 0 if torch.cuda.is_available() else "cpu"

    print(f"🔧 Loading YOLO model from: {MODEL_PATH} (device: {DEVICE})")
    model = YOLO(MODEL_PATH)

    # The first detection is slow while the GPU warms up; do it now so the first real photo is fast.
    model.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), imgsz=IMAGE_SIZE, device=DEVICE, verbose=False)

    # The model is shared between requests; run one inference at a time.
    model_lock = threading.Lock()

    def yolo_detect(image: np.ndarray):
        # Photos larger than IMAGE_SIZE are checked tile by tile so small, distant sacs keep their detail.
        with model_lock:
            boxes, confs, classes = detect_tiled(model, image, tile=IMAGE_SIZE, conf=CONF_THRESHOLD, device=DEVICE)
        # Same fields the YOLOv5 version returned, so the web page does not change.
        return [
            {"xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2, "confidence": conf, "class": cls, "name": model.names[cls]}
            for (x1, y1, x2, y2), conf, cls in zip(boxes, confs, classes)
        ]

    set_detector(yolo_detect)
    print(f"✅ Model loaded with {len(model.names)} class(es): {', '.join(model.names.values())}")
    print(f"🔍 Minimum confidence for detections: {CONF_THRESHOLD:.2f}, image size: {IMAGE_SIZE}")


def detect(image: np.ndarray):
    if _detector is None:
        raise RuntimeError("Model not loaded")
    return _detector(image)


# --- Initialize FastAPI ---
@asynccontextmanager
async def lifespan(app):
    if _detector is None:  # already set when started through main() or by a test
        load_model()
    yield


app = FastAPI(title="Pollen Detection Server", version=SERVER_VERSION, lifespan=lifespan)


# --- Serve index.html ---
@app.get("/", response_class=HTMLResponse)
def root():
    return (SERVER_DIR / "index.html").read_text(encoding="utf-8")


# --- Health check (never runs the model) ---
@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": SERVER_VERSION,
        "model_path": MODEL_PATH,
        "model_loaded": _detector is not None,
        "image_size": IMAGE_SIZE,
        "device": "auto" if DEVICE is None else str(DEVICE),
        "conf_threshold": CONF_THRESHOLD,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_pixels": MAX_PIXELS,
    }


# --- Detection Helpers ---
class BadImage(Exception):
    """The upload cannot be checked; `status` is the HTTP status to answer with."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _too_many_pixels(w, h):
    return BadImage(413, f"Image too large: {w} x {h} pixels (limit {MAX_PIXELS // 1_000_000} megapixels)")


def _header_size(data: bytes):
    """Read (width, height) from the file header without decoding the pixels; None if unknown."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Image.DecompressionBombError:
        raise BadImage(413, f"Image too large (limit {MAX_PIXELS // 1_000_000} megapixels)")
    except Exception:
        return None


def decode_image(data: bytes):
    """Decode JPEG/PNG bytes to a BGR array, or return None if the bytes aren't an image."""
    if not data:
        return None
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    # OpenCV decodes to BGR, which is what Ultralytics expects for arrays.
    return img


def load_image(data: bytes):
    """Decode an upload, raising BadImage (4xx) for anything that is not a reasonably sized image."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise BadImage(413, f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)")
    size = _header_size(data)  # checked before decoding, so a huge image never reaches memory
    if size and size[0] * size[1] > MAX_PIXELS:
        raise _too_many_pixels(*size)
    img = decode_image(data)
    if img is None:
        raise BadImage(400, "Could not decode image")
    h, w = img.shape[:2]
    if w * h > MAX_PIXELS:
        raise _too_many_pixels(w, h)
    return img


def _plural(k, word):
    return f"{k} {word}{'' if k == 1 else 's'}"


def _percent(conf):
    return int(math.floor(conf * 100 + 0.5))  # rounds like the page's Math.round


def summarize(detections):
    """Group the raw boxes and word the verdict exactly as the web page does for a photo."""
    boxes = [(d["xmin"], d["ymin"], d["xmax"], d["ymax"]) for d in detections]
    verdict, groups = photo_verdict(boxes, [d["confidence"] for d in detections])
    if verdict == "detected":
        strong = [g for g in groups if g["strong"]]
        message = (f"Pollen detected: {_plural(sum(g['count'] for g in strong), 'sac')} in "
                   f"{_plural(len(strong), 'cluster')} (most confident {_percent(max(g['top'] for g in strong))}%)")
    elif verdict == "possible":
        message = f"Possible pollen, look closer: {_plural(len(groups), 'spot')} marked"
    else:
        message = "No pollen sacs found"
    return {
        "verdict": verdict,
        "message": message,
        "groups": [
            {
                "xmin": g["xmin"], "ymin": g["ymin"], "xmax": g["xmax"], "ymax": g["ymax"],
                "count": g["count"],
                "top_confidence": g["top"],
                "strong": g["strong"],
                "members": [
                    {"xmin": boxes[i][0], "ymin": boxes[i][1], "xmax": boxes[i][2], "ymax": boxes[i][3],
                     "confidence": detections[i]["confidence"]}
                    for i in g["members"]
                ],
            }
            for g in groups
        ],
    }


def check_image(data: bytes):
    """Decode, detect and group. Runs in a worker thread. Raises BadImage for a bad upload."""
    img = load_image(data)
    detections = detect(img)
    h, w = img.shape[:2]
    # "detections" is unchanged from earlier versions; everything after it is new.
    return {"detections": detections, "width": w, "height": h, **summarize(detections)}


# --- Image Upload Endpoint ---
@app.post("/frame")
async def detect_frame(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD_BYTES + 1)  # never read more than the limit into memory
    try:
        return await run_in_threadpool(check_image, data)
    except BadImage as err:
        raise HTTPException(status_code=err.status, detail=err.detail)


# --- WebSocket Streaming Endpoint ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            # A bad frame gets an error reply and the connection stays open for the next one.
            if data is None:
                await websocket.send_json({"error": "Send the image as a binary message", "detections": []})
                continue
            try:
                result = await run_in_threadpool(check_image, data)
            except BadImage as err:
                result = {"error": err.detail, "detections": []}
            except Exception as err:  # a detector failure must not drop the stream
                print(f"Detection failed: {err!r}")
                result = {"error": "Detection failed", "detections": []}
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass


# --- Server Entrypoint ---
def main():
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    load_model()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
