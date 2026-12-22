import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
from ultralytics import YOLO

from tiling import detect_tiled
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

# Windows consoles and log files may not be UTF-8; don't crash on the emoji in log lines.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

# --- Paths (relative to the repo, so this runs on any machine) ---
SERVER_DIR = Path(__file__).resolve().parent
REPO_DIR = SERVER_DIR.parent
# --- Configuration (override with environment variables) ---
MODEL_PATH = os.getenv("MODEL_PATH", str(REPO_DIR / "models" / "pollen_yolo11s_1280.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.2"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "1280"))
DEVICE = os.getenv("DEVICE") or (0 if torch.cuda.is_available() else "cpu")

# --- Load YOLO11 model (Ultralytics) ---
if not Path(MODEL_PATH).is_file():
    raise SystemExit(f"Model weights not found: {MODEL_PATH} (set MODEL_PATH to your .pt file)")

print(f"🔧 Loading YOLO model from: {MODEL_PATH} (device: {DEVICE})")
model = YOLO(MODEL_PATH)

# The first detection is slow while the GPU warms up; do it now so the first real photo is fast.
model.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), imgsz=IMAGE_SIZE, device=DEVICE, verbose=False)

# The model is shared between requests; run one inference at a time.
model_lock = threading.Lock()

print(f"✅ Model loaded with {len(model.names)} class(es): {', '.join(model.names.values())}")
print(f"🔍 Minimum confidence for detections: {CONF_THRESHOLD:.2f}, image size: {IMAGE_SIZE}")

# --- Initialize FastAPI ---
app = FastAPI(title="Pollen Detection Server")

# --- Serve index.html ---
@app.get("/", response_class=HTMLResponse)
def root():
    return (SERVER_DIR / "index.html").read_text(encoding="utf-8")

# --- Detection Helpers ---
def decode_image(data: bytes):
    """Decode JPEG/PNG bytes to a BGR array, or return None if the bytes aren't an image."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    # OpenCV decodes to BGR, which is what Ultralytics expects for arrays.
    return img

def detect(image: np.ndarray):
    # Photos larger than IMAGE_SIZE are checked tile by tile so small, distant sacs keep their detail.
    with model_lock:
        boxes, confs, classes = detect_tiled(model, image, tile=IMAGE_SIZE, conf=CONF_THRESHOLD, device=DEVICE)
    # Same fields the YOLOv5 version returned, so the web page does not change.
    return [
        {"xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2, "confidence": conf, "class": cls, "name": model.names[cls]}
        for (x1, y1, x2, y2), conf, cls in zip(boxes, confs, classes)
    ]

# --- Image Upload Endpoint ---
@app.post("/frame")
async def detect_frame(file: UploadFile = File(...)):
    img = decode_image(await file.read())
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    detections = await run_in_threadpool(detect, img)
    return {"detections": detections}

# --- WebSocket Streaming Endpoint ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            img = decode_image(await websocket.receive_bytes())
            if img is None:
                await websocket.send_json({"error": "Could not decode image", "detections": []})
                continue
            detections = await run_in_threadpool(detect, img)
            await websocket.send_json({"detections": detections})
    except WebSocketDisconnect:
        pass

# --- Server Entrypoint ---
def main():
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()
