import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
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
LOCAL_YOLO_DIR = REPO_DIR / "yolov5"

# --- Configuration (override with environment variables) ---
MODEL_PATH = os.getenv("MODEL_PATH", str(LOCAL_YOLO_DIR / "runs" / "train" / "exp5" / "weights" / "best.pt"))
YOLO_REPO = os.getenv("YOLO_REPO") or (
    str(LOCAL_YOLO_DIR) if (LOCAL_YOLO_DIR / "hubconf.py").exists() else "ultralytics/yolov5"
)
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.1"))

# --- Load YOLOv5 Model ---
if not Path(MODEL_PATH).is_file():
    raise SystemExit(f"Model weights not found: {MODEL_PATH} (set MODEL_PATH to your .pt file)")

source = "local" if Path(YOLO_REPO).is_dir() else "github"
print(f"🔧 Loading custom YOLOv5 model from: {MODEL_PATH} (code: {YOLO_REPO}, {source})")
model = torch.hub.load(YOLO_REPO, "custom", path=MODEL_PATH, source=source)
model.conf = CONF_THRESHOLD

# The model is shared between requests; run one inference at a time.
model_lock = threading.Lock()

# --- Log model info ---
if model.names:
    print(f"✅ Model loaded successfully with {len(model.names)} class(es):")
    for i, name in model.names.items():
        print(f"  - {i}: {name}")
else:
    print("⚠️ Warning: No class names found in model.")

print(f"🔍 Minimum confidence threshold for detections: {model.conf:.2f}")

# --- Initialize FastAPI ---
app = FastAPI(title="YOLOv5 Detection Server")

# --- Serve index.html ---
@app.get("/", response_class=HTMLResponse)
def root():
    return (SERVER_DIR / "index.html").read_text(encoding="utf-8")

# --- Detection Helpers ---
def decode_image(data: bytes):
    """Decode JPEG/PNG bytes to an RGB array, or return None if the bytes aren't an image."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    # OpenCV decodes to BGR; YOLOv5 hub models expect RGB.
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def detect(image: np.ndarray):
    with model_lock:
        results = model(image)
    return results.pandas().xyxy[0].to_dict(orient="records")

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
