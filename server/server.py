import os
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
import uvicorn
import cv2
import numpy as np
import torch

# Load YOLOv5 model at startup
MODEL_REPO = os.getenv("YOLO_REPO", "ultralytics/yolov5")
MODEL_NAME = os.getenv("YOLO_MODEL", "yolov5s")
MODEL_PATH = os.getenv("MODEL_PATH")  # optional path to custom weights

if MODEL_PATH:
    model = torch.hub.load(MODEL_REPO, 'custom', path=MODEL_PATH)
else:
    model = torch.hub.load(MODEL_REPO, MODEL_NAME, pretrained=True)

app = FastAPI(title="YOLOv5 Detection Server")

# Helper to run inference and return result dict

def detect(image: np.ndarray):
    results = model(image)
    return results.pandas().xyxy[0].to_dict(orient="records")


@app.post("/frame")
async def detect_frame(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    detections = detect(img)
    return {"detections": detections}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            detections = detect(img)
            await websocket.send_json({"detections": detections})
    except WebSocketDisconnect:
        pass


def main():
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server.server:app", host=host, port=port)


if __name__ == "__main__":
    main()
