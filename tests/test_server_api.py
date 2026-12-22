"""Tests for the HTTP / WebSocket API in server/server.py, with a fake detector.

No GPU, no torch and no model weights are needed. Run:  python tests/test_server_api.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
import server  # noqa: E402

# Importing the server must not pull in the model stack.
assert "torch" not in sys.modules and "ultralytics" not in sys.modules, "server import loaded torch"

seen = []          # shapes of the images the fake detector was given
fake_boxes = []    # what the fake detector returns: (xmin, ymin, xmax, ymax, confidence)


def fake_detector(image):
    seen.append(image.shape)
    return [{"xmin": float(a), "ymin": float(b), "xmax": float(c), "ymax": float(d),
             "confidence": conf, "class": 0, "name": "pollen-sac"} for a, b, c, d, conf in fake_boxes]


server.set_detector(fake_detector)
client = TestClient(server.app)


def use(*boxes):
    fake_boxes[:] = boxes
    seen.clear()


def box(x, y, conf, s=10):
    return (x, y, x + s, y + s, conf)


def image_bytes(w=64, h=48, ext=".jpg"):
    ok, data = cv2.imencode(ext, np.full((h, w, 3), 127, np.uint8))
    assert ok
    return data.tobytes()


def post(data, name="photo.jpg", mime="image/jpeg"):
    return client.post("/frame", files={"file": (name, data, mime)})


# ---------- /health and / ----------
def test_health_reports_config_without_running_the_model():
    use(box(0, 0, 0.9))
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["version"] == server.SERVER_VERSION
    assert j["model_path"] == server.MODEL_PATH
    assert j["image_size"] == server.IMAGE_SIZE
    assert j["conf_threshold"] == server.CONF_THRESHOLD
    assert isinstance(j["device"], str) and j["device"]
    assert j["model_loaded"] is True
    assert seen == []                                   # the detector was not called


def test_health_says_when_no_model_is_loaded():
    server.set_detector(None)
    try:
        assert client.get("/health").json()["model_loaded"] is False
    finally:
        server.set_detector(fake_detector)


def test_page_is_served():
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()


# ---------- POST /frame ----------
def test_frame_clear():
    use()
    r = post(image_bytes(64, 48))
    assert r.status_code == 200
    j = r.json()
    assert j["detections"] == [] and j["groups"] == []
    assert j["verdict"] == "clear" and j["message"] == "No pollen sacs found"
    assert (j["width"], j["height"]) == (64, 48)
    assert seen == [(48, 64, 3)]


def test_frame_keeps_the_old_detections_field_unchanged():
    use(box(0, 0, 0.7), box(300, 300, 0.25))
    j = post(image_bytes()).json()
    assert j["detections"] == [
        {"xmin": 0.0, "ymin": 0.0, "xmax": 10.0, "ymax": 10.0, "confidence": 0.7, "class": 0, "name": "pollen-sac"},
        {"xmin": 300.0, "ymin": 300.0, "xmax": 310.0, "ymax": 310.0, "confidence": 0.25, "class": 0, "name": "pollen-sac"},
    ]                                                   # every raw box, including ones no group uses


def test_frame_detected_one_cluster():
    use(box(0, 0, 0.4), box(25, 0, 0.62), box(50, 0, 0.25))
    j = post(image_bytes()).json()
    assert j["verdict"] == "detected"
    assert j["message"] == "Pollen detected: 3 sacs in 1 cluster (most confident 62%)"
    assert len(j["groups"]) == 1
    g = j["groups"][0]
    assert (g["xmin"], g["ymin"], g["xmax"], g["ymax"]) == (0, 0, 60, 10)
    assert g["count"] == 3 and g["strong"] is True and abs(g["top_confidence"] - 0.62) < 1e-9
    assert [m["confidence"] for m in g["members"]] == [0.62, 0.4, 0.25]   # most confident first
    assert g["members"][0] == {"xmin": 25.0, "ymin": 0.0, "xmax": 35.0, "ymax": 10.0, "confidence": 0.62}


def test_frame_detected_single_confident_sac():
    use(box(0, 0, 0.9))
    j = post(image_bytes()).json()
    assert j["verdict"] == "detected"
    assert j["message"] == "Pollen detected: 1 sac in 1 cluster (most confident 90%)"


def test_frame_detected_message_counts_only_strong_clusters():
    # Two strong clusters (3 sacs, and 1 sac at 0.8) plus a lone 0.55 "possible" spot.
    use(box(0, 0, 0.4), box(25, 0, 0.4), box(50, 0, 0.4), box(500, 500, 0.8), box(1000, 0, 0.55))
    j = post(image_bytes()).json()
    assert j["verdict"] == "detected" and len(j["groups"]) == 3
    assert [g["strong"] for g in j["groups"]] == [True, True, False]
    assert j["message"] == "Pollen detected: 4 sacs in 2 clusters (most confident 80%)"


def test_frame_possible():
    use(box(0, 0, 0.55))
    j = post(image_bytes()).json()
    assert j["verdict"] == "possible" and j["message"] == "Possible pollen, look closer: 1 spot marked"
    assert j["groups"][0]["strong"] is False and j["groups"][0]["count"] == 1
    use(box(0, 0, 0.55), box(500, 500, 0.4), box(525, 500, 0.4))
    j = post(image_bytes()).json()
    assert j["verdict"] == "possible" and j["message"] == "Possible pollen, look closer: 2 spots marked"


def test_frame_weak_boxes_alone_are_clear_but_still_listed():
    use(box(0, 0, 0.45), box(300, 300, 0.3))
    j = post(image_bytes()).json()
    assert j["verdict"] == "clear" and j["groups"] == [] and len(j["detections"]) == 2


def test_percent_rounds_like_the_page():
    assert server._percent(0.625) == 63 and server._percent(0.604) == 60 and server._percent(0.995) == 100


def test_frame_accepts_png():
    use()
    r = post(image_bytes(30, 20, ".png"), "photo.png", "image/png")
    assert r.status_code == 200 and (r.json()["width"], r.json()["height"]) == (30, 20)


# ---------- POST /frame: bad uploads ----------
def test_frame_rejects_non_image():
    use(box(0, 0, 0.9))
    for data, name, mime in [(b"hello, not an image", "notes.txt", "text/plain"),
                             (b"\xff\xd8\xff\xe0" + b"\x00" * 200, "broken.jpg", "image/jpeg"),
                             (b"", "empty.jpg", "image/jpeg")]:
        r = post(data, name, mime)
        assert r.status_code == 400, (name, r.status_code)
        assert r.json()["detail"] == "Could not decode image"
    assert seen == []


def test_frame_rejects_missing_file():
    assert client.post("/frame").status_code == 422


def test_frame_rejects_too_many_pixels():
    use(box(0, 0, 0.9))
    old = server.MAX_PIXELS
    server.MAX_PIXELS = 1000
    try:
        r = post(image_bytes(64, 48))                   # 3072 pixels
        assert r.status_code == 413 and "64 x 48" in r.json()["detail"]
        assert post(image_bytes(40, 25)).status_code == 200   # exactly at the limit
    finally:
        server.MAX_PIXELS = old
    assert seen == [(25, 40, 3)]


def test_default_limits_are_40_megapixels_and_25_mb():
    assert server.MAX_PIXELS == 40_000_000 and server.MAX_UPLOAD_BYTES == 25 * 1024 * 1024


def test_frame_rejects_a_real_image_over_40_megapixels():
    use()
    ok, data = cv2.imencode(".png", np.zeros((5001, 8000), np.uint8))   # 40.008 MP, small file
    assert ok
    r = post(data.tobytes(), "huge.png", "image/png")
    assert r.status_code == 413 and "8000 x 5001" in r.json()["detail"]
    assert seen == []


def test_frame_rejects_too_many_bytes():
    use(box(0, 0, 0.9))
    data = image_bytes()
    old = server.MAX_UPLOAD_BYTES
    server.MAX_UPLOAD_BYTES = len(data) - 1
    try:
        r = post(data)
        assert r.status_code == 413 and "File too large" in r.json()["detail"]
        server.MAX_UPLOAD_BYTES = len(data)
        assert post(data).status_code == 200
    finally:
        server.MAX_UPLOAD_BYTES = old


# ---------- WebSocket /ws ----------
def test_ws_returns_grouped_result():
    use(box(0, 0, 0.4), box(25, 0, 0.4), box(0, 25, 0.4))
    with client.websocket_connect("/ws") as ws:
        ws.send_bytes(image_bytes())
        j = ws.receive_json()
    assert "error" not in j                             # the page treats any "error" as a failed frame
    assert len(j["detections"]) == 3 and j["verdict"] == "detected"
    assert j["message"] == "Pollen detected: 3 sacs in 1 cluster (most confident 40%)"
    assert j["groups"][0]["count"] == 3


def test_ws_bad_frame_gets_an_error_and_the_connection_keeps_working():
    use(box(0, 0, 0.9))
    with client.websocket_connect("/ws") as ws:
        ws.send_bytes(b"not an image")
        assert ws.receive_json() == {"error": "Could not decode image", "detections": []}
        ws.send_bytes(b"")
        assert ws.receive_json() == {"error": "Could not decode image", "detections": []}
        ws.send_text("hello")
        j = ws.receive_json()
        assert j["error"] and j["detections"] == []
        old = server.MAX_PIXELS
        server.MAX_PIXELS = 1000
        try:
            ws.send_bytes(image_bytes(64, 48))
            j = ws.receive_json()
        finally:
            server.MAX_PIXELS = old
        assert "too large" in j["error"] and j["detections"] == []
        assert seen == []
        ws.send_bytes(image_bytes())                    # still usable after four bad frames
        j = ws.receive_json()
        assert "error" not in j and j["verdict"] == "detected" and len(j["detections"]) == 1


def test_ws_detector_failure_gets_an_error_and_the_connection_keeps_working():
    def broken(image):
        raise RuntimeError("boom")

    use(box(0, 0, 0.9))
    with client.websocket_connect("/ws") as ws:
        server.set_detector(broken)
        try:
            ws.send_bytes(image_bytes())
            assert ws.receive_json() == {"error": "Detection failed", "detections": []}
        finally:
            server.set_detector(fake_detector)
        ws.send_bytes(image_bytes())
        assert ws.receive_json()["verdict"] == "detected"


def test_no_model_stack_was_loaded():
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
