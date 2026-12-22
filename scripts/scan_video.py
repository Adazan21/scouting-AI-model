"""Scan a video file for male cannabis pollen sacs and report where they were seen.

    python scripts/scan_video.py flight.mp4 --out runs/flight_scan

About three frames per second are checked (change with --every). Each checked frame is cut
into full-detail tiles (server/tiling.py), the boxes are grouped into clusters with the
product's rules (server/grouping.py), and a strong cluster only counts once it has been seen
in roughly the same place in 2 of the last 3 checked frames (a Python port of `trackLive`
in demo/index.html, with an allowance for camera motion). Confirmed frames close together
in time are merged into "sightings".

Written to the --out folder:
    sightings.csv         one row per sighting
    sighting_001.jpg ...  the best frame of each sighting, clusters outlined
    annotated.mp4         the checked frames with boxes, banner and timestamp (--no-video to skip)
    report.html           a self-contained page listing the sightings
    frames.csv            one row per checked frame (what the tool saw, for troubleshooting)

Only timestamps are reported; no attempt is made to read GPS from a video.

The pure logic (track_frame, SightingMerger, default_every, clock) needs neither a model nor
a GPU and is tested by tests/test_video_tracking.py.
"""
import argparse
import csv
import html
import math
import os
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_DIR / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from grouping import group_detections  # noqa: E402  (pure Python)

DEFAULT_WEIGHTS = REPO_DIR / "models" / "pollen_yolo11s_1280.pt"
GPU_LOCK_DIR = REPO_DIR / "runs" / "gpu.lock"
GPU_LOCK_OWNER = "scan-video"
TARGET_FPS = 3.0          # frames checked per second of video unless --every is given
CAUTION = ("This check can miss pollen sacs, and it can raise false alarms. "
           "Do not rely on it alone: walk the field and look at the plants yourself.")

# ---------------------------------------------------------------------------------------
# Pure logic: multi-frame confirmation and merging into sightings (no model, no OpenCV)
# ---------------------------------------------------------------------------------------
WINDOW, NEEDED, GRACE = 3, 2, 2   # same numbers as LIVE_WINDOW / LIVE_NEEDED / LIVE_GRACE on the page


def new_state():
    return {"tracks": []}


def _grow(g, long_side):
    # The camera moves between frames, so boxes are grown generously before comparing them:
    # by half the cluster's size, and never less than 5% of the frame.
    m = max(0.5 * max(g["xmax"] - g["xmin"], g["ymax"] - g["ymin"]), 0.05 * long_side)
    return (g["xmin"] - m, g["ymin"] - m, g["xmax"] + m, g["ymax"] + m)


def _touches(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _moved(g, dx, dy):
    if not dx and not dy:
        return g
    return {**g, "xmin": g["xmin"] + dx, "xmax": g["xmax"] + dx, "ymin": g["ymin"] + dy, "ymax": g["ymax"] + dy}


def track_frame(prev, groups, long_side, shift=(0.0, 0.0), t=0.0, reset=False):
    """One step of multi-frame confirmation. Port of trackLive in demo/index.html.

    prev      state from the previous checked frame (new_state() for the first)
    groups    this frame's clusters from grouping.group_detections
    long_side longer side of the frame in pixels
    shift     (dx, dy) in pixels: how far the picture content moved since the previous checked
              frame (camera motion). Followed clusters are moved by it before being compared.
    t         time of this frame in seconds (remembered as the moment a cluster was first seen)
    reset     True at a scene cut: nothing followed so far can be the same thing

    Returns (state, level, shown):
      level  "found" (a confirmed cluster), "confirming" (a strong cluster not yet confirmed),
             "possible" (only weak spots) or "clear"
      shown  what to draw: confirmed clusters with strong=True, everything else strong=False.
             Confirmed clusters also carry "seen" (False while held over a missed frame) and
             "first_t" (time the cluster was first seen).
    Nothing passed in is changed.
    """
    dx, dy = shift
    strong = [g for g in groups if g["strong"]]
    used = set()
    tracks = []
    for tr in ([] if reset else prev["tracks"]):
        last = _moved(tr["group"], dx, dy)
        box = _grow(last, long_side)
        i = next((k for k, g in enumerate(strong) if k not in used and _touches(box, _grow(g, long_side))), -1)
        seen = i >= 0
        if seen:
            used.add(i)
        hits = (tr["hits"] + [seen])[-WINDOW:]
        misses = 0 if seen else tr["misses"] + 1
        if misses >= GRACE:
            continue  # gone: stop following it
        tracks.append({
            "group": strong[i] if seen else last,   # a missed cluster keeps its last (moved) position
            "hits": hits, "misses": misses,
            "confirmed": tr["confirmed"] or sum(hits) >= NEEDED,
            "first_t": tr["first_t"],
        })
    for k, g in enumerate(strong):
        if k not in used:
            tracks.append({"group": g, "hits": [True], "misses": 0, "confirmed": False, "first_t": t})

    confirmed = [tr for tr in tracks if tr["confirmed"]]
    pending = [tr for tr in tracks if not tr["confirmed"] and tr["misses"] == 0]
    held = [_grow(tr["group"], long_side) for tr in confirmed if tr["misses"] > 0]
    weak = [g for g in groups if not g["strong"] and not any(_touches(h, _grow(g, long_side)) for h in held)]
    shown = ([{**tr["group"], "strong": True, "seen": tr["misses"] == 0, "first_t": tr["first_t"]} for tr in confirmed]
             + [{**tr["group"], "strong": False} for tr in pending]
             + [{**g, "strong": False} for g in weak])
    level = "found" if confirmed else "confirming" if pending else "possible" if weak else "clear"
    return {"tracks": tracks}, level, shown


def frame_record(index, t, shown):
    """Summarise a checked frame for SightingMerger, or None if no confirmed cluster is visible in it.

    A confirmed cluster that is only being held over a missed frame does not count: a sighting
    ends at the last frame in which the cluster was actually seen.
    """
    seen = [g for g in shown if g["strong"] and g.get("seen", True)]
    if not seen:
        return None
    return {
        "index": index, "t": t,
        "start_t": min(g.get("first_t", t) for g in seen),  # back to the first, unconfirmed, look
        "top": max(g["top"] for g in seen),
        "sacs": max(g["count"] for g in seen),
        "clusters": len(seen),
    }


class SightingMerger:
    """Merge confirmed frames into sightings. Feed records in time order with add()."""

    def __init__(self, max_gap=2.0):
        self.max_gap = max_gap
        self.sightings = []

    def add(self, rec):
        """Returns (sighting, is_best): the sighting the frame went into and whether this frame
        is now that sighting's best frame (highest confidence, then most sacs)."""
        s = self.sightings[-1] if self.sightings else None
        if s is None or rec["t"] - s["end"] > self.max_gap:
            s = {"id": len(self.sightings) + 1, "start": rec["start_t"], "end": rec["t"], "peak_conf": 0.0,
                 "max_sacs": 0, "max_clusters": 0, "frames": 0, "best_index": None, "best_t": None, "_best": None}
            if self.sightings:  # never reach back into the previous sighting
                s["start"] = max(s["start"], self.sightings[-1]["end"])
            self.sightings.append(s)
        s["end"] = rec["t"]
        s["frames"] += 1
        s["peak_conf"] = max(s["peak_conf"], rec["top"])
        s["max_sacs"] = max(s["max_sacs"], rec["sacs"])
        s["max_clusters"] = max(s["max_clusters"], rec["clusters"])
        score = (rec["top"], rec["sacs"])
        is_best = s["_best"] is None or score > s["_best"]
        if is_best:
            s["_best"], s["best_index"], s["best_t"] = score, rec["index"], rec["t"]
        return s, is_best


def default_every(fps, target=TARGET_FPS):
    """Check every Nth frame so that about `target` frames per second are checked."""
    if not fps or not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    return max(1, int(round(fps / target)))


def clock(seconds):
    """12.4 -> '0:12', 3725 -> '1:02:05'."""
    s = int(max(0, seconds))
    h, m, s = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def plain_duration(seconds):
    s = max(0.0, seconds)
    if s < 1:
        return "under a second"
    if s < 60:
        k = int(round(s))
        return f"{k} second{'' if k == 1 else 's'}"
    m, r = divmod(int(round(s)), 60)
    if m >= 60:
        return f"{m // 60} h {m % 60} min"
    return f"{m} min {r} s" if r else f"{m} min"


def _plural(k, word):
    return f"{k} {word}{'' if k == 1 else 's'}"


def headline(n_sightings, length_s):
    if n_sightings:
        return f"{_plural(n_sightings, 'pollen sighting')} in {plain_duration(length_s)} of video"
    return f"No pollen sightings in {plain_duration(length_s)} of video"


# ---------------------------------------------------------------------------------------
# GPU lock (the GPU is shared; one job at a time)
# ---------------------------------------------------------------------------------------
class GpuLock:
    """Directory lock: os.mkdir either creates it or fails. Only ever removes a lock it created."""

    def __init__(self, path=GPU_LOCK_DIR, owner=GPU_LOCK_OWNER, wait_s=60, max_wait_s=3 * 3600, enabled=True):
        self.path, self.owner, self.wait_s, self.max_wait_s, self.enabled = Path(path), owner, wait_s, max_wait_s, enabled
        self.mine = False

    def __enter__(self):
        if not self.enabled:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        while True:
            try:
                os.mkdir(self.path)
            except FileExistsError:
                waited = time.time() - started
                if waited >= self.max_wait_s:
                    raise SystemExit(f"GPU still in use after {waited / 3600:.1f} h ({self.path} exists). "
                                     "Try again later, use --device cpu, or --no-gpu-lock if you are sure it is free.")
                holder = "?"
                try:
                    holder = (self.path / "owner.txt").read_text(encoding="utf-8").strip() or "?"
                except OSError:
                    pass
                print(f"GPU is in use by '{holder}'; waiting {self.wait_s} s (waited {waited / 60:.0f} min so far)", flush=True)
                time.sleep(self.wait_s)
                continue
            self.mine = True
            try:
                (self.path / "owner.txt").write_text(self.owner, encoding="utf-8")
            except OSError:
                pass
            return self

    def __exit__(self, *exc):
        if self.mine:
            try:
                (self.path / "owner.txt").unlink(missing_ok=True)
                os.rmdir(self.path)
            except OSError as err:
                print(f"Warning: could not remove GPU lock {self.path}: {err}", flush=True)
            self.mine = False
        return False


# ---------------------------------------------------------------------------------------
# Video reading
# ---------------------------------------------------------------------------------------
class VideoReader:
    """Frames of a video in order, upright, with a timestamp for each.

    Handles rotation metadata (phone / drone clips stored sideways), variable frame rates
    (uses the container's timestamps when they make sense) and unreadable frames (skipped).
    """

    MAX_BAD_IN_A_ROW = 60

    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps_known = bool(fps and math.isfinite(fps) and 1 <= fps <= 1000)
        self.fps = fps if self.fps_known else 30.0
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frame_count = int(n) if n and math.isfinite(n) and n > 0 else 0
        # Rotation: ask OpenCV to turn frames upright; if this build cannot, do it here.
        self.rotate = None
        auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        meta = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
        self.rotation_meta = int(self.cap.get(meta) or 0) % 360 if meta is not None else 0
        auto_on = False
        if auto is not None:
            self.cap.set(auto, 1)
            auto_on = self.cap.get(auto) == 1
        if not auto_on and self.rotation_meta in (90, 180, 270):
            self.rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                           270: cv2.ROTATE_90_COUNTERCLOCKWISE}[self.rotation_meta]
        self.index = -1          # index of the frame last grabbed
        self.t = 0.0             # its time in seconds
        self.bad = 0             # unreadable frames skipped
        self.used_container_time = 0
        self._last_msec = -1.0

    def grab(self):
        """Advance one frame without decoding it to an image. False at the end of the video."""
        bad_run = 0
        while not self.cap.grab():
            # A failed grab is either the end or a damaged frame. Past the declared length it is the end.
            bad_run += 1
            if (self.frame_count and self.index + bad_run >= self.frame_count) or bad_run > self.MAX_BAD_IN_A_ROW:
                return False
        self.bad += bad_run
        self.index += 1 + bad_run
        msec = self.cap.get(self.cv2.CAP_PROP_POS_MSEC)
        if msec is not None and math.isfinite(msec) and msec > self._last_msec and (msec > 0 or self.index == 0):
            self.t = msec / 1000.0             # container timestamp: right for variable frame rates
            self._last_msec = msec
            self.used_container_time += 1
        elif self.index > 0:
            self.t += (1 + bad_run) / self.fps  # no usable timestamp: count frames
        return True

    def retrieve(self):
        """Decode the grabbed frame (BGR, upright), or None if it cannot be decoded."""
        try:
            ok, frame = self.cap.retrieve()
        except self.cv2.error:
            ok, frame = False, None
        if not ok or frame is None or frame.size == 0:
            self.bad += 1
            return None
        if self.rotate is not None:
            frame = self.cv2.rotate(frame, self.rotate)
        return frame

    def close(self):
        self.cap.release()


class MotionEstimator:
    """How far the picture moved between two checked frames (pixels of the full frame), by phase
    correlation on small grey copies. Also flags scene cuts."""

    SIDE = 192

    def __init__(self):
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.prev = None
        self.window = None

    def update(self, frame):
        """Returns ((dx, dy), cut). (0, 0) when the motion cannot be measured."""
        cv2, np = self.cv2, self.np
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.SIDE, self.SIDE), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).flatten()
        hist /= max(hist.sum(), 1)
        grey = np.float32(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        if self.window is None:
            self.window = cv2.createHanningWindow((self.SIDE, self.SIDE), cv2.CV_32F)
        prev, self.prev = self.prev, (grey, hist)
        if prev is None:
            return (0.0, 0.0), False
        (sx, sy), response = cv2.phaseCorrelate(prev[0], grey, self.window)
        # Histogram intersection: 1 = same colours. A pan keeps most of them, a cut does not.
        same = float(np.minimum(prev[1], hist).sum())
        cut = same < 0.5 and response < 0.1
        if response < 0.1 or not (math.isfinite(sx) and math.isfinite(sy)):
            return (0.0, 0.0), cut
        return (sx * w / self.SIDE, sy * h / self.SIDE), cut


# ---------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------
RED, AMBER, GREEN, WHITE, BLACK = (40, 40, 230), (0, 190, 255), (70, 170, 60), (255, 255, 255), (0, 0, 0)


def banner_text(level, shown):
    strong = [g for g in shown if g["strong"]]
    if level == "found":
        return (f"Pollen detected: {_plural(sum(g['count'] for g in strong), 'sac')} in "
                f"{_plural(len(strong), 'cluster')} (most confident {int(max(g['top'] for g in strong) * 100 + 0.5)}%)"), RED
    if level == "confirming":
        return "Possible pollen, checking the next frames...", AMBER
    if level == "possible":
        return f"Possible pollen, look closer: {_plural(len(shown), 'spot')} marked", AMBER
    return "No pollen sacs found", GREEN


def annotate(frame, shown, boxes, level, t, max_side=None):
    """Return a copy of the frame (optionally scaled so its long side is max_side) with clusters,
    banner and timestamp drawn."""
    import cv2
    h, w = frame.shape[:2]
    k = 1.0
    if max_side and max(h, w) > max_side:
        k = max_side / max(h, w)
        out = cv2.resize(frame, (max(2, int(round(w * k))), max(2, int(round(h * k)))), interpolation=cv2.INTER_AREA)
    else:
        out = frame.copy()
    oh, ow = out.shape[:2]
    u = max(1.0, max(oh, ow) / 1000.0)            # drawing unit: scales lines and text with the picture
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * u, max(1, int(round(1.6 * u)))

    def label(text, x, y, colour):
        (tw, tht), base = cv2.getTextSize(text, font, fs, th)
        x = int(min(max(0, x), max(0, ow - tw - 6)))
        y = int(min(max(tht + 6, y), oh - base - 2))
        cv2.rectangle(out, (x, y - tht - 6), (x + tw + 6, y + base), colour, -1)
        cv2.putText(out, text, (x + 3, y - 2), font, fs, WHITE, th, cv2.LINE_AA)

    for g in shown:
        colour = RED if g["strong"] else AMBER
        for i in g.get("members", []):
            if 0 <= i < len(boxes) and g.get("seen", True):
                b = boxes[i]
                cv2.rectangle(out, (int(b[0] * k), int(b[1] * k)), (int(b[2] * k), int(b[3] * k)), colour, max(1, int(u)))
        pad = 6 * u
        p1 = (int(g["xmin"] * k - pad), int(g["ymin"] * k - pad))
        p2 = (int(g["xmax"] * k + pad), int(g["ymax"] * k + pad))
        cv2.rectangle(out, p1, p2, colour, max(2, int(round(3 * u))))
        text = f"{_plural(g['count'], 'sac')} {int(g['top'] * 100 + 0.5)}%" if g["strong"] else "possible"
        label(text, p1[0], p1[1] - 2, colour)

    text, colour = banner_text(level, shown)
    bs = fs * 1.2
    (tw, tht), base = cv2.getTextSize(text, font, bs, th)
    if tw > ow - 16 * u:  # narrow (upright phone) frames: shrink the banner text to fit
        bs *= (ow - 16 * u) / tw
        (tw, tht), base = cv2.getTextSize(text, font, bs, th)
    bar = tht + base + int(14 * u)
    cv2.rectangle(out, (0, 0), (ow, bar), colour, -1)
    cv2.putText(out, text, (int(8 * u), bar - base - int(5 * u)), font, bs, WHITE, th, cv2.LINE_AA)
    stamp = clock(t) + f".{int((t % 1) * 10)}"
    (sw, sh), sbase = cv2.getTextSize(stamp, font, fs * 1.2, th)
    x, y = ow - sw - int(10 * u), oh - sbase - int(8 * u)
    cv2.rectangle(out, (x - int(6 * u), y - sh - int(6 * u)), (ow, oh), BLACK, -1)
    cv2.putText(out, stamp, (x, y), font, fs * 1.2, WHITE, th, cv2.LINE_AA)
    return out


def save_jpeg(path, image, quality=88):
    """cv2.imwrite fails on non-ASCII Windows paths; encode in memory and write the bytes."""
    import cv2
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    Path(path).write_bytes(buf.tobytes())


class AnnotatedVideo:
    """MP4 writer that falls back to another codec if the first cannot be opened."""

    CODECS = (("avc1", ".mp4", "H.264"), ("mp4v", ".mp4", "MPEG-4"), ("MJPG", ".avi", "Motion JPEG (.avi)"))

    def __init__(self, out_dir, fps):
        self.out_dir, self.fps = Path(out_dir), fps
        self.writer = self.path = self.codec = None
        self.size = None
        self.failed = False
        self.frames = 0

    def _open(self, size):
        import cv2
        tried = []
        for fourcc, ext, name in self.CODECS:
            path = self.out_dir / f"annotated{ext}"
            try:
                w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), self.fps, size)
            except cv2.error:
                w = None
            if w is not None and w.isOpened():
                self.writer, self.path, self.codec, self.size = w, path, name, size
                if tried:
                    print(f"Note: could not write video with {', '.join(tried)}; using {name} instead ({path.name}).", flush=True)
                return
            if w is not None:
                w.release()
            try:
                if path.exists() and path.stat().st_size == 0:
                    path.unlink()
            except OSError:
                pass
            tried.append(name)
        self.failed = True
        print(f"Warning: no video codec worked ({', '.join(tried)}); no annotated video will be written.", flush=True)

    def write(self, image):
        import cv2
        if self.failed:
            return
        h, w = image.shape[:2]
        size = (w - w % 2, h - h % 2)  # encoders want even sizes
        if self.writer is None:
            self._open(size)
            if self.failed:
                return
        if (w, h) != self.size:
            image = cv2.resize(image, self.size) if (size != self.size) else image[: self.size[1], : self.size[0]]
        self.writer.write(image)
        self.frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()


# ---------------------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------------------
CSV_FIELDS = ["sighting", "start", "end", "start_s", "end_s", "duration_s", "peak_confidence",
              "max_sacs_in_cluster", "max_clusters", "frames_confirmed", "best_frame_time", "best_frame_time_s",
              "best_frame_index", "best_frame_file"]


def sighting_rows(sightings):
    rows = []
    for s in sightings:
        rows.append({
            "sighting": s["id"], "start": clock(s["start"]), "end": clock(s["end"]),
            "start_s": f"{s['start']:.2f}", "end_s": f"{s['end']:.2f}", "duration_s": f"{s['end'] - s['start']:.2f}",
            "peak_confidence": f"{s['peak_conf']:.3f}", "max_sacs_in_cluster": s["max_sacs"],
            "max_clusters": s["max_clusters"], "frames_confirmed": s["frames"],
            "best_frame_time": clock(s["best_t"]), "best_frame_time_s": f"{s['best_t']:.2f}",
            "best_frame_index": s["best_index"], "best_frame_file": s.get("file", ""),
        })
    return rows


def write_csv(path, sightings):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(sighting_rows(sightings))


def sighting_sentence(s):
    if clock(s["start"]) == clock(s["end"]):
        when = f"At {clock(s['start'])}"
    else:
        when = f"From {clock(s['start'])} to {clock(s['end'])} ({plain_duration(s['end'] - s['start'])})"
    return (f"{when}: up to {_plural(s['max_sacs'], 'sac')} in one cluster, "
            f"most confident {int(s['peak_conf'] * 100 + 0.5)}%. Clearest view at {clock(s['best_t'])}.")


def write_report(path, video_name, sightings, info):
    e = html.escape
    cards = []
    for s in sightings:
        img = (f'<a href="{e(s["file"])}"><img src="{e(s["file"])}" alt="Best frame of sighting {s["id"]}"></a>'
               if s.get("file") else "")
        cards.append(f'<div class="card">{img}<div><h2>Sighting {s["id"]} &middot; {e(clock(s["start"]))}</h2>'
                     f'<p>{e(sighting_sentence(s))}</p>'
                     f'<p class="small">Seen in {_plural(s["frames"], "checked frame")}. '
                     f'Tap the picture to see it full size.</p></div></div>')
    if not cards:
        cards.append('<p class="none">No pollen sightings were confirmed in this video. '
                     'That does not prove the field is clear.</p>')
    notes = [f"Video: {e(video_name)}, {info['width']} x {info['height']}, {plain_duration(info['length_s'])} long.",
             f"Checked {info['processed']} frames (every {_plural(info['every'], 'frame')}, about "
             f"{info['checked_per_s']:.1f} per second of video).",
             "A sighting is only reported when a cluster of sacs is seen in about the same place in two of three "
             "checked frames in a row, so something that flashes up in a single frame is ignored.",
             "Times are positions in the video. No GPS position is read from the video; match the times to your "
             "flight log to find the place."]
    if info.get("bad"):
        notes.append(f"{_plural(info['bad'], 'frame')} could not be read and were skipped.")
    if info.get("missing"):
        notes.append(f"The file is damaged or cut short: {_plural(info['missing'], 'frame')} could not be read. "
                     f"Times after the damaged part may be up to {info['missing_s']:.1f} seconds early.")
    if info.get("video_file"):
        notes.append(f'Annotated video: <a href="{e(info["video_file"])}">{e(info["video_file"])}</a> '
                     f'({e(info["video_codec"])}; shows only the checked frames). '
                     f'Table: <a href="sightings.csv">sightings.csv</a>.')
    else:
        notes.append('Table: <a href="sightings.csv">sightings.csv</a>.')
    cls = "found" if sightings else "clear"
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pollen scan: {e(video_name)}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",Arial,sans-serif;margin:0;background:#f4f5f2;color:#1c1f1a;line-height:1.45}}
main{{max-width:900px;margin:0 auto;padding:20px}}
h1{{font-size:1.1rem;font-weight:600;color:#555;margin:0 0 10px}}
.top{{font-size:1.6rem;font-weight:700;padding:16px 18px;border-radius:10px;color:#fff;margin:0 0 10px}}
.top.found{{background:#c62828}} .top.clear{{background:#2e7d32}}
.caution{{background:#fff3cd;border:1px solid #e0c060;border-radius:10px;padding:12px 16px;margin:0 0 20px;font-weight:600}}
.card{{display:flex;gap:16px;background:#fff;border:1px solid #d9dcd4;border-radius:10px;padding:14px;margin:0 0 14px;align-items:flex-start}}
.card img{{width:320px;max-width:100%;height:auto;border-radius:6px;display:block}}
.card h2{{font-size:1.15rem;margin:0 0 6px}} .card p{{margin:0 0 6px}}
.small{{color:#666;font-size:.9rem}} .none{{background:#fff;border:1px solid #d9dcd4;border-radius:10px;padding:16px}}
ul{{padding-left:20px;color:#444;font-size:.95rem}}
@media (max-width:640px){{.card{{flex-direction:column}} .card img{{width:100%}}}}
</style></head><body><main>
<h1>Pollen scan of {e(video_name)}</h1>
<p class="top {cls}">{e(headline(len(sightings), info['length_s']))}</p>
<p class="caution">{e(CAUTION)}</p>
{chr(10).join(cards)}
<h1>About this scan</h1>
<ul>{''.join(f'<li>{n}</li>' for n in notes)}</ul>
</main></body></html>
"""
    Path(path).write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------------------
def scan(args, detect):
    """Run the scan. `detect(frame) -> (boxes, confs)` is the detector (a fake one in tests)."""
    import cv2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("sighting_*.jpg")) + [out_dir / "annotated.mp4", out_dir / "annotated.avi"]:
        try:
            old.unlink()   # results of an earlier scan into the same folder
        except OSError:
            pass

    reader = VideoReader(args.video)
    every = args.every or default_every(reader.fps)
    if not reader.fps_known:
        print("Note: the video does not state a frame rate; assuming 30 frames per second.", flush=True)
    if reader.rotation_meta:
        print(f"Video is stored rotated by {reader.rotation_meta} degrees; frames are turned upright "
              f"({'by this tool' if reader.rotate is not None else 'by OpenCV'}).", flush=True)
    total = reader.frame_count
    print(f"Video: {Path(args.video).name}, {reader.fps:.2f} frames/s, "
          f"{total if total else 'unknown number of'} frames; checking every {_plural(every, 'frame')}.", flush=True)

    video = None if args.no_video else AnnotatedVideo(out_dir, max(1.0, reader.fps / every))
    motion = MotionEstimator()
    merger = SightingMerger(args.merge_gap)
    state = new_state()
    processed = 0
    frame_rows = []
    width = height = 0
    last_t = 0.0
    started = last_print = time.time()
    detect_s = 0.0
    try:
        while reader.grab():
            last_t = reader.t
            if reader.index % every:
                continue
            frame = reader.retrieve()
            if frame is None:
                continue
            if args.max_side and max(frame.shape[:2]) > args.max_side:
                k = args.max_side / max(frame.shape[:2])
                frame = cv2.resize(frame, (int(round(frame.shape[1] * k)), int(round(frame.shape[0] * k))),
                                   interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
            t0 = time.time()
            boxes, confs = detect(frame)
            detect_s += time.time() - t0
            groups = group_detections(boxes, confs)
            shift, cut = motion.update(frame)
            state, level, shown = track_frame(state, groups, max(width, height), shift, reader.t, reset=cut)
            processed += 1
            strong_now = [g for g in groups if g["strong"]]
            frame_rows.append([reader.index, f"{reader.t:.3f}", level, len(groups), len(strong_now),
                               f"{max((g['top'] for g in groups), default=0):.3f}",
                               max((g["count"] for g in groups), default=0), f"{shift[0]:.0f}", f"{shift[1]:.0f}", int(cut)])

            rec = frame_record(reader.index, reader.t, shown)
            drawn = None
            if rec is not None:
                s, is_best = merger.add(rec)
                if is_best:
                    drawn = annotate(frame, shown, boxes, level, reader.t, args.image_side)
                    s["file"] = f"sighting_{s['id']:03d}.jpg"
                    save_jpeg(out_dir / s["file"], drawn)
            if video is not None:
                if drawn is None or args.video_side != args.image_side:
                    drawn = annotate(frame, shown, boxes, level, reader.t, args.video_side)
                video.write(drawn)

            now = time.time()
            if now - last_print >= 5 or processed == 1:
                last_print = now
                rate = processed / max(now - started, 1e-6)
                if total:
                    done = min(1.0, (reader.index + 1) / total)
                    eta = (now - started) * (1 - done) / max(done, 1e-6)
                    progress = f"{done * 100:5.1f}%  ETA {clock(eta)}"
                else:
                    progress = "length unknown"
                print(f"  {clock(reader.t)} of video  {progress}  {rate:.2f} frames/s checked  "
                      f"{_plural(len(merger.sightings), 'sighting')} so far", flush=True)
    finally:
        reader.close()
        if video is not None:
            video.close()

    length_s = last_t + (1.0 / reader.fps if reader.index >= 0 else 0.0)
    elapsed = time.time() - started
    sightings = merger.sightings
    write_csv(out_dir / "sightings.csv", sightings)
    with open(out_dir / "frames.csv", "w", newline="", encoding="utf-8") as f:  # one row per checked frame
        w = csv.writer(f)
        w.writerow(["frame_index", "time_s", "level", "clusters", "strong_clusters", "top_confidence",
                    "max_sacs_in_cluster", "shift_x", "shift_y", "scene_cut"])
        w.writerows(frame_rows)
    info = {"width": width, "height": height, "length_s": length_s, "processed": processed, "every": every,
            "checked_per_s": processed / length_s if length_s > 0 else 0.0, "bad": reader.bad,
            "video_file": video.path.name if video is not None and video.path is not None and video.frames else None,
            "video_codec": video.codec if video is not None else None}
    info["missing"] = max(0, total - (reader.index + 1)) if total and total - (reader.index + 1) > 1 else 0
    info["missing_s"] = info["missing"] / reader.fps
    write_report(out_dir / "report.html", Path(args.video).name, sightings, info)

    print()
    if processed == 0:
        print("No frames could be read from the video.")
    print(headline(len(sightings), length_s) + ".")
    for s in sightings:
        print(f"  {s['id']:>3}. {sighting_sentence(s)}")
    print(CAUTION)
    if reader.bad:
        print(f"{_plural(reader.bad, 'unreadable frame')} skipped.")
    if info["missing"]:
        print(f"Warning: the file says it holds {total} frames but only {reader.index + 1} could be read (damaged or "
              f"cut short). Times after a damaged part may be up to {info['missing'] / reader.fps:.1f} s early.")
    if processed:
        print(f"Checked {processed} frames of {width} x {height} in {elapsed:.1f} s "
              f"({processed / max(elapsed, 1e-6):.2f} frames/s overall, {processed / max(detect_s, 1e-6):.2f} frames/s detection only).")
    print(f"Report: {out_dir / 'report.html'}")
    return {"sightings": sightings, "length_s": length_s, "processed": processed, "elapsed": elapsed,
            "detect_s": detect_s, "width": width, "height": height, "bad": reader.bad, "info": info}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Scan a video for male cannabis pollen sacs and list where they were seen.")
    p.add_argument("video", help="video file to scan")
    p.add_argument("--every", type=int, default=0, metavar="N",
                   help=f"check every Nth frame (default: about {TARGET_FPS:g} frames per second of video)")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="model weights (.pt)")
    p.add_argument("--conf", type=float, default=0.2,
                   help="lowest box confidence kept (default 0.2; the grouping rules need the weak boxes)")
    p.add_argument("--out", default=None, metavar="DIR", help="output folder (default: runs/scan_<video name>)")
    p.add_argument("--max-side", type=int, default=0,
                   help="shrink frames so their long side is at most this many pixels before checking "
                        "(faster, but small distant sacs are lost; default: full detail)")
    p.add_argument("--device", default=None, help="0 for the GPU, cpu for the processor (default: GPU if there is one)")
    p.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    p.add_argument("--no-gpu-lock", action="store_true", help="do not wait for / take runs/gpu.lock")
    p.add_argument("--tile", type=int, default=1280, help="tile size in pixels (default 1280)")
    p.add_argument("--merge-gap", type=float, default=2.0,
                   help="confirmed frames closer together than this many seconds are one sighting (default 2)")
    p.add_argument("--video-side", type=int, default=1280, help="long side of the annotated video (default 1280)")
    p.add_argument("--image-side", type=int, default=1920, help="long side of the best-frame pictures (default 1920)")
    args = p.parse_args(argv)
    if args.every < 0 or args.max_side < 0:
        p.error("--every and --max-side must be positive")
    if not Path(args.video).is_file():
        p.error(f"video not found: {args.video}")
    if args.out is None:
        args.out = str(REPO_DIR / "runs" / f"scan_{Path(args.video).stem}")
    return args


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if not Path(args.weights).is_file():
        raise SystemExit(f"Model weights not found: {args.weights}")

    import torch
    device = args.device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    elif str(device).isdigit():
        device = int(device)
    on_gpu = str(device) != "cpu"

    with GpuLock(enabled=on_gpu and not args.no_gpu_lock):
        import numpy as np
        from ultralytics import YOLO

        from tiling import detect_tiled

        print(f"Loading model {args.weights} (device: {device})", flush=True)
        model = YOLO(args.weights)
        model.predict(np.zeros((args.tile, args.tile, 3), np.uint8), imgsz=args.tile, device=device, verbose=False)

        def detect(frame):
            boxes, confs, _ = detect_tiled(model, frame, tile=args.tile, conf=args.conf, device=device)
            return boxes, confs

        scan(args, detect)


if __name__ == "__main__":
    main()
