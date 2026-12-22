"""Collect a subset of LIVE-plant photos from the Zenodo record
"Dataset of well-known Thai cannabis plants" (https://zenodo.org/records/10635922,
CC BY 4.0) as hard negatives for the pollen-sac detector.

The live photos are one 7.2 GB ZIP. Zenodo supports HTTP range requests, so this
reads the ZIP central directory remotely and fetches only the selected members.

Run with:  .venv-rocm\\Scripts\\python.exe -I scripts\\collect_thai_cannabis.py <step>
Steps: list | fetch | sheets | split      (all output goes to negatives_thai/)
Downloaded content is treated as data only: members are decoded with Pillow and
re-saved under names generated here; nothing is extracted by archive path.
"""
import csv
import io
import json
import os
import random
import re
import sys
import time
import zipfile

import requests
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "negatives_thai")
IMG_DIR = os.path.join(OUT, "images")
SHEET_DIR = os.path.join(OUT, "sheets")
RECORD_API = "https://zenodo.org/api/records/10635922"
RECORD_URL = "https://zenodo.org/records/10635922"
ARCHIVE = "live_dataset.zip"
UA = {"User-Agent": "dataset-builder/1.0"}
TARGET = 1500
MAX_SIDE = 2560
MIN_INTERVAL = 2.0  # seconds between requests, per worker
WORKERS = 6
LICENCE = "CC BY 4.0"
CITATION = ("Chumchu, P., & Patil, K. (2024). Dataset of well-known Thai cannabis plants "
            "[Data set]. Zenodo / Mendeley Data. https://doi.org/10.17632/rd8c7fjrs8.3")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DROP_WORDS = ("dried", "dry", "pack", "label", "product")

Image.MAX_IMAGE_PIXELS = 120_000_000


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests with one cached window."""

    def __init__(self, url, size, session):
        self.url, self.size, self.s = url, size, session
        self.pos = 0
        self.buf_start = 0
        self.buf = b""
        self.last = 0.0
        self.nreq = 0
        self.nbytes = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, start, end):  # inclusive end
        for attempt in range(6):
            wait = MIN_INTERVAL - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = self.s.get(self.url, headers={**UA, "Range": f"bytes={start}-{end}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    self.nreq += 1
                    self.nbytes += len(r.content)
                    return r.content
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("retry-after", 60)) + 1)
                    continue
                err = f"HTTP {r.status_code}, {len(r.content)} bytes"
            except requests.RequestException as e:
                err = repr(e)
            time.sleep(5 * (attempt + 1))
        raise IOError(f"range {start}-{end} failed: {err}")

    def prefetch(self, start, length):
        start = max(0, start)
        end = min(self.size, start + length) - 1
        if start >= self.buf_start and end < self.buf_start + len(self.buf):
            return
        self.buf = self._get(start, end)
        self.buf_start = start

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.pos >= self.buf_start and self.pos + n <= self.buf_start + len(self.buf)):
            self.prefetch(self.pos, max(n, 256 * 1024))
        o = self.pos - self.buf_start
        data = self.buf[o:o + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


_REMOTE = {}
_REMOTE_LOCK = __import__("threading").Lock()


def open_remote():
    """Open the remote ZIP. Record metadata and the central-directory tail are
    fetched once and shared by all workers."""
    s = requests.Session()
    with _REMOTE_LOCK:
        if not _REMOTE:
            for attempt in range(6):
                try:
                    rec = s.get(RECORD_API, headers=UA, timeout=120).json()
                    break
                except (requests.RequestException, ValueError):
                    time.sleep(10 * (attempt + 1))
            else:
                sys.exit("record metadata unavailable")
            lic = (rec["metadata"].get("license") or {}).get("id", "")
            if not lic.lower().startswith("cc-by-4"):
                sys.exit(f"unexpected licence {lic!r}; stopping")
            f = next(x for x in rec["files"] if x["key"] == ARCHIVE)
            rf = RangeFile(f["links"]["self"], f["size"], s)
            tail = 4 * 1024 * 1024
            rf.prefetch(max(0, rf.size - tail), tail)  # central directory
            _REMOTE.update(url=rf.url, size=rf.size, buf=rf.buf, start=rf.buf_start)
    rf = RangeFile(_REMOTE["url"], _REMOTE["size"], s)
    rf.buf, rf.buf_start = _REMOTE["buf"], _REMOTE["start"]
    return rf, zipfile.ZipFile(rf)


def strain_of(path):
    parts = [p for p in path.split("/") if p]
    return parts[-2] if len(parts) >= 2 else "unknown"


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_") or "x"


def step_list():
    os.makedirs(OUT, exist_ok=True)
    rf, zf = open_remote()
    items = [{"name": i.filename, "size": i.file_size, "csize": i.compress_size,
              "off": i.header_offset, "crc": i.CRC} for i in zf.infolist() if not i.is_dir()]
    json.dump(items, open(os.path.join(OUT, "_listing.json"), "w", encoding="utf-8"))
    print(len(items), "members;", rf.nreq, "requests")
    dirs = {}
    for it in items:
        d = os.path.dirname(it["name"])
        c = dirs.setdefault(d, [0, 0])
        c[0] += 1
        c[1] += it["size"]
    for d, (n, b) in sorted(dirs.items()):
        print(f"{n:6d} {b / 1e6:9.1f} MB  {d}")


def choose(items):
    ok = [it for it in items if it["name"].lower().endswith(IMG_EXT)
          and not any(w in it["name"].lower() for w in DROP_WORDS)]
    by = {}
    for it in ok:
        by.setdefault(strain_of(it["name"]), []).append(it)
    rnd = random.Random(0)
    per = TARGET // len(by) + 1
    chosen = []
    for st in sorted(by):
        lst = sorted(by[st], key=lambda x: x["name"])
        chosen += rnd.sample(lst, min(per, len(lst)))
    chosen = sorted(chosen, key=lambda x: x["off"])[:]
    rnd.shuffle(chosen)
    chosen = sorted(chosen[:TARGET], key=lambda x: x["off"])
    return chosen


def step_fetch():
    """Fetch the chosen members with a few parallel range-request workers (resumable)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from PIL import ImageOps
    os.makedirs(IMG_DIR, exist_ok=True)
    items = json.load(open(os.path.join(OUT, "_listing.json"), encoding="utf-8"))
    chosen = choose(items)
    src_path = os.path.join(OUT, "sources.csv")
    done = {}
    if os.path.exists(src_path):
        for r in csv.DictReader(open(src_path, encoding="utf-8", newline="")):
            done[r["original_path"]] = r
    fh = open(src_path, "a", encoding="utf-8", newline="")
    w = csv.writer(fh)
    if not done:
        w.writerow(["file", "original_path", "strain", "licence", "attribution", "record_url"])
    todo = [it for it in chosen if not (f"{ARCHIVE}/{it['name']}" in done and os.path.exists(
        os.path.join(IMG_DIR, done[f"{ARCHIVE}/{it['name']}"]["file"])))]
    random.Random(2).shuffle(todo)  # interleave strains so an early stop is still balanced
    print(len(chosen), "chosen,", len(todo), "to fetch", flush=True)
    lock = threading.Lock()
    tl = threading.local()
    stat = {"n": 0, "bad": 0, "bytes": 0}

    def work(it):
        if not hasattr(tl, "zf"):
            tl.rf, tl.zf = open_remote()
        strain = strain_of(it["name"])
        stem = slug(os.path.splitext(os.path.basename(it["name"]))[0])
        fname = f"thai_{slug(strain)}_{stem}.jpg"
        try:
            tl.rf.prefetch(it["off"], it["csize"] + 4096)
            data = tl.zf.read(it["name"])  # zipfile checks the CRC-32
            im = Image.open(io.BytesIO(data))
            im.load()
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            im.save(os.path.join(IMG_DIR, fname), "JPEG", quality=92)
        except Exception as e:
            with lock:
                stat["bad"] += 1
                print("FAIL", it["name"], repr(e)[:200], flush=True)
            return
        with lock:
            w.writerow([fname, f"{ARCHIVE}/{it['name']}", strain, LICENCE, CITATION, RECORD_URL])
            fh.flush()
            stat["n"] += 1
            stat["bytes"] += it["csize"]
            if stat["n"] % 50 == 0:
                print(stat["n"], len(todo), f"{stat['bytes'] / 1e9:.2f} GB fetched", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, todo))
    fh.close()
    print("done; fetched", stat["n"], "failures:", stat["bad"], f"{stat['bytes'] / 1e9:.2f} GB")


def rows():
    rs = list(csv.DictReader(open(os.path.join(OUT, "sources.csv"), encoding="utf-8", newline="")))
    return [r for r in rs if os.path.exists(os.path.join(IMG_DIR, r["file"]))]


def step_sheets():
    from PIL import ImageDraw
    os.makedirs(SHEET_DIR, exist_ok=True)
    rs = rows()
    bad = 0
    for r in rs:  # verify every image opens
        try:
            with Image.open(os.path.join(IMG_DIR, r["file"])) as im:
                im.load()
        except Exception as e:
            bad += 1
            print("BAD", r["file"], e)
    print(len(rs), "images verified,", bad, "bad")
    by = {}
    for r in rs:
        by.setdefault(r["strain"], []).append(r["file"])
    rnd = random.Random(1)
    for v in by.values():
        v.sort()
        rnd.shuffle(v)
    strains = sorted(by)
    pick = []
    i = 0
    while len(pick) < 120:
        st = strains[i % len(strains)]
        if by[st]:
            pick.append(by[st].pop())
        i += 1
    T = 400
    for s in range(10):
        sheet = Image.new("RGB", (4 * T, 3 * (T + 18)), "white")
        d = ImageDraw.Draw(sheet)
        for j, f in enumerate(pick[s * 12:(s + 1) * 12]):
            im = Image.open(os.path.join(IMG_DIR, f)).convert("RGB")
            im.thumbnail((T, T))
            x, y = (j % 4) * T, (j // 4) * (T + 18)
            sheet.paste(im, (x + (T - im.width) // 2, y + (T - im.height) // 2))
            d.text((x + 3, y + T + 3), f[:64], fill="black")
        sheet.save(os.path.join(SHEET_DIR, f"sheet_{s + 1:02d}.jpg"), quality=88)
    print("sheets written")


def step_split():
    files = sorted(r["file"] for r in rows())
    ex_path = os.path.join(OUT, "exclude.txt")
    ex = set()
    if os.path.exists(ex_path):
        ex = {l.strip() for l in open(ex_path, encoding="utf-8") if l.strip() and not l.startswith("#")}
    files = [f for f in files if f not in ex]
    held = files[4::5]
    train = [f for f in files if f not in set(held)]
    open(os.path.join(OUT, "held_out.txt"), "w", encoding="utf-8").write("\n".join(held) + "\n")
    open(os.path.join(OUT, "train_candidates.txt"), "w", encoding="utf-8").write("\n".join(train) + "\n")
    print(len(held), "held out;", len(train), "train candidates;", len(ex), "excluded")


if __name__ == "__main__":
    {"list": step_list, "fetch": step_fetch, "sheets": step_sheets, "split": step_split}[sys.argv[1]]()
