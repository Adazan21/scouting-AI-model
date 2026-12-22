"""Pollen Scanner: a small window for running the scanning tools without a command line.

Started by double-clicking "Pollen Scanner.bat" in the project folder. Three buttons:

    Check a folder of photos   runs scripts/scan_folder.py
    Check a video              runs scripts/scan_video.py
    Open the live camera page  runs server/server.py and opens http://localhost:8000

Each scan writes into a new, dated folder under scans/ and its report.html is opened in the
default browser when the scan finishes. The tools themselves are not changed; this window only
starts them, shows what they print, and stops them again.

How a scan is stopped: the tool is started through this file (`--run-tool`), which runs the tool
unchanged in the same process and watches for a "stop" message. On Cancel the tool is interrupted
the same way Ctrl+C would (so it gives the graphics card back and scan_folder writes a report of
what it had checked); if it has not stopped after a few seconds it is ended by force, and if it
was holding runs/gpu.lock at that moment the lock is removed. Only processes started by this
window are ever stopped.

`python scripts/scan_gui.py --self-test` exercises every flow against stand-in tool scripts in a
temporary folder (no model, no graphics card, no browser, no visible window).
"""
import collections
import ctypes
import datetime
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}  # same as scan_folder.py
VIDEO_PATTERNS = "*.mp4 *.mov *.m4v *.avi *.mkv *.wmv *.webm *.mts *.3gp"
LOCK_OWNERS = {"folder": "scan-folder", "video": "scan-video"}  # what each tool writes into gpu.lock/owner.txt
CAUTION = ("Caution: this check can miss pollen sacs, and it can mark things that are not sacs. "
           "Do not rely on it alone. Keep walking the field and checking plants by eye.")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ----------------------------------------------------------------------------------------------
# Child side: run a tool unchanged, and interrupt it when the window says stop
# ----------------------------------------------------------------------------------------------
def run_tool(argv):
    """`scan_gui.py --run-tool TOOL.py ARGS...`: run TOOL.py as if started directly, but raise
    KeyboardInterrupt in it when a line arrives on stdin or stdin closes (the window went away)."""
    import _thread
    import runpy

    tool, args = argv[0], argv[1:]

    def watch():
        try:
            sys.stdin.readline()
        except Exception:
            pass
        _thread.interrupt_main()

    sys.argv = [tool] + args
    sys.path.insert(0, str(Path(tool).resolve().parent))
    try:
        threading.Thread(target=watch, daemon=True).start()
        runpy.run_path(tool, run_name="__main__")
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
        return 130
    return 0


# ----------------------------------------------------------------------------------------------
# Helpers (no tkinter)
# ----------------------------------------------------------------------------------------------
def find_python():
    """python.exe of the project's environment (never pythonw: the tools print their progress)."""
    exe = "python.exe" if os.name == "nt" else "python"
    for cand in (REPO_DIR / ".venv-rocm" / "Scripts" / exe, Path(sys.executable).with_name(exe)):
        if cand.is_file():
            return str(cand)
    return sys.executable


def count_photos(folder):
    n = 0
    for _root, _dirs, files in os.walk(folder):
        n += sum(1 for name in files if Path(name).suffix.lower() in IMAGE_EXTENSIONS)
    return n


def new_out_dir(scans_dir, kind, source):
    """scans/2026-08-14_10-32-05_photos_<name>, created; never an existing folder."""
    name = re.sub(r"[^A-Za-z0-9._\-]+", "_", Path(source).stem if kind == "video" else Path(source).name).strip("_.")[:40]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base = f"{stamp}_{'video' if kind == 'video' else 'photos'}" + (f"_{name}" if name else "")
    out, k = Path(scans_dir) / base, 1
    while out.exists():
        k += 1
        out = Path(scans_dir) / f"{base}_{k}"
    out.mkdir(parents=True)
    return out


def _kernel32():
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    return k


def attach_job(proc, kill_on_close):
    """Put a process this window started into its own Windows "job", so that it and everything it
    starts can be ended together and at once. (The environment's python.exe is a small launcher
    whose child is the real interpreter.)

    kill_on_close=True also makes Windows end it if this program ends for any reason, even a crash.
    That is used for the camera page server, which would otherwise keep the graphics card. Scans are
    not tied this way: they notice the window has gone and stop by themselves, handing the card back.
    """
    proc.scan_job = None
    if os.name != "nt":
        return False
    try:
        from ctypes import wintypes
        k = _kernel32()
        job = k.CreateJobObjectW(None, None)
        if not job:
            return False
        if kill_on_close:
            class Basic(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class Extended(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

            info = Extended()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                return False
        if not k.AssignProcessToJobObject(job, int(proc._handle)):
            return False
        proc.scan_job = job  # the handle is kept open on purpose; Windows closes it when this program ends
        return True
    except Exception:
        return False


def kill_tree(proc):
    """End a process this window started, and anything it started. Never touches anything else."""
    job = getattr(proc, "scan_job", None)
    if job:
        try:
            _kernel32().TerminateJobObject(job, 1)
        except Exception:
            pass
    if proc.poll() is not None:
        return
    try:
        proc.kill()
        proc.wait(timeout=5)
        return
    except Exception:
        pass
    if os.name == "nt":  # last resort
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=20)
            proc.wait(timeout=5)
        except Exception:
            pass


def release_stale_lock(lock_dir, owner):
    """Remove the GPU lock left by a tool that was ended by force. Only if its owner file names that tool."""
    lock_dir = Path(lock_dir)
    try:
        who = (lock_dir / "owner.txt").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if who != owner:
        return False
    try:
        (lock_dir / "owner.txt").unlink()
        os.rmdir(lock_dir)
        return True
    except OSError:
        return False


def health_ok(port, timeout=2.0):
    """True when the camera page's server answers on this computer."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            return resp.status == 200 and json.loads(resp.read().decode("utf-8", "replace")).get("status") == "ok"
    except Exception:
        return False


def pid_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return code.value == 259  # STILL_ACTIVE


_FAILURES = [  # (text to look for in what the tool printed, plain-language explanation)
    ("Model weights not found", "The detector's model file is missing from the 'models' folder, so nothing could be checked."),
    ("Could not open video", "That video file could not be opened. It may be damaged or in a format this computer cannot play."),
    ("video not found", "That video file could not be found."),
    ("No frames could be read", "No pictures could be read from that video. It may be damaged."),
    ("Not a folder", "That folder could not be found."),
    ("GPU still", "The graphics card stayed busy with another job for too long. Try again later."),
    ("out of memory", "The computer ran out of memory during the check. Close other programs and try again."),
    ("No module named", "A part of the software is missing (the Python environment is incomplete)."),
    ("10048", "Another program is already using the camera page's address (port 8000). Close it and try again."),
    ("address already in use", "Another program is already using the camera page's address (port 8000). Close it and try again."),
    ("PermissionError", "A file or folder could not be written. Check that the project folder is not read-only."),
]


def explain_failure(lines, what):
    text = "\n".join(lines).lower()
    for needle, plain in _FAILURES:
        if needle.lower() in text:
            return plain
    return f"{what} stopped because of a problem. The last lines in the box below say what happened."


class Config:
    """Everything the window needs to know; the self-test swaps in stand-ins."""

    def __init__(self, **kw):
        self.python = find_python()
        self.folder_tool = SCRIPT_DIR / "scan_folder.py"
        self.video_tool = SCRIPT_DIR / "scan_video.py"
        self.server_script = REPO_DIR / "server" / "server.py"
        self.scans_dir = REPO_DIR / "scans"
        self.lock_dir = REPO_DIR / "runs" / "gpu.lock"
        self.port = 8000
        self.grace_s = 15.0            # how long a cancelled scan gets to stop by itself
        self.health_timeout_s = 300.0  # how long the camera page may take to start (it loads the model)
        self.opener = getattr(os, "startfile", None)
        self.confirm = None            # function(question) -> bool; None = ask with a message box
        self.extra_env = {}
        self.__dict__.update(kw)


class Job:
    def __init__(self, kind, source=None, out_dir=None):
        self.kind, self.source, self.out_dir = kind, source, out_dir
        self.proc = None
        self.cancelled = False     # the user asked for it to stop
        self.forced = False        # it had to be ended by force
        self.holds_lock = False    # it has told us it is using the graphics card
        self.waiting_gpu = False   # it is waiting for the graphics card
        self.ready = False         # (server) the page answers
        self.done = False
        self.summary = ""
        self.tail = collections.deque(maxlen=60)


# ----------------------------------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------------------------------
class ScannerApp:
    POLL_MS = 80

    def __init__(self, root, cfg=None):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = root
        self.cfg = cfg or Config()
        self.q = queue.Queue()
        self.job = None            # the scan in progress
        self.server = None         # the camera page server this window started
        self.last_out_dir = None
        self.last_report = None
        self.lines = []            # everything shown in the text box
        self.status_history = []   # every status message shown (newest last)
        self.closed = False
        self._build()
        self._set_status("Choose what you want to do.", "info")
        self._refresh_buttons()
        self._after = root.after(self.POLL_MS, self._poll)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---- layout ----
    def _build(self):
        tk, ttk = self.tk, self.ttk
        root = self.root
        root.title("Pollen Scanner")
        root.minsize(680, 600)
        big = ("Segoe UI", 14, "bold")
        normal = ("Segoe UI", 11)
        pad = {"padx": 14, "pady": 5}

        tk.Label(root, text="Pollen Scanner", font=("Segoe UI", 20, "bold")).pack(anchor="w", padx=14, pady=(12, 0))
        tk.Label(root, text="Pick one of the three buttons. Results are saved in the 'scans' folder.",
                 font=normal).pack(anchor="w", padx=14)

        self.btn_folder = tk.Button(root, text="Check a folder of photos", font=big, height=2, command=self.pick_folder)
        self.btn_video = tk.Button(root, text="Check a video", font=big, height=2, command=self.pick_video)
        self.btn_server = tk.Button(root, text="Open the live camera page", font=big, height=2, command=self.start_server)
        for b in (self.btn_folder, self.btn_video, self.btn_server):
            b.pack(fill="x", **pad)

        self.status = tk.Label(root, text="", font=("Segoe UI", 12, "bold"), wraplength=640, justify="left", anchor="w")
        self.status.pack(fill="x", padx=14, pady=(10, 2))
        self.bar = ttk.Progressbar(root, mode="determinate", maximum=100)
        self.bar.pack(fill="x", padx=14, pady=2)
        self.detail = tk.Label(root, text="", font=normal, wraplength=640, justify="left", anchor="w")
        self.detail.pack(fill="x", padx=14)

        row = tk.Frame(root)
        row.pack(fill="x", padx=14, pady=6)
        self.btn_cancel = tk.Button(row, text="Cancel", font=normal, width=12, command=self.cancel)
        self.btn_stop_server = tk.Button(row, text="Stop the server", font=normal, width=16, command=self.stop_server)
        self.btn_open_folder = tk.Button(row, text="Open folder", font=normal, width=12, command=self.open_folder)
        self.btn_open_report = tk.Button(row, text="Open report", font=normal, width=12, command=self.open_report)
        for b in (self.btn_cancel, self.btn_stop_server, self.btn_open_folder, self.btn_open_report):
            b.pack(side="left", padx=(0, 8))

        tk.Label(root, text=CAUTION, font=("Segoe UI", 10), wraplength=640, justify="left", anchor="w",
                 bg="#fff3cd", padx=8, pady=6).pack(side="bottom", fill="x", padx=14, pady=(4, 12))

        box = tk.Frame(root)
        box.pack(fill="both", expand=True, padx=14, pady=(0, 4))
        scroll = tk.Scrollbar(box)
        scroll.pack(side="right", fill="y")
        self.text = tk.Text(box, height=12, wrap="word", font=("Consolas", 10), state="disabled",
                            yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.text.yview)

    # ---- small UI helpers ----
    _COLOURS = {"info": "#1c1f1a", "busy": "#8a5a00", "good": "#1b6e20", "bad": "#b71c1c"}

    def _set_status(self, text, kind="info"):
        self.status_history.append(text)
        self.status.config(text=text, fg=self._COLOURS.get(kind, "#1c1f1a"))

    def _log(self, line):
        self.lines.append(line)
        self.text.config(state="normal")
        self.text.insert("end", line + "\n")
        self.text.see("end")
        self.text.config(state="disabled")

    def _busy_bar(self, on):
        self.bar.stop()
        if on:
            self.bar.config(mode="indeterminate")
            self.bar.start(60)
        else:
            self.bar.config(mode="determinate", value=0)

    def _set_bar(self, percent):
        if str(self.bar.cget("mode")) != "determinate":
            self.bar.stop()
            self.bar.config(mode="determinate")
        self.bar.config(value=max(0.0, min(100.0, percent)))

    def _refresh_buttons(self):
        def en(b, on):
            b.config(state="normal" if on else "disabled")
        idle = self.job is None and self.server is None
        for b in (self.btn_folder, self.btn_video, self.btn_server):
            en(b, idle)
        en(self.btn_cancel, self.job is not None and not self.job.cancelled)
        en(self.btn_stop_server, self.server is not None and not self.server.cancelled)
        en(self.btn_open_folder, self.last_out_dir is not None and Path(self.last_out_dir).is_dir())
        en(self.btn_open_report, self.last_report is not None and Path(self.last_report).is_file())

    def _open(self, target):
        try:
            self.cfg.opener(str(target))
            return True
        except Exception as err:
            self._log(f"(Could not open {target}: {err})")
            return False

    def open_folder(self):
        if self.last_out_dir and Path(self.last_out_dir).is_dir():
            self._open(self.last_out_dir)

    def open_report(self):
        if self.last_report and Path(self.last_report).is_file():
            self._open(self.last_report)

    # ---- starting a scan ----
    def pick_folder(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(parent=self.root, title="Choose the folder that holds the photos", mustexist=True)
        if folder:
            self.start_scan("folder", folder)

    def pick_video(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.root, title="Choose the video to check",
                                          filetypes=[("Videos", VIDEO_PATTERNS), ("All files", "*.*")])
        if path:
            self.start_scan("video", path)

    def start_scan(self, kind, source):
        """Start checking a folder ('folder') or a video ('video'). Returns True if a scan was started."""
        if self.job is not None or self.server is not None:
            self._set_status("Something is already running. Stop it first.", "bad")
            return False
        source = Path(source)
        self.detail.config(text="")
        if kind == "folder":
            if not source.is_dir():
                self._set_status("That folder could not be found.", "bad")
                return False
            n = count_photos(source)
            if n == 0:
                self._set_status("No photos found in that folder. Choose the folder that holds the photo files "
                                 "(JPG, PNG or TIFF).", "bad")
                return False
            tool, what = self.cfg.folder_tool, f"Checking {n} photo{'' if n == 1 else 's'} from {source}"
        else:
            if not source.is_file():
                self._set_status("That video file could not be found.", "bad")
                return False
            tool, what = self.cfg.video_tool, f"Checking the video {source.name}"
        try:
            out_dir = new_out_dir(self.cfg.scans_dir, kind, source)
        except OSError as err:
            self._set_status(f"Could not create a folder for the results in {self.cfg.scans_dir}.", "bad")
            self._log(str(err))
            return False

        job = Job(kind, source, out_dir)
        cmd = [self.cfg.python, "-u", str(Path(__file__).resolve()), "--run-tool", str(tool), str(source), "--out", str(out_dir)]
        try:
            job.proc = self._spawn(cmd, stdin=subprocess.PIPE)
            attach_job(job.proc, kill_on_close=False)
        except OSError as err:
            self._set_status("The check could not be started (the Python environment could not be run).", "bad")
            self._log(str(err))
            self._remove_if_empty(out_dir)
            return False
        self.job = job
        self.last_out_dir, self.last_report = out_dir, None
        self._log("")
        self._log(f"--- {what} ---")
        self._log(f"Results folder: {out_dir}")
        self._set_status(what + " ...", "busy")
        self._busy_bar(True)
        self._refresh_buttons()
        threading.Thread(target=self._reader, args=(self.q, job), daemon=True).start()
        return True

    def _spawn(self, cmd, stdin):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env.update(self.cfg.extra_env)
        return subprocess.Popen(cmd, cwd=str(REPO_DIR), stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env, creationflags=NO_WINDOW)

    # The worker threads below are given the queue and settings only, never the window: Tk objects
    # must not be kept alive (or released) by another thread.
    @staticmethod
    def _reader(q, job):
        """Worker thread: pass on each printed line, then the exit code."""
        try:
            for line in job.proc.stdout:
                q.put(("line", job, line.rstrip("\r\n").split("\r")[-1]))
        except Exception:
            pass
        q.put(("exit", job, job.proc.wait()))

    # ---- stopping a scan ----
    def cancel(self):
        job = self.job
        if job is None or job.cancelled or job.done:
            return
        job.cancelled = True
        self._set_status("Stopping ...", "busy")
        self._refresh_buttons()
        threading.Thread(target=self._stop_scan, args=(self.q, job, self.cfg), daemon=True).start()

    @staticmethod
    def _stop_scan(q, job, cfg):
        """Worker thread: ask the tool to stop; end it by force if it does not."""
        proc = job.proc
        try:
            proc.stdin.write("stop\n")
            proc.stdin.flush()
            proc.stdin.close()
        except Exception:
            pass
        # While it is only waiting for the graphics card it sleeps for a minute at a time and holds nothing.
        grace = 1.0 if (job.waiting_gpu and not job.holds_lock) else cfg.grace_s
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            job.forced = True
            kill_tree(proc)
            if job.holds_lock and release_stale_lock(cfg.lock_dir, LOCK_OWNERS[job.kind]):
                q.put(("line", job, "(The graphics card was handed back.)"))

    # ---- the camera page ----
    def start_server(self):
        if self.job is not None or self.server is not None:
            self._set_status("Something is already running. Stop it first.", "bad")
            return False
        self.detail.config(text="")
        url = f"http://localhost:{self.cfg.port}/"
        if health_ok(self.cfg.port, timeout=1.0):
            self._set_status("The camera page was already running, so it has been opened in your browser. "
                             "It was not started by this window, so this window will not stop it.", "good")
            self._open(url)
            return False
        job = Job("server")
        try:
            job.proc = self._spawn([self.cfg.python, "-u", str(self.cfg.server_script)], stdin=subprocess.DEVNULL)
            attach_job(job.proc, kill_on_close=True)
        except OSError as err:
            self._set_status("The camera page could not be started (the Python environment could not be run).", "bad")
            self._log(str(err))
            return False
        self.server = job
        self._log("")
        self._log("--- Starting the live camera page ---")
        self._set_status("Starting the camera page. Getting the detector ready can take a minute ...", "busy")
        self._busy_bar(True)
        self._refresh_buttons()
        threading.Thread(target=self._reader, args=(self.q, job), daemon=True).start()
        threading.Thread(target=self._wait_health, args=(self.q, job, self.cfg), daemon=True).start()
        return True

    @staticmethod
    def _wait_health(q, job, cfg):
        deadline = time.time() + cfg.health_timeout_s
        while time.time() < deadline and job.proc.poll() is None and not job.cancelled:
            if health_ok(cfg.port):
                if job.proc.poll() is None and not job.cancelled:
                    q.put(("ready", job, None))
                return
            time.sleep(0.5)
        if job.proc.poll() is None and not job.cancelled:
            q.put(("timeout", job, None))

    def stop_server(self):
        job = self.server
        if job is None or job.cancelled or job.done:
            return
        job.cancelled = True
        self._set_status("Stopping the camera page ...", "busy")
        self._refresh_buttons()
        threading.Thread(target=kill_tree, args=(job.proc,), daemon=True).start()

    # ---- events from the worker threads ----
    def _poll(self):
        if self.closed:
            return
        self.drain()
        self._after = self.root.after(self.POLL_MS, self._poll)

    def drain(self):
        while True:
            try:
                what, job, value = self.q.get_nowait()
            except queue.Empty:
                return
            if what == "line":
                self._on_line(job, value)
            elif what == "exit":
                self._on_exit(job, value)
            elif what == "ready" and not job.done and not job.cancelled:
                job.ready = True
                self._busy_bar(False)
                self._set_status("The camera page is running and has been opened in your browser "
                                 f"(http://localhost:{self.cfg.port}). Press 'Stop the server' when you are done.", "good")
                self._open(f"http://localhost:{self.cfg.port}/")
            elif what == "timeout" and not job.done and not job.cancelled:
                job.cancelled = job.forced = True
                self._log("(The camera page did not answer in time; stopping it.)")
                threading.Thread(target=kill_tree, args=(job.proc,), daemon=True).start()

    def _on_line(self, job, line):
        if not line.strip():
            return
        self._log(line)
        job.tail.append(line)
        if job.kind == "server" or job.cancelled:
            return
        if line.startswith("GPU is in use by"):
            job.waiting_gpu = True
            m = re.search(r"in use by '([^']*)'.*waited (\d+) min", line)
            who = f" ({m.group(1)})" if m and m.group(1) not in ("", "?", "unknown") else ""
            waited = f" Waited {m.group(2)} min so far." if m else ""
            self._set_status(f"The graphics card is busy with another job{who}. The check will start by itself "
                             f"when that job finishes.{waited} You can leave this open, or press Cancel.", "busy")
            return
        if line.startswith("Loading model"):
            job.waiting_gpu = False
            job.holds_lock = not ("on CPU" in line or "device: cpu" in line)
            self._set_status("Getting the detector ready (this can take a minute) ...", "busy")
            return
        m = re.match(r"^\[(\d+)/(\d+)\]", line)  # scan_folder: [3/120] name: verdict ... ETA 4m10s
        if m:
            i, n = int(m.group(1)), max(1, int(m.group(2)))
            self._set_bar(100.0 * i / n)
            eta = re.search(r"ETA (\S+)", line)
            self._set_status(f"Checked photo {i} of {n}" + (f", about {eta.group(1)} left" if eta and i < n else ""), "busy")
            return
        m = re.search(r"(\d+(?:\.\d+)?)%\s+ETA (\S+)", line)  # scan_video:   0:12 of video  41.0%  ETA 0:20 ...
        if m:
            self._set_bar(float(m.group(1)))
            self._set_status(f"{float(m.group(1)):.0f}% of the video checked, about {m.group(2)} left", "busy")
            return
        if line.startswith("Done:") or re.match(r"^(No pollen sightings|\d+ pollen sightings?) in ", line):
            job.summary = line.strip().removeprefix("Done:").strip().rstrip(".")
        elif line.startswith("Interrupted"):
            self._set_status("Stopping ...", "busy")

    def _on_exit(self, job, rc):
        job.done = True
        self._busy_bar(False)
        if job.kind == "server":
            self.server = None
            if job.forced and not job.ready:
                self._set_status("The camera page did not start in time, so it was stopped. "
                                 "The graphics card may be busy with another job; try again later.", "bad")
            elif job.cancelled:
                self._set_status("The camera page is stopped.", "info")
            elif job.ready:
                self._set_status("The camera page stopped by itself. Press the button to start it again.", "bad")
            else:
                self._set_status("The camera page could not start. " + explain_failure(job.tail, "It"), "bad")
            self._refresh_buttons()
            return

        self.job = None
        report = job.out_dir / "report.html"
        have_report = report.is_file()
        self.last_report = report if have_report else None
        what = "The photo check" if job.kind == "folder" else "The video check"
        if job.cancelled:
            self._set_status("Stopped." + (" A report of what was checked before stopping is in the results folder "
                                           "(press 'Open report')." if have_report else " Nothing was finished."), "info")
        elif rc == 0 and have_report:
            self._set_bar(100)
            self._set_status("Finished" + (f": {job.summary}" if job.summary else "") +
                             ". The report has been opened in your browser.", "good")
            self._open(report)
        elif rc == 0:
            self._set_status(f"{what} ended but did not write a report. The last lines in the box below say why.", "bad")
        else:
            self._set_status(explain_failure(job.tail, what), "bad")
        if not have_report:
            self._remove_if_empty(job.out_dir)
        self.detail.config(text=f"Results folder: {job.out_dir}" if job.out_dir.is_dir() else "")
        self._refresh_buttons()

    @staticmethod
    def _remove_if_empty(folder):
        """Tidy away a results folder in which nothing was written."""
        try:
            for sub in sorted(Path(folder).rglob("*"), reverse=True):
                if sub.is_dir():
                    sub.rmdir()   # fails, and stops the tidy-up, if anything was written
                else:
                    return
            Path(folder).rmdir()
        except OSError:
            pass

    # ---- closing ----
    def on_close(self):
        running = self.job is not None or self.server is not None
        if self.job is not None and not self.job.cancelled:
            question = "A check is still running. Stop it and close?"
            if self.cfg.confirm is not None:
                ok = self.cfg.confirm(question)
            else:
                from tkinter import messagebox
                ok = messagebox.askokcancel("Pollen Scanner", question, parent=self.root)
            if not ok:
                return
        if running:
            try:
                self.root.withdraw()
            except Exception:
                pass
        self.shutdown()
        self.closed = True
        try:
            self.root.after_cancel(self._after)
        except Exception:
            pass
        self.root.destroy()

    def shutdown(self):
        """Stop everything this window started, and wait until it is gone."""
        job, server = self.job, self.server
        if server is not None:
            server.cancelled = True
            kill_tree(server.proc)
        if job is not None:
            if not job.cancelled:
                job.cancelled = True
                self._stop_scan(self.q, job, self.cfg)
            else:  # a stop is already under way in a worker thread
                try:
                    job.proc.wait(timeout=self.cfg.grace_s + 30)
                except Exception:
                    kill_tree(job.proc)
            kill_tree(job.proc)


# ----------------------------------------------------------------------------------------------
# Self-test (stand-in tools, no model, no graphics card, no browser, window never shown)
# ----------------------------------------------------------------------------------------------
_FAKE_TOOL = r'''
import os, sys, time
from pathlib import Path
mode = os.environ.get("FAKE_MODE", "ok")
src = sys.argv[1]
out = Path(sys.argv[sys.argv.index("--out") + 1])
lock = Path(os.environ["FAKE_LOCK"])
owner = os.environ.get("FAKE_OWNER", "scan-folder")
def say(s): print(s, flush=True)
def take():
    os.mkdir(lock); (lock / "owner.txt").write_text(owner, encoding="utf-8")
def give():
    (lock / "owner.txt").unlink(); os.rmdir(lock)
def report(): (out / "report.html").write_text("<html>fake report</html>", encoding="utf-8")
say(f"PID {os.getpid()}")
if mode == "weights":
    raise SystemExit("Model weights not found: nowhere.pt")
if mode == "crash":
    raise RuntimeError("boom")
if mode == "noreport":
    say("Done: nothing"); sys.exit(0)
if mode == "gpuwait":
    say("GPU is in use by 'train'; waiting 60 s (waited 0 min so far)")
    time.sleep(1.5)
if mode == "gpuwait_forever":
    while True:
        say("GPU is in use by 'train'; waiting 60 s (waited 0 min so far)")
        time.sleep(60)
if mode == "video":
    say("Video: clip.mp4, 30.00 frames/s, 300 frames; checking every 10 frames.")
    take(); say("Loading model fake.pt (device: 0)")
    for k in range(1, 5):
        time.sleep(0.15)
        say(f"  0:0{k} of video  {k * 25.0:5.1f}%  ETA 0:0{4 - k}  2.00 frames/s checked  1 sighting so far")
    report(); give()
    say(""); say("1 pollen sighting in 10 seconds of video."); say(f"Report: {out / 'report.html'}")
    sys.exit(0)
say(f"3 photos in {src}; checking 3")
take()
say("Loading model fake.pt on GPU 0")
if mode == "stubborn":       # ignores the polite request, like a tool stuck inside the graphics driver
    while True:
        try:
            time.sleep(0.2)
        except KeyboardInterrupt:
            say("ignoring the interrupt")
n = 400 if mode == "slow" else 3
try:
    for i in range(1, n + 1):
        time.sleep(0.15)
        say(f"[{i}/{n}] photo_{i}.jpg: clear  12.0 MP 0.2s  ETA 0m0{n - i}s")
except KeyboardInterrupt:
    say("Interrupted: writing the report for the photos checked so far. Run again with --resume to finish.")
finally:
    give(); report()
say("Done: 3 photos checked, 1 flagged (1 detected, 0 possible)")
say(f"Report: {out / 'report.html'}")
'''

_FAKE_SERVER = r'''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
print(f"PID {os.getpid()}", flush=True)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "weights":
    raise SystemExit("Model weights not found: nowhere.pt (set MODEL_PATH to your .pt file)")
print("Loading YOLO model (fake)", flush=True)
time.sleep(3600 if mode == "never" else 1.0)
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": "ok"}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(os.environ["FAKE_PORT"])), H).serve_forever()
'''


def self_test():
    import shutil
    import socket
    import tempfile
    import tkinter as tk

    tmp = Path(tempfile.mkdtemp(prefix="scan_gui_test_"))
    fake_tool, fake_server = tmp / "fake_tool.py", tmp / "fake_server.py"
    fake_tool.write_text(_FAKE_TOOL, encoding="utf-8")
    fake_server.write_text(_FAKE_SERVER, encoding="utf-8")
    photos = tmp / "photos"
    photos.mkdir()
    (photos / "a.jpg").write_bytes(b"x")
    empty = tmp / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("no photos here", encoding="utf-8")
    video = tmp / "clip.mp4"
    video.write_bytes(b"x")
    lock = tmp / "gpu.lock"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    results, started_pids = [], []

    def check(name, ok, extra=""):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{extra}]" if extra and not ok else ""), flush=True)

    class Case:
        """A hidden window with stand-in tools."""

        def __init__(self, mode="ok", **kw):
            self.opened = []
            self.root = tk.Tk()
            self.root.withdraw()
            cfg = Config(python=sys.executable, folder_tool=fake_tool, video_tool=fake_tool, server_script=fake_server,
                         scans_dir=tmp / "scans", lock_dir=lock, port=port, grace_s=10.0, health_timeout_s=30.0,
                         opener=self.opened.append, confirm=lambda q: True,
                         extra_env={"FAKE_MODE": mode, "FAKE_LOCK": str(lock), "FAKE_PORT": str(port)})
            cfg.__dict__.update(kw)
            self.app = ScannerApp(self.root, cfg)

        def pump(self, cond, timeout=25.0):
            end = time.time() + timeout
            while time.time() < end:
                self.root.update()
                if cond():
                    return True
                time.sleep(0.02)
            return False

        def pids(self):
            found = [int(l.split()[1]) for l in self.app.lines if re.match(r"^PID \d+$", l)]
            started_pids.extend(found)
            return found

        def gone(self, timeout=8.0):
            """Every process the stand-in reported is no longer running."""
            end = time.time() + timeout
            while time.time() < end:
                if not any(pid_alive(p) for p in self.pids()):
                    return True
                time.sleep(0.1)
            return False

        def status(self):
            return self.app.status_history[-1]

        def close(self):
            if not self.app.closed:
                self.app.on_close()
            import gc
            gc.collect()  # release the Tk objects here, in the main thread

    def scans():
        return sorted(p.name for p in (tmp / "scans").iterdir()) if (tmp / "scans").is_dir() else []

    try:
        # 1. folder scan runs to the end
        c = Case("ok")
        seen = []
        check("folder: scan starts", c.app.start_scan("folder", photos))
        check("folder: buttons locked and Cancel enabled while running",
              str(c.app.btn_folder["state"]) == "disabled" and str(c.app.btn_cancel["state"]) == "normal")
        c.pump(lambda: seen.append(len(c.app.lines)) or c.app.job is None)
        out = c.app.last_out_dir
        check("folder: progress lines streamed one by one", "[2/3] photo_2.jpg: clear  12.0 MP 0.2s  ETA 0m01s" in c.app.lines
              and len(set(seen)) >= 4, f"distinct line counts seen: {len(set(seen))}")
        check("folder: progress shown in plain words", any("Checked photo 2 of 3" in s for s in c.app.status_history))
        check("folder: finished message with the tool's summary", c.status().startswith("Finished: 3 photos checked, 1 flagged"), c.status())
        check("folder: report.html opened once", c.opened == [str(out / "report.html")], str(c.opened))
        check("folder: results in a dated folder under scans/", out.parent == tmp / "scans" and
              re.match(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_photos_photos$", out.name) is not None, out.name)
        check("folder: Open folder / Open report enabled, Cancel disabled, big buttons back",
              all(str(b["state"]) == "normal" for b in (c.app.btn_open_folder, c.app.btn_open_report, c.app.btn_folder))
              and str(c.app.btn_cancel["state"]) == "disabled")
        c.app.open_folder()
        check("folder: 'Open folder' opens the results folder", c.opened[-1] == str(out))
        check("folder: tool process ended, lock released", c.gone() and not lock.exists())
        c.close()

        # 2. video scan runs to the end
        c = Case("video")
        c.app.start_scan("video", video)
        c.pump(lambda: c.app.job is None)
        check("video: percent progress shown", any("50% of the video checked" in s for s in c.app.status_history))
        check("video: finished with the sightings line", c.status().startswith("Finished: 1 pollen sighting in 10 seconds of video"), c.status())
        check("video: report.html opened", c.opened == [str(c.app.last_out_dir / "report.html")])
        check("video: dated folder named after the video", c.app.last_out_dir.name.endswith("_video_clip"))
        check("video: tool process ended, lock released", c.gone() and not lock.exists())
        c.close()

        # 3. cancel: the tool stops by itself (as scan_folder does on Ctrl+C)
        c = Case("slow")
        c.app.start_scan("folder", photos)
        c.pump(lambda: any(l.startswith("[2/") for l in c.app.lines))
        job = c.app.job
        c.app.cancel()
        c.pump(lambda: c.app.job is None)
        check("cancel: tool was interrupted politely and stopped by itself (not by force)",
              any(l.startswith("Interrupted") for l in c.app.lines) and not job.forced)
        check("cancel: status says stopped, partial report offered, browser not opened",
              c.status().startswith("Stopped.") and "Open report" in c.status() and c.opened == [], c.status())
        check("cancel: process gone, lock released by the tool", c.gone() and not lock.exists())
        check("cancel: window usable again", str(c.app.btn_folder["state"]) == "normal")
        c.close()

        # 4. cancel: the tool ignores the request -> ended by force, its lock removed
        c = Case("stubborn", grace_s=2.0)
        c.app.start_scan("folder", photos)
        c.pump(lambda: "Loading model fake.pt on GPU 0" in c.app.lines)
        check("force: stand-in holds the lock", (lock / "owner.txt").is_file())
        c.app.cancel()
        c.pump(lambda: c.app.job is None)
        c.pump(lambda: not lock.exists(), 5)
        check("force: process tree ended after the grace time", c.gone() and "ignoring the interrupt" in c.app.lines)
        check("force: its abandoned lock was removed", not lock.exists())
        check("force: no report -> empty results folder tidied away, status 'Stopped. Nothing was finished.'",
              not c.app.last_out_dir.exists() and c.status() == "Stopped. Nothing was finished.", c.status())
        c.close()

        # 5. forced stop never removes a lock that names another owner
        c = Case("stubborn", grace_s=2.0, extra_env={"FAKE_MODE": "stubborn", "FAKE_LOCK": str(lock), "FAKE_OWNER": "someone-else"})
        c.app.start_scan("folder", photos)
        c.pump(lambda: "Loading model fake.pt on GPU 0" in c.app.lines)
        c.app.cancel()
        c.pump(lambda: c.app.job is None)
        time.sleep(0.3)
        check("force: a lock naming another owner is left alone", c.gone() and (lock / "owner.txt").is_file())
        shutil.rmtree(lock, ignore_errors=True)
        c.close()

        # 6. graphics card busy: message surfaced, then the scan carries on
        c = Case("gpuwait")
        c.app.start_scan("folder", photos)
        c.pump(lambda: c.app.job is None)
        check("gpu busy: plain message shown while waiting",
              any(s.startswith("The graphics card is busy with another job (train)") for s in c.app.status_history))
        check("gpu busy: scan then finished and report opened", c.status().startswith("Finished") and len(c.opened) == 1)
        c.gone()
        c.close()

        # 7. graphics card busy and the user cancels: ended quickly, nobody's lock touched
        os.mkdir(lock)
        (lock / "owner.txt").write_text("train", encoding="utf-8")
        c = Case("gpuwait_forever")
        c.app.start_scan("folder", photos)
        c.pump(lambda: any("graphics card is busy" in s for s in c.app.status_history))
        t0 = time.time()
        c.app.cancel()
        c.pump(lambda: c.app.job is None)
        check("gpu busy + cancel: stopped without waiting out the grace time", time.time() - t0 < 8 and c.gone(), f"{time.time() - t0:.1f}s")
        check("gpu busy + cancel: the other job's lock is untouched", (lock / "owner.txt").read_text() == "train")
        shutil.rmtree(lock)
        c.close()

        # 8. error paths
        c = Case("ok")
        before = scans()
        check("error: empty folder -> nothing started", c.app.start_scan("folder", empty) is False and c.app.job is None)
        check("error: 'No photos found in that folder'", c.status().startswith("No photos found in that folder"), c.status())
        check("error: missing folder / missing video reported", c.app.start_scan("folder", tmp / "nope") is False
              and c.status() == "That folder could not be found." and c.app.start_scan("video", tmp / "nope.mp4") is False
              and c.status() == "That video file could not be found.")
        check("error: no results folder created for these", scans() == before)
        c.close()

        for mode, expect in (("weights", "The detector's model file is missing"),
                             ("crash", "The photo check stopped because of a problem"),
                             ("noreport", "The photo check ended but did not write a report")):
            c = Case(mode)
            c.app.start_scan("folder", photos)
            c.pump(lambda: c.app.job is None)
            check(f"error: tool failure '{mode}' explained, browser not opened, window usable",
                  c.status().startswith(expect) and c.opened == [] and str(c.app.btn_folder["state"]) == "normal", c.status())
            check(f"error: '{mode}' left no process and no empty folder", c.gone() and not c.app.last_out_dir.exists())
            c.close()

        # 9. closing the window during a scan stops it
        c = Case("slow")
        c.app.start_scan("folder", photos)
        c.pump(lambda: any(l.startswith("[1/") for l in c.app.lines))
        pids = c.pids()
        c.close()
        check("close during scan: process stopped, lock released", c.app.closed and bool(pids) and c.gone() and not lock.exists())

        # 10. camera page: start, wait for /health, open, stop
        c = Case("ok")
        check("server: starts", c.app.start_server())
        check("server: scan buttons locked while it runs", str(c.app.btn_folder["state"]) == "disabled")
        check("server: nothing opened before /health answers", c.opened == [] and c.app.server is not None)
        c.pump(lambda: c.app.server is not None and c.app.server.ready)
        check("server: page opened once it answered", c.opened == [f"http://localhost:{port}/"] and health_ok(port), str(c.opened))
        check("server: 'Stop the server' enabled", str(c.app.btn_stop_server["state"]) == "normal")
        check("server: a scan cannot be started meanwhile", c.app.start_scan("folder", photos) is False)
        c.app.stop_server()
        c.pump(lambda: c.app.server is None)
        check("server: stopped, process gone, page no longer answers",
              c.status() == "The camera page is stopped." and c.gone() and not health_ok(port, 0.5), c.status())
        c.close()

        # 11. camera page: closing the window stops the server
        c = Case("ok")
        c.app.start_server()
        c.pump(lambda: c.app.server is not None and c.app.server.ready)
        pids = c.pids()
        c.close()
        check("server: closing the window stops it", bool(pids) and c.gone() and not health_ok(port, 0.5))

        # 12. camera page: fails to start / never answers
        c = Case("weights")
        c.app.start_server()
        c.pump(lambda: c.app.server is None)
        check("server: start failure explained", c.status().startswith("The camera page could not start. The detector's model file is missing")
              and c.opened == [] and c.gone(), c.status())
        c.close()

        c = Case("never", health_timeout_s=2.0)
        c.app.start_server()
        c.pump(lambda: c.app.server is None)
        check("server: no answer in time -> stopped and explained", c.status().startswith("The camera page did not start in time")
              and c.opened == [] and c.gone(), c.status())
        c.close()

        # 13. a camera page somebody else started is opened but never stopped
        other = subprocess.Popen([sys.executable, str(fake_server)], env=dict(os.environ, FAKE_PORT=str(port)),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                 creationflags=NO_WINDOW)
        try:
            end = time.time() + 15
            while time.time() < end and not health_ok(port, 0.5):
                time.sleep(0.2)
            c = Case("ok")
            check("foreign server: page opened, nothing started", c.app.start_server() is False and c.app.server is None
                  and c.opened == [f"http://localhost:{port}/"])
            c.close()
            check("foreign server: still running after the window closed", other.poll() is None and health_ok(port))
        finally:
            other.kill()
            other.wait(timeout=10)

        # 14. if this program dies without tidying up, its camera page server dies with it and a scan stops itself
        helper = tmp / "abandon.py"
        helper.write_text(
            "import os, sys, subprocess, time\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import scan_gui\n"
            "kind = sys.argv[2]\n"
            "if kind == 'server':\n"
            "    p = subprocess.Popen([sys.executable, '-u', sys.argv[3]], stdin=subprocess.DEVNULL)\n"
            "    print('TIED', scan_gui.attach_job(p, True), flush=True)\n"
            "else:\n"
            "    p = subprocess.Popen([sys.executable, '-u', os.path.join(sys.argv[1], 'scan_gui.py'), '--run-tool',\n"
            "                          sys.argv[3], sys.argv[4], '--out', sys.argv[5]], stdin=subprocess.PIPE)\n"
            "time.sleep(3)\n"
            "os._exit(1)\n", encoding="utf-8")
        for kind, args, env in (("server", [str(fake_server)], {"FAKE_PORT": str(port)}),
                                ("scan", [str(fake_tool), str(photos), str(tmp)], {"FAKE_MODE": "slow", "FAKE_LOCK": str(lock)})):
            r = subprocess.run([sys.executable, str(helper), str(SCRIPT_DIR), kind] + args, env=dict(os.environ, **env),
                               capture_output=True, text=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=60)
            pids = [int(l.split()[1]) for l in r.stdout.splitlines() if re.match(r"^PID \d+$", l)]
            started_pids.extend(pids)
            end = time.time() + 10
            while time.time() < end and any(pid_alive(p) for p in pids):
                time.sleep(0.1)
            if kind == "server":
                check("abandoned: the camera page server ends when this program dies",
                      "TIED True" in r.stdout and bool(pids) and not any(pid_alive(p) for p in pids), r.stdout + r.stderr)
            else:
                check("abandoned: a scan stops itself and gives the lock back when this program dies",
                      bool(pids) and not any(pid_alive(p) for p in pids) and "Interrupted" in r.stdout and not lock.exists(),
                      r.stdout[-300:] + r.stderr[-300:])

        # 15. the real tools exist where the window expects them
        real = Config()
        check("real tools found", all(Path(p).is_file() for p in (real.python, real.folder_tool, real.video_tool, real.server_script)))
    finally:
        end = time.time() + 5
        while time.time() < end and any(pid_alive(p) for p in started_pids):
            time.sleep(0.2)
        left = sorted({p for p in started_pids if pid_alive(p)})
        if left and os.name == "nt":  # Windows reuses process numbers: only count ones still running our stand-ins
            try:
                listing = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_Process | ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.CommandLine }"],
                    capture_output=True, text=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=60).stdout
                ours = {int(l.split("|", 1)[0]) for l in listing.splitlines()
                        if "|" in l and l.split("|", 1)[0].isdigit() and tmp.name in l}
                left = [p for p in left if p in ours]
            except Exception:
                pass
        check("nothing left running", not left, f"still alive: {left}")
        shutil.rmtree(tmp, ignore_errors=True)
        check("temporary folder removed", not tmp.exists())

    print(f"\n{sum(results)}/{len(results)} checks passed", flush=True)
    return 0 if all(results) else 1


# ----------------------------------------------------------------------------------------------
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--run-tool"]:
        return run_tool(argv[1:])
    if argv[:1] == ["--self-test"]:
        return self_test()
    try:
        import tkinter as tk
        root = tk.Tk()
        ScannerApp(root)
        root.mainloop()
    except Exception:
        # Started without a console (pythonw), so say what went wrong in a box and in a file.
        import traceback
        detail = traceback.format_exc()
        try:
            (REPO_DIR / "scans").mkdir(exist_ok=True)
            (REPO_DIR / "scans" / "scanner_error.txt").write_text(detail, encoding="utf-8")
        except OSError:
            pass
        try:
            ctypes.windll.user32.MessageBoxW(0, "Pollen Scanner could not start.\n\n" + detail[-600:], "Pollen Scanner", 0x10)
        except Exception:
            pass
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
