"""Run every tests/test_*.py and print one PASS / FAIL / SKIP line per file.

    python tests/run_all.py            run everything
    python tests/run_all.py grouping   run only the files whose name contains "grouping"

Each test file is a plain script that is run on its own with the same Python that runs this
one, so no test runner has to be installed. A file passes when it exits with code 0.

Skip convention: a test file that cannot run because something it needs is missing (Node.js
is not installed, a data file that is not in the repository is absent, ...) prints the reason
and exits with code 77. That is reported as SKIP and does not make the run fail.

Exit code of this script: 0 when nothing failed, 1 when at least one file failed (or no test
files were found).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

SKIP_CODE = 77
TIMEOUT = 900        # seconds per file
TAIL_LINES = 40      # lines of output shown for a failing file

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent


def run_one(path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    start = time.perf_counter()
    try:
        done = subprocess.run([sys.executable, str(path)], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=TIMEOUT)
        code, raw = done.returncode, done.stdout
    except subprocess.TimeoutExpired as e:
        code, raw = "timeout", (e.stdout or b"") + f"\n(timed out after {TIMEOUT} s)".encode()
    return code, raw.decode("utf-8", errors="replace"), time.perf_counter() - start


def tail(text, n):
    lines = text.rstrip().splitlines()
    return lines[-n:]


def main(argv):
    wanted = argv[1:]
    files = sorted(p for p in TESTS.glob("test_*.py") if not wanted or any(w in p.name for w in wanted))
    if not files:
        print("no test files found in", TESTS)
        return 1
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    failed = []
    for path in files:
        code, out, seconds = run_one(path)
        status = "PASS" if code == 0 else "SKIP" if code == SKIP_CODE else "FAIL"
        counts[status] += 1
        line = f"{status}  {path.name}  ({seconds:.1f} s)"
        if status == "SKIP":
            reason = tail(out, 1)
            text = reason[0].strip() if reason else ""
            if text.upper().startswith("SKIP"):
                text = text[4:].lstrip(" :-")
            line += "  " + (text or "no reason given")
        elif status == "FAIL":
            line += f"  exit code {code}"
            failed.append(path.name)
        print(line, flush=True)
        if status == "FAIL":
            for row in tail(out, TAIL_LINES):
                print("    | " + row)
            sys.stdout.flush()
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
          + (":  " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
