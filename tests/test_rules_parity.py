"""Do the three copies of the grouping rules agree?

The rules that turn raw detection boxes into clusters and a verdict exist three times:
  * JavaScript in demo/index.html      (groupDetections, report, trackLive)
  * JavaScript in server/index.html    (the same functions)
  * Python in server/grouping.py       (used by the server API and the scoring tools)

This test pulls the JavaScript out of both pages by text, runs it in Node.js on a few
thousand random and adversarial detection sets, runs server/grouping.py on the same sets,
and asserts identical verdicts, groups, members and group boxes. It also checks that the
blocks the two pages are meant to share are textually identical, and (if a Python port of
trackLive exists) compares the live-mode tracker on random frame sequences.

Run:  python tests/test_rules_parity.py          (needs `node` on PATH; no GPU, no network)
"""
import difflib
import importlib.util
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import grouping  # noqa: E402

PAGES = {"demo": ROOT / "demo" / "index.html", "server": ROOT / "server" / "index.html"}

# Functions that must be the same text in both pages, and the constants each one must have.
SHARED_FUNCTIONS = ["groupDetections", "drawGroups", "trackLive"]
REQUIRED_CONSTANTS = {
    "groupDetections": ["CORE_CONF"],
    "drawGroups": [],
    "trackLive": ["LIVE_WINDOW", "LIVE_NEEDED", "LIVE_GRACE"],
}
# The line in `report` that turns groups into a level. The Node harness below re-derives the
# verdict the same way, so if a page changes this line the harness must be changed with it.
REPORT_LEVEL_RULE = 'groups.some(g => g.strong) ? "found" : groups.length ? "possible" : "clear"'

TOLERANCE = 1e-6
SEED = 20261222
MAX_SHOWN = 5  # mismatches printed in full


# ---------------------------------------------------------------- pulling JS out of HTML
def _skip_string(src, i):
    """src[i] opens a ' " or ` string; return the index just past its end."""
    quote = src[i]
    i += 1
    while i < len(src):
        c = src[i]
        if c == "\\":
            i += 2
            continue
        if c == quote:
            return i + 1
        if quote == "`" and c == "$" and src[i + 1:i + 2] == "{":
            i = _match(src, i + 1, "{", "}")  # a ${ ... } inside a template string
            continue
        i += 1
    raise AssertionError("unterminated string while reading JavaScript")


def _match(src, start, opener, closer):
    """src[start] is `opener`; return the index just past the matching `closer`.

    Skips strings, template strings and comments. Regular-expression literals are not
    understood (none of the rule functions use one containing a bracket).
    """
    assert src[start] == opener
    depth = 0
    i = start
    while i < len(src):
        c = src[i]
        if c in "'\"`":
            i = _skip_string(src, i)
            continue
        if src.startswith("//", i):
            i = src.find("\n", i)
            if i < 0:
                break
            continue
        if src.startswith("/*", i):
            i = src.index("*/", i) + 2
            continue
        if c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise AssertionError(f"no matching {closer!r} found while reading JavaScript")


def extract_function(src, name, where):
    found = list(re.finditer(r"(?:async\s+)?function\s+" + re.escape(name) + r"\s*\(", src))
    assert found, f"{where}: `function {name}(` not found - was it renamed or removed?"
    assert len(found) == 1, f"{where}: `function {name}(` is defined {len(found)} times"
    m = found[0]
    after_params = _match(src, m.end() - 1, "(", ")")
    brace = src.index("{", after_params)
    return src[m.start():_match(src, brace, "{", "}")]


def extract_const(src, name, where, required=True):
    """The whole `const ... NAME = ...;` statement (it may declare several names)."""
    for m in re.finditer(r"\b(?:const|let|var)\s", src):
        i = m.end()
        end = None
        while i < len(src):  # the statement ends at the first `;` outside brackets/strings
            c = src[i]
            if c in "'\"`":
                i = _skip_string(src, i)
            elif c in "([{":
                i = _match(src, i, c, {"(": ")", "[": "]", "{": "}"}[c])
            elif c == ";":
                end = i + 1
                break
            elif c == "\n" and src[i - 1:i] not in (",", "=") and "=" in src[m.end():i]:
                end = i  # no semicolon: stop at the line end
                break
            else:
                i += 1
        if end is None:
            continue
        statement = src[m.start():end]
        # NAME declared at the top level of this statement: right after the keyword or a comma.
        if re.search(r"(?:^(?:const|let|var)\s+|,\s*)" + re.escape(name) + r"\s*=", statement):
            return statement
    assert not required, f"{where}: constant `{name}` not found - was it renamed or removed?"
    return None


def _strip_comments(js):
    js = re.sub(r"/\*.*?\*/", "", js, flags=re.S)
    return re.sub(r"//[^\n]*", "", js)


def page_rules(name):
    """{'functions': {name: text}, 'constants': {name: statement text}, 'report': text}"""
    src = PAGES[name].read_text(encoding="utf-8")
    where = str(PAGES[name].relative_to(ROOT))
    functions, constants = {}, {}
    for fn in SHARED_FUNCTIONS:
        text = functions[fn] = extract_function(src, fn, where)
        wanted = list(REQUIRED_CONSTANTS[fn])
        # Any other ALL_CAPS name the function uses that the page defines as a constant.
        for ident in sorted(set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", _strip_comments(text)))):
            if ident not in wanted and extract_const(src, ident, where, required=False):
                wanted.append(ident)
        for c in wanted:
            constants[c] = extract_const(src, c, where)
    return {"functions": functions, "constants": constants,
            "report": extract_function(src, "report", where)}


# ---------------------------------------------------------------- running the JS in Node
HARNESS = r"""
// Generated by tests/test_rules_parity.py. Loads the rule functions cut out of each page
// and runs them on the cases in cases.json. groupDetections and trackLive are pure, so no
// DOM is needed. `report` writes to the page, so it is not run: the verdict is re-derived
// here from the groups exactly as `report` does it for a photo -
//   any strong group -> "found" (detected), other groups -> "possible", none -> "clear".
// (The Python test asserts that `report` in each page still contains that line.)
const fs = require("fs");
const path = require("path");
const pages = {};
for (const name of __PAGE_NAMES__) {
  const code = fs.readFileSync(path.join(__dirname, name + ".rules.js"), "utf8");
  pages[name] = new Function(code + "\nreturn { groupDetections, trackLive };")();
}
const input = JSON.parse(fs.readFileSync(path.join(__dirname, "cases.json"), "utf8"));
const verdictOf = groups => groups.some(g => g.strong) ? "detected" : groups.length ? "possible" : "clear";
const plain = g => ({ xmin: g.xmin, ymin: g.ymin, xmax: g.xmax, ymax: g.ymax, count: g.count,
                      top: g.top, strong: !!g.strong, members: g.members.map(d => d.idx) });
const toDetections = c => c.map((d, idx) => ({ xmin: d[0], ymin: d[1], xmax: d[2], ymax: d[3], confidence: d[4], idx }));
const out = {};
for (const name of Object.keys(pages)) {
  const { groupDetections, trackLive } = pages[name];
  const photos = input.photos.map(c => {
    const groups = groupDetections(toDetections(c));
    return { verdict: verdictOf(groups), groups: groups.map(plain) };
  });
  const sequences = input.sequences.map(seq => {
    let state = { tracks: [] };                      // what newLiveState() returns in the page
    return seq.frames.map(frame => {
      const r = trackLive(state, groupDetections(toDetections(frame)), seq.longSide);
      state = r.state;
      return { level: r.level, groups: r.groups.map(plain),
               tracks: state.tracks.map(t => ({ group: plain(t.group), hits: t.hits, misses: t.misses, confirmed: t.confirmed })) };
    });
  });
  out[name] = { photos, sequences };
}
fs.writeFileSync(path.join(__dirname, "results.json"), JSON.stringify(out));
"""


def run_node(rules, photos, sequences):
    node = shutil.which("node")
    assert node, "Node.js (`node`) was not found on PATH; it is needed to run the pages' JavaScript"
    with tempfile.TemporaryDirectory(prefix="rules_parity_") as tmp:
        tmp = Path(tmp)
        for name, r in rules.items():
            # dict.fromkeys: one statement can declare several constants; emit it once
            code = "\n".join(list(dict.fromkeys(r["constants"].values())) +
                             [r["functions"]["groupDetections"], r["functions"]["trackLive"]])
            (tmp / f"{name}.rules.js").write_text(code, encoding="utf-8")
        (tmp / "cases.json").write_text(json.dumps({"photos": photos, "sequences": sequences}), encoding="utf-8")
        (tmp / "harness.js").write_text(HARNESS.replace("__PAGE_NAMES__", json.dumps(list(rules))), encoding="utf-8")
        done = subprocess.run([node, str(tmp / "harness.js")], capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, "the Node harness failed:\n" + done.stdout + done.stderr
        return json.loads((tmp / "results.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the Python side
def python_photo(case):
    verdict, groups = grouping.photo_verdict([d[:4] for d in case], [d[4] for d in case])
    return {"verdict": verdict,
            "groups": [{"xmin": g["xmin"], "ymin": g["ymin"], "xmax": g["xmax"], "ymax": g["ymax"],
                        "count": g["count"], "top": g["top"], "strong": bool(g["strong"]),
                        "members": list(g["members"])} for g in groups]}


def compare_groups(a, b):
    """'' if two lists of groups agree, else a one-line reason."""
    if len(a) != len(b):
        return f"group count {len(a)} vs {len(b)}"
    for k, (ga, gb) in enumerate(zip(a, b)):
        if ga["count"] != gb["count"] or len(ga["members"]) != len(gb["members"]):
            return f"group {k}: member count {ga['count']} vs {gb['count']}"
        if ga["members"] != gb["members"]:
            return f"group {k}: members {ga['members']} vs {gb['members']}"
        if ga["strong"] != gb["strong"]:
            return f"group {k}: strong {ga['strong']} vs {gb['strong']}"
        for key in ("xmin", "ymin", "xmax", "ymax", "top"):
            if not math.isclose(ga[key], gb[key], rel_tol=0, abs_tol=TOLERANCE):
                return f"group {k}: {key} {ga[key]!r} vs {gb[key]!r}"
    return ""


def compare_photo(a, b):
    if a["verdict"] != b["verdict"]:
        return f"verdict {a['verdict']} vs {b['verdict']}"
    return compare_groups(a["groups"], b["groups"])


def describe(case, results):
    lines = ["  detections (xmin, ymin, xmax, ymax, confidence):"]
    lines += [f"    [{i}] {d[:4]} conf={d[4]!r}" for i, d in enumerate(case)]
    for who, r in results.items():
        lines.append(f"  {who}: verdict={r['verdict']}, {len(r['groups'])} group(s)")
        for g in r["groups"]:
            lines.append(f"      box=({g['xmin']}, {g['ymin']}, {g['xmax']}, {g['ymax']}) count={g['count']} "
                         f"top={g['top']} strong={g['strong']} members={g['members']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- making the cases
THRESHOLDS = [0.2, 0.35, 0.5, 0.6]
EDGE_CONFS = sorted({c for t in THRESHOLDS for c in (
    t, t - 1e-12, t + 1e-12, t - 1e-9, t + 1e-9, t - 1e-3, t + 1e-3, t - 0.01, t + 0.01,
    math.nextafter(t, 0), math.nextafter(t, 1))} | {0.25, 0.3, 0.45, 0.55, 0.75, 0.9, 0.99, 1.0})
EDGE_CONFS = [c for c in EDGE_CONFS if c >= 0.2]      # the detector never returns less than 0.2
BELOW_FLOOR = [0.0, 0.01, 0.05, 0.1, 0.15, 0.19, 0.2 - 1e-9, 0.2 - 1e-12, math.nextafter(0.2, 0)]


def conf(rng, pool=None):
    r = rng.random()
    if r < 0.45:
        return rng.choice(pool or EDGE_CONFS)
    if r < 0.6:
        return round(rng.uniform(0.2, 1.0), 2)
    return rng.uniform(0.2, 1.0)


def rand_box(rng, cx=None, cy=None, integer=False):
    w, h = rng.uniform(4, 90), rng.uniform(4, 90)
    x = rng.uniform(0, 3000) if cx is None else cx + rng.uniform(-1, 1) * rng.choice([20, 80, 200])
    y = rng.uniform(0, 3000) if cy is None else cy + rng.uniform(-1, 1) * rng.choice([20, 80, 200])
    if integer:
        x, y, w, h = round(x), round(y), max(1, round(w)), max(1, round(h))
    return [x, y, x + w, y + h]


def gen_random(rng):
    case = []
    for _ in range(rng.choice([0, 1, 1, 2, 3, 4, 6, 10, 20])):
        if rng.random() < 0.7:  # a cluster
            cx, cy = rng.uniform(0, 3000), rng.uniform(0, 3000)
            integer = rng.random() < 0.3
            for _ in range(rng.randint(1, 7)):
                case.append(rand_box(rng, cx, cy, integer) + [conf(rng)])
        else:
            case.append(rand_box(rng) + [conf(rng)])
    rng.shuffle(case)
    return case


def gen_lone(rng):
    return [rand_box(rng) + [rng.choice(EDGE_CONFS)]]


def gen_threshold_cluster(rng):
    """1-4 boxes side by side, close enough to group, every confidence right at a threshold."""
    s = rng.choice([10, 16, 33.3])
    x0, y0 = rng.uniform(0, 500), rng.uniform(0, 500)
    case = []
    for k in range(rng.randint(1, 4)):
        x = x0 + k * s * rng.choice([1.2, 1.5, 2.0, 2.9])
        case.append([x, y0, x + s, y0 + s, rng.choice(EDGE_CONFS)])
    return case


def gen_touching(rng):
    """Two boxes whose grown boxes exactly touch, just overlap or just miss, plus extras."""
    wa, ha, wb, hb = (rng.choice([8, 10, 12, 25, 40]) for _ in range(4))
    ma, mb = max(wa, ha), max(wb, hb)
    ax, ay = rng.choice([0, 100, 1000]), rng.choice([0, 100, 1000])
    gap = rng.choice([0, 0, 1e-9, -1e-9, 1e-6, -1e-6, 1, -1, 0.5, -0.5])
    a = [ax, ay, ax + wa, ay + ha]
    if rng.random() < 0.5:   # side by side
        bx = ax + wa + ma + mb + gap
        by = ay + rng.choice([0, 3, -3])
    else:                    # corner to corner
        bx = ax + wa + ma + mb + gap
        by = ay + ha + ma + mb + rng.choice([gap, 0, -1])
    b = [bx, by, bx + wb, by + hb]
    case = [a + [conf(rng)], b + [conf(rng)]]
    r = rng.random()
    if r < 0.4:   # a third box: makes a chain, or is a weak box beside the pair
        cx = bx + wb + mb + 10 + rng.choice([0, 1e-9, -1e-9, -5, 5])
        case.append([cx, by, cx + 10, by + 10, conf(rng)])
    elif r < 0.6:
        case.append([ax - ma - 6 + rng.choice([0, 1e-9, -1e-9]) - 3, ay, ax - ma - 6 + 3, ay + 3, conf(rng)])
    rng.shuffle(case)
    return case


def gen_duplicates(rng):
    """Identical boxes, nested boxes and boxes covering each other by about half."""
    x, y, s = rng.uniform(0, 1000), rng.uniform(0, 1000), rng.choice([10, 20, 64])
    if rng.random() < 0.5:
        x, y = round(x), round(y)
    base = [x, y, x + s, y + s]
    case = [base + [conf(rng)]]
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice(["same", "same", "nested", "half", "half_eps", "shift", "big", "near"])
        if kind == "same":
            b = list(base)
        elif kind == "nested":
            f = rng.choice([0.1, 0.25, 0.4])
            b = [x + s * f, y + s * f, x + s * (1 - f), y + s * (1 - f)]
        elif kind == "half":      # the overlap is exactly half the box: not a duplicate
            b = [x + s / 2, y, x + s * 1.5, y + s]
        elif kind == "half_eps":
            e = rng.choice([1e-9, -1e-9, 1e-6, -1e-6, 0.01, -0.01])
            b = [x + s / 2 + e, y, x + s * 1.5 + e, y + s]
        elif kind == "shift":
            dx, dy = rng.uniform(-s, s), rng.uniform(-s, s)
            b = [x + dx, y + dy, x + dx + s, y + dy + s]
        elif kind == "big":       # a larger box around it
            p = rng.choice([1, s / 2, s * 2])
            b = [x - p, y - p, x + s + p, y + s + p]
        else:
            b = [x + s * 1.5, y, x + s * 2.5, y + s]
        c = case[-1][4] if rng.random() < 0.3 else conf(rng)   # equal confidences test sort order
        case.append(b + [c])
    rng.shuffle(case)
    return case


def gen_zero_size(rng):
    """Points and lines (zero width and/or height), alone and beside real boxes."""
    case = []
    x, y = rng.choice([0, 50, 400]), rng.choice([0, 50, 400])
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice(["point", "hline", "vline", "box", "same_point", "inside"])
        dx, dy = rng.choice([0, 0, 5, 10, 20, 30]), rng.choice([0, 0, 5, 10, 20])
        if kind == "point":
            b = [x + dx, y + dy, x + dx, y + dy]
        elif kind == "same_point":
            b = [x, y, x, y]
        elif kind == "hline":
            b = [x + dx, y + dy, x + dx + 10, y + dy]
        elif kind == "vline":
            b = [x + dx, y + dy, x + dx, y + dy + 10]
        elif kind == "inside":
            b = [x + 5, y + 5, x + 5, y + 5]
        else:
            b = [x + dx, y + dy, x + dx + 10, y + dy + 10]
        case.append(b + [conf(rng)])
    return case


def gen_weak_join(rng):
    """A confirmed pair (or a lone core box) with weak boxes at and around touching distance."""
    s = 10
    case = [[0, 0, s, s, rng.choice([0.35, 0.36, 0.5, 0.59, 0.6, 0.9])]]
    if rng.random() < 0.8:
        case.append([15, 0, 15 + s, s, rng.choice([0.35, 0.4, 0.34999, 0.5, 0.7])])
    if rng.random() < 0.3:   # a second confirmed pair, so a weak box can reach two groups
        case += [[80, 0, 90, 10, 0.4], [95, 0, 105, 10, 0.45]]
    for _ in range(rng.randint(1, 4)):
        ws = rng.choice([4, 10, 20])
        x = rng.choice([25 + s + ws, 25 + s + ws + 1e-9, 25 + s + ws - 1e-9, 30, 45, 52, 60, 200, -ws - s - ws, 3])
        y = rng.choice([0, 0, 12, s + s + ws, s + s + ws - 1e-9])
        case.append([x, y, x + ws, y + ws, rng.choice([0.2, 0.2 + 1e-12, 0.25, 0.3, 0.35 - 1e-12, 0.35 - 1e-9, 0.35])])
    rng.shuffle(case)
    return case


def gen_below_floor(rng):
    """Like gen_weak_join / gen_random but with some confidences under 0.2 (see main())."""
    case = gen_weak_join(rng) if rng.random() < 0.6 else gen_random(rng) or gen_lone(rng)
    for k in rng.sample(range(len(case)), max(1, len(case) // 3)):
        case[k][4] = rng.choice(BELOW_FLOOR)
    return case


FIXED_CASES = [
    [],
    [[0, 0, 0, 0, 0.9]],
    [[0, 0, 0, 0, 0.9], [0, 0, 0, 0, 0.9], [0, 0, 0, 0, 0.9]],
    [[0, 0, 10, 10, 0.2]],
    [[0, 0, 10, 10, 0.35], [15, 0, 25, 10, 0.35]],
    [[0, 0, 10, 10, 0.35], [15, 0, 25, 10, 0.35], [30, 0, 40, 10, 0.2]],
    [[0, 0, 10, 10, 0.36], [15, 0, 25, 10, 0.36], [0, 0, 10, 10, 0.3]],
    [[0, 0, 10, 10, 0.5], [0, 0, 10, 10, 0.5]],
    [[0, 0, 10, 10, 0.4], [30, 0, 40, 10, 0.4]],   # grown boxes share an edge only
    [[0, 0, 10, 10, 0.4], [29.999999, 0, 39.999999, 10, 0.4]],
    [[10, 10, 0, 0, 0.9], [5, 5, 6, 6, 0.9]],        # an inside-out box
]

GENERATORS = [  # (name, generator, how many)
    ("random", gen_random, 2500),
    ("lone box at a threshold", gen_lone, 400),
    ("cluster at thresholds", gen_threshold_cluster, 700),
    ("grown boxes touching / not quite", gen_touching, 900),
    ("duplicates and nested boxes", gen_duplicates, 900),
    ("zero-size boxes", gen_zero_size, 500),
    ("weak box beside a cluster", gen_weak_join, 900),
]
BELOW_FLOOR_CASES = 600


def make_sequences(rng, count=300):
    """Frame sequences for trackLive: a few clusters that drift, flicker, appear and vanish."""
    sequences = []
    for _ in range(count):
        long_side = rng.choice([640, 1280, 1920, 3840])
        spots = [{"x": rng.uniform(0, long_side), "y": rng.uniform(0, long_side * 0.6),
                  "n": rng.randint(1, 4), "c": rng.choice([0.4, 0.5, 0.55, 0.6, 0.8]),
                  "p": rng.choice([0.3, 0.6, 0.9, 1.0]), "s": rng.choice([10, 30, 80])}
                 for _ in range(rng.randint(0, 4))]
        if rng.random() < 0.3 and spots:   # two spots close together, to fight over one track
            twin = dict(spots[0]); twin["x"] += rng.choice([0.03, 0.06, 0.12]) * long_side
            spots.append(twin)
        frames = []
        for _ in range(rng.randint(1, 14)):
            frame = []
            for sp in spots:
                sp["x"] += rng.uniform(-1, 1) * rng.choice([0, 2, 0.04 * long_side, 0.2 * long_side])
                sp["y"] += rng.uniform(-1, 1) * rng.choice([0, 2, 0.04 * long_side])
                if rng.random() > sp["p"]:
                    continue
                for k in range(sp["n"] if rng.random() < 0.8 else rng.randint(1, sp["n"])):
                    x = sp["x"] + k * sp["s"] * 1.4
                    frame.append([x, sp["y"], x + sp["s"], sp["y"] + sp["s"],
                                  min(1.0, max(0.2, sp["c"] + rng.choice([0, 0, -0.1, 0.1, -0.2])))])
            frames.append(frame)
        sequences.append({"longSide": long_side, "frames": frames})
    return sequences


# ---------------------------------------------------------------- a Python trackLive, if any
def find_python_tracker():
    """(module path, function name) of a Python port of trackLive, or None."""
    for folder in ("scripts", "server"):
        for path in sorted((ROOT / folder).glob("*.py")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "trackLive" not in text and "track_live" not in text:
                continue   # must say it is a port of the page's trackLive
            m = re.search(r"^def\s+(track_frame|track_live|trackLive|track_live_groups|live_track)\s*\(", text, flags=re.M)
            if m:
                return path, m.group(1)
    return None


def plain(g):
    return {"xmin": g["xmin"], "ymin": g["ymin"], "xmax": g["xmax"], "ymax": g["ymax"], "count": g["count"],
            "top": g["top"], "strong": bool(g["strong"]), "members": list(g["members"])}


def compare_frame(a, b):
    """'' if a page frame result and a Python frame result agree, else a one-line reason."""
    if a["level"] != b["level"]:
        return f"level {a['level']} vs {b['level']}"
    why = compare_groups(a["groups"], b["groups"])
    if why:
        return "shown " + why
    if len(a["tracks"]) != len(b["tracks"]):
        return f"tracks followed {len(a['tracks'])} vs {len(b['tracks'])}"
    for k, (ta, tb) in enumerate(zip(a["tracks"], b["tracks"])):
        for key in ("hits", "misses", "confirmed"):
            if ta[key] != tb[key]:
                return f"track {k}: {key} {ta[key]} vs {tb[key]}"
        why = compare_groups([ta["group"]], [tb["group"]])
        if why:
            return f"track {k}: {why}"
    return ""


def python_sequences(path, fn_name, sequences):
    """Run the Python tracker; returns per-frame {'level', 'groups'} lists like the JS side."""
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_parity_tracker_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)     # the module must be importable without side effects
    track = getattr(module, fn_name)
    new_state = getattr(module, "new_live_state", None) or getattr(module, "new_state", None)
    out = []
    for seq in sequences:
        state = new_state() if new_state else {"tracks": []}
        frames = []
        for frame in seq["frames"]:
            groups = grouping.group_detections([d[:4] for d in frame], [d[4] for d in frame])
            r = track(state, groups, seq["longSide"])
            if isinstance(r, dict):
                state, level, shown = r["state"], r["level"], r["groups"]
            else:
                state, level, shown = r
            tracks = [{"group": plain(t["group"]), "hits": [bool(h) for h in t["hits"]], "misses": t["misses"],
                       "confirmed": bool(t["confirmed"])} for t in state["tracks"]]
            frames.append({"level": level, "tracks": tracks, "groups": [
                plain(g) for g in shown]})
        out.append(frames)
    return out


# ---------------------------------------------------------------- the checks
def test_shared_blocks_identical(rules):
    problems = []
    demo, server = rules["demo"], rules["server"]
    for kind in ("functions", "constants"):
        for name in sorted(set(demo[kind]) | set(server[kind])):
            a, b = demo[kind].get(name), server[kind].get(name)
            if a == b:
                continue
            if a is None or b is None:
                problems.append(f"{kind[:-1]} {name} is used in only one of the two pages")
                continue
            diff = "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), "demo/index.html",
                                                  "server/index.html", lineterm="", n=2))
            problems.append(f"{kind[:-1]} {name} differs between the two pages:\n{diff}")
    assert not problems, "\n\n".join(problems)
    print(f"ok  shared JavaScript identical in both pages: {', '.join(SHARED_FUNCTIONS)} "
          f"and {', '.join(sorted(demo['constants']))}")


def test_report_rule_unchanged(rules):
    squash = lambda s: re.sub(r"\s+", " ", s)
    for name, r in rules.items():
        assert squash(REPORT_LEVEL_RULE) in squash(r["report"]), (
            f"{name}/index.html: `report` no longer derives the level with\n    {REPORT_LEVEL_RULE}\n"
            "The Node harness in this test re-derives the verdict that way; update both together "
            "(and server/grouping.py verdict_from_groups).")
    print("ok  `report` in both pages derives the verdict as the harness assumes")


def check_photos(label, cases, js, strict=True):
    """Compare demo JS, server JS and Python on `cases`. Returns the list of mismatches."""
    bad = []
    for k, case in enumerate(cases):
        results = {"demo/index.html": js["demo"]["photos"][k], "server/index.html": js["server"]["photos"][k],
                   "server/grouping.py": python_photo(case)}
        names = list(results)
        reasons = [f"{names[0]} vs {other}: {why}" for other in names[1:]
                   if (why := compare_photo(results[names[0]], results[other]))]
        if reasons:
            bad.append((case, results, reasons))
    if bad:
        print(f"{'FAIL' if strict else 'note'}  {label}: {len(bad)} of {len(cases)} cases disagree")
        for case, results, reasons in sorted(bad, key=lambda b: len(b[0]))[:MAX_SHOWN]:   # smallest first
            print("  " + "; ".join(reasons))
            print(describe(case, results))
    else:
        print(f"ok  {label}: {len(cases)} cases agree")
    return bad


def main():
    if not shutil.which("node"):      # exit code 77 = skipped, see tests/run_all.py
        print("SKIP  Node.js (`node`) was not found on PATH; it is needed to run the pages' JavaScript")
        sys.exit(77)
    rng = random.Random(SEED)
    rules = {name: page_rules(name) for name in PAGES}
    failures = []

    for check in (test_shared_blocks_identical, test_report_rule_unchanged):
        try:
            check(rules)
        except AssertionError as err:
            failures.append(check.__name__)
            print(f"FAIL  {check.__name__}:\n{err}")

    # Build every case first so Node is started only once.
    buckets = [("fixed edge cases", FIXED_CASES)]
    buckets += [(name, [gen(rng) for _ in range(count)]) for name, gen, count in GENERATORS]
    below = [gen_below_floor(rng) for _ in range(BELOW_FLOOR_CASES)]
    sequences = make_sequences(rng)
    photos = [c for _, cases in buckets for c in cases] + below
    js = run_node(rules, photos, sequences)

    start = 0
    for name, cases in buckets:
        part = {p: {"photos": js[p]["photos"][start:start + len(cases)]} for p in js}
        if check_photos(name, cases, part):
            failures.append(name)
        start += len(cases)
    in_range = start
    verdicts = [r["verdict"] for r in js["demo"]["photos"][:in_range]]
    print(f"    ({in_range} photo cases; verdicts seen: " +
          ", ".join(f"{v} {verdicts.count(v)}" for v in ("detected", "possible", "clear")) + ")")

    # Confidences under 0.2. The detector never returns these (CONF = 0.2 in the demo page,
    # CONF_THRESHOLD defaults to 0.2 in server.py) and grouping.py ignores them, but the
    # pages' groupDetections has no lower bound. Reported, not failed: see
    # docs/rules_parity_findings.md.
    part = {p: {"photos": js[p]["photos"][start:]} for p in js}
    below_bad = check_photos("boxes under 0.2 confidence (outside the detector's range; not a failure)",
                             below, part, strict=False)
    js_pair_bad = [b for b in below_bad if any(r.startswith("demo/index.html vs server/index.html") for r in b[2])]
    if js_pair_bad:
        failures.append("the two pages disagree with each other on boxes under 0.2")

    # Live mode: the two pages against each other, and against a Python port if there is one.
    seq_bad = 0
    frames = sum(len(s["frames"]) for s in sequences)
    for k in range(len(sequences)):
        if js["demo"]["sequences"][k] != js["server"]["sequences"][k]:
            seq_bad += 1
    if seq_bad:
        failures.append("trackLive differs between pages")
        print(f"FAIL  trackLive: the two pages disagree on {seq_bad} of {len(sequences)} sequences")
    else:
        levels = [f["level"] for s in js["demo"]["sequences"] for f in s]
        print(f"ok  trackLive, demo page vs server page: {len(sequences)} sequences ({frames} frames) agree; levels seen: "
              + ", ".join(f"{v} {levels.count(v)}" for v in ("found", "confirming", "possible", "clear")))

    tracker = find_python_tracker()
    if tracker is None:
        print("skip  trackLive, page vs Python: no Python port found in scripts/ or server/ "
              "(looked for `def track_frame(` / `def track_live(` in a file that mentions trackLive)")
    else:
        path, fn_name = tracker
        rel = path.relative_to(ROOT)
        try:
            py = python_sequences(path, fn_name, sequences)
        except Exception as err:  # the port's interface is not what this test expects
            failures.append("python tracker could not be run")
            print(f"FAIL  trackLive, page vs {rel}:{fn_name}: could not run it as "
                  f"{fn_name}(state, groups, long_side) -> (state, level, groups) or a dict with those keys: {err!r}")
        else:
            bad = []
            for k, seq in enumerate(sequences):
                for f, (a, b) in enumerate(zip(js["demo"]["sequences"][k], py[k])):
                    why = compare_frame(a, b)
                    if why:
                        bad.append((k, f, why))
                        break
            if bad:
                failures.append("trackLive page vs python")
                print(f"FAIL  trackLive, page vs {rel}:{fn_name}: {len(bad)} of {len(sequences)} sequences disagree")
                for k, f, why in bad[:MAX_SHOWN]:
                    print(f"  sequence {k}, frame {f}: {why}\n    longSide={sequences[k]['longSide']} "
                          f"frames={json.dumps(sequences[k]['frames'][:f + 1])}")
            else:
                print(f"ok  trackLive, page vs {rel}:{fn_name}: {len(sequences)} sequences ({frames} frames) agree")

    assert not failures, "rules parity FAILED: " + "; ".join(failures)
    print("\nAll parity checks passed.")


if __name__ == "__main__":
    main()
