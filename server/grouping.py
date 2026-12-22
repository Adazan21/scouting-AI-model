"""Group pollen-sac detections into clusters and give a photo-level verdict.

A faithful Python port of `groupDetections` and `report` in demo/index.html, so that
offline evaluation judges a photo exactly the way the web page does. Pure Python: no
torch, no numpy needed.

Rules (same order as the page):
  1. Boxes with confidence >= CORE_CONF (0.35) are "core" boxes; the rest (down to
     WEAK_CONF, 0.2) are "weak".
  2. Each core box is grown by its longer side in every direction; core boxes whose grown
     boxes intersect (strictly) belong to the same group (transitively).
  3. A weak box joins the first group that had >= 2 core boxes ("confirmed") if its grown
     box intersects the grown box of one of that group's core members. It adds to the
     count but never raises the group's top confidence.
  4. Inside a group each sac is counted once: going from most to least confident, a box
     whose intersection with an already kept box covers more than DUPLICATE_COVER (0.5)
     of the smaller of the two is dropped.
  5. A group left with a single box and top confidence < LONE_MIN_CONF (0.5) is dropped.
  6. A group is "strong" if it has >= STRONG_COUNT (3) boxes or top >= STRONG_CONF (0.6).
Verdict: "detected" if any strong group, else "possible" if any group survives, else "clear".
"""

CORE_CONF = 0.35
WEAK_CONF = 0.2
LONE_MIN_CONF = 0.5
STRONG_COUNT = 3
STRONG_CONF = 0.6
DUPLICATE_COVER = 0.5

VERDICTS = ("detected", "possible", "clear")


def _grow(box):
    m = max(box[2] - box[0], box[3] - box[1])  # reach out one box-width each way
    return (box[0] - m, box[1] - m, box[2] + m, box[3] + m)


def _touches(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _same_sac(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    if small <= 0:
        return False
    return w * h / small > DUPLICATE_COVER


def group_detections(boxes, confs, core_conf=CORE_CONF, weak_conf=WEAK_CONF):
    """Group detections the way the web page does.

    boxes: sequence of (xmin, ymin, xmax, ymax); confs: matching confidences.
    Returns a list of groups, each a dict with keys
      xmin, ymin, xmax, ymax  outline of the group (includes boxes later dropped as duplicates,
                              as on the page)
      count                   number of distinct sacs
      top                     highest confidence among the group's core boxes
      strong                  True if the group alone justifies "detected"
      members                 indices into `boxes` of the sacs counted, most confident first
    """
    boxes = [tuple(float(v) for v in b[:4]) for b in boxes]
    confs = [float(c) for c in confs]
    core = [i for i, c in enumerate(confs) if c >= core_conf]
    weak = [i for i, c in enumerate(confs) if weak_conf <= c < core_conf]

    n = len(core)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [_grow(boxes[i]) for i in core]
    for i in range(n):
        for j in range(i + 1, n):
            if _touches(grown[i], grown[j]):
                parent[find(i)] = find(j)

    by_root = {}  # insertion ordered, like the page's Map
    for k, i in enumerate(core):
        b = boxes[i]
        g = by_root.get(find(k))
        if g is None:
            g = by_root[find(k)] = {"xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3],
                                    "count": 0, "top": 0.0, "members": [], "_core": []}
        g["xmin"] = min(g["xmin"], b[0]); g["ymin"] = min(g["ymin"], b[1])
        g["xmax"] = max(g["xmax"], b[2]); g["ymax"] = max(g["ymax"], b[3])
        g["count"] += 1
        g["top"] = max(g["top"], confs[i])
        g["members"].append(i)
        g["_core"].append(grown[k])

    # A weaker detection right beside a confirmed cluster joins that cluster.
    confirmed = [g for g in by_root.values() if g["count"] >= 2]
    for i in weak:
        b = boxes[i]
        box = _grow(b)
        g = next((g for g in confirmed if any(_touches(c, box) for c in g["_core"])), None)
        if g is None:
            continue
        g["xmin"] = min(g["xmin"], b[0]); g["ymin"] = min(g["ymin"], b[1])
        g["xmax"] = max(g["xmax"], b[2]); g["ymax"] = max(g["ymax"], b[3])
        g["count"] += 1
        g["members"].append(i)

    groups = []
    for g in by_root.values():
        # Count each sac once.
        kept = []
        for i in sorted(g["members"], key=lambda i: -confs[i]):  # stable, like Array.sort
            if not any(_same_sac(boxes[k], boxes[i]) for k in kept):
                kept.append(i)
        g["members"] = kept
        g["count"] = len(kept)
        del g["_core"]
        if g["count"] == 1 and g["top"] < LONE_MIN_CONF:
            continue  # lone weak box: too often a false alarm
        g["strong"] = g["count"] >= STRONG_COUNT or g["top"] >= STRONG_CONF
        groups.append(g)
    return groups


def verdict_from_groups(groups):
    if any(g["strong"] for g in groups):
        return "detected"
    return "possible" if groups else "clear"


def photo_verdict(boxes, confs, core_conf=CORE_CONF, weak_conf=WEAK_CONF):
    """Return (verdict, groups); verdict is one of "detected", "possible", "clear"."""
    groups = group_detections(boxes, confs, core_conf, weak_conf)
    return verdict_from_groups(groups), groups
