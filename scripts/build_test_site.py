"""Build the public demo page (demo/index.html) and its experiment copy (demo/test/index.html).

The look lives in demo/src/ (style.css, top.html, bottom.html, motion.js). The detector code, the
measured tables and the limits text are taken word for word from demo/src/classic.html, the
earlier design, so the two never drift apart. Run it again after changing anything in demo/src:

    python scripts/build_test_site.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "demo" / "src"
SITE = "https://adazan21.github.io/scouting-AI-model/"


def between(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a)]


def build(out, sub):
    """sub is "" for the page at the site root, or a folder name such as "test"."""
    up = "../" if sub else ""
    classic = (SRC / "classic.html").read_text(encoding="utf-8")

    head = classic[: classic.index('<link rel="icon"')]
    if sub:
        head = head.replace(f'rel="canonical" href="{SITE}"', f'rel="canonical" href="{SITE}{sub}/"')
        head = head.replace("<title>", '<meta name="robots" content="noindex" />\n  <title>')

    reference = between(classic, '<section class="ref" id="how">', '<section class="wrap partner"')
    reference = reference.replace(" data-reveal", "")

    detector = classic[classic.index("  <!-- ONNX Runtime Web"):]
    swaps = [('PAGE_VERSION = "demo-', f'PAGE_VERSION = "{sub or "site"}-')]
    if sub:
        swaps += [('src="vendor/ort', 'src="../vendor/ort'), ('"pollen.onnx?', '"../pollen.onnx?'),
                  ('new URL("vendor/"', 'new URL("../vendor/"')]
    for a, b in swaps:
        assert a in detector, a
        detector = detector.replace(a, b)

    part = lambda name: (SRC / name).read_text(encoding="utf-8").replace("../samples/", up + "samples/")
    page = (
        head
        + '<link rel="icon" href="data:," />\n'
        + '  <script>if (!matchMedia("(prefers-reduced-motion: reduce)").matches) document.documentElement.classList.add("anim");</script>\n'
        + "  <style>\n" + part("style.css") + "  </style>\n</head>\n<body>\n"
        + part("top.html") + "\n  " + reference + part("bottom.html")
        + "\n  <script>\n" + part("motion.js") + "  </script>\n\n" + detector
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({len(page):,} characters)")


if __name__ == "__main__":
    build(ROOT / "demo" / "index.html", "")
    build(ROOT / "demo" / "test" / "index.html", "test")
