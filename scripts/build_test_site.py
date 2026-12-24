"""Build demo/test/index.html, the design experiment, from demo/index.html.

The test page keeps the detector code, the measured tables and the limits text of the main page
word for word, and replaces the look and the opening. Run it again after the main page changes:

    python scripts/build_test_site.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "demo" / "index.html"
OUT = ROOT / "demo" / "test" / "index.html"
PARTS = ROOT / "demo" / "test" / "parts"


def between(text, start, end):
    a = text.index(start)
    b = text.index(end, a)
    return text[a:b]


def main():
    src = SRC.read_text(encoding="utf-8")

    head = src[: src.index('<link rel="icon"')]
    head = head.replace(
        'rel="canonical" href="https://adazan21.github.io/scouting-AI-model/"',
        'rel="canonical" href="https://adazan21.github.io/scouting-AI-model/test/"',
    ).replace("<title>", '<meta name="robots" content="noindex" />\n  <title>')

    reference = between(src, '<section class="ref" id="how">', '<section class="wrap partner"')
    reference = reference.replace(" data-reveal", "")

    detector = src[src.index("  <!-- ONNX Runtime Web"):]
    for a, b in [
        ('src="vendor/ort', 'src="../vendor/ort'),
        ('"pollen.onnx?', '"../pollen.onnx?'),
        ('new URL("vendor/"', 'new URL("../vendor/"'),
        ('PAGE_VERSION = "demo-', 'PAGE_VERSION = "test-'),
    ]:
        assert a in detector, a
        detector = detector.replace(a, b)

    style = (PARTS / "style.css").read_text(encoding="utf-8")
    top = (PARTS / "top.html").read_text(encoding="utf-8")
    bottom = (PARTS / "bottom.html").read_text(encoding="utf-8")
    motion = (PARTS / "motion.js").read_text(encoding="utf-8")

    page = (
        head
        + '<link rel="icon" href="data:," />\n  <script>if (!matchMedia("(prefers-reduced-motion: reduce)").matches) document.documentElement.classList.add("anim");</script>\n  <style>\n' + style + "  </style>\n</head>\n<body>\n"
        + top + "\n  " + reference + bottom
        + "\n  <script>\n" + motion + "  </script>\n\n" + detector
    )
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(page):,} characters)")


if __name__ == "__main__":
    main()
