"""Exercise the publication checks without modifying the checkout."""
import base64
import io
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_repo import (
    FIGURES, LANGUAGES, LOOPS, ROOT, Links, audit_figure, audit_page, audit_player, audit_scores,
    check_link, scan, scan_bytes,
)


class PublicationTest(unittest.TestCase):
    def test_privacy_tokens(self):
        scan_bytes(__file__, Path(__file__).read_bytes())
        for token in ("Administra" + "tor", "Ma" + "62" + "16", "N" + "TU", "gr" + "oup",
                      "团" + "队", "课" + "程", "test@" + "example.invalid"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "restricted"):
                scan("sample", token)

    def test_svg(self):
        stream = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(stream, "PNG")
        uri = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
        source = "plot.svg"
        svg = f'<svg><image href="{uri}"/><path d="M 0.62' + '16 1Z"/></svg>'
        scan_bytes(source, svg.encode())
        check_link(source, Links(source, svg).urls[0], set(), {})
        with self.assertRaisesRegex(ValueError, "incorrect inline"):
            check_link(source, uri.replace("png", "jpeg"), set(), {})

    def test_figure(self):
        im = Image.new("RGB", (20, 20), "white")
        im.format = "PNG"
        with self.assertRaisesRegex(ValueError, "300 dpi"):
            audit_figure("plot", im)
        im.info["dpi"] = (299.9994, 299.9994)
        audit_figure("plot", im)
        im.putpixel((0, 0), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "white"):
            audit_figure("plot", im)

    def test_localization_and_video(self):
        name = "docs/index.html"
        markup = (
            '<html lang="zh-CN"><script src="app.js"></script><a href="en.html">English</a>'
            '<video autoplay muted loop playsinline preload="auto" src="media/demo.mp4"></video>'
            + "手势" * 50
            + "".join(f'<img src="media/{f}_zh.png">' for f in FIGURES)
            + "".join(f'<img src="media/{f}_zh.gif">' for f in LOOPS)
            + "</html>"
        )
        audit_page(name, "zh", Links(name, markup), markup)
        for value, change, expected in [
            ("zh-CN", "en", "language"), ("_zh.gif", "_en.gif", "language"),
            ("_zh.png", "_en.png", "language"), (LOOPS[0], LOOPS[1], "missing embedded"),
            ("auto\"", "none\"", "autoplay"), ("autoplay", "", "autoplay"),
            ("muted", "", "autoplay"), ("playsinline", "", "autoplay"), (" loop", "", "autoplay"),
        ]:
            changed = markup.replace(value, change, 1)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, expected):
                audit_page(name, "zh", Links(name, changed), changed)

    def test_player(self):
        js = """document.addEventListener("DOMContentLoaded", () => {
            v.muted = true;
            const play = () => v.play().catch(()=>{});
            play();
            new IntersectionObserver(play).observe(v);
        });"""
        audit_player(js)
        for value in ("DOMContentLoaded", "IntersectionObserver", ".play()", ".muted = true"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "autoplay"):
                audit_player(js.replace(value, ""))
        with self.assertRaisesRegex(ValueError, "locale"):
            audit_player(js + "if (navigator.language) location.replace('en.html');")

    def test_score_tables(self):
        for lang, (_, name) in LANGUAGES.items():
            rows = Links(name, (ROOT / name).read_text(encoding="utf8")).scores
            audit_scores(name, lang, rows)
            rows[0][-1] = "0.00"
            with self.assertRaisesRegex(ValueError, "frozen results"):
                audit_scores(name, lang, rows)
