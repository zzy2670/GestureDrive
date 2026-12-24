"""Offline checkout checks. Requires Git, Pillow and ffprobe on PATH.

Inspect paths, text and metadata for identifying patterns. Review pixels and
spoken content separately. Public URLs are checked against local destinations
and the expected release route, without contacting remote servers.
"""
import base64
import csv
import io
import json
import posixpath
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from PIL import Image, ImageSequence

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "zzy2670"
EMAIL = "127746031+zzy2670@users.noreply.github.com"
REPO = "/zzy2670/GestureDrive"
RELEASE = "https://github.com" + REPO + "/releases/tag/v1.0.0"
SITE = "https://zzy2670.github.io/GestureDrive/"
FIGURES = (
    "fig1_cascade_vision_control_architecture",
    "fig2_feature_filters_and_gradcam",
    "fig3_safety_arbitration_matrix_and_cases",
    "fig4_ab_protocol_and_latency_pareto",
    "fig5_error_decomposition_and_watchdog_dynamics",
    "fig6_example_gallery_and_ros_gazebo",
)
LOOPS = ("hero_gesture_control", "arbitration_override_loop", "ros_watchdog_braking")
LANGUAGES = {"zh": ("README.md", "docs/index.html"), "en": ("README.en.md", "docs/en.html")}
EMBEDDED = re.compile(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=\s]+)")

# Split literal patterns so the policy itself is safe to distribute.
PRIVATE = re.compile(
    r"(?<![a-z])N[T]U(?![a-z])|\b(?:M[S]c|C[A][123])\b|Nan[y]ang|南[洋]|硕[士]|M[A]62|62[1]6"
    r"|Administra[t]or"
    r"|pro[j]ect\s+2|cou[r]se|assig[n]ment|home[w]ork|rep[o]rt|def[e]nse"
    r"|课[程]|作[业]|报[告]|答[辩]|(?<!add_mutually_exclusive_)gro[u]p|te[a]m|\b(?:o[u]r|w[e])\s"
    r"|小[组]|团[队]|队[友]|分[工]|我[们]|机器人[组]|ResNet-Gestur[e]-Control"
    r"|[\w.+%-]+@[\w.-]+\.[a-z]{2,}|(?:[a-z]:[\\/]|/)(?:users|home)[\\/][\w.-]+"
    r"|(?<![\w.])(?:\+?86[- ]?)?1[3-9]\d{9}(?!\w)|(?<![\w.])\d{17}[\dX]\b"
    r"|(?:gh[pousr]_|github_pat_|sk-)[\w-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY",
    re.I,
)


def require(valid, context):
    if not valid:
        raise ValueError(context)


def scan(label, text):
    hit = PRIVATE.search(text.replace(EMAIL, ""))
    if hit:
        line = text.count("\n", 0, hit.start()) + 1
        raise ValueError(f"{label}:{line} contains a restricted identifier")


def scan_bytes(label, data):
    if b"\0" in data:
        # Avoid treating random short runs inside compressed pixels as prose.
        text = "\0".join(re.findall(r"[\x20-\x7e\u3400-\u9fff]{8,}|[\u3400-\u9fff]{2,}",
                                   data.decode("utf8", "replace")))
    else:
        text = data.decode("utf-8-sig")
        if label.endswith(".svg"):
            # SVG path coordinates and encoded pixels are not prose.
            text = EMBEDDED.sub("", text)
            text = re.sub(r'\b(?:d|points|transform)="[^"]+"', "", text)
            text = re.sub(r"\d+\.\d+", "", text)
    scan(label, text)


def git(*args, data=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=data)


def audit_history():
    require(git("rev-parse", "--is-shallow-repository").strip() == b"false",
            "Fetch full history before verification")
    require(git("branch", "--show-current").strip() == b"main", "Check out main")
    require(git("rev-list", "--count", "main").strip() == b"1", "Expected one root commit on main")
    commits = git("rev-list", "--all", "HEAD").decode().splitlines()
    seen = set()
    for rev in commits:
        commit = git("cat-file", "commit", rev).decode()
        # Parent and tree hashes are opaque identifiers, not prose.
        headers, _, message = commit.partition("\n\n")
        scan(rev, message)
        for line in headers.splitlines():
            if not line.startswith(("tree ", "parent ")):
                scan(rev, line)
        for field in ("author", "committer"):
            require(f"\n{field} {AUTHOR} <{EMAIL}> " in commit, f"{rev}: unexpected {field}")
        blobs = {}
        for entry in git("ls-tree", "-rz", rev).split(b"\0")[:-1]:
            info, name = entry.split(b"\t", 1)
            mode, kind, oid = info.split()
            path = name.decode()
            scan(rev, path)
            require(kind == b"blob" and mode.startswith(b"100"), f"External entry in {rev}")
            if oid not in seen:
                blobs[oid] = path
        if blobs:
            stream = io.BytesIO(git("cat-file", "--batch", data=b"\n".join(blobs) + b"\n"))
            for oid, path in blobs.items():
                actual, kind, size = stream.readline().split()
                require(actual == oid and kind == b"blob", f"Missing blob in {rev}")
                scan_bytes(f"{rev[:9]}/{path}", stream.read(int(size)))
                require(stream.read(1) == b"\n", "Incomplete Git output")
            seen.update(blobs)
    print(f"Checked {len(commits)} commits and {len(seen)} distinct blobs")


class Links(HTMLParser):
    def __init__(self, path, text):
        super().__init__()
        self.urls = []
        self.images = []
        self.videos = []
        self.scores = []
        self.reading_score = False
        self.language = None
        self.redirect = False
        self.ids = set()
        if path.endswith(".md"):
            text = re.sub(r"(?ms)^(\x60{3}|~~~).*?^\1.*?$", "", text)
            text = re.sub(r"\x60[^\x60\n]*\x60", "", text)
            self.urls.extend(re.findall(r"\]\(\s*<?([^\s)>]+)", text))
            self.images.extend(re.findall(r"!\[[^]]*\]\(\s*<?([^\s)>]+)", text))
            self.urls.extend(re.findall(r"(?m)^\s*\[[^]]+\]:\s*<?([^\s>]+)", text))
            self.urls.extend(re.findall(r"<(https?://[^>]+)>", text))
            for heading in re.findall(r"(?m)^#{1,6}\s+(.+)$", text):
                slug = re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
                self.ids.add(slug)
        if path.endswith((".md", ".html", ".svg")):
            self.feed(text)
            self.close()
        if path.endswith((".html", ".css", ".svg")):
            self.urls.extend(re.findall(r"""url\(\s*['"]?([^'")\s]+)""", text))
        if path.endswith(".js"):
            self.urls.extend(re.findall(r"""['"]((?:media/|https://)[^'"]+)['"]""", text))

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "tr" and "data-split" in values:
            self.reading_score = True
            self.scores.append([values["data-split"]])
        if tag == "html":
            self.language = values.get("lang")
        if tag == "video":
            self.videos.append(values)
        if tag == "meta" and values.get("http-equiv", "").lower() == "refresh":
            self.redirect = True
        for attr, value in attrs:
            if attr in {"id", "name"} and value:
                self.ids.add(value)
            if attr in {"src", "href", "poster", "xlink:href"}:
                self.urls.append(value)
                if tag == "img" or attr == "poster":
                    self.images.append(value)
            if attr == "srcset":
                sources = [item.strip().split()[0] for item in value.split(",")]
                self.urls.extend(sources)
                self.images.extend(sources)

    def handle_data(self, data):
        if self.reading_score and data.strip():
            self.scores[-1].append(data.strip())

    def handle_endtag(self, tag):
        if tag == "tr":
            self.reading_score = False


def check_link(source, url, files, pages):
    if source.endswith(".svg") and url and url.startswith("data:"):
        embedded = EMBEDDED.fullmatch(url)
        require(embedded, f"{source}: invalid inline image")
        raw = base64.b64decode("".join(embedded[2].split()), validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            require(im.format.lower() == embedded[1], f"{source}: incorrect inline image type")
            scan(source, str(im.info) + str(dict(im.getexif())))
            im.load()
        return
    error = f"{source}: broken link {url!r}"
    require(url and not re.search(r"\s|\\", url), error)
    parsed = urlsplit(url)
    path = unquote(parsed.path)
    if parsed.scheme or parsed.netloc:
        require(parsed.scheme == "https" and parsed.hostname and "." in parsed.hostname, error)
        if parsed.netloc == "zzy2670.github.io":
            require(path.startswith("/GestureDrive/"), error)
            dest = "docs/" + path.removeprefix("/GestureDrive/")
        elif parsed.netloc == "github.com" and path.startswith(REPO + "/"):
            if path == REPO + "/" or url == RELEASE:
                return
            match = re.fullmatch(REPO + r"/(?:blob|tree|raw)/main/(.+)", path)
            require(match, error)
            dest = match[1]
        else:
            return
    else:
        dest = posixpath.normpath(posixpath.join(posixpath.dirname(source), path)) if path else source
        if source.startswith("docs/"):
            require(dest.startswith("docs/") or dest == "docs", error)
    dest = dest.rstrip("/")
    if dest not in files:
        require(any(f.startswith(dest + "/") for f in files), error)
        if dest == "docs" or dest.startswith("docs/"):
            dest += "/index.html"
        else:
            return
    require(dest in files, error)
    if parsed.fragment:
        require(dest in pages and unquote(parsed.fragment) in pages[dest].ids, error)


def check_movie(path):
    data = path.read_bytes()
    offset = 0
    boxes = []
    while offset < len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        boxes.append(data[offset + 4:offset + 8])
        if size == 1:
            size = int.from_bytes(data[offset + 8:offset + 16], "big")
        require(8 <= size <= len(data) - offset, f"Invalid MP4 box in {path}")
        offset += size
    require(b"moov" in boxes and b"mdat" in boxes and boxes.index(b"moov") < boxes.index(b"mdat"),
            f"{path} needs faststart")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,nb_read_frames,pix_fmt:format_tags:stream_tags",
         "-of", "json", str(path)], check=True, capture_output=True)
    info = json.loads(probe.stdout)
    video = info["streams"][0]
    for section in [video, info["format"]]:
        scan(str(path), str(section.get("tags", {})))
    require(not probe.stderr and video["codec_name"] == "h264" and
            video["pix_fmt"] == "yuv420p" and int(video["nb_read_frames"]) > 1,
            f"Invalid H.264 playback in {path}")


def audit_scores(name, lang, rows):
    expected = []
    labels = ("原始", "合并") if lang == "zh" else ("Original", "Merged")
    with (ROOT / "benchmarks/variants.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            protocol = row["protocol"]
            expected.append([
                protocol, row["architecture"].replace("resnet", "ResNet-"),
                labels[row["labels"] == "merged"], protocol,
                f"{float(row['whole_accuracy']):.2%}", f"{float(row['oracle_accuracy']):.2%}",
                f"{float(row['whole_macro_f1']):.4f}",
                f"{float(row['whole_mean_ms']):.2f}",
            ])
    require(sorted(rows) == sorted(expected), f"{name}: table differs from frozen results")


def audit_page(name, lang, page, text):
    other = "en" if lang == "zh" else "zh"
    markdown, website = LANGUAGES[other]
    zh = lang == "zh"
    movie = "media/demo.mp4" if zh else "media/demo_en.mp4"
    if name.endswith(".md"):
        require(len(text.splitlines()) >= 220, f"{name}: incomplete introduction")
        scores = []
        for line in text.splitlines():
            if line.startswith("| ResNet-"):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                scores.append([cells[2], *cells])
        audit_scores(name, lang, scores)
        for number in ("91.84%", "99.07%", "33.07 ms", "3,180", "797", "3,102", "3,724",
                       "3,759", "7,200", "1,555", "253", "137", "116"):
            require(number in text, f"{name}: missing frozen result {number}")
        require({RELEASE, markdown, SITE if zh else SITE + "en.html", movie} <= set(page.urls),
                f"{name}: incomplete navigation")
        if zh:
            nav = (f"[English]({markdown}) · [交互演示]({SITE}) · "
                   f"[推理视频]({movie}) · [预训练权重 v1.0.0]({RELEASE})")
            require(nav in text.splitlines()[:6], f"{name}: incorrect top bar")
    else:
        require(page.language == ("zh-CN" if zh else "en"), f"{name}: incorrect language")
        require(not page.redirect and "navigator.language" not in text,
                f"{name}: unexpected redirect or language detection")
        require({Path(website).name, "app.js", movie} <= set(page.urls), f"{name}: missing link")
        require(page.videos, f"{name}: missing video")
        for attrs in page.videos:
            require({"autoplay", "muted", "loop", "playsinline"} <= attrs.keys()
                    and attrs.get("preload") == "auto", f"{name}: missing autoplay attributes")
    if zh:
        require(len(re.findall(r"[\u4e00-\u9fff]", text)) >= 100, f"{name}: missing Chinese prose")
    for url in page.urls:
        if url in page.images or url.endswith((".gif", ".png", ".svg")):
            require(url.endswith((f"_{lang}.gif", f"_{lang}.png", f"_{lang}.svg")),
                    f"{name}: incorrect image language {url}")
        if url.endswith(".mp4"):
            require(url == movie, f"{name}: incorrect video language {url}")
    for stem in FIGURES + LOOPS:
        extensions = ("gif",) if stem in LOOPS else ("png", "svg")
        require(any(f"media/{stem}_{lang}.{ext}" in page.images for ext in extensions),
                f"{name}: missing embedded {stem}")


def audit_player(script):
    require(not re.search(r"navigator\s*\.\s*languages?\b|location\s*\.\s*(replace|assign)\(",
                          script), "Unexpected locale detection or redirection")
    for pattern in (r"DOMContentLoaded", r"new\s+IntersectionObserver\b",
                    r"\.muted\s*=\s*true", r"\.play\(\)\s*\.catch\("):
        require(re.search(pattern, script), f"Missing autoplay behavior: {pattern}")


def audit_figure(name, im):
    dpi = im.info.get("dpi", ())
    require(im.format == "PNG" and len(dpi) == 2 and all(abs(x - 300) < 0.1 for x in dpi),
            f"{name}: expected a 300 dpi PNG")
    pixels = im.convert("RGBA")
    for x in (0, im.width - 1):
        for y in (0, im.height - 1):
            require(pixels.getpixel((x, y)) == (255, 255, 255, 255),
                    f"{name}: expected an opaque white background")


def audit_variants(files):
    index = json.loads((ROOT / "benchmarks/checkpoints.json").read_text(encoding="utf8"))
    expected = set()
    for labels in ("merged", "unmerged"):
        for split in "AB":
            for arch in ("resnet18", "resnet34", "resnet50"):
                path = f"configs/variants/{labels}/{split}/{arch}/config.json"
                expected.add(path)
                config = json.loads((ROOT / path).read_text(encoding="utf8"))
                reference = index[f"{labels}_{split}_{arch}"]
                require(config["architecture"] == arch and
                        config["provenance"]["protocol"].split("_")[0] == split and
                        config["thresholds"] == reference["thresholds"] and
                        config["classifier_dropout"] == reference["parameters"]["dropout"] and
                        set(config["mapping"]) == set("012345"), f"{path}: model mismatch")
                for kind in ("classifier", "detector"):
                    weight = f"weights/{kind}.pt"
                    require(config["weights"][kind] == dict(path=weight, sha256=reference[weight]),
                            f"{path}: inconsistent {kind} weights")
    actual = {p for p in files if p.startswith("configs/variants/") and p.endswith("/config.json")}
    require(actual == expected, "Expected exactly 12 tracked variant configs")


def audit_checkout():
    files = set(git("ls-files", "-z").decode().split("\0")[:-1])
    require(not any("__pycache__" in Path(p).parts or p.lower().endswith(".pyc") for p in files),
            "Tracked Python bytecode")
    require({"*.pyc", "__pycache__/"} <= set((ROOT / ".gitignore").read_text().splitlines()),
            "Missing bytecode exclusions")
    audit_variants(files)
    required = {"LICENSE", "docs/.nojekyll", "docs/style.css", "docs/app.js",
                "scripts/live_control.py", "src/gesture_control/command_adapter.py",
                "src/gesture_control/stream.py", "src/gesture_control/mediapipe_baseline.py",
                "tests/test_stream.py", "tests/test_mediapipe_baseline.py",
                "ros_bridge/gesture_drive_control/scripts/run_images.py",
                "ros_bridge/gesture_drive_control/scripts/launch_sim.py",
                "scripts/build_publication_figures.py", "scripts/render.py"}
    shared = {"demo.mp4", "demo_en.mp4"}
    for lang, destinations in LANGUAGES.items():
        required.update(destinations)
        shared.update(f"{stem}_{lang}.{ext}" for stem in FIGURES for ext in ("png", "svg"))
        shared.update(f"{stem}_{lang}.gif" for stem in LOOPS)
    for folder in ("media", "docs/media"):
        required.update(f"{folder}/{name}" for name in shared)
    require(required <= files, f"Missing tracked files: {sorted(required - files)}")
    require(not any(name.lower().startswith("readme.zh") for name in files), "Stale README")
    for name in shared:
        require((ROOT / "media" / name).read_bytes() == (ROOT / "docs/media" / name).read_bytes(),
                f"Pages copy differs from media/{name}")
        if "_en." in name:
            peer = name.replace("_en.", "." if name == "demo_en.mp4" else "_zh.")
            require((ROOT / "media" / name).read_bytes() != (ROOT / "media" / peer).read_bytes(),
                    f"Identical language versions: {name} and {peer}")
    require(any(f.startswith("examples/") and f.endswith(".jpg") for f in files), "Missing examples")
    pages = {}
    for name in sorted(files):
        scan("tracked path", name)
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(), f"Missing or linked file {name}")
        if path.parent in (ROOT / "media", ROOT / "docs/media"):
            require(path.name in shared, f"Stale media: {name}")
        data = path.read_bytes()
        scan_bytes(name, data)
        ext = path.suffix.lower()
        if ext in {".md", ".html", ".svg", ".css", ".js"}:
            pages[name] = Links(name, data.decode("utf-8-sig"))
        if ext in {".xml", ".launch", ".sdf", ".world", ".svg"}:
            ElementTree.fromstring(data)
        elif ext == ".mp4":
            check_movie(path)
        elif ext in {".jpg", ".jpeg", ".png", ".gif"}:
            with Image.open(path) as im:
                scan(name, str(im.info) + str(dict(im.getexif())))
                if ext == ".png" and path.name in shared:
                    audit_figure(name, im)
                if ext == ".gif":
                    require(im.format == "GIF" and len(data) < 8_000_000 and im.n_frames > 1
                            and im.info.get("loop") == 0, f"{name} must loop and be under 8 MB")
                for frame in ImageSequence.Iterator(im):
                    if ext == ".gif":
                        require(frame.info.get("duration", 0) > 0, f"{name}: missing frame delay")
                    frame.load()
    for source, links in pages.items():
        for url in links.urls:
            check_link(source, url, files, pages)
    for lang, destinations in LANGUAGES.items():
        for name in destinations:
            audit_page(name, lang, pages[name], (ROOT / name).read_text(encoding="utf-8-sig"))
            if name.endswith(".html"):
                require({"vote1", "vote2", "sort", "split", "results"} <= pages[name].ids,
                        f"{name}: missing interactive controls")
                require(all("controls" in v for v in pages[name].videos), f"{name}: missing controls")
                audit_scores(name, lang, pages[name].scores)
    audit_player((ROOT / "docs/app.js").read_text(encoding="utf8"))
    print(f"Checked {len(files)} tracked files and {sum(len(p.urls) for p in pages.values())} links offline")


if __name__ == "__main__":
    suite = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
                            "-p", "test_*.py"], cwd=ROOT, stderr=subprocess.PIPE)
    sys.stderr.buffer.write(suite.stderr)
    require(suite.returncode == 0 and re.search(rb"Ran [1-9]\d* tests?", suite.stderr), "Unit tests failed")
    subprocess.run([sys.executable, "-B", "scripts/verify_metrics_and_arbitration.py"], cwd=ROOT, check=True)
    audit_checkout()
    audit_history()
    print("PASS")
