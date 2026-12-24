"""Build the bilingual animation set from anonymized replay.py frames.

Requires Pillow, FFmpeg, Microsoft YaHei and Arial. Render from the repository
root with python scripts/render.py. Time traces are illustrative commands,
not measured wheel velocities.
"""

import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "media"
SOURCE = ROOT / "scripts/assets/replay"
REPLAY = json.loads((ROOT / "benchmarks/replay.json").read_text())
NAVY, STEEL, TEAL, AMBER = "#1B365D", "#3B6E8C", "#0F766E", "#B45309"
SLATE, MUTED, GRID, FAINT = "#334155", "#64748B", "#CBD5E1", "#F1F5F9"
SIZE = (1200, 600)
SPEED = [(0, 0), (0.2, 0), (-0.2, 0), (0, 0.8), (0, -0.8), (0, 0)]
PULSES = [(4, 0.65), (12, 0.88), (20, 0.93), (28, 0.80), (36, 0.94)]
# Controller polls at 20 Hz. Twelve ticks complete the timeout interval.
BRAKE = PULSES[-1][0] + 13


@lru_cache(None)
def font(size, bold, zh):
    return ImageFont.truetype(
        (
            ("msyhbd.ttc" if bold else "msyh.ttc")
            if zh
            else ("arialbd.ttf" if bold else "arial.ttf")
        ),
        size,
    )


@lru_cache(None)
def source(name, w, h):
    with Image.open(SOURCE / f"{name}.png") as photo:
        return (
            ImageOps.contain(photo.convert("RGB"), (w, h), Image.Resampling.LANCZOS),
            photo.width,
        )


class Frame:
    def __init__(self, zh):
        self.zh = zh
        self.image = Image.new("RGB", SIZE, "white")
        self.draw = ImageDraw.Draw(self.image)
        self.gestures = self.local(
            ["弃权", "双指", "张掌", "竖拇指", "倒拇指", "握拳"],
            ["Abstain", "V sign", "Palm", "Thumb up", "Thumb down", "Fist"],
        )
        self.actions = self.local(
            ["方向冲突归零", "前进", "后退", "左转", "右转", "急停覆盖"],
            [
                "Conflict: stop",
                "Forward",
                "Reverse",
                "Turn left",
                "Turn right",
                "Stop override",
            ],
        )

    def local(self, zh, en):
        return zh if self.zh else en

    def label(self, x, y, value, size=22, color=NAVY, anchor="mm", bold=True):
        self.draw.text(
            (x, y),
            str(value),
            fill=color,
            font=font(size, bold, self.zh),
            anchor=anchor,
        )

    def line(self, pts, color=GRID, width=2):
        self.draw.line(pts, fill=color, width=width)

    def dot(self, x, y, color, r=6):
        self.draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def header(self, title, meta):
        self.label(32, 40, title, 32, NAVY, "lm")
        self.label(1168, 40, meta, 20, STEEL, "rm")
        self.line((32, 78, 1168, 78), NAVY)

    def steps(self, items, k, f):
        stride = 1148 / len(items)
        for j, (name, color) in enumerate(items):
            x = 32 + stride * j
            self.line((x, 516, x + stride - 12, 516), GRID, 4)
            if j == k:
                self.line((x, 516, x + f * (stride - 12), 516), color, 6)
            self.label(
                x, 553, f"0{j+1}    {name}", 21, color if k == j else MUTED, "lm"
            )

    def detected(self, i, cx, cy, w, h):
        photo, original = source(i, w, h)
        x, y = cx - photo.width // 2, cy - photo.height // 2
        self.image.paste(photo, (x, y))
        for j, hand in enumerate(REPLAY[i]["hands"]):
            a, b, c, d = [round(n * photo.width / original) for n in hand["bbox"]]
            accent = AMBER if hand["wire"] == 5 else TEAL
            self.draw.rectangle(
                (x + a - 1, y + b - 1, x + c + 1, y + d + 1), outline="white", width=5
            )
            self.draw.rectangle((x + a, y + b, x + c, y + d), outline=accent, width=3)
            px = min(x + a, x + photo.width - 95)
            self.draw.rectangle((px, y + b - 26, px + 95, y + b + 2), fill=accent)
            self.label(
                px + 47,
                y + b - 13,
                f"{'AB'[j]}  {hand['detector_score']:.1%}",
                16,
                "white",
            )

    def chassis(self, x, y, t, cmd):
        # The wire protocol only permits straight travel or pure rotation.
        v, w = SPEED[cmd]
        accent = AMBER if cmd == 5 else TEAL if cmd else SLATE
        for offset in range(-120, 121, 30):
            self.line((x + offset, y - 90, x + offset, y + 90), FAINT)
        for offset in range(-90, 91, 30):
            self.line((x - 120, y + offset, x + 120, y + offset), FAINT)
        if v:
            y -= 40
            self.line((x, y, x, y - v * t * 220), TEAL, 4)
            self.dot(x, y, TEAL, 5)
            y -= v * t * 220
        if w:
            self.draw.arc(
                (x - 70, y - 70, x + 70, y + 70),
                -90 - math.degrees(w * t),
                -90,
                TEAL,
                5,
            )
        # Antialias the wheels and heading marker at arbitrary yaw angles.
        body = Image.new("RGBA", (360, 360))
        d = ImageDraw.Draw(body)
        d.ellipse((51, 51, 309, 309), fill=FAINT, outline=NAVY, width=10)
        for a in (26, 295):
            d.rounded_rectangle((a, 105, a + 39, 255), 13, fill=NAVY)
            for b in range(120, 250, 24):
                d.line((a + 4, b, a + 35, b), fill=STEEL, width=6)
        if v or w:
            d.polygon([(180, 82), (247, 241), (180, 212), (113, 241)], fill=accent)
        else:
            d.rounded_rectangle((123, 123, 237, 237), 10, fill=accent)
        body = body.rotate(
            math.degrees(w * t), resample=Image.Resampling.BICUBIC
        ).resize((120, 120), Image.Resampling.LANCZOS)
        self.image.paste(body, (x - 60, round(y) - 60), body)

    def hero(self, n):
        step, tick = divmod(n, 20)
        i = [0, 2, 3, 4][step]
        hands = REPLAY[i]["hands"]
        cmd = REPLAY[i]["wire"]
        accent = AMBER if cmd == 5 else TEAL if cmd else SLATE
        L = self.local
        self.header(
            L("手势识别与差速控制", "Gesture inference and differential drive"),
            L(
                "协议 B   /   合并标签   /   ResNet-18",
                "Protocol B   /   Merged   /   ResNet-18",
            ),
        )
        for x in (397, 810):
            self.line((x, 105, x, 481))
        self.label(207, 118, L("RGB 输入与手部检测", "RGB input and detection"))
        self.detected(i, 207, 295, 351, 290)
        self.label(
            207,
            468,
            "SSDLite320   ·   "
            + (L("测试图像", "Test image") if i < 3 else L("双手拼接样本", "Joined crops")),
            19,
            STEEL,
        )
        self.label(
            602, 118, L("外扩裁剪与第 4 层 Grad-CAM", "Crop and Layer 4 Grad-CAM")
        )
        s = 170 if len(hands) == 1 else 124
        for j, h in enumerate(hands):
            y = 186 if len(hands) == 1 else 147 + j * 178
            for k, suffix in enumerate(("", "c")):
                self.image.paste(
                    source(f"{i}-{j}{suffix}", s, s)[0], (603 - s - 5 + k * (s + 10), y)
                )
            self.label(
                603,
                y + s + 24,
                f"{'AB'[j]}    {self.gestures[h['wire']]}    {h['confidence']:.1%}    /    ID {h['wire']}",
                19,
                AMBER if h["wire"] == 5 else TEAL,
            )
        self.label(1000, 118, L("多手仲裁与速度指令", "Votes and velocity"))
        self.label(
            1000,
            169,
            " + ".join(str(h["wire"]) for h in hands)
            + f"   →   ID {cmd}   {self.actions[cmd]}",
            25,
            accent,
        )
        self.chassis(1000, 309, tick / 10, cmd)
        v, w = SPEED[cmd]
        self.label(1000, 438, f"v  =  {v:.2f} m/s", 21, accent)
        self.label(1000, 470, f"ω  =  {w:.2f} rad/s", 21, accent)
        self.steps(
            [
                (self.actions[c], col)
                for c, col in zip([2, 3, 5, 0], [TEAL, TEAL, AMBER, SLATE])
            ],
            step,
            (tick + 1) / 20,
        )

    def arbitration(self, n):
        L = self.local
        k, tick = divmod(n, 20)
        self.header(
            L("多手指令仲裁", "Multi-hand arbitration"),
            L("协议 B   /   单帧与双手拼接样本", "Protocol B   /   Image and paired crops"),
        )
        for j, i in enumerate([0, 3, 4]):
            x = 214 + j * 386
            row = REPLAY[i]
            cmd = row["wire"]
            color = [TEAL, AMBER, SLATE][j] if j == k else MUTED
            if j:
                self.line((x - 193, 102, x - 193, 375))
            hands = row["hands"]
            self.label(
                x, 118, "  +  ".join(self.gestures[h["wire"]] for h in hands), 23, color
            )
            self.detected(i, x, 229, 344, 174)
            self.label(
                x,
                350,
                " + ".join(str(h["wire"]) for h in hands)
                + f"   →   ID {cmd}   {self.actions[cmd]}",
                24,
                color,
            )
            if j == k:
                self.line((x - 170, 382, x + 170, 382), color, 5)
        # Piecewise constant reverse command. The stop takes effect at the transition.
        self.label(32, 423, "v   (m/s)", 20, NAVY, "lm")
        self.label(32, 455, "ω = 0 rad/s", 17, MUTED, "lm")
        self.label(183, 421, "0", 18, SLATE, "rm")
        self.label(183, 479, "−0.20", 18, SLATE, "rm")
        x = 204 + n * 16
        self.line((204, 421, 1164, 421), GRID)
        self.line((204, 479, 1164, 479), FAINT)
        self.line((204, 479, min(x, 524), 479), TEAL, 5)
        if n >= 20:
            self.line((524, 479, 524, 421, min(844, x), 421), AMBER, 5)
        if n >= 40:
            self.line((844, 421, x, 421), SLATE, 5)
        self.dot(x, 479 if n < 20 else 421, [TEAL, AMBER, SLATE][k], 8)
        self.steps(
            list(
                zip(
                    L(
                        ["单手后退", "握拳优先", "方向冲突"],
                        ["Reverse", "Fist priority", "Motion conflict"],
                    ),
                    [TEAL, AMBER, SLATE],
                )
            ),
            k,
            (tick + 1) / 20,
        )

    def watchdog(self, n):
        L = self.local
        self.header(
            L("看门狗超时制动", "Watchdog braking"),
            "gesture_drive_control   /   " + L("指令时序仿真", "Simulated commands"),
        )

        def X(t):
            return 210 + t * 15

        def Y(p):
            return 295 - 400 * (p - 0.6)

        self.draw.rectangle((X(36), 116, X(48), 473), fill="#FFF7ED")
        for tick in range(0, 61, 10):
            self.line((X(tick), 124, X(tick), 475), GRID, 1)
            self.label(X(tick), 493, f"{tick/20:.1f}", 18, MUTED)
        self.label(1166, 493, "t (s)", 18, SLATE, "rm")
        self.label(32, 167, L("置信度", "Confidence"), 22, NAVY, "lm")
        self.label(32, 395, "cmd_vel", 22, NAVY, "lm")
        self.label(32, 431, "v   (m/s)", 19, STEEL, "lm")
        for v in (0.6, 0.8, 1.0):
            self.label(190, Y(v), f"{v:.2f}", 18, TEAL if v == 0.8 else MUTED, "rm")
            self.line((210, Y(v), 1110, Y(v)), TEAL if v == 0.8 else GRID)
        self.label(322, 109, L("接收门限 ≥ 0.80", "Gate ≥ 0.80"), 19, TEAL)
        self.label(X(42), 109, "0.60 s", 20, AMBER)
        self.line((X(36), 129, X(48), 129), AMBER, 3)
        for t in (36, 48):
            self.line((X(t), 120, X(t), 138), AMBER, 3)
        for t, p in PULSES:
            if t > n:
                break
            color = TEAL if p >= 0.8 else AMBER
            self.line((X(t), 295, X(t), Y(p)), color, 4)
            self.dot(X(t), Y(p), color, 7)
            self.label(
                X(t) - 13,
                Y(p) - 2 if p > 0.90 else Y(p) - 17,
                f"{p:.2f}",
                18,
                color,
                "rm",
            )
        for y, v in [(365, "0.20"), (465, "0")]:
            self.label(190, y, v, 18, MUTED, "rm")
            self.line((210, y, 1110, y), GRID)
        self.line((210, 465, X(min(n, 12)), 465), SLATE, 5)
        if n >= 12:
            self.line((X(12), 465, X(12), 365, X(min(n, BRAKE)), 365), TEAL, 5)
        if n >= BRAKE:
            self.line((X(BRAKE), 365, X(BRAKE), 465, X(n), 465), AMBER, 5)
            self.label(1029, 398, "cmd_vel → 0", 20, AMBER)
        moving = 12 <= n < BRAKE
        self.line((X(n), 296, X(n), 353), STEEL, 2)
        self.dot(X(n), 365 if moving else 465, TEAL if moving else AMBER, 8)
        self.line((32, 520, 1168, 520))
        label = L(
            ["等待指令", "置信度不足", "续发前进指令", "等待下一帧", "超时归零"],
            [
                "Waiting",
                "Confidence too low",
                "Forward command renewed",
                "Awaiting input",
                "Timeout stop",
            ],
        )
        idx = sum(n >= t for t in (4, 12, 37, BRAKE))
        self.label(
            32,
            558,
            f"t = {n/20:.2f} s     /     {label[idx]}",
            22,
            TEAL if moving else AMBER,
            "lm",
        )
        self.label(
            1168,
            558,
            f"v = {0.2 if moving else 0:.2f} m/s      ω = 0 rad/s",
            22,
            NAVY,
            "rm",
        )


def render(draw, n, zh):
    frame = Frame(zh)
    draw(frame, n)
    return frame.image


def build(zh):
    lang = "zh" if zh else "en"
    video = MEDIA / ("demo.mp4" if zh else "demo_en.mp4")
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1200x600",
        "-framerate",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for draw, name, count in [
            (Frame.hero, "hero_gesture_control", 80),
            (Frame.arbitration, "arbitration_override_loop", 60),
            (Frame.watchdog, "ros_watchdog_braking", 61),
        ]:
            frames = []
            for n in range(count):
                image = render(draw, n, zh)
                process.stdin.write(image.tobytes())
                if n == 0 or (draw == Frame.hero and n % 20 == 0):
                    sample = render(draw, 60, zh) if draw == Frame.watchdog else image
                    palette = sample.quantize(colors=256)
                    colors = palette.getpalette()
                    # Pillow's nearest-colour lookup bins adjacent whites together.
                    index = image.quantize(
                        palette=palette, dither=Image.Dither.NONE
                    ).getpixel((0, 0))
                    colors[3 * index : 3 * index + 3] = [255, 255, 255]
                frame = image.quantize(palette=palette, dither=Image.Dither.NONE)
                frame.putpalette(colors)
                frames.append(frame)
            gif = MEDIA / f"{name}_{lang}.gif"
            frames[0].save(
                gif, save_all=True, append_images=frames[1:], duration=100, loop=0
            )
            shutil.copyfile(gif, ROOT / "docs/media" / gif.name)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg failed")
    shutil.copyfile(video, ROOT / "docs/media" / video.name)


if __name__ == "__main__":
    build(True)
    build(False)
