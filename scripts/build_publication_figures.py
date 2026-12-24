"""Rebuild the bilingual plates from frozen measurements and de-identified inputs."""

import csv
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gesture_control.arbitration import arbitrate

DATA = ROOT / "benchmarks"
ART = ROOT / "scripts/assets"
NAVY, STEEL, TEAL, AMBER = "#1B365D", "#3B6E8C", "#0F766E", "#B45309"
SLATE, MUTED, LIGHT, BORDER = "#334155", "#64748B", "#F8FAFC", "#CBD5E1"
mpl.rcParams.update(
    {
        "svg.hashsalt": "GestureDrive",
        "svg.fonttype": "path",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.7,
        "text.color": SLATE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 8,
        "axes.labelcolor": SLATE,
        "axes.unicode_minus": False,
    }
)


def tr(zh, en):
    return zh if lang == "zh" else en


def plate(height=510):
    return plt.figure(figsize=(8, height / 125), facecolor="white")


def label(f, x, y, value, size=8, color=SLATE, bold=False, ha="center"):
    f.text(
        x,
        y,
        value,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
    )


def title(f, x, y, value):
    label(f, x, y, value, 10, NAVY, True)


def line(f, x, y, color=BORDER, style="-"):
    f.add_artist(Line2D(x, y, transform=f.transFigure, color=color, lw=0.8, ls=style))


def picture(f, bounds, image, **kw):
    ax = f.add_axes(bounds)
    ax.imshow(image, **kw)
    ax.axis("off")
    return ax


def arrow(f, a, b, c=TEAL):
    f.add_artist(
        FancyArrowPatch(
            a,
            b,
            transform=f.transFigure,
            color=c,
            arrowstyle="-|>",
            mutation_scale=10,
            lw=1.3,
        )
    )


def architecture():
    f = plate(560)
    title(
        f,
        0.5,
        0.961,
        "(a)  "
        + tr("从单目观测到差速驱动", "Monocular sensing and differential drive"),
    )
    picture(f, [0.05, 0.408, 0.90, 0.506], Image.open(ART / "scene.png"))
    for x, s in zip(
        [0.123, 0.355, 0.51, 0.79],
        tr(
            ["单目 RGB", "张掌后退", "握拳急停", "差速底盘与制动包络"],
            ["RGB camera", "Reverse", "Stop override", "Drive and braking envelope"],
        ),
    ):
        label(f, x, 0.378, s, 8.5, AMBER if x == 0.51 else SLATE, True)
    line(f, [0.025, 0.975], [0.332] * 2, style="--")
    title(
        f,
        0.5,
        0.283,
        "(b)  "
        + tr("逐帧推理与速度指令更新", "Per-frame inference and velocity updates"),
    )
    stages = [
        ("SSDLite320", "MobileNetV3 ≥ 0.30"),
        (tr("方形外扩", "Square crop"), "1.2×   /   224 × 224"),
        (tr("手势分类", "Classification"), "ResNet-18 / 34 / 50"),
        (
            tr("多手仲裁", "Arbitration"),
            tr("五类指令 · 握拳优先", "5 actions · fist first"),
        ),
        (tr("ROS 看门狗", "ROS watchdog"), "≥ 0.80   /   0.60 s"),
    ]
    for i, (s, t) in enumerate(stages):
        x = 0.112 + i * 0.194
        c = [NAVY, STEEL, NAVY, AMBER, TEAL][i]
        f.add_artist(
            Rectangle(
                (x - 0.083, 0.115),
                0.166,
                0.105,
                transform=f.transFigure,
                ec=c,
                fc=["#F1F5FA", LIGHT, "#F1F5FA", "#FFFAEB", "#F0FDFA"][i],
                lw=1,
            )
        )
        label(f, x, 0.186, s, 8.2, c, True)
        label(f, x, 0.144, t, 7.55)
        if i:
            arrow(f, (x - 0.113, 0.168), (x - 0.081, 0.168), NAVY)
    line(f, [0.888, 0.888, 0.112], [0.115, 0.049, 0.049], TEAL)
    arrow(f, (0.112, 0.046), (0.112, 0.115))
    label(
        f,
        0.5,
        0.079,
        tr(
            "指令续发   /   超时归零",
            "Valid commands renew motion   /   timeout clears velocity",
        ),
        7.6,
        TEAL,
        True,
    )
    label(f, 0.888, 0.021, "cmd_vel    (v, ω)", 7.6, TEAL)
    return f


def features():
    f = plate(488)
    title(
        f, 0.209, 0.946, "(a)  " + tr("卷积核与分层权重", "Filters and layer weights")
    )
    title(
        f,
        0.71,
        0.946,
        "(b)  "
        + tr("标注裁剪与第 4 层类激活图", "Annotated crops and Layer 4 Grad-CAM"),
    )
    line(f, [0.411] * 2, [0.05, 0.97], style="--")
    w = np.load(ART / "conv1.npy").transpose(0, 2, 3, 1)
    tiles = (127.5 + 127.5 * w / np.max(abs(w), axis=(1, 2, 3), keepdims=True)).astype(
        "uint8"
    )
    grid = np.full((8 * 23, 8 * 23, 3), 255, np.uint8)
    for n, t in enumerate(tiles):
        y, x = divmod(n, 8)
        grid[y * 23 : y * 23 + 21, x * 23 : x * 23 + 21] = t.repeat(3, 0).repeat(3, 1)
    picture(f, [0.067, 0.377, 0.29, 0.52], grid, interpolation="nearest")
    label(f, 0.21, 0.339, "Conv1     /     64 × RGB     /     7 × 7", 8, NAVY, True)
    label(
        f,
        0.21,
        0.269,
        tr("卷积权重绝对值均值", "Mean absolute convolution weight"),
        8,
        STEEL,
        True,
    )
    ax = f.add_axes([0.034, 0.089, 0.352, 0.138])
    vals = [0.0762, 0.0324, 0.0246, 0.0175, 0.0123]
    ax.plot(vals, "o-", color=TEAL, lw=1.3, ms=4)
    ax.fill_between(range(5), vals, color="#E5F4F2")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.018, f"{v:.4f}", ha="center", fontsize=7.2)
    ax.set(ylim=(0, 0.11), xlim=(-0.48, 4.48), yticks=[])
    ax.set_xticks(range(5), ["Stem", "L1", "L2", "L3", "L4"])
    ax.spines["left"].set_visible(False)
    for i, s in enumerate(
        tr(
            ["双指前进", "张掌后退", "握拳急停", "竖拇指左转", "倒拇指右转"],
            ["Forward", "Reverse", "Stop", "Turn left", "Turn right"],
        )
    ):
        x = 0.557 + 0.212 * (i % 2) if i < 4 else 0.557
        y = 0.663 - 0.29 * (i // 2)
        for j, k in enumerate(["rgb", "cam"]):
            picture(
                f,
                [x - 0.103 + j * 0.104, y, 0.101, 0.208],
                Image.open(ART / f"{k}{i}.png"),
            )
        label(f, x, y - 0.033, s, 8, AMBER if i == 2 else NAVY, True)
    label(f, 0.78, 0.24, "Layer 4   /   Grad-CAM", 8, NAVY, True)
    label(f, 0.78, 0.18, tr("左侧   RGB 裁剪", "Left    RGB crop"), 7.8)
    label(f, 0.78, 0.123, tr("右侧   正响应叠加", "Right    Positive response"), 7.8)
    label(f, 0.78, 0.065, tr("暖色表示响应较强", "Warmer = stronger"), 7.6, AMBER)
    return f


def safety():
    f = plate(548)
    picture(f, [0.073, 0.733, 0.854, 0.253], Image.open(ART / "hands.png"))
    for j, (x, s) in enumerate(
        zip(
            [0.34, 0.421, 0.5, 0.579, 0.66],
            tr(
                ["前进", "后退", "左转", "右转", "急停"],
                ["Fwd", "Back", "Left", "Right", "Stop"],
            ),
        )
    ):
        label(f, x, 0.708, f"{j+1}  {s}", 7.8, AMBER if j == 4 else NAVY, True)
    line(f, [0.025, 0.975], [0.665] * 2, style="--")
    title(f, 0.19, 0.616, "(a)  " + tr("双手仲裁矩阵", "Two-hand arbitration"))
    title(
        f,
        0.677,
        0.616,
        "(b)  "
        + tr("单手检测与双手拼接测试样本", "Single hand and two-hand composites"),
    )
    ax = f.add_axes([0.059, 0.164, 0.272, 0.368])
    ax.set(xlim=(0, 6), ylim=(6, 0))
    ax.axis("off")
    for i in range(6):
        ax.text(i + 0.5, -0.32, str(i), ha="center", va="center", weight="bold")
        ax.text(-0.4, i + 0.5, str(i), ha="center", va="center", weight="bold")
        for j in range(6):
            v = arbitrate([i, j])
            c = (
                AMBER
                if v == 5
                else TEAL if i == j and v else "#DEF1EF" if v else "#E9EEF4"
            )
            ax.add_patch(Rectangle((j, i), 1, 1, fc=c, ec="white", lw=1.5))
            ax.text(
                j + 0.5,
                i + 0.5,
                str(v),
                color="white" if c in (AMBER, TEAL) else SLATE,
                ha="center",
                va="center",
                weight="bold",
                fontsize=9,
            )
    label(
        f,
        0.191,
        0.116,
        tr("行、列为输入 ID，格内为输出 ID", "Input IDs on axes · output in cells"),
        7.4,
    )
    label(
        f,
        0.191,
        0.054,
        tr("穷举验证   /   1,555 个序列", "Exhaustive check   /   1,555 sequences"),
        7.7,
        TEAL,
        True,
    )
    replay = json.loads((DATA / "replay.json").read_text())
    for i, k in enumerate([0, 3, 4]):
        x = 0.466 + 0.206 * i
        im = Image.open(ART / f"replay/{k}.png")
        offset = 81 if not i else 0
        if not i:
            im = im.crop((0, offset, 384, offset + 192))
        ax = picture(f, [x - 0.098, 0.313, 0.196, 0.18], im)
        hands = replay[k]["hands"]
        for h in hands:
            l, t, r, b = h["bbox"]
            ax.add_patch(
                Rectangle(
                    (l, t - offset),
                    r - l,
                    b - t,
                    ec="#FFB755" if h["wire"] == 5 else "#4CFFDE",
                    fc="none",
                    lw=1.15,
                )
            )
        c = [TEAL, AMBER, SLATE][i]
        label(
            f,
            x,
            0.542,
            tr(
                ["单手运动指令", "握拳优先", "方向冲突归零"],
                ["One hand", "Stop override", "Conflict → zero"],
            )[i],
            8.4,
            c,
            True,
        )
        label(
            f,
            x,
            0.27,
            "  +  ".join(f"{h['wire']} ({h['confidence']:.3f})" for h in hands),
            7.3,
        )
        label(f, x, 0.193, f"ID = {replay[k]['wire']}", 9, c, True)
        label(f, x, 0.123, "(−0.20, 0)" if i == 0 else "(0, 0)", 8.5, c)
    label(
        f,
        0.675,
        0.05,
        tr(
            "指令 ID（分类置信度）    /    速度",
            "Command ID (class confidence)    /    Velocity",
        )
        + "    (v, ω)    [m/s, rad/s]",
        7.5,
    )
    return f


def tradeoff():
    f = plate(490)
    title(
        f,
        0.25,
        0.95,
        "(a)  " + tr("整图准确率与推理时延", "Accuracy and inference latency"),
    )
    title(
        f,
        0.75,
        0.95,
        "(b)  " + tr("按受试者划分后的准确率变化", "Accuracy under subject separation"),
    )
    line(f, [0.5] * 2, [0.04, 0.975], style="--")
    with (DATA / "variants.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    raw = json.loads((DATA / "cpu.json").read_text())
    samples = raw["samples_ms"]
    assert (
        sum(np.size(v) for scopes in samples.values() for v in scopes.values()) == 7200
    )
    ax = f.add_axes([0.084, 0.478, 0.384, 0.351])
    dens = f.add_axes([0.084, 0.177, 0.384, 0.178])
    colors = [NAVY, STEEL, TEAL, AMBER]
    names = tr(
        ["原始 A", "原始 B", "合并 A", "合并 B"],
        ["Raw A", "Raw B", "Merged A", "Merged B"],
    )
    acc = np.array([float(r["whole_accuracy"]) * 100 for r in rows]).reshape(4, 3)
    for i, c in enumerate(colors):
        subset = rows[3 * i : 3 * i + 3]
        ms = [np.ravel(samples[r["model"]][raw["scopes"][1]]) for r in subset]
        x = np.mean(ms, axis=1)
        front = [j for j in range(3) if not any((x < x[j]) & (acc[i] >= acc[i, j]))]
        ax.plot(x[front], acc[i, front], color=c, lw=1, ls="--", alpha=0.8)
        ax.scatter(
            x,
            acc[i],
            s=13,
            marker=["o", "s", "^", "D"][i],
            color=c,
            edgecolor="white",
            lw=0.6,
            zorder=4,
            label=names[i],
        )
        for timing in ms:
            bins = np.arange(16, 109, 2)
            count, edges = np.histogram(timing, bins)
            dens.plot(edges[:-1] + 1, count / len(timing) * 100, color=c, lw=0.9)
    ax.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        frameon=False,
        fontsize=7.3,
        handletextpad=0.15,
        columnspacing=0.65,
        borderpad=0,
    )
    ax.set(
        xlim=(30, 54),
        ylim=(91.25, 94.65),
        ylabel=tr("整图准确率 (%)", "Accuracy (%)"),
        xticks=[33, 43, 50],
        xticklabels=["33 ms", "43 ms", "50 ms"],
    )
    for x, n in zip([33, 43, 50], [18, 34, 50]):
        ax.text(x, 91.37, f"R{n}", ha="center", fontsize=7, color=MUTED)
    dens.set(
        xlim=(16, 108),
        xlabel=tr("8 线程整图时延 (ms)", "Whole image · 8 threads (ms)"),
        ylabel=tr("占比 (%)", "Share (%)"),
    )
    for a in [ax, dens]:
        a.grid(axis="y", color=BORDER, lw=0.5, alpha=0.65)
        a.set_axisbelow(True)
    label(
        f,
        0.27,
        0.397,
        tr("2 ms 分箱   /   每配置 300 次", "2 ms bins   /   300 runs per model"),
        7.5,
        STEEL,
    )
    label(
        f,
        0.252,
        0.033,
        tr("合并 B", "Merged B")
        + "   R18   33.07 ms · 91.84%     R50   +17.47 ms · +0.58 pp",
        7.1,
        AMBER,
        True,
    )
    d = f.add_axes([0.638, 0.23, 0.271, 0.553])
    for i in range(6):
        a, b = acc[(i // 3) * 2 : (i // 3) * 2 + 2, i % 3]
        d.plot([b, a], [i, i], lw=2.2, color=BORDER)
        for v, c, m, ha, dx in [
            (a, NAVY, "o", "left", 0.085),
            (b, TEAL, "s", "right", -0.085),
        ]:
            d.plot(v, i, m, color=c, ms=3.4)
            d.text(v + dx, i, f"{v:.2f}", ha=ha, va="center", fontsize=7.4, color=c)
        d.text(
            95.36,
            i,
            f"{a-b:.2f}",
            ha="center",
            va="center",
            color=AMBER if a - b >= 1 else SLATE,
            fontsize=8,
        )
    d.set(
        ylim=(5.55, -0.55),
        xlim=(91.18, 94.96),
        xticks=[92, 93, 94],
        xlabel=tr("整图准确率 (%)", "Whole-image accuracy (%)"),
    )
    d.set_yticks(
        range(6),
        [tr("原始", "Raw") + f"  R{n}" for n in (18, 34, 50)]
        + [tr("合并", "Merged") + f"  R{n}" for n in (18, 34, 50)],
    )
    d.axhline(2.5, color=BORDER, lw=0.7, ls="--")
    d.grid(axis="x", lw=0.4, color=BORDER)
    label(f, 0.678, 0.85, tr("A   随机划分", "A   Random"), 8, NAVY, True)
    label(f, 0.814, 0.85, tr("B   受试者互斥", "B   Disjoint"), 8, TEAL, True)
    label(f, 0.938, 0.85, "A−B (pp)", 7.5, SLATE, True)
    label(
        f,
        0.748,
        0.055,
        tr(
            "A   3,180 张    /    B   3,102 张 · 797 名新受试者",
            "A   3,180 images    /    B   3,102 images · 797 unseen subjects",
        ),
        7.5,
    )
    return f


def errors():
    f = plate(458)
    title(
        f,
        0.236,
        0.944,
        "(a)  " + tr("协议 B 下的错误分解", "Protocol B error breakdown"),
    )
    title(
        f,
        0.745,
        0.944,
        "(b)  " + tr("看门狗与指令续期（模拟）", "Watchdog and renewal (simulation)"),
    )
    line(f, [0.468] * 2, [0.046, 0.97], style="--")
    label(
        f,
        0.235,
        0.847,
        tr("合并标签", "Merged labels") + "    /    ResNet-18",
        8.4,
        NAVY,
        True,
    )
    for i, (s, n, v, c) in enumerate(
        [
            (tr("标注裁剪", "Annotated crops"), "3,724 / 3,759", "99.07%", TEAL),
            (tr("整图", "Whole images"), "2,849 / 3,102", "91.84%", NAVY),
        ]
    ):
        y = 0.737 - i * 0.099
        label(f, 0.033, y, s, 8.4, ha="left")
        label(f, 0.244, y, n, 8.3)
        label(f, 0.384, y, v, 10, c, True)
    for y in [0.794, 0.58]:
        line(f, [0.033, 0.435], [y] * 2)
    label(
        f,
        0.234,
        0.511,
        tr("整图错误   /   253 张", "Whole-image errors   /   253"),
        8.4,
        NAVY,
        True,
    )
    left = 0.033
    for n, c in [(137, AMBER), (116, STEEL)]:
        width = 0.402 * n / 253
        f.add_artist(
            Rectangle(
                (left, 0.375), width, 0.086, fc=c, ec="white", transform=f.transFigure
            )
        )
        label(f, left + width / 2, 0.418, f"{n}   ({n/253:.1%})", 8.2, "white", True)
        left += width
    label(f, 0.14, 0.323, tr("未检出手", "No detection"), 8, AMBER, True)
    label(f, 0.346, 0.323, tr("有检测框", "Box present"), 8, STEEL, True)
    picture(f, [0.045, 0.037, 0.115, 0.235], Image.open(ART / "miss.png"))
    label(
        f,
        0.18,
        0.199,
        tr("漏检样本   /   低对比度握拳", "Missed low-contrast fist"),
        8,
        AMBER,
        True,
        "left",
    )
    label(
        f,
        0.18,
        0.109,
        tr("整图检测阈值   0.30", "Detection threshold   0.30"),
        8,
        ha="left",
    )
    top = f.add_axes([0.58, 0.58, 0.382, 0.239])
    bot = f.add_axes([0.58, 0.203, 0.382, 0.236])
    for a in [top, bot]:
        a.set_xlim(0, 3)
        a.set_xticks(np.arange(0, 3.1, 0.6))
        a.axvspan(1.8, 2.4, fc="#FFF3DB")
        a.axvline(2.4, color=AMBER, ls=":", lw=1)
        a.grid(axis="y", color=BORDER, lw=0.45)
        a.set_axisbelow(True)
    top.set(ylim=(0.5, 1.03), yticks=[0.6, 0.8, 1], ylabel=tr("置信度", "Confidence"))
    top.tick_params(labelbottom=False)
    top.axhline(0.8, ls="--", color=STEEL, lw=0.9)
    for t, p in zip([0.2, 0.6, 1, 1.4, 1.8], [0.65, 0.88, 0.93, 0.80, 0.94]):
        c = TEAL if p >= 0.8 else AMBER
        top.vlines(t, 0.5, p, color=c, lw=1.5)
        top.plot(t, p, "o", color=c, ms=4.6)
    top.text(2.93, 0.83, "≥ 0.80", ha="right", color=STEEL, fontsize=7.6)
    label(f, 0.671, 0.862, tr("有效指令续期", "Accepted renewals"), 8, TEAL, True)
    label(f, 0.849, 0.862, "0.60 s", 8, AMBER, True)
    bot.set(
        ylim=(-0.03, 0.26),
        yticks=[0, 0.1, 0.2],
        xlabel=tr("时间 (s)", "Time (s)"),
        ylabel="v (m/s)",
    )
    bot.step([0, 0.6, 2.45, 3], [0, 0.2, 0, 0], where="post", color=NAVY, lw=1.8)
    bot.plot(2.45, 0, "o", color=AMBER)
    label(f, 0.726, 0.504, tr("前进指令", "Forward") + "   /   0.20 m/s", 8, NAVY, True)
    label(f, 0.899, 0.504, "cmd_vel → 0", 8, AMBER, True)
    label(
        f,
        0.747,
        0.037,
        tr("超时后首次轮询归零", "Zero on first poll after expiry") + "    /    2.45 s",
        7.8,
        AMBER,
    )
    return f


def gallery():
    """Frozen merged-B ResNet-18 predictions and a nominal 20 Hz drive example."""
    f = plate(590)
    centers = [0.17, 0.5, 0.83]
    headings = tr(
        [
            "单手运动指令",
            "并拢双指",
            "V 形手势",
            "双手拼接测试样本",
            "ROS 速度指令",
            "Gazebo 场景与运动学轨迹",
        ],
        [
            "Single-hand commands",
            "Two fingers together",
            "V sign",
            "Two-hand composite",
            "ROS velocity commands",
            "Gazebo map and model path",
        ],
    )
    for i, heading in enumerate(headings):
        title(f, centers[i % 3], 0.95 if i < 3 else 0.465, f"({chr(97+i)})  {heading}")
    line(f, [0.022, 0.978], [0.518] * 2)

    # scripts/predict.py on each full, anonymized JPEG. Crop only for display.
    samples = [
        ("2", (233, 164, 291, 258), 2, 0.892),
        ("5", (102, 222, 164, 310), 4, 0.925),
        ("two_up", (96, 170, 135, 237), 1, 0.847),
        ("two_up_inverted", (236, 482, 285, 572), 1, 0.882),
        ("peace", (144, 30, 210, 168), 1, 0.919),
        ("peace_inverted", (131, 187, 188, 300), 1, 0.931),
    ]
    names = tr(
        ["后退", "右转", "正向", "倒置", "正向", "倒置"],
        [
            "Reverse",
            "Turn right",
            "two_up",
            "two_up_inverted",
            "peace",
            "peace_inverted",
        ],
    )
    for i, (stem, (l, t, r, b), wire, score) in enumerate(samples):
        x = centers[i // 2] + (-0.075 if i % 2 == 0 else 0.075)
        side = round((b - t) * 1.36)
        left, top = (l + r - side) // 2, (t + b - side) // 2
        with Image.open(ROOT / "examples" / f"{stem}.jpg") as src:
            tile = src.crop((left, top, left + side, top + side))
        ax = picture(f, [x - 0.073, 0.654, 0.146, 0.25], tile, interpolation="lanczos")
        ax.add_patch(
            Rectangle((l - left, t - top), r - l, b - t, ec="#50FFE1", fc="none", lw=1)
        )
        label(f, x, 0.62, names[i], 7.6, NAVY, True)
        label(f, x, 0.565, f"ID {wire}   ({score:.3f})", 8, TEAL, True)

    pair = json.loads((DATA / "replay.json").read_text())[4]
    ax = picture(f, [0.022, 0.161, 0.296, 0.252], Image.open(ART / "replay/4.png"))
    for hand in pair["hands"]:
        l, t, r, b = hand["bbox"]
        ax.add_patch(Rectangle((l, t), r - l, b - t, ec="#50FFE1", fc="none", lw=1))
    votes = "  +  ".join(f"{h['wire']} ({h['confidence']:.3f})" for h in pair["hands"])
    label(f, centers[0], 0.119, f"{votes}  →  ID {pair['wire']}", 8, NAVY, True)
    label(
        f,
        centers[0],
        0.055,
        tr("方向冲突归零", "Conflict") + "    (v, ω) = (0, 0)",
        8,
        AMBER,
        True,
    )

    # Integrate the same piecewise-constant Twist samples shown in panel (e).
    launch = ROOT / "ros_bridge/gesture_drive_control"
    params = {
        el.get("name"): el.get("value")
        for el in ET.parse(launch / "launch/workshop.launch").iter("param")
    }
    t = np.arange(561) / 20
    v = float(params["linear_speed"]) * ((t < 14) | ((t >= 16) & (t < 26)))
    w = float(params["angular_speed"]) * ((t >= 14) & (t < 16))
    angle = np.cumsum(w) / 20
    path = np.r_[0, np.cumsum(v[:-1] * np.exp(1j * angle[:-1])) / 20]
    for i, (values, unit, color) in enumerate(
        [(v, "v (m/s)", TEAL), (w, "ω (rad/s)", AMBER)]
    ):
        ax = f.add_axes([0.393, 0.308 - i * 0.17, 0.244, 0.107])
        ax.step(t, values, where="post", lw=1.7, color=color)
        ax.set(
            xlim=(0, 28),
            ylim=(-0.08 * values.max(), 1.15 * values.max()),
            yticks=[0, values.max()],
            xticks=[0, 7, 14, 21, 28],
            ylabel=unit,
        )
        ax.tick_params(labelbottom=bool(i))
        for edge in [14, 16, 26]:
            ax.axvline(edge, lw=0.7, ls="--", color=BORDER, zorder=0)
    label(f, 0.515, 0.047, tr("时间 (s)", "Time (s)"), 8)
    ax = f.add_axes([0.698, 0.12, 0.264, 0.303])
    for obj in ET.parse(launch / "worlds/workshop.world").iter("model"):
        x, y, *_ = map(float, obj.findtext("pose").split())
        dx, dy, _ = map(float, obj.findtext("link/collision/geometry/box/size").split())
        ax.add_patch(
            Rectangle(
                (x - dx / 2, y - dy / 2),
                dx,
                dy,
                fc=MUTED if "wall" in obj.get("name") else BORDER,
            )
        )
    ax.set(xlim=(-4.1, 4.1), ylim=(-3.1, 3.1), aspect="equal", xticks=[], yticks=[])
    ax.axis("off")
    ax.plot(path.real, path.imag, color=TEAL, lw=2)
    ax.plot(0, 0, "o", color=NAVY, ms=5)
    ax.plot(path.real[-1], path.imag[-1], "s", color=AMBER, ms=5)
    ax.text(-0.27, 0, "(0, 0)", ha="right", va="center", color=NAVY)
    ax.plot([1.8, 2.8], [-2, -2], color=SLATE, lw=1.5)
    ax.text(2.3, -1.7, "1 m", ha="center")
    label(
        f,
        centers[2],
        0.055,
        tr("运动学示例", "Kinematic example") + " · workshop.world",
        8,
        NAVY,
    )
    return f


if __name__ == "__main__":
    for lang in ("zh", "en"):
        mpl.rcParams["font.family"] = tr("Microsoft YaHei", "DejaVu Sans")
        for fn, stem in [
            (architecture, "fig1_cascade_vision_control_architecture"),
            (features, "fig2_feature_filters_and_gradcam"),
            (safety, "fig3_safety_arbitration_matrix_and_cases"),
            (tradeoff, "fig4_ab_protocol_and_latency_pareto"),
            (errors, "fig5_error_decomposition_and_watchdog_dynamics"),
            (gallery, "fig6_example_gallery_and_ros_gazebo"),
        ]:
            if sys.argv[1:] and stem[3] not in sys.argv[1:]:
                continue
            fig = fn()
            for ext in ("png", "svg"):
                path = ROOT / "media" / f"{stem}_{lang}.{ext}"
                fig.savefig(path, dpi=300, facecolor="white", metadata={"Date": None})
                if ext == "svg":
                    lines = path.read_text(encoding="utf8").splitlines()
                    path.write_text(
                        "".join(line.rstrip() + "\n" for line in lines),
                        encoding="utf8",
                        newline="\n",
                    )
                shutil.copyfile(path, ROOT / "docs/media" / path.name)
            plt.close(fig)
