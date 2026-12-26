"""Hình minh họa tự vẽ: cơ sở sinh học và sơ đồ thuật toán, dùng chung cho báo cáo và slide -> slide/images/ill_*.png"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

from noc.utils import io

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, NAVY, SOFT, PALE, PEACH = "#257de0", "#f47230", "#0e3d7e", "#c9d1da", "#e8f1fc", "#fdeee4"
PEOPLE = [BLUE, ORANGE, "#1f9e77"]
# Locus: (nhiễm sắc thể, vị trí Mb trên hg38 theo UCSC Genome Browser, kênh màu của GlobalFiler)
LOCI = {
    "D1S1656": (1, 230.7, "P"), "D2S441": (2, 67.9, "Y"), "D2S1338": (2, 217.9, "P"), "TPOX": (2, 1.5, "B"),
    "D3S1358": (3, 45.4, "B"), "FGA": (4, 154.6, "Y"), "D5S818": (5, 123.7, "R"), "CSF1PO": (5, 150.1, "B"),
    "SE33": (6, 88.3, "R"), "D7S820": (7, 84.1, "R"), "D8S1179": (8, 124.8, "G"), "D10S1248": (10, 129.2, "P"),
    "TH01": (11, 2.2, "Y"), "vWA": (12, 6.0, "B"), "D12S391": (12, 12.2, "P"), "D13S317": (13, 82.1, "R"),
    "D16S539": (16, 86.3, "B"), "D18S51": (18, 63.2, "G"), "D19S433": (19, 29.8, "Y"), "D21S11": (21, 19.1, "G"),
    "D22S1045": (22, 37.0, "R"),
}
DYE = {"B": ("Blue", "#257de0"), "G": ("Green", "#1f9e4a"), "Y": ("Yellow", "#c99700"), "R": ("Red", "#d1343f"), "P": ("Purple", "#8a4fc7")}
CHROM_MB = [249.0, 242.2, 198.3, 190.2, 181.5, 170.8, 159.3, 145.1, 138.4, 133.8, 135.1, 133.3, 114.4, 107.0, 102.0, 90.3, 83.3, 80.4, 58.6, 64.4, 46.7, 50.8]
CENTROMERE_MB = [123.4, 93.9, 90.9, 50.0, 48.8, 59.8, 60.1, 45.2, 43.0, 39.8, 53.4, 35.5, 17.7, 17.2, 19.0, 36.8, 25.1, 18.5, 26.2, 28.1, 12.0, 15.0]


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(-0.1, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(io.ROOT / "slide" / "images" / f"ill_{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, text="", fc=PALE, ec=NAVY, size=10, bold=False, color=INK, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, a, b, color=MUTED, lw=1.5, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def label(ax, x, y, s, size=10, color=INK, ha="center", va="center", **k):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.35, **k)


def chromosome(ax, x, y0, y1, yc, w, color, bands=0):
    """Một nhiễm sắc tử: hai nhánh bo tròn, thắt lại ở tâm động."""
    for a, b in ((y0, yc), (yc, y1)):
        r = min(w / 2, abs(b - a) / 2)
        ax.add_patch(FancyBboxPatch((x - w / 2, a), w, b - a, boxstyle=f"round,pad=0,rounding_size={r}", fc=color, ec="none"))
    rng = np.random.default_rng(3)
    for y in rng.uniform(y0 + 0.12 * (y1 - y0), y1 - 0.12 * (y1 - y0), bands):
        if abs(y - yc) > 0.06 * (y1 - y0):
            ax.add_patch(Rectangle((x - w / 2, y), w, 0.025 * (y1 - y0), fc="white", alpha=0.35, ec="none"))


def dna():
    fig, ax = canvas(11.5, 5.4, 23, 10.8)
    # Tế bào
    ax.add_patch(Ellipse((2.5, 6.2), 4.4, 5.0, fc="#fbf4ec", ec="#c9a77c", lw=1.6))
    ax.add_patch(Circle((2.5, 6.2), 1.25, fc=PALE, ec=NAVY, lw=1.4))
    rng = np.random.default_rng(1)
    for k in range(9):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.15, 0.85)
        cx, cy, t = 2.5 + r * np.cos(a), 6.2 + r * np.sin(a), rng.uniform(0, np.pi)
        ax.plot([cx - 0.2 * np.cos(t), cx + 0.2 * np.cos(t)], [cy - 0.2 * np.sin(t), cy + 0.2 * np.sin(t)], color=(BLUE, ORANGE)[k % 2], lw=3.4, solid_capstyle="round")
    label(ax, 2.5, 3.1, "Tế bào, nhân chứa\n23 cặp nhiễm sắc thể", 10)
    # Cặp nhiễm sắc thể tương đồng
    arrow(ax, (4.95, 6.2), (6.0, 6.2))
    for x, c in ((6.8, BLUE), (8.0, ORANGE)):
        chromosome(ax, x, 3.9, 8.8, 6.95, 0.62, c, 7)
        ax.add_patch(Rectangle((x - 0.42, 8.15), 0.84, 0.24, fc="none", ec=INK, lw=1.6))
    label(ax, 6.8, 9.3, "từ cha", 9.5, BLUE)
    label(ax, 8.0, 9.3, "từ mẹ", 9.5, ORANGE)
    label(ax, 7.4, 3.1, "Cặp nhiễm sắc thể\nsố 11", 10)
    ax.plot([8.45, 10.2], [8.39, 10.0], color=MUTED, lw=1, ls=":")
    ax.plot([8.45, 10.2], [8.15, 7.0], color=MUTED, lw=1, ls=":")
    # Chuỗi xoắn kép
    x = np.linspace(10.3, 22.4, 600)
    p = 2 * np.pi * (x - 10.3) / 2.2
    y1, y2 = 8.5 + 0.85 * np.sin(p), 8.5 - 0.85 * np.sin(p)
    base = {"A": "#1f9e4a", "T": "#d1343f", "C": BLUE, "G": "#c99700"}
    seq = "AATG" * 14
    for k, xi in enumerate(np.arange(10.45, 22.3, 0.275)):
        s = 0.85 * np.sin(2 * np.pi * (xi - 10.3) / 2.2)
        if abs(s) > 0.12:
            b = seq[k % len(seq)]
            ax.plot([xi, xi], [8.5, 8.5 + s], color=base[b], lw=2.2)
            ax.plot([xi, xi], [8.5, 8.5 - s], color=base[{"A": "T", "T": "A", "C": "G", "G": "C"}[b]], lw=2.2)
    ax.plot(x, y1, color=NAVY, lw=3)
    ax.plot(x, y2, color="#6d8fb8", lw=3)
    label(ax, 16.35, 10.15, "ADN tại locus TH01: đơn vị AATG lặp lại nhiều lần liên tiếp", 10.5)
    # Hai allele
    for y, n, c, who in ((5.2, 6, BLUE, "Allele 6"), (3.6, 9, ORANGE, "Allele 9")):
        label(ax, 10.25, y + 0.35, who, 10.5, c, ha="left", weight="bold")
        ax.add_patch(Rectangle((12.2, y + 0.2), 1.0, 0.3, fc=SOFT, ec="none"))
        for k in range(n):
            ax.add_patch(Rectangle((13.2 + 0.86 * k, y), 0.82, 0.7, fc=c, ec="white", lw=1, alpha=0.9))
            label(ax, 13.61 + 0.86 * k, y + 0.35, "AATG", 6.8, "white")
        ax.add_patch(Rectangle((13.2 + 0.86 * n, y + 0.2), 1.0, 0.3, fc=SOFT, ec="none"))
    label(ax, 16.35, 2.35, "Tên allele là số lần lặp. Hai allele dài khác nhau nên tách được bằng điện di.\nNgười này có kiểu gen TH01 = (6, 9). Phần xám là trình tự hai bên, giống nhau ở mọi người.", 9.6, MUTED)
    save(fig, "dna")


def karyotype():
    """Hai hàng 11 nhiễm sắc thể, cùng một tỷ lệ độ dài."""
    fig, ax = canvas(12, 6.4, 24, 480)
    for i, (L, c) in enumerate(zip(CHROM_MB, CENTROMERE_MB)):
        x, top = 1 + 2.1 * (i % 11), 455 if i < 11 else 175
        for a, b in ((0, c), (c, L)):
            ax.add_patch(FancyBboxPatch((x - 0.2, top - b), 0.4, b - a, boxstyle="round,pad=0,rounding_size=0.2", mutation_aspect=min(20, (b - a) / 0.45), fc="#dfe5ec", ec="#8d99a8", lw=0.9))
        label(ax, x, top + 11, str(i + 1), 10.5, NAVY, weight="bold")
        for name, (ch, mb, d) in LOCI.items():
            if ch == i + 1:
                ax.add_patch(Rectangle((x - 0.29, top - mb - 2.6), 0.58, 5.2, fc=DYE[d][1], ec="white", lw=0.6, zorder=4))
                label(ax, x + 0.36, top - mb + {"vWA": 3, "D12S391": -4}.get(name, 0), name, 8.3, ha="left")
    for k, (n, c) in enumerate(DYE.values()):
        ax.add_patch(Rectangle((9.6 + 2.6 * k, 6), 0.4, 11, fc=c, ec="none"))
        label(ax, 10.15 + 2.6 * k, 11.5, n, 10, ha="left")
    label(ax, 9.2, 11.5, "Kênh màu của GlobalFiler:", 10, MUTED, ha="right")
    save(fig, "karyotype")


def workflow():
    fig, ax = canvas(12, 3.5, 24, 7)
    xs = [0.3, 4.4, 8.5, 12.6, 16.7, 20.8]
    names = ["1. Mẫu hiện trường", "2. Tách ADN", "3. PCR", "4. Điện di mao quản", "5. Điện di đồ", "6. Bảng đỉnh"]
    notes = ["ADN của nhiều người\ntrộn lẫn", "đo lượng ADN", "nhân bản 24 marker,\ngắn mang gắn màu", "đoạn ngắn chạy\nnhanh hơn", "mỗi allele là\nmột đỉnh", "locus, allele,\nchiều cao, kích thước"]
    notes[2] = "nhân bản 24 marker,\ngắn huỳnh quang"
    for x, n, t in zip(xs, names, notes):
        box(ax, x, 1.75, 2.9, 3.4, fc="white", ec=SOFT)
        label(ax, x + 1.45, 5.65, n, 10.3, NAVY, weight="bold")
        label(ax, x + 1.45, 0.9, t, 9.2, MUTED)
        if x < 20:
            arrow(ax, (x + 3.0, 3.45), (x + 4.0, 3.45), NAVY, 2)
    rng = np.random.default_rng(5)
    for k in range(16):
        ax.add_patch(Circle((0.75 + rng.uniform(0, 2.0), 2.2 + rng.uniform(0, 2.5)), 0.17, fc=PEOPLE[k % 3], ec="white", lw=0.8))
    x0 = xs[1]  # ống nghiệm
    ax.add_patch(FancyBboxPatch((x0 + 0.95, 2.1), 1.0, 2.6, boxstyle="round,pad=0,rounding_size=0.45", fc="white", ec=NAVY, lw=1.5))
    ax.add_patch(FancyBboxPatch((x0 + 1.02, 2.17), 0.86, 1.4, boxstyle="round,pad=0,rounding_size=0.4", fc="#bcd8f7", ec="none"))
    x0 = xs[2]  # PCR: 1 -> 2 -> 4
    for col, n in enumerate((1, 2, 4)):
        for k in range(n):
            y = 3.45 + (k - (n - 1) / 2) * 0.68
            for dy, c in ((0.09, NAVY), (-0.09, ORANGE)):
                ax.plot([x0 + 0.3 + 0.88 * col, x0 + 0.88 + 0.88 * col], [y + dy, y + dy], color=c, lw=2.4, solid_capstyle="round")
    x0 = xs[3]  # mao quản
    ax.add_patch(FancyBboxPatch((x0 + 0.25, 3.0), 2.4, 0.9, boxstyle="round,pad=0,rounding_size=0.4", fc="#f3f6fa", ec=NAVY, lw=1.5))
    for dx, w, c in ((0.5, 0.42, BLUE), (1.12, 0.3, "#1f9e4a"), (1.65, 0.2, ORANGE), (2.1, 0.12, "#d1343f")):
        ax.add_patch(Rectangle((x0 + dx, 3.3), w, 0.3, fc=c, ec="none"))
    label(ax, x0 + 0.45, 4.3, "−", 14)
    label(ax, x0 + 2.45, 4.3, "+", 13)
    arrow(ax, (x0 + 0.5, 2.5), (x0 + 2.4, 2.5), MUTED, 1.2)
    x0 = xs[4]  # điện di đồ
    t = np.linspace(0, 2.5, 400)
    y = sum(h * np.exp(-((t - m) ** 2) / 0.0035) for m, h in ((0.3, 1.3), (0.62, 1.9), (0.5, 0.2), (1.25, 0.9), (1.6, 2.2), (1.48, 0.25), (2.15, 1.2)))
    ax.plot(x0 + 0.2 + t, 2.2 + y, color=BLUE, lw=1.6)
    ax.plot([x0 + 0.2, x0 + 2.7], [2.2, 2.2], color=INK, lw=0.8)
    x0 = xs[5]
    for r, row in enumerate([("Locus", "Al.", "RFU"), ("TH01", "6", "812"), ("TH01", "9", "790"), ("vWA", "14", "455"), ("vWA", "17", "430")]):
        for c, v in enumerate(row):
            label(ax, x0 + (0.3, 1.45, 2.0)[c], 4.65 - 0.58 * r, v, 8.4, NAVY if r == 0 else INK, ha="left", weight="bold" if r == 0 else "normal")
    save(fig, "workflow")


def epg(peaks, meta):
    """Hai hồ sơ thật: vị trí và chiều cao đỉnh lấy từ dữ liệu, dạng chuông chỉ để dễ nhìn."""
    dyes = {"B": BLUE}
    rows = []
    for noc in (1, 3):
        s = meta[(meta["noc"] == noc) & (meta["injection_s"] == 25) & (meta["degradation"] == "none") & (meta["inhibitor"] == "none") & (meta["template_ng"] >= 0.2)]
        n = peaks[peaks["dye"].eq("B") & peaks["sample_id"].isin(s["sample_id"])].groupby("sample_id")["height"].agg(["size", "max"])
        n = n[n["max"].between(1500, 12000)]
        rows.append((noc, (n["size"] - n["size"].median()).abs().sort_values(kind="mergesort").index[0]))
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.6), sharex=True)
    x = np.linspace(85, 410, 9000)
    for ax, (noc, sid) in zip(axes, rows):
        d = peaks[(peaks["sample_id"] == sid) & peaks["dye"].eq("B")]
        top = d["height"].max()
        for r in d.itertuples():
            y = r.height * np.exp(-((x - r.size_bp) ** 2) / (2 * 0.55**2))
            c = "#9aa3ad" if r.is_stutter else BLUE
            sel = np.abs(x - r.size_bp) < 3
            ax.fill_between(x[sel], y[sel], color=c, alpha=0.9, lw=0)
            if not r.is_stutter:
                ax.text(r.size_bp, r.height + 0.03 * top, r.allele, ha="center", va="bottom", fontsize=8.5, color=INK)
        for loc, g in d.groupby("locus"):
            a, b = g["size_bp"].min() - 5, g["size_bp"].max() + 5
            n = int((~g["is_stutter"]).sum())
            ax.plot([a, b], [1.24 * top] * 2, color=NAVY, lw=4, solid_capstyle="butt")
            ax.text((a + b) / 2, 1.28 * top, f"{loc}: {n} allele", ha="center", va="bottom", fontsize=9, color=NAVY)
        ax.axhline(50, color=ORANGE, lw=1, ls="--")
        ax.set_ylim(0, 1.48 * top)
        ax.set_ylabel("RFU", color=MUTED)
        ax.set_title(f"Hồ sơ {noc} người ({'người' if noc == 1 else 'bộ người'} {meta.set_index('sample_id').loc[sid, 'genotype_set'].replace('_', ', ')})", loc="left", fontsize=10.5, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, colors=MUTED)
    axes[1].set_xlabel("Kích thước đoạn ADN (bp)", color=MUTED)
    axes[1].legend([Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color="#9aa3ad"), plt.Line2D([], [], color=ORANGE, ls="--")],
                   ["allele giữ lại", "đỉnh bị đánh dấu stutter", "ngưỡng 50 RFU"], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout()
    save(fig, "epg")


def challenges():
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.5))

    def bell(ax, m, h, c, base=0.0, w=0.16):
        x = np.linspace(m - 0.6, m + 0.6, 200)
        g = np.exp(-((x - m) ** 2) / (2 * w**2))
        ax.fill_between(x, base * g, (base + h) * g, color=c, lw=0)

    ax = axes[0]
    for m, h, c, b in ((14, 1, BLUE, 0), (16, 1, BLUE, 0), (16, 0.8, ORANGE, 1), (18, 0.8, ORANGE, 0)):
        bell(ax, m, h, c, b)
    ax.set_title("Trùng allele", fontsize=11, color=NAVY, weight="bold")
    ax.set_xlabel("Hai người, bốn allele,\nnhưng chỉ thấy ba đỉnh", color=MUTED)
    ax.set_xticks([14, 16, 18])
    ax = axes[1]
    bell(ax, 15, 1.7, BLUE)
    bell(ax, 14, 0.2, "#9aa3ad")
    ax.annotate("stutter", (14, 0.24), (13.6, 0.8), ha="center", fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_title("Stutter", fontsize=11, color=NAVY, weight="bold")
    ax.set_xlabel("PCR trượt một đơn vị lặp,\nsinh đỉnh giả bên trái", color=MUTED)
    ax.set_xticks([14, 15])
    ax.set_xlim(12.8, 16)
    ax = axes[2]
    for m, h, c in ((12, 1.7, BLUE), (14, 1.6, BLUE), (16, 0.38, ORANGE), (17, 0.12, ORANGE)):
        bell(ax, m, h, c)
    ax.axhline(0.24, color=INK, ls="--", lw=1)
    ax.text(18.0, 0.28, "ngưỡng", fontsize=9, ha="right", color=INK)
    ax.set_title("Mất allele (dropout)", fontsize=11, color=NAVY, weight="bold")
    ax.set_xlabel("Người góp ít có đỉnh\nrơi dưới ngưỡng", color=MUTED)
    ax.set_xticks([12, 14, 16, 17])
    ax = axes[3]
    m = np.arange(100, 420, 32)
    for k, v in enumerate(m):
        x = np.linspace(v - 12, v + 12, 60)
        ax.fill_between(x, 1.7 * np.exp(-0.0062 * (v - 100)) * np.exp(-((x - v) ** 2) / 18), color=BLUE, lw=0)
    ax.plot(m, 1.82 * np.exp(-0.0062 * (m - 100)), color=ORANGE, lw=1.8)
    ax.set_title("Suy thoái ADN", fontsize=11, color=NAVY, weight="bold")
    ax.set_xlabel("Đoạn dài bị đứt trước,\nđỉnh thấp dần theo bp", color=MUTED)
    ax.set_xticks([100, 200, 300, 400])
    for ax in axes:
        ax.set_ylim(0, 2.1)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors=INK)
    axes[0].text(14.0, 1.12, "A", color=BLUE, ha="center", weight="bold")
    axes[0].text(16.0, 1.9, "A + B", color=INK, ha="center", weight="bold")
    axes[0].text(18.0, 0.92, "B", color=ORANGE, ha="center", weight="bold")
    fig.tight_layout(w_pad=2.5)
    save(fig, "challenges")


def mini_peaks(ax, x, y, w, hs, cs, h=0.8):
    ax.plot([x, x + w], [y, y], color=INK, lw=0.8)
    t = np.linspace(0, w, 200)
    for k, (v, c) in enumerate(zip(hs, cs)):
        m = w * (k + 0.5) / len(hs)
        ax.fill_between(x + t, y, y + h * v * np.exp(-((t - m) ** 2) / (0.0016 * w * w)), color=c, lw=0)


def output(ax, x, y, h=2.2, title="P(NoC)"):
    for k, v in enumerate((0.05, 0.12, 0.6, 0.18, 0.05)):
        yy = y + h - (k + 1) * h / 5
        ax.add_patch(Rectangle((x + 0.35, yy + 0.06), 1.5 * v / 0.6, h / 5 - 0.12, fc=ORANGE if k == 2 else SOFT, ec="none"))
        label(ax, x + 0.15, yy + h / 10, str(k + 1), 9)
    label(ax, x + 1.0, y + h + 0.32, title, 10, NAVY, weight="bold")


def alg_mac():
    fig, ax = canvas(11, 3.3, 22, 6.6)
    G = "#9aa3ad"
    for k, (n, hs, cs, c) in enumerate((("D3S1358", (0.9, 0.6, 0.8), (BLUE,) * 3, 3), ("SE33", (0.7, 0.12, 0.9, 0.5, 0.8, 0.45), (BLUE, G, BLUE, BLUE, BLUE, BLUE), 5), ("TPOX", (1.0, 0.7), (BLUE,) * 2, 2))):
        y = 4.5 - 2.0 * k
        label(ax, 1.2, y + 0.45, n, 10.5, NAVY, weight="bold")
        mini_peaks(ax, 2.3, y, 4.4, hs, cs, 1.2)
        arrow(ax, (7.0, y + 0.45), (8.3, y + 0.45))
        box(ax, 8.5, y, 1.7, 0.95, f"$c_l = {c}$", fc=PEACH if c == 5 else PALE, ec=ORANGE if c == 5 else NAVY, size=11)
        arrow(ax, (10.3, y + 0.45), (12.0, 3.2), ORANGE if c == 5 else SOFT)
    box(ax, 12.1, 2.55, 3.0, 1.3, "Locus nhiều\nallele nhất: 5", size=10.5)
    arrow(ax, (15.2, 3.2), (16.2, 3.2))
    box(ax, 16.3, 2.55, 2.6, 1.3, r"$\lceil 5/2 \rceil = 3$", size=12.5)
    arrow(ax, (19.0, 3.2), (19.8, 3.2))
    box(ax, 19.9, 2.55, 1.9, 1.3, "NoC ≥ 3", fc=PEACH, ec=ORANGE, bold=True)
    label(ax, 4.6, 0.12, "Đỉnh xám là stutter, đã bị loại trước khi đếm", 9, MUTED)
    save(fig, "alg_mac")


def alg_ml():
    fig, ax = canvas(11.5, 4.3, 23, 8.6)
    box(ax, 0.0, 1.4, 4.7, 5.8, "51 đặc trưng\ncủa một hồ sơ\n\nsố allele từng locus\nMAC, TAC\nsố locus có ≥ 3…8 allele\ntỷ lệ chiều cao đỉnh\nđộ dốc suy thoái", size=9.4)
    arrow(ax, (4.7, 5.6), (6.4, 6.3))
    arrow(ax, (4.7, 3.0), (6.4, 2.3))
    label(ax, 7.2, 8.25, "LDA: tìm hướng chiếu tách các nhóm NoC", 10.5, NAVY, ha="left", weight="bold")
    rng = np.random.default_rng(0)
    for k in range(5):
        c = plt.cm.Blues(0.3 + 0.15 * k)
        p = rng.normal((8.2 + 1.75 * k, 6.35 + 0.18 * (k % 2)), (0.36, 0.45), (22, 2))
        ax.scatter(p[:, 0], p[:, 1], s=12, color=c, lw=0)
        label(ax, 8.2 + 1.75 * k, 5.05, str(k + 1), 10)
        if k < 4:
            ax.plot([9.07 + 1.75 * k] * 2, [5.35, 7.75], color=MUTED, lw=1, ls="--")
    label(ax, 7.2, 5.05, "NoC", 9.5, MUTED)
    label(ax, 7.2, 4.05, "Random Forest: 300 cây hỏi ngưỡng rồi bỏ phiếu", 10.5, NAVY, ha="left", weight="bold")
    for k, q in enumerate(("TAC > 80?", "MAC > 2?", "> 3 locus có\n≥ 5 allele?")):
        x = 8.4 + 3.1 * k
        box(ax, x - 1.25, 2.45, 2.5, 0.95, q, size=8.8)
        for dx, leaf in ((-0.7, ("2", "1", "3")[k]), (0.7, ("4", "3", "5")[k])):
            ax.plot([x, x + dx], [2.42, 1.55], color=MUTED, lw=1.2)
            ax.add_patch(Circle((x + dx, 1.2), 0.36, fc=PEACH if leaf == "3" else "white", ec=ORANGE if leaf == "3" else SOFT, lw=1.3))
            label(ax, x + dx, 1.2, leaf, 9.5)
    arrow(ax, (16.6, 6.4), (18.9, 5.1))
    arrow(ax, (16.6, 2.2), (18.9, 3.5))
    output(ax, 19.4, 3.1)
    save(fig, "alg_ml")


def alg_cnn(B, loci, grid_lo):
    fig, ax = canvas(12, 4.0, 24, 8)
    img = B[:, 8:80]
    ax.imshow(img, extent=(0.9, 9.4, 1.3, 6.7), aspect="auto", cmap="Blues", vmin=0, vmax=img.max(), interpolation="nearest")
    ax.add_patch(Rectangle((0.9, 1.3), 8.5, 5.4, fc="none", ec=NAVY, lw=1.2))
    ax.add_patch(Rectangle((3.35, 1.3), 0.65, 5.4, fc=ORANGE, alpha=0.22, ec=ORANGE, lw=1.8))
    arrow(ax, (4.1, 7.05), (6.2, 7.05), ORANGE, 2)
    label(ax, 6.4, 7.05, "cửa sổ trượt", 9.5, ORANGE, ha="left")
    label(ax, 0.45, 4.0, "21 locus", 10, rotation=90)
    label(ax, 5.1, 0.8, "số lần lặp của allele (một hồ sơ 3 người thật)", 10)
    arrow(ax, (9.6, 4.0), (10.6, 4.0))
    for k, (c, h, L) in enumerate(((32, 3.0, "98"), (64, 3.9, "49"), (128, 4.8, "24"))):
        x = 10.8 + 2.2 * k
        for j in range(4):
            ax.add_patch(Rectangle((x + 0.16 * j, 4.0 - h / 2 + 0.12 * j), 0.95 - 0.2 * k, h * 0.86, fc=PALE, ec=NAVY, lw=1))
        label(ax, x + 0.75, 0.95, f"{c} kênh", 9.5)
        if k < 2:
            arrow(ax, (x + 1.55, 4.0), (x + 2.1, 4.0))
    label(ax, 13.6, 7.35, "3 khối: tích chập, BatchNorm, ReLU, MaxPool", 10, NAVY, weight="bold")
    arrow(ax, (16.9, 4.0), (17.7, 4.0))
    box(ax, 17.8, 3.1, 2.5, 1.8, "Trung bình\ntoàn cục,\nsoftmax", size=10)
    arrow(ax, (20.4, 4.0), (21.1, 4.0))
    output(ax, 21.3, 2.9)
    save(fig, "alg_cnn")


def alg_tawseem():
    fig, ax = canvas(12, 4.2, 24, 8.4)
    for k, (n, hs) in enumerate((("D3S1358", (0.9, 0.6, 0.8)), ("vWA", (0.7, 0.9, 0.5, 0.8)), ("SE33", (0.6, 0.9, 0.5, 0.8, 0.4)))):
        y = 5.9 - 2.5 * k - (0.3 if k == 2 else 0)
        label(ax, 1.1, y + 0.6, n, 10, NAVY, weight="bold")
        mini_peaks(ax, 2.1, y + 0.15, 2.5, hs, [BLUE] * len(hs), 0.95)
        arrow(ax, (4.8, y + 0.6), (5.5, y + 0.6))
        for j, (t, c) in enumerate((("allele", PALE), ("bp", PALE), ("RFU", PALE), ("thiếu", "#f1f1f1"), ("locus", "#f1f1f1"))):
            ax.add_patch(Rectangle((5.6 + 0.98 * j, y + 0.2), 0.95, 0.8, fc=c, ec=NAVY, lw=0.8))
            label(ax, 6.07 + 0.98 * j, y + 0.6, t, 8)
        arrow(ax, (10.6, y + 0.6), (11.5, 4.1 + 0.9 * (1 - k)))
        arrow(ax, (16.1, 4.1 + 0.9 * (1 - k)), (17.0, y + 0.6))
        for j, v in enumerate(((0.1, 0.5, 0.3, 0.08, 0.02), (0.02, 0.2, 0.5, 0.2, 0.08), (0.01, 0.1, 0.55, 0.24, 0.1))[k]):
            ax.add_patch(Rectangle((17.15 + 0.36 * j, y + 0.1), 0.3, 1.8 * v, fc=ORANGE if j == 2 else SOFT, ec="none"))
        arrow(ax, (19.1, y + 0.6), (20.0, 4.1), SOFT)
    label(ax, 3.3, 2.75, "⋮  21 locus", 11, MUTED)
    box(ax, 11.6, 2.3, 4.4, 3.6, "MLP dùng chung\n\n15 tầng ẩn × 64 nơ-ron\nReLU, 7 lớp dropout 0,2", size=9.4)
    label(ax, 8.05, 7.75, "mỗi locus là một mẫu", 10, MUTED)
    label(ax, 18.05, 7.95, "một dự đoán\ncho mỗi locus", 9.5, MUTED)
    label(ax, 21.9, 1.5, "trung bình\nlog xác suất", 9.5, MUTED)
    output(ax, 21.0, 3.0)
    save(fig, "alg_tawseem")


def alg_deepnoc():
    fig, ax = canvas(12.4, 4.7, 24.8, 9.4)
    mini_peaks(ax, 0.3, 4.6, 2.6, (0.6, 0.15, 0.95, 0.5, 0.8), (BLUE, "#9aa3ad", BLUE, BLUE, BLUE), 1.3)
    label(ax, 1.6, 4.0, "21 locus × 16 đỉnh", 9.5, MUTED)
    stages = [(4.0, "TẦNG ĐỈNH", "dense dùng chung\ncho mọi đỉnh", "số bản sao allele\ntại đỉnh (0–10)"), (10.2, "TẦNG LOCUS", "gộp 16 đỉnh\ncủa một locus", "NoC và tỷ lệ trộn\nnhìn từ locus"),
              (16.4, "TẦNG HỒ SƠ", "gộp 21 locus", "tỷ lệ trộn\ncủa hồ sơ")]
    arrow(ax, (3.1, 5.1), (3.9, 5.1))
    for x, t, body, aux in stages:
        box(ax, x, 4.1, 3.7, 2.0, body, size=10.3)
        label(ax, x + 1.85, 6.55, t, 10.3, NAVY, weight="bold")
        box(ax, x, 0.9, 3.7, 1.55, aux, fc=PEACH, ec=ORANGE, size=9.6)
        arrow(ax, (x + 1.4, 4.05), (x + 1.4, 2.5), ORANGE)
        arrow(ax, (x + 3.0, 2.5), (x + 4.75, 4.75), ORANGE, 1.5, rad=0.18)
        arrow(ax, (x + 3.8, 5.3), (x + 6.05 if x < 16 else x + 5.0, 5.3))
    label(ax, 12.0, 8.55, "Màu cam: đầu ra phụ, có nhãn thật từ kiểu gen đã biết khi huấn luyện, rồi đưa ngược vào nhánh chính", 10, MUTED)
    output(ax, 21.6, 4.0)
    save(fig, "alg_deepnoc")


def alg_deepsets():
    fig, ax = canvas(12.4, 4.9, 24.8, 9.8)
    hs, cs = (0.95, 0.75, 0.55, 0.16), (BLUE, BLUE, BLUE, "#9aa3ad")
    label(ax, 1.5, 8.6, "Các đỉnh của\nmột locus", 10, NAVY, weight="bold")
    for k in range(4):
        y = 6.4 - 1.75 * k
        mini_peaks(ax, 0.6, y, 1.6, (hs[k],), (cs[k],), 1.2)
        arrow(ax, (2.4, y + 0.55), (3.3, y + 0.55))
        box(ax, 3.4, y + 0.1, 1.6, 0.95, r"$\varphi$", size=14)
        ax.plot([5.1, 5.7], [y + 0.55] * 2, color=MUTED, lw=1.5)
    label(ax, 4.2, 8.45, "cùng một\nmạng", 9.5, MUTED)
    ax.plot([5.7, 5.7], [1.7, 6.95], color=MUTED, lw=1.5, solid_capstyle="round")
    for y, t, n in ((6.3, r"$\sum_p$", "tổng"), (4.45, r"$\max_p$", "lớn nhất"), (2.6, r"$n_l$", "đếm đỉnh")):
        box(ax, 6.7, y, 2.0, 1.1, t, fc=PEACH if n == "đếm đỉnh" else PALE, ec=ORANGE if n == "đếm đỉnh" else NAVY, size=12.5)
        label(ax, 7.7, y - 0.3, n, 9, MUTED)
        arrow(ax, (5.7, y + 0.55), (6.6, y + 0.55))
        arrow(ax, (8.8, y + 0.55), (9.9, 5.0))
    box(ax, 10.0, 4.2, 1.7, 1.6, r"$\rho$", size=15)
    arrow(ax, (11.8, 5.0), (12.7, 5.0))
    for k in range(6):
        ax.add_patch(Rectangle((12.9, 7.0 - 0.8 * k), 2.5, 0.62, fc=PALE, ec=NAVY, lw=0.9))
        label(ax, 14.15, 7.31 - 0.8 * k, ("locus 1", "locus 2", "locus 3", "⋮", "locus 20", "locus 21")[k], 9)
    label(ax, 14.15, 8.3, "vector của\n21 locus", 10, NAVY, weight="bold")
    arrow(ax, (15.6, 5.0), (16.5, 5.0))
    box(ax, 16.6, 3.9, 2.6, 2.2, "trung bình,\nlớn nhất,\nđộ lệch chuẩn", size=9.2)
    arrow(ax, (19.3, 5.0), (20.0, 5.0))
    box(ax, 20.1, 4.2, 1.5, 1.6, "MLP", size=10.5)
    arrow(ax, (21.7, 5.0), (22.2, 5.0))
    output(ax, 22.3, 3.9)
    label(ax, 12.4, 0.45, "Đổi thứ tự các đỉnh không làm đổi kết quả. Mạng không thấy tên allele hay kích thước đoạn.", 10, MUTED)
    save(fig, "alg_deepsets")


def splits():
    fig, ax = canvas(12, 4.5, 24, 9)
    cols = [("Ngẫu nhiên theo hồ sơ", "Gặp lại đúng bộ người cũ", ["A+B  (5 s)", "A+B  (25 s)", "C+D  (5 s)"], ["A+B  (15 s)"], "cùng bộ A+B"),
            ("Theo bộ người", "Tổ hợp mới, nhưng còn người quen", ["A+C  (5 s)", "B+D  (15 s)", "A  (25 s)"], ["A+B  (15 s)"], "vẫn có A và B"),
            ("Tách hẳn theo người", "Người hoàn toàn mới (kết quả chính)", ["C+D  (5 s)", "E+F  (15 s)", "C  (25 s)"], ["A+B  (15 s)"], "không ai chung")]
    for k, (t, sub, tr, te, note) in enumerate(cols):
        x = 0.3 + 8.0 * k
        main = k == 2
        box(ax, x, 0.3, 7.4, 8.3, fc="white", ec=ORANGE if main else SOFT, lw=2 if main else 1.2)
        label(ax, x + 3.7, 7.95, t, 11.5, NAVY, weight="bold")
        label(ax, x + 3.7, 7.2, sub, 9.5, MUTED)
        label(ax, x + 1.95, 6.2, "Huấn luyện", 10)
        label(ax, x + 5.5, 6.2, "Kiểm thử", 10)
        for j, s in enumerate(tr):
            risky = any(ch in s.split("(")[0] for ch in "AB")
            box(ax, x + 0.5, 4.7 - 1.25 * j, 2.9, 0.95, s, fc=PEACH if risky else PALE, ec=ORANGE if risky else NAVY, size=10)
        box(ax, x + 4.05, 3.45, 2.9, 0.95, te[0], fc=PEACH, ec=ORANGE, size=10)
        label(ax, x + 3.7, 1.1, note, 10.5, ORANGE if not main else "#1f7a45", weight="bold")
    save(fig, "splits")


def overview():
    fig, ax = canvas(12, 4.4, 24, 8.8)
    box(ax, 0.0, 3.3, 3.4, 2.2, "PROVEDIt\n10.195 hồ sơ\ndữ liệu thật", bold=True, size=9.6)
    arrow(ax, (3.5, 4.4), (4.2, 4.4))
    box(ax, 4.3, 3.3, 3.5, 2.2, "Ngưỡng 50 RFU,\nđánh dấu stutter\ntheo đỉnh cha")
    for y, rep, m, deep in ((7.0, "Số allele từng locus", "MAC", 0), (5.25, "51 đặc trưng tổng hợp", "LDA, Random Forest", 0), (3.5, "Ma trận locus × số lần lặp", "CNN1D", 1),
                            (1.75, "Bảng đỉnh có tên allele", "TAWSEEM, deepNoC", 1), (0.0, "Tập đỉnh không tên allele", "DeepSets", 1)):
        arrow(ax, (7.9, 4.4), (9.0, y + 0.7), SOFT)
        box(ax, 9.1, y + 0.05, 5.0, 1.3, rep, fc="white", ec=SOFT)
        arrow(ax, (14.2, y + 0.7), (14.9, y + 0.7))
        box(ax, 15.0, y + 0.05, 4.8, 1.3, m, fc=PEACH if deep else PALE, ec=ORANGE if deep else NAVY, bold=True, size=9.2)
        arrow(ax, (19.9, y + 0.7), (20.8, 4.4), SOFT)
    box(ax, 20.9, 3.3, 2.9, 2.2, "NoC\ntừ 1 đến 5,\nkèm xác suất", bold=True, size=9.6)
    save(fig, "overview")


def main():
    proc = io.resolve(io.load_config(), "processed")
    peaks, meta = pd.read_parquet(proc / "peaks.parquet"), pd.read_parquet(proc / "meta.parquet")
    z = np.load(proc / "representations.npz")
    pick = np.where((meta["noc"] == 3) & (meta["injection_s"] == 25) & (meta["template_ng"] >= 0.2) & (meta["degradation"] == "none"))[0][0]
    for f in (dna, karyotype, workflow, challenges, alg_mac, alg_ml, alg_tawseem, alg_deepnoc, alg_deepsets, splits, overview):
        f()
    epg(peaks, meta)
    alg_cnn(z["B"][pick], z["loci"], None)


if __name__ == "__main__":
    main()
