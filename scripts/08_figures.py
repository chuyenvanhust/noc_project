"""Vẽ biểu đồ kết quả, dùng chung cho báo cáo và slide -> slide/images/fig_*.png"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from noc.labels_vi import DEEP, FAMILY, MAIN, NAMES, SOTA
from noc.results import Results, vn
from noc.utils import io

INK, MUTED, GRID, SOFT, NAVY = "#191919", "#666666", "#e3e3e3", "#c9d1da", "#0e3d7e"
TONE = {"Quy tắc": "#7d8a99", "Học máy cổ điển": "#257de0", "Học sâu": "#f47230"}
LEVELS = [("random", "Ngẫu nhiên\ntheo hồ sơ"), ("group", "Theo\nbộ người"), ("donor", "Tách hẳn\ntheo người")]


def tone(m):
    return TONE[FAMILY[m]]


def comma(ax, *axes):
    """Dấu thập phân kiểu Việt Nam trên trục số."""
    for a in axes:
        getattr(ax, f"{a}axis").set_major_formatter(lambda v, _: f"{round(v, 6):g}".replace(".", ","))


def clean(ax, grid="x"):
    ax.spines[["top", "right"] + (["left"] if grid == "x" else [])].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)


def save(fig, name):
    fig.savefig(io.ROOT / "slide" / "images" / f"fig_{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def benchmark(R):
    order = R.ranking()[::-1]
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    for y, m in enumerate(order):
        ax.barh(y, R.v(m), color=tone(m), height=0.62)
        ax.plot([R.v(m, "ci_low"), R.v(m, "ci_high")], [y, y], color=INK, lw=1.3)
        ax.text(0.86, y, R.b(m), va="center", ha="right", color=INK, weight="bold")
    ax.axvline(0.2, color=INK, ls=":", lw=1.2)
    ax.text(0.205, len(order) - 0.45, "đoán bừa", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order], color=INK)
    ax.set_xlim(0, 0.87)
    ax.set_xlabel("Balanced accuracy trên người hoàn toàn mới (vạch đen: KTC 95%)", color=MUTED)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=v) for v in TONE.values()], ["Quy tắc", "Học máy", "Học sâu"], loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3, frameon=False)
    clean(ax)
    comma(ax, "x")
    save(fig, "benchmark")


def novelty(R):
    """Mỗi mô hình một ô nhỏ: điểm dưới ba cách chia."""
    fig, axes = plt.subplots(2, 4, figsize=(8.8, 4.6), sharey=True)
    axes = axes.ravel()
    axes[-1].set_visible(False)
    for ax, m in zip(axes, MAIN):
        v = [R.v(m, protocol=p) for p, _ in LEVELS]
        ax.plot(range(3), v, "-o", color=tone(m), lw=2.4, ms=7)
        for x, y in enumerate(v):
            low = x == 1 and y < min(v[0], v[2]) or x == 1 and v[0] - y > 0.05
            ax.text(x, y - 0.14 if low else y + 0.05, vn(y, 2), ha="center", fontsize=9, color=INK)
        ax.set_title(NAMES[m], fontsize=10, color=INK)
        ax.set_xticks(range(3), ["hồ sơ", "bộ\nngười", "từng\nngười"], fontsize=9)
        ax.set_xlim(-0.45, 2.45)
        ax.set_ylim(0.05, 1.12)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        clean(ax, "y")
        comma(ax, "y")
    for ax in axes[[0, 4]]:
        ax.set_ylabel("Balanced accuracy", color=MUTED)
    fig.text(0.87, 0.27, "Trục ngang: đơn vị\ndùng để tách tập\nkiểm thử khỏi tập\nhuấn luyện", ha="center", va="center", fontsize=9.5, color=MUTED)
    fig.tight_layout(w_pad=0.6)
    save(fig, "novelty")


def sota(R):
    """Cùng một phương pháp, chỉ tính hồ sơ 25 giây: người đã gặp (danh sách của bài deepNoC) và người mới."""
    d = R.sota.drop(index="tree").sort_values("new25_ba")
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for y, (m, r) in enumerate(d.iterrows()):
        lo, hi = sorted([r["new25_ba"], r["paper_ba"]]) if r["paper_ba"] == r["paper_ba"] else (r["new25_ba"],) * 2
        ax.plot([lo, hi], [y, y], color=SOFT, lw=3, zorder=1)
        ax.scatter(r["paper_ba"], y, s=70, facecolor="white", edgecolor=NAVY, lw=2, zorder=2)
        ax.scatter(r["new25_ba"], y, s=80, color=TONE["Học sâu"], zorder=3)
        ax.text(1.08, y, "–" if r["paper_ba"] != r["paper_ba"] else vn(r["paper_ba"], 2), ha="center", va="center", color=INK)
        ax.text(1.18, y, vn(r["new25_ba"], 2), ha="center", va="center", color=INK, weight="bold")
    ax.text(1.08, len(d) - 0.35, "đã gặp", ha="center", color=MUTED, fontsize=9)
    ax.text(1.18, len(d) - 0.35, "mới", ha="center", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(d)), [NAMES[m] for m in d.index], color=INK)
    for t, m in zip(ax.get_yticklabels(), d.index):
        t.set_weight("bold" if m in (*SOTA, "deepnoc_sim") else "normal")
    ax.set_xlim(0.15, 1.24)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.6, len(d))
    ax.set_xlabel("Balanced accuracy trên hồ sơ tiêm 25 giây", color=MUTED)
    ax.legend([plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=NAVY, mew=2), plt.Line2D([], [], marker="o", ls="", ms=8, color=TONE["Học sâu"])],
              ["Người đã gặp (danh sách của bài deepNoC)", "Người hoàn toàn mới"], loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, frameon=False)
    clean(ax)
    comma(ax, "x")
    save(fig, "sota")


def confusion(tdir, models=("mac", "tawseem", "deepsets")):
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", NAVY])
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.3))
    for ax, m in zip(axes, models):
        c = pd.read_csv(tdir / f"confusion_{m}.csv", index_col=0).to_numpy()
        ax.imshow(c, cmap=cmap, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{100 * c[i, j]:.0f}", ha="center", va="center", color="white" if c[i, j] > 0.5 else INK, fontsize=11)
        ax.set_xticks(range(5), range(1, 6))
        ax.set_yticks(range(5), range(1, 6))
        ax.set_title(NAMES[m], fontsize=11, color=INK)
        ax.set_xlabel("NoC dự đoán", color=MUTED)
        ax.tick_params(length=0, colors=INK)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("NoC thật (% theo hàng)", color=MUTED)
    fig.tight_layout()
    save(fig, "confusion")


def ablation(R):
    rows = [("DeepSets đầy đủ", "deepsets"), ("cho thấy tên allele", "deepsets_allele"), ("bỏ chiều cao đỉnh", "deepsets_noheight"), ("bỏ phép đếm trực tiếp", "deepsets_mean"),
            ("deepNoC rút gọn", "deepnoc"), ("bỏ đầu ra phụ", "deepnoc_noaux")]
    ys = [6.4, 5.4, 4.4, 3.4, 1.7, 0.7]
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    for y, (t, m) in zip(ys, rows):
        full = m in ("deepsets", "deepnoc")
        ax.barh(y, R.v(m, protocol="group"), height=0.66, color=TONE["Học sâu"] if full else "#fbcdb2")
        ax.plot([R.v(m, "ci_low", "group"), R.v(m, "ci_high", "group")], [y, y], color=INK, lw=1.3)
        ax.text(0.86, y, R.b(m, protocol="group"), va="center", ha="right", color=INK, weight="bold" if full else "normal")
    ax.set_yticks(ys, [t for t, _ in rows], color=INK)
    ax.set_xlim(0, 0.87)
    ax.set_xlabel("Balanced accuracy, chia theo bộ người (vạch đen: KTC 95%)", color=MUTED)
    clean(ax)
    comma(ax, "x")
    save(fig, "ablation")


def learning_curve(R):
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    n_all = 6
    for m, dy in (("deepsets", 0.014), ("rf", -0.045), ("deepnoc", 0.014)):
        v = [R.v(m, protocol=p) for p in ("sets2", "sets4", "group")]
        c = {"deepsets": "#f47230", "rf": "#257de0", "deepnoc": "#a3420f"}[m]
        ax.plot([2, 4, n_all], v, "-o", color=c, lw=2.4, ms=7)
        ax.text(n_all + 0.12, v[-1], NAMES[m], va="center", color=INK, fontsize=10)
        for x, y in zip((2, 4, n_all), v):
            ax.text(x, y + dy, vn(y, 2), ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(R.v("mac", protocol="group"), color=TONE["Quy tắc"], ls="--", lw=1.6)
    ax.text(n_all + 0.12, R.v("mac", protocol="group") + 0.008, "MAC", va="bottom", color=INK, fontsize=10)
    ax.set_xticks([2, 4, n_all], ["2", "4", "tất cả (5–7)"])
    ax.set_xlim(1.7, 7.4)
    ax.set_ylim(0.2, 0.75)
    ax.set_xlabel("Số bộ người cho mỗi lớp hỗn hợp trong tập huấn luyện", color=MUTED)
    ax.set_ylabel("Balanced accuracy", color=MUTED)
    clean(ax, "y")
    comma(ax, "y")
    save(fig, "learning_curve")


def by_set(tdir):
    d = pd.read_csv(tdir / "by_genotype_set.csv")
    d = d[d["noc"] > 1]
    fig, ax = plt.subplots(figsize=(9.4, 3.7))
    ticks, x0 = [], 0
    for noc in range(2, 6):
        s = d[d["noc"] == noc].sort_values("deepsets")
        x = x0 + np.arange(len(s))
        ax.vlines(x, s["mac"], s["deepsets"], color=SOFT, lw=2)
        ax.scatter(x, s["mac"], s=44, color=TONE["Quy tắc"], marker="D", zorder=3, label=NAMES["mac"] if noc == 2 else None)
        ax.scatter(x, s["deepsets"], s=52, color=TONE["Học sâu"], zorder=4, label=NAMES["deepsets"] if noc == 2 else None)
        ticks.append(x.mean())
        x0 = x[-1] + 2.5
    ax.set_xticks(ticks, [f"NoC = {k}" for k in range(2, 6)], color=INK)
    ax.set_ylabel("Tỷ lệ đoán đúng", color=MUTED)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    clean(ax, "y")
    comma(ax, "y")
    save(fig, "by_genotype_set")


def factors(R):
    panels = [("min_donor_visible", "Allele còn thấy của người yếu nhất", ["<=50%", "50-80%", "80-95%", ">95%"]), ("injection_s", "Thời gian tiêm (giây)", ["5", "15", "25"]),
              ("degradation", "Suy thoái", ["Không", "DNase", "UV", "Sonication", "Fragmentase"])]
    d = R.factor.xs("2-5", level="scope")
    panels = [(f, t, [l for l in lv if (f, l) in d.index and not np.isnan(d.loc[(f, l), "mac"])]) for f, t, lv in panels]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.4), sharey=True, gridspec_kw={"width_ratios": [len(p[2]) for p in panels]})
    for ax, (f, title, levels) in zip(axes, panels):
        for m, dx in (("mac", -0.19), ("deepsets", 0.19)):
            v = [d.loc[(f, l), m] for l in levels]
            ax.bar(np.arange(len(levels)) + dx, v, 0.35, color=tone(m), label=NAMES[m])
            for x, y in enumerate(v):
                ax.text(x + dx, y + 0.012, vn(y, 2), ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(levels)), [l.replace("<=", "≤ ").replace("-", "–") for l in levels], fontsize=9)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        clean(ax, "y")
        comma(ax, "y")
    axes[0].set_ylabel("Tỷ lệ đúng trên hỗn hợp", color=MUTED)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "factors")


def selective(R):
    s = R.selective[R.selective["coverage"] >= 0.03]
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.plot(100 * s["coverage"], 100 * s["accuracy"], "-o", color=TONE["Học sâu"], lw=2.4, ms=5)
    for t in (0.5, 0.7, 0.9):
        if t in s.index:
            ax.annotate(f"ngưỡng {vn(t, 1)}", (100 * s.loc[t, "coverage"], 100 * s.loc[t, "accuracy"]), xytext=(8, 8), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("Phần hỗn hợp được trả lời (%)", color=MUTED)
    ax.set_ylabel("Đúng trong số trả lời (%)", color=MUTED)
    ax.set_xlim(0, 108)
    clean(ax, "both")
    save(fig, "selective")


def training_curves(tdir):
    d = pd.read_csv(tdir / "training_curves.csv")
    fig, axes = plt.subplots(1, len(DEEP), figsize=(9.6, 3.1), sharey=True)
    for ax, m in zip(axes, DEEP):
        s = d[d["model"] == m]
        ax.plot(s["epoch"], s["train_nll"], color=TONE["Học máy cổ điển"], lw=2.2, label="Người đã gặp (tập huấn luyện)")
        ax.plot(s["epoch"], s["val_nll"], color=TONE["Học sâu"], lw=2.2, label="Bộ người mới (tập kiểm định)")
        b = s.loc[s["val_nll"].idxmin()]
        ax.plot(b["epoch"], b["val_nll"], "o", color=INK, ms=6, label="Điểm dừng tốt nhất")
        ax.axhline(np.log(5), color=MUTED, ls=":", lw=1.2, label="Đoán bừa")
        ax.set_title(NAMES[m], fontsize=11, color=INK)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_ylim(0, 6.6)
        clean(ax, "y")
        comma(ax, "y")
    axes[0].set_ylabel("Cross-entropy (cân bằng lớp)", color=MUTED)
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False)
    save(fig, "training_curves")


def dataset(meta):
    n, g = meta["noc"].value_counts().sort_index(), meta.groupby("noc")["genotype_set"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, v, title in zip(axes, (n, g), ("Số hồ sơ", "Số bộ người độc lập")):
        ax.bar(v.index, v, color=TONE["Học máy cổ điển"], width=0.62)
        for k, val in v.items():
            ax.text(k, val + v.max() * 0.015, f"{val:,}".replace(",", "."), ha="center", color=INK, fontsize=9.5)
        ax.set_ylim(0, v.max() * 1.1)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("NoC", color=MUTED)
        clean(ax, "y")
    fig.tight_layout()
    save(fig, "dataset")


def main():
    cfg = io.load_config()
    tdir = io.resolve(cfg, "outputs") / "tables"
    R = Results()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    dataset(pd.read_parquet(io.resolve(cfg, "processed") / "meta.parquet"))
    for f in (benchmark, novelty, sota, ablation, learning_curve, factors, selective):
        f(R)
    training_curves(tdir)
    confusion(tdir)
    by_set(tdir)
    print("Đã vẽ biểu đồ.")


if __name__ == "__main__":
    main()
