"""Sinh toàn bộ 7 hình vẽ & biểu đồ TRẮNG ĐEN HOÀN TOÀN (grayscale + hatch) cho báo cáo Word."""
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def plot_bw_pipeline():
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.25, 2.55, 2.15, 1.35, "01. Parse PROVEDIt\n6 file CSV GlobalFiler\n10.195 mẫu, 1.02M peaks", "#F5F5F5", 1.2),
        (2.85, 2.55, 2.15, 1.35, "02. Tiền xử lý\nAT = 50 RFU, lọc Y/AMEL\nheight + height_norm", "#F5F5F5", 1.2),
        (5.45, 2.55, 2.15, 1.35, "03. Chia nhóm (Split)\nTheo genotype_set (80)\nTrain/Val/Test + 5-fold", "#E6E6E6", 1.6),
        (8.05, 2.55, 2.15, 1.35, "04. Đặc trưng A & B\nRep A: (10195, 47)\nRep B: (10195, 21, 45)", "#F5F5F5", 1.2),
        (0.25, 0.45, 2.15, 1.35, "05. Baselines\nMAC, Random Forest,\nXGBoost (Rep A)", "#FFFFFF", 1.2),
        (2.85, 0.45, 2.15, 1.35, "06. Deep Learning\nMLP, CNN1D, SeqRNN,\nHybridNet (PyTorch)", "#FFFFFF", 1.2),
        (5.45, 0.45, 2.15, 1.35, "Benchmark đa Seed\n7 mô hình x 5 seeds\n(mean ± std, thời gian)", "#D9D9D9", 1.8),
        (8.05, 0.45, 2.15, 1.35, "07. Phân tích sâu\nCalibration, Lỗi sinh học,\nPerm. Imp. & 1D Saliency", "#F5F5F5", 1.2),
    ]

    for x, y, w, h, txt, fc, lw in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.1",
            facecolor=fc,
            edgecolor="black",
            linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, linespacing=1.35)

    arrow_kw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="black", lw=1.3)
    # Top row arrows
    for x1, x2 in [(2.46, 2.80), (5.06, 5.40), (7.66, 8.00)]:
        ax.annotate("", xy=(x2, 3.22), xytext=(x1, 3.22), arrowprops=arrow_kw)
    # Connector from 04 down to 05 and 06
    ax.plot([9.12, 9.12, 1.32, 1.32], [2.49, 2.15, 2.15, 1.86], color="black", lw=1.3)
    ax.annotate("", xy=(1.32, 1.86), xytext=(1.32, 2.02), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.92, 1.86), xytext=(3.92, 2.15), arrowprops=arrow_kw)
    # Bottom row arrows
    for x1, x2 in [(2.46, 2.80), (5.06, 5.40), (7.66, 8.00)]:
        ax.annotate("", xy=(x2, 1.12), xytext=(x1, 1.12), arrowprops=arrow_kw)

    ax.text(
        5.25,
        4.18,
        "Sơ đồ tổng thể Pipeline ước lượng NoC trên dữ liệu PROVEDIt (chống rò rỉ theo genotype_set)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_pipeline.png", dpi=200)
    plt.close(fig)


def plot_bw_data_distribution():
    meta = pd.read_parquet(ROOT / "data/processed/meta.parquet")
    sp = pd.read_csv(ROOT / "data/splits/split.csv")
    df = meta.merge(sp, on="sample_id")
    ct = pd.crosstab(df["noc"], df["split"])[["train", "val", "test"]]
    grp_counts = df.groupby("noc")["genotype_set"].nunique()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.4, 1.0]})
    x = np.arange(len(ct.index))
    w = 0.25

    ax1.bar(x - w, ct["train"], width=w, facecolor="#222222", edgecolor="black", label="Train (7.063)")
    ax1.bar(x, ct["val"], width=w, facecolor="#999999", edgecolor="black", hatch="///", label="Val (1.429)")
    ax1.bar(x + w, ct["test"], width=w, facecolor="#FFFFFF", edgecolor="black", hatch="...", label="Test (1.703)")
    ax1.set_yscale("log")
    ax1.set_ylim(20, 14000)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"NoC={c}" for c in ct.index], fontsize=9)
    ax1.set_ylabel("Số lượng mẫu (thang log)", fontsize=9.5)
    ax1.set_title("(a) Phân bố 10.195 mẫu theo NoC và tập chia", fontsize=10, fontweight="bold")
    ax1.legend(frameon=True, edgecolor="black", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    for i, c in enumerate(ct.index):
        ax1.text(i - w, ct.loc[c, "train"] * 1.13, str(ct.loc[c, "train"]), ha="center", fontsize=8)
        ax1.text(i, ct.loc[c, "val"] * 1.13, str(ct.loc[c, "val"]), ha="center", fontsize=8)
        ax1.text(i + w, ct.loc[c, "test"] * 1.13, str(ct.loc[c, "test"]), ha="center", fontsize=8)

    fills = ["#333333", "#AAAAAA", "#AAAAAA", "#666666", "#AAAAAA"]
    hatches = ["", "///", "///", "xxx", "///"]
    bars = ax2.bar(x, grp_counts.values, color=fills, edgecolor="black")
    for b, ht in zip(bars, hatches):
        b.set_hatch(ht)
    ax2.set_ylim(0, 58)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"NoC={c}" for c in grp_counts.index], fontsize=9)
    ax2.set_ylabel("Số nhóm genotype_set độc lập", fontsize=9.5)
    ax2.set_title("(b) Số nhóm genotype_set duy nhất theo NoC", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{int(h)}", ha="center", fontweight="bold", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_data_distribution.png", dpi=200)
    plt.close(fig)


def plot_bw_benchmark():
    bdf = pd.read_csv(ROOT / "benchmark/results/benchmark.csv")
    order = ["rf", "mlp", "xgboost", "hybrid", "mac", "cnn1d", "rnn"]
    labels = ["RF\n(A)", "MLP\n(A)", "XGBoost\n(A)", "Hybrid\n(A+B)", "MAC\n(Rule)", "CNN1D\n(B)", "SeqRNN\n(B)"]
    stats = bdf.groupby("model")[["accuracy", "macro_f1", "ece"]].agg(["mean", "std"]).loc[order]

    fills = ["#222222", "#555555", "#888888", "#BBBBBB", "#FFFFFF", "#DDDDDD", "#EEEEEE"]
    hatches = ["", "///", "", "xxx", "---", "...", "\\\\\\"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0))
    x = np.arange(len(order))
    panels = [
        ("accuracy", "(a) Accuracy (cao hơn là tốt)", (0, 1.08)),
        ("macro_f1", "(b) Macro-F1 (cao hơn là tốt)", (0, 0.72)),
        ("ece", "(c) ECE (thấp hơn là tốt)", (0, 0.65)),
    ]
    for ax, (metric, title, ylim) in zip(axes, panels):
        means = stats[(metric, "mean")].values
        stds = stats[(metric, "std")].values
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=3,
            color=fills,
            edgecolor="black",
            linewidth=0.9,
            ecolor="black",
        )
        for b, ht in zip(bars, hatches):
            b.set_hatch(ht)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_benchmark_comparison.png", dpi=200)
    plt.close(fig)


def plot_bw_confusion():
    mlp_d = np.load(ROOT / "outputs/logs/mlp_seed46_preds.npz", allow_pickle=True)
    y_true = mlp_d["test_y"]
    y_pred_mlp = mlp_d["test_probs"].argmax(axis=1)
    classes = [int(c) for c in mlp_d["classes"]]

    rf = joblib.load(ROOT / "outputs/logs/rf_seed42.joblib")
    feat = pd.read_parquet(ROOT / "data/processed/features_A.parquet")
    feat.index = feat.index.astype(str)
    sids = [str(s) for s in mlp_d["test_sample_ids"].tolist()]
    X_te = feat.loc[sids].to_numpy(dtype=np.float32)
    y_pred_rf = rf.predict(X_te)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for ax, yp, title in [
        (axes[0], y_pred_rf, "(a) Random Forest (Test Acc = 90,2%)"),
        (axes[1], y_pred_mlp, "(b) MLP tốt nhất - seed 46 (Test Acc = 90,3%)"),
    ]:
        cm = confusion_matrix(y_true, yp, labels=list(range(len(classes))))
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([f"NoC {c}" for c in classes], fontsize=8.5)
        ax.set_yticklabels([f"NoC {c}" for c in classes], fontsize=8.5)
        ax.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=9)
        ax.set_ylabel("Nhãn thật (True)", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = cm[i, j]
                pct = cm_norm[i, j] * 100
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_confusion_matrix.png", dpi=200)
    plt.close(fig)


def plot_bw_calibration():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from noc.evaluate.calibration import apply_temperature, expected_calibration_error

    d = np.load(ROOT / "outputs/logs/mlp_seed46_preds.npz", allow_pickle=True)
    cal = pd.read_csv(ROOT / "outputs/tables/calibration_summary.csv").iloc[0]
    temp = float(cal["temperature"])
    y_true = d["test_y"]
    probs_before = d["test_probs"]
    probs_after = apply_temperature(d["test_logits"], temp)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    n_bins = 10
    bins = np.linspace(0, 1, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2.0

    for ax, probs, title, hatch in [
        (axes[0], probs_before, "(a) Trước hiệu chỉnh (MLP, seed=46)", ""),
        (axes[1], probs_after, f"(b) Sau Temperature Scaling (T={temp:.3f})", "///"),
    ]:
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
        correct = (pred == y_true).astype(float)
        accs = np.zeros(n_bins)
        for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
            m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
            if m.any():
                accs[i] = float(correct[m].mean())
        ece = expected_calibration_error(probs, y_true, n_bins=n_bins)
        ax.plot([0, 1], [0, 1], "--", color="black", lw=1.2, label="Hiệu chỉnh lý tưởng")
        ax.bar(
            centers,
            accs,
            width=1.0 / n_bins * 0.82,
            facecolor="#CCCCCC",
            edgecolor="black",
            hatch=hatch,
            label=f"Thực nghiệm (ECE={ece:.4f})",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Độ tin cậy dự đoán (Confidence)", fontsize=9)
        ax.set_ylabel("Độ chính xác thực tế (Accuracy)", fontsize=9)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=8)
        ax.grid(linestyle="--", color="#CCCCCC", alpha=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_calibration.png", dpi=200)
    plt.close(fig)


def plot_bw_error_factors():
    e_tpl = pd.read_csv(ROOT / "outputs/tables/error_by_template_ng.csv")
    e_inh = pd.read_csv(ROOT / "outputs/tables/error_by_inhibitor.csv")
    e_deg = pd.read_csv(ROOT / "outputs/tables/error_by_degradation.csv")

    tpl_order = ["<=0.05", "0.05-0.125", "0.125-0.25", "0.25-0.5", ">0.5"]
    e_tpl = e_tpl.set_index("group").reindex([g for g in tpl_order if g in e_tpl["group"].values]).reset_index()

    inh_order = ["none", "Humic_15", "Humic_22", "Humic_35"]
    e_inh = e_inh.set_index("group").reindex([g for g in inh_order if g in e_inh["group"].values]).reset_index()

    e_deg_top = e_deg[e_deg["n_samples"] >= 40].sort_values("accuracy", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9))

    axes[0].bar(e_tpl["group"], e_tpl["accuracy"] * 100, facecolor="#555555", edgecolor="black")
    axes[0].set_ylim(0, 114)
    axes[0].set_title("(a) Theo nồng độ DNA (ng)", fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)", fontsize=9)
    axes[0].tick_params(axis="x", rotation=25, labelsize=8)
    axes[0].grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    for i, (acc, n) in enumerate(zip(e_tpl["accuracy"] * 100, e_tpl["n_samples"])):
        axes[0].text(i, acc + 2.0, f"{acc:.1f}%\n(n={n})", ha="center", fontsize=7.2)

    inh_fills = ["#333333", "#888888", "#BBBBBB", "#FFFFFF"]
    inh_hatches = ["", "///", "...", "xxx"]
    bars1 = axes[1].bar(e_inh["group"], e_inh["accuracy"] * 100, color=inh_fills, edgecolor="black")
    for b, ht in zip(bars1, inh_hatches):
        b.set_hatch(ht)
    axes[1].set_ylim(0, 114)
    axes[1].set_title("(b) Theo chất ức chế (Humic)", fontsize=9.5, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    axes[1].grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.8)
    for i, (acc, n) in enumerate(zip(e_inh["accuracy"] * 100, e_inh["n_samples"])):
        axes[1].text(i, acc + 2.0, f"{acc:.1f}%\n(n={n})", ha="center", fontsize=7.5)

    axes[2].barh(e_deg_top["group"], e_deg_top["accuracy"] * 100, facecolor="#CCCCCC", edgecolor="black", hatch="///")
    axes[2].set_xlim(0, 140)
    axes[2].set_title("(c) Theo suy thoái (n >= 40)", fontsize=9.5, fontweight="bold")
    axes[2].set_xlabel("Accuracy (%)", fontsize=9)
    axes[2].tick_params(axis="y", labelsize=8)
    axes[2].grid(axis="x", linestyle="--", color="#CCCCCC", alpha=0.8)
    for i, (acc, n) in enumerate(zip(e_deg_top["accuracy"] * 100, e_deg_top["n_samples"])):
        axes[2].text(acc + 1.8, i, f"{acc:.1f}% (n={n})", va="center", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_error_factors.png", dpi=200)
    plt.close(fig)


def plot_bw_explainability():
    imp = pd.read_csv(ROOT / "outputs/tables/permutation_importance.csv").head(15).iloc[::-1]
    sal = pd.read_csv(ROOT / "outputs/tables/saliency_1d_loci.csv").iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8))

    ax1.barh(
        imp["feature"],
        imp["importance_mean"],
        xerr=imp["importance_std"],
        capsize=2.5,
        facecolor="#555555",
        edgecolor="black",
        ecolor="black",
    )
    ax1.set_xlabel("Độ giảm Macro-F1 khi hoán vị", fontsize=9)
    ax1.set_title("(a) Permutation Importance - Top 15 (Biểu diễn A)", fontsize=9.5, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=8)
    ax1.grid(axis="x", linestyle="--", color="#CCCCCC", alpha=0.8)

    ax2.barh(
        sal["locus"],
        sal["saliency"],
        facecolor="#CCCCCC",
        edgecolor="black",
        hatch="///",
    )
    ax2.set_xlabel("Trung bình |d(logit) / d(x)|", fontsize=9)
    ax2.set_title("(b) 1D Gradient Saliency theo 21 locus (Biểu diễn B)", fontsize=9.5, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=7.8)
    ax2.grid(axis="x", linestyle="--", color="#CCCCCC", alpha=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "bw_explainability.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot_bw_pipeline()
    plot_bw_data_distribution()
    plot_bw_benchmark()
    plot_bw_confusion()
    plot_bw_calibration()
    plot_bw_error_factors()
    plot_bw_explainability()
    print("Generated 7 pure B&W figures in:", FIG_DIR)
