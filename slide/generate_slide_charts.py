"""Sinh các biểu đồ chất lượng cao cho bộ slide Beamer HUST từ kết quả PROVEDIt thật."""
import shutil
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "slide" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

HUST_BLUE = "#005a8c"
HUST_LIGHT = "#3a86b7"
HUST_RED = "#ce1628"
HUST_ORANGE = "#e07a5f"
HUST_GRAY = "#6c757d"


def copy_existing_figures():
    for name in [
        "reliability_before.png",
        "reliability_after.png",
        "permutation_importance.png",
        "saliency_1d_loci.png",
    ]:
        src = ROOT / "outputs" / "figures" / name
        if src.exists():
            shutil.copy2(src, IMG_DIR / name)


def plot_data_distribution():
    meta = pd.read_parquet(ROOT / "data/processed/meta.parquet")
    sp = pd.read_csv(ROOT / "data/splits/split.csv")
    df = meta.merge(sp, on="sample_id")
    ct = pd.crosstab(df["noc"], df["split"])[["train", "val", "test"]]
    grp_counts = df.groupby("noc")["genotype_set"].nunique()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.4, 1.0]})

    x = np.arange(len(ct.index))
    w = 0.25
    ax1.bar(x - w, ct["train"], width=w, color=HUST_BLUE, label="Train (7,063)")
    ax1.bar(x, ct["val"], width=w, color=HUST_LIGHT, label="Val (1,429)")
    ax1.bar(x + w, ct["test"], width=w, color=HUST_ORANGE, label="Test (1,703)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"NoC={c}" for c in ct.index])
    ax1.set_ylabel("Số lượng mẫu (thang log)")
    ax1.set_title("Phân bố 10.195 mẫu theo NoC và tập chia")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    for i, c in enumerate(ct.index):
        ax1.text(i - w, ct.loc[c, "train"] * 1.12, str(ct.loc[c, "train"]), ha="center", fontsize=8)
        ax1.text(i, ct.loc[c, "val"] * 1.12, str(ct.loc[c, "val"]), ha="center", fontsize=8)
        ax1.text(i + w, ct.loc[c, "test"] * 1.12, str(ct.loc[c, "test"]), ha="center", fontsize=8)

    bars = ax2.bar(x, grp_counts.values, color=[HUST_BLUE, HUST_LIGHT, HUST_LIGHT, HUST_RED, HUST_LIGHT])
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"NoC={c}" for c in grp_counts.index])
    ax2.set_ylabel("Số bộ genotype_set độc lập")
    ax2.set_title("Số nhóm genotype_set duy nhất theo NoC")
    ax2.grid(axis="y", alpha=0.3)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{int(h)}", ha="center", fontweight="bold", fontsize=9)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_data_distribution.png", dpi=180)
    plt.close(fig)


def plot_benchmark_comparison():
    bdf = pd.read_csv(ROOT / "benchmark/results/benchmark.csv")
    order = ["rf", "mlp", "xgboost", "hybrid", "mac", "cnn1d", "rnn"]
    labels = ["RF\n(A)", "MLP\n(A)", "XGBoost\n(A)", "Hybrid\n(A+B)", "MAC\n(Rule)", "CNN1D\n(B)", "SeqRNN\n(B)"]
    stats = bdf.groupby("model")[["accuracy", "macro_f1", "ece"]].agg(["mean", "std"]).loc[order]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    x = np.arange(len(order))
    colors = [HUST_BLUE, HUST_RED, HUST_BLUE, HUST_ORANGE, HUST_GRAY, HUST_LIGHT, HUST_LIGHT]

    panels = [
        ("accuracy", "Accuracy (cao hơn là tốt)", (0, 1.08)),
        ("macro_f1", "Macro-F1 (cao hơn là tốt)", (0, 0.72)),
        ("ece", "ECE (thấp hơn là tốt)", (0, 0.65)),
    ]
    for ax, (metric, title, ylim) in zip(axes, panels):
        means = stats[(metric, "mean")].values
        stds = stats[(metric, "std")].values
        bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.9, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_benchmark_comparison.png", dpi=180)
    plt.close(fig)


def plot_confusion_matrices():
    # MLP best seed=46
    mlp_d = np.load(ROOT / "outputs/logs/mlp_seed46_preds.npz", allow_pickle=True)
    y_true = mlp_d["test_y"]
    y_pred_mlp = mlp_d["test_probs"].argmax(axis=1)
    classes = [int(c) for c in mlp_d["classes"]]

    # RF seed=42
    rf = joblib.load(ROOT / "outputs/logs/rf_seed42.joblib")
    feat = pd.read_parquet(ROOT / "data/processed/features_A.parquet")
    feat.index = feat.index.astype(str)
    sids = [str(s) for s in mlp_d["test_sample_ids"].tolist()]
    X_te = feat.loc[sids].to_numpy(dtype=np.float32)
    y_pred_rf = rf.predict(X_te)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for ax, yp, title in [
        (axes[0], y_pred_rf, "Random Forest (Test Acc = 90.2%)"),
        (axes[1], y_pred_mlp, "MLP tốt nhất - seed 46 (Test Acc = 90.3%)"),
    ]:
        cm = confusion_matrix(y_true, yp, labels=list(range(len(classes))))
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([f"NoC {c}" for c in classes], fontsize=8.5)
        ax.set_yticklabels([f"NoC {c}" for c in classes], fontsize=8.5)
        ax.set_xlabel("Dự đoán (Predicted)")
        ax.set_ylabel("Nhãn thật (True)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = cm[i, j]
                pct = cm_norm[i, j] * 100
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_confusion_matrix.png", dpi=180)
    plt.close(fig)


def plot_error_factors():
    e_tpl = pd.read_csv(ROOT / "outputs/tables/error_by_template_ng.csv")
    e_inh = pd.read_csv(ROOT / "outputs/tables/error_by_inhibitor.csv")
    e_deg = pd.read_csv(ROOT / "outputs/tables/error_by_degradation.csv")

    tpl_order = ["<=0.05", "0.05-0.125", "0.125-0.25", "0.25-0.5", ">0.5"]
    e_tpl = e_tpl.set_index("group").reindex([g for g in tpl_order if g in e_tpl["group"].values]).reset_index()

    inh_order = ["none", "Humic_15", "Humic_22", "Humic_35"]
    e_inh = e_inh.set_index("group").reindex([g for g in inh_order if g in e_inh["group"].values]).reset_index()

    e_deg_top = e_deg[e_deg["n_samples"] >= 40].sort_values("accuracy", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    axes[0].bar(e_tpl["group"], e_tpl["accuracy"] * 100, color=HUST_BLUE, alpha=0.88)
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Accuracy theo nồng độ DNA (ng)", fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].tick_params(axis="x", rotation=25, labelsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for i, (acc, n) in enumerate(zip(e_tpl["accuracy"] * 100, e_tpl["n_samples"])):
        axes[0].text(i, acc + 1.8, f"{acc:.1f}%\n(n={n})", ha="center", fontsize=7)

    axes[1].bar(e_inh["group"], e_inh["accuracy"] * 100, color=[HUST_BLUE, HUST_LIGHT, HUST_ORANGE, HUST_RED], alpha=0.88)
    axes[1].set_ylim(0, 110)
    axes[1].set_title("Accuracy theo chất ức chế (Humic)", fontsize=9.5, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    for i, (acc, n) in enumerate(zip(e_inh["accuracy"] * 100, e_inh["n_samples"])):
        axes[1].text(i, acc + 1.8, f"{acc:.1f}%\n(n={n})", ha="center", fontsize=7.5)

    axes[2].barh(e_deg_top["group"], e_deg_top["accuracy"] * 100, color=HUST_LIGHT, alpha=0.9)
    axes[2].set_xlim(0, 138)
    axes[2].set_title("Accuracy theo suy thoái (n >= 40)", fontsize=9.5, fontweight="bold")
    axes[2].set_xlabel("Accuracy (%)")
    axes[2].tick_params(axis="y", labelsize=8)
    axes[2].grid(axis="x", alpha=0.3)
    for i, (acc, n) in enumerate(zip(e_deg_top["accuracy"] * 100, e_deg_top["n_samples"])):
        axes[2].text(acc + 1.5, i, f"{acc:.1f}% (n={n})", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_error_factors.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    copy_existing_figures()
    plot_data_distribution()
    plot_benchmark_comparison()
    plot_confusion_matrices()
    plot_error_factors()
    print("Generated all slide images in:", IMG_DIR)
