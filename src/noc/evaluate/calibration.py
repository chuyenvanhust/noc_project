from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """ECE trên độ tin cậy của lớp dự đoán."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Áp dụng temperature scaling lên logits và trả về xác suất softmax."""
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_temperature(logits: np.ndarray, y_val: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Tìm T > 0 cực tiểu NLL (có thể có trọng số) trên dữ liệu validation."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.int64)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    def nll(log_t: float) -> float:
        s = z / np.exp(log_t)
        s = s - s.max(axis=1, keepdims=True)
        logp = s[np.arange(len(y)), y] - np.log(np.exp(s).sum(axis=1))
        return float(-(w * logp).sum() / w.sum())

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def plot_reliability(probs, y_true, path, n_bins: int = 10, title: str | None = None):
    """Vẽ reliability diagram và lưu vào outputs/figures."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    bin_accs = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins, dtype=int)
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        bin_counts[i] = int(m.sum())
        if bin_counts[i] > 0:
            bin_accs[i] = float(correct[m].mean())

    ece = expected_calibration_error(probs, y_true, n_bins=n_bins)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.bar(
        bin_centers,
        bin_accs,
        width=1.0 / n_bins * 0.85,
        alpha=0.75,
        edgecolor="black",
        label=f"Empirical (ECE={ece:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title or "Reliability Diagram")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
