from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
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


def fit_temperature(logits: np.ndarray, y_val: np.ndarray) -> float:
    """Tối ưu tham số nhiệt độ T > 0 trên tập validation để cực tiểu NLL."""
    logits_t = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(y_val), dtype=torch.long)

    # Grid search khởi tạo tốt cho LBFGS
    grid = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0]
    best_t = 1.0
    best_nll = float("inf")
    with torch.no_grad():
        for cand in grid:
            nll = float(F.cross_entropy(logits_t / cand, y_t).item())
            if nll < best_nll:
                best_nll = nll
                best_t = cand

    log_t = torch.nn.Parameter(torch.tensor([np.log(best_t)], dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_t).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits_t / temp, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        opt_t = float(torch.exp(log_t).clamp(min=0.05, max=20.0).item())
        opt_nll = float(F.cross_entropy(logits_t / opt_t, y_t).item())
    return opt_t if opt_nll <= best_nll else float(best_t)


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
