"""Chỉ số và khoảng tin cậy từ dự đoán out-of-fold.

Hồ sơ của cùng một bộ người không độc lập, nên bootstrap lấy mẫu lại theo genotype_set.
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .calibration import expected_calibration_error


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    recall = np.array([(pred[y == c] == c).mean() for c in range(probs.shape[1])])
    mix = y > 0
    bal = np.array([1.0 / (y == c).sum() for c in range(probs.shape[1])])[y] / probs.shape[1]
    out = {
        "accuracy": float((pred == y).mean()),
        "balanced_acc": float(recall.mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mixture_acc": float(recall[1:].mean()),
        "within_1": float((bal * (np.abs(pred - y) <= 1)).sum()),
        "mae": float((bal * np.abs(pred - y)).sum()),
        "ece_mixture": expected_calibration_error(probs[mix], y[mix]),
        "nll_balanced": float(-(bal * np.log(np.clip(probs[np.arange(len(y)), y], 1e-6, 1))).sum()),
    }
    out.update({f"recall_{c + 1}": float(r) for c, r in enumerate(recall)})
    return out


def _group_table(correct: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """(lớp, số đúng trung bình, số mẫu) theo từng nhóm."""
    names, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv)
    return np.array([y[inv == g][0] for g in range(len(names))]), np.bincount(inv, weights=correct), n


def bootstrap_weights(cls: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Số lần mỗi nhóm được chọn, lấy mẫu lại trong từng lớp. Dùng chung cho mọi mô hình để so sánh cặp."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(cls)))
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    return W


def bootstrap_balanced_acc(probs: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Phân phối bootstrap của balanced accuracy; probs shape (R, N, C) được lấy trung bình qua các lần lặp."""
    correct = (probs.argmax(2) == y).mean(0)
    cls, ok, n = _group_table(correct, y, groups)
    W = bootstrap_weights(cls, n_boot, seed)
    return np.mean([(W[:, cls == c] @ ok[cls == c]) / (W[:, cls == c] @ n[cls == c]) for c in np.unique(cls)], axis=0)


def mean_confusion(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ma trận nhầm lẫn chuẩn hóa theo hàng, trung bình qua các lần lặp."""
    return np.mean([confusion_matrix(y, p.argmax(1), labels=range(probs.shape[2]), normalize="true") for p in probs], axis=0)


def noc_adjusted_accuracy(correct: np.ndarray, y: np.ndarray, factor: np.ndarray, level, classes) -> tuple[float, int]:
    """Độ chính xác tại một mức của yếu tố, trung bình đều qua các lớp NoC để khỏi lẫn với cơ cấu NoC."""
    sel = factor == level
    vals = [correct[sel & (y == c)].mean() for c in classes if (sel & (y == c)).any()]
    return (float(np.mean(vals)) if len(vals) == len(classes) else float("nan")), int(sel.sum())


def paired_p(diff: np.ndarray) -> float:
    """p hai phía từ phân phối bootstrap của chênh lệch, không nhỏ hơn 1/số lần bootstrap."""
    return float(min(1.0, max(2 * min((diff <= 0).mean(), (diff >= 0).mean()), 1 / len(diff))))


def holm(p: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh Holm cho nhiều so sánh."""
    order, n = np.argsort(p), len(p)
    out = np.empty(n)
    out[order] = np.minimum(1.0, np.maximum.accumulate(np.asarray(p)[order] * (n - np.arange(n))))
    return out
