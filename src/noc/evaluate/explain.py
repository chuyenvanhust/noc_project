import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn


def _predict_classes(model, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    if isinstance(model, nn.Module):
        dev = torch.device(device)
        model = model.to(dev)
        model.eval()
        with torch.no_grad():
            x_t = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev)
            return model(x_t).argmax(dim=1).cpu().numpy()
    return np.asarray(model.predict(X))


def permutation_importance_features(
    model,
    X,
    y,
    feature_names,
    n_repeats: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> pd.DataFrame:
    """Đo độ giảm macro-F1 khi hoán vị từng đặc trưng trên biểu diễn A."""
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    names = list(feature_names)
    rng = np.random.default_rng(seed)

    base_pred = _predict_classes(model, X_arr, device=device)
    base_score = float(f1_score(y_arr, base_pred, average="macro", zero_division=0))

    rows = []
    for j, name in enumerate(names):
        drops = []
        for _ in range(int(n_repeats)):
            X_perm = X_arr.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            pred = _predict_classes(model, X_perm, device=device)
            score = float(f1_score(y_arr, pred, average="macro", zero_division=0))
            drops.append(base_score - score)
        rows.append(
            {
                "feature": name,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=0)),
            }
        )

    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def saliency_1d(model: nn.Module, x, target_class: int, device: str = "cpu") -> np.ndarray:
    """Gradient saliency 1D: trả về độ đóng góp trung bình theo từng locus shape (n_loci,)."""
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    if x_t.ndim == 2:
        x_t = x_t.unsqueeze(0)
    x_t = x_t.clone().detach().requires_grad_(True)

    model.zero_grad(set_to_none=True)
    logits = model(x_t)
    score = logits[:, int(target_class)].sum()
    score.backward()

    grad_abs = x_t.grad.detach().abs().cpu().numpy()  # (N, n_loci, n_alleles)
    locus_importance = grad_abs.mean(axis=(0, 2))
    return locus_importance.astype(np.float32)
