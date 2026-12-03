import numpy as np
import torch
from torch.utils.data import Dataset


class NoCDataset(Dataset):
    """Dataset cho cả ba chế độ biểu diễn:
    - rep='A': X shape (N, F)                 - vector đặc trưng thủ công
    - rep='B': X shape (N, n_loci, n_alleles) - ma trận locus x allele
    - rep='A+B': X là ma trận B, X_aux là vector A
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, X_aux: np.ndarray | None = None):
        self.X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        self.X_aux = (
            torch.as_tensor(np.asarray(X_aux), dtype=torch.float32) if X_aux is not None else None
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        if self.X_aux is not None:
            return (self.X[i], self.X_aux[i]), self.y[i]
        return self.X[i], self.y[i]


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Trọng số nghịch đảo tần suất lớp để xử lý mất cân bằng."""
    y_arr = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y_arr, minlength=n_classes).astype(np.float64)
    present = counts > 0
    n_present = int(present.sum())
    weights = np.ones(n_classes, dtype=np.float64)
    if n_present > 0 and len(y_arr) > 0:
        weights[present] = len(y_arr) / (n_present * counts[present])
    return weights.astype(np.float32)
