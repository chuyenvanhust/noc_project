"""Biểu diễn B: ma trận locus x số lần lặp.

Cột là số lần lặp của allele trên lưới cố định (hai cột cho mỗi số nguyên: allele nguyên và
microvariant), nên cùng một cột mang cùng ý nghĩa ở mọi locus và lưới không phụ thuộc dữ liệu.
"""
import numpy as np
import pandas as pd

GRID_MIN, GRID_MAX = 3, 52


def build_matrices(peaks: pd.DataFrame, sample_ids: list[str], loci: list[str]) -> np.ndarray:
    """X shape (N, n_loci, 2 * số bậc lưới), giá trị log1p(RFU) / 10 của đỉnh cao nhất trong ô."""
    X = np.zeros((len(sample_ids), len(loci), 2 * (GRID_MAX - GRID_MIN)), dtype=np.float32)
    i = peaks["sample_id"].map({s: k for k, s in enumerate(sample_ids)})
    j = peaks["locus"].map({l: k for k, l in enumerate(loci)})
    a = peaks["allele_num"]
    ok = i.notna() & j.notna() & (a >= GRID_MIN) & (a < GRID_MAX)
    a = a[ok].to_numpy(dtype=float)
    col = 2 * (np.floor(a) - GRID_MIN) + (np.abs(a - np.floor(a)) > 1e-6)
    val = np.log1p(peaks.loc[ok, "height"].to_numpy(dtype=float)) / 10.0
    np.maximum.at(X, (i[ok].to_numpy(int), j[ok].to_numpy(int), col.astype(int)), val.astype(np.float32))
    return X
