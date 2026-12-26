"""Biểu diễn A: đặc trưng tổng hợp mỗi hồ sơ, chỉ tính từ bảng đỉnh (không dùng metadata).

Số allele, MAC và TAC tính trên đỉnh đã lọc stutter; số đỉnh thô giữ thành đặc trưng riêng.
"""
import numpy as np
import pandas as pd


def _slope(size: np.ndarray, logh: np.ndarray) -> float:
    ok = size > 0
    if ok.sum() < 2 or np.var(size[ok]) < 1e-9:
        return 0.0
    x, y = size[ok] - size[ok].mean(), logh[ok] - logh[ok].mean()
    return float((x * y).mean() / (x * x).mean())


def _stats(prefix: str, v: np.ndarray) -> dict:
    if len(v) == 0:
        return {f"{prefix}_{k}": 0.0 for k in ("mean", "std", "median", "min")}
    return {
        f"{prefix}_mean": float(v.mean()),
        f"{prefix}_std": float(v.std()),
        f"{prefix}_median": float(np.median(v)),
        f"{prefix}_min": float(v.min()),
    }


def _sample_features(locus: np.ndarray, h: np.ndarray, size: np.ndarray, stut: np.ndarray, loci: list[str]) -> dict:
    keep = ~stut
    raw_counts = np.array([(locus == j).sum() for j in range(len(loci))], dtype=float)
    counts = np.array([((locus == j) & keep).sum() for j in range(len(loci))], dtype=float)
    row = {f"n_alleles_{l}": c for l, c in zip(loci, counts)}
    row["mac"] = max(1.0, np.ceil(counts.max() / 2))
    row["mac_raw"] = max(1.0, np.ceil(raw_counts.max() / 2))
    row["max_alleles"] = counts.max()
    row["tac"] = counts.sum()
    row["tac_raw"] = raw_counts.sum()
    row["std_alleles"] = counts.std()
    for k in range(3, 9):
        row[f"n_loci_ge{k}"] = float((counts >= k).sum())
    row["n_loci_le1"] = float((counts <= 1).sum())
    row["n_loci_zero"] = float((counts == 0).sum())
    row["n_stutter"] = float(stut.sum())
    row["stutter_frac"] = float(stut.mean()) if len(stut) else 0.0

    hk, lk, sk = h[keep], locus[keep], size[keep]
    logh = np.log1p(hk)
    row["log_total_rfu"] = float(np.log1p(hk.sum()))
    row["log_mean_rfu"] = float(np.log1p(hk.mean())) if len(hk) else 0.0
    row["cv_rfu"] = float(hk.std() / hk.mean()) if len(hk) else 0.0
    row["std_log_rfu"] = float(logh.std()) if len(hk) else 0.0
    row["max_over_median_rfu"] = float(hk.max() / np.median(hk)) if len(hk) else 0.0

    adj, minmax, share_top2, entropy = [], [], [], []
    for j in range(len(loci)):
        hh = np.sort(hk[lk == j])[::-1]
        if len(hh) == 0:
            continue
        p = hh / hh.sum()
        share_top2.append(p[:2].sum())
        entropy.append(np.exp(-(p * np.log(p)).sum()))  # số allele hiệu dụng
        if len(hh) >= 2:
            adj.extend(hh[1:] / hh[:-1])
            minmax.append(hh[-1] / hh[0])
    row.update(_stats("phr", np.asarray(adj)))
    row["phr_minmax_mean"] = float(np.mean(minmax)) if minmax else 0.0
    row["top2_share_mean"] = float(np.mean(share_top2)) if share_top2 else 0.0
    row["eff_alleles_mean"] = float(np.mean(entropy)) if entropy else 0.0
    row["eff_alleles_max"] = float(np.max(entropy)) if entropy else 0.0
    row["degradation_slope"] = _slope(sk, logh)
    return row


def build_features(peaks: pd.DataFrame, sample_ids: list[str], loci: list[str]) -> pd.DataFrame:
    """DataFrame (index = sample_id) theo đúng thứ tự sample_ids."""
    pos = {l: j for j, l in enumerate(loci)}
    df = peaks[peaks["locus"].isin(pos)]
    groups = {sid: g for sid, g in df.groupby("sample_id", sort=False)}
    empty = df.iloc[0:0]
    rows = []
    for sid in sample_ids:
        g = groups.get(sid, empty)
        rows.append(
            _sample_features(
                g["locus"].map(pos).to_numpy(dtype=int),
                g["height"].to_numpy(dtype=float),
                g["size_bp"].to_numpy(dtype=float),
                g["is_stutter"].to_numpy(dtype=bool),
                loci,
            )
        )
    return pd.DataFrame(rows, index=pd.Index(sample_ids, name="sample_id")).astype(np.float32)
