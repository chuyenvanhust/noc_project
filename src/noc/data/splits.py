"""Chia dữ liệu THEO NHÓM để tránh rò rỉ (cùng bộ người đóng góp không xuất hiện ở nhiều tập)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_group_split(
    meta: pd.DataFrame,
    group_col: str,
    ratios=(0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Trả về DataFrame [sample_id, split] với split ∈ {train, val, test}, chia theo group_col.

    Phân tầng theo nhãn 'noc' ở mức nhóm để giữ cân bằng lớp đồng thời đảm bảo
    mỗi nhóm chỉ thuộc đúng một tập.
    """
    train_r, val_r, test_r = ratios
    if not np.isclose(train_r + val_r + test_r, 1.0, atol=1e-6):
        raise ValueError(f"Tổng ratios phải bằng 1.0, nhận được {ratios}")

    rng = np.random.default_rng(seed)
    # Determine primary class per group for stratification
    grp_df = (
        meta.groupby(group_col, sort=True)["noc"]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
        .rename(columns={"noc": "stratum"})
    )

    group_to_split: dict = {}
    for _, sub in grp_df.groupby("stratum", sort=True):
        groups = list(sub[group_col].values)
        rng.shuffle(groups)
        n = len(groups)
        if n >= 3:
            n_val = max(1, int(round(n * val_r)))
            n_test = max(1, int(round(n * test_r)))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
        elif n == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            n_train, n_val, n_test = 1, 0, 0

        for g in groups[:n_train]:
            group_to_split[g] = "train"
        for g in groups[n_train : n_train + n_val]:
            group_to_split[g] = "val"
        for g in groups[n_train + n_val :]:
            group_to_split[g] = "test"

    # Guarantee non-empty val and test when total unique groups >= 3
    all_groups = list(group_to_split.keys())
    if len(all_groups) >= 3:
        for needed in ("val", "test"):
            if needed not in group_to_split.values():
                train_groups = [g for g, sp in group_to_split.items() if sp == "train"]
                if len(train_groups) > 1:
                    group_to_split[train_groups[-1]] = needed

    splits = meta[group_col].map(group_to_split).values
    return pd.DataFrame({"sample_id": meta["sample_id"].values, "split": splits})


def make_group_kfold(
    meta: pd.DataFrame,
    group_col: str,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """StratifiedGroupKFold -> DataFrame [sample_id, fold] không rò rỉ nhóm."""
    n_groups = meta[group_col].nunique()
    k = min(int(n_folds), int(n_groups))
    if k < 2:
        raise ValueError(f"Cần ít nhất 2 nhóm để chia k-fold, hiện có {n_groups}")

    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = np.full(len(meta), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(meta, meta["noc"], groups=meta[group_col])):
        folds[val_idx] = fold_idx
    return pd.DataFrame({"sample_id": meta["sample_id"].values, "fold": folds})


def assert_no_leakage(meta: pd.DataFrame, split_df: pd.DataFrame, group_col: str) -> None:
    """Kiểm tra mỗi nhóm chỉ nằm trong đúng một split; raise AssertionError nếu vi phạm."""
    merged = meta[["sample_id", group_col]].merge(split_df[["sample_id", "split"]], on="sample_id", how="inner")
    if len(merged) != len(meta):
        raise AssertionError(f"Số mẫu sau khi ghép split không khớp: {len(merged)} vs {len(meta)}")
    n_splits_per_group = merged.groupby(group_col)["split"].nunique()
    leaked = n_splits_per_group[n_splits_per_group > 1]
    if not leaked.empty:
        raise AssertionError(f"Phát hiện rò rỉ nhóm ({group_col}) giữa các split: {list(leaked.index)}")
