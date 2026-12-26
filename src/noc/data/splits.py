"""Chia dữ liệu THEO NHÓM để tránh rò rỉ (cùng bộ người đóng góp không xuất hiện ở nhiều tập)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def group_fold_ids(y, groups, n_folds: int, seed: int) -> np.ndarray:
    """Chia nhóm vào fold theo vòng tròn trong từng lớp, nên mọi fold có đủ lớp nếu đủ nhóm.

    StratifiedGroupKFold của scikit-learn cân theo số mẫu và có thể tạo fold thiếu hẳn một lớp
    khi mỗi lớp chỉ có 7-8 nhóm.
    """
    rng = np.random.default_rng(seed)
    label = pd.Series(np.asarray(y)).groupby(np.asarray(groups)).agg(lambda s: s.mode().iloc[0])
    fold_of = {}
    for _, members in label.groupby(label):
        names = sorted(members.index)
        rng.shuffle(names)
        order = rng.permutation(n_folds)  # để các fold dư nhóm khác nhau giữa các lớp
        for i, g in enumerate(names):
            fold_of[g] = int(order[i % n_folds])
    return np.array([fold_of[g] for g in groups])


def make_group_kfold(meta: pd.DataFrame, group_col: str, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """DataFrame [sample_id, fold], mỗi nhóm nằm trong đúng một fold."""
    if meta[group_col].nunique() < n_folds:
        raise ValueError(f"Cần ít nhất {n_folds} nhóm để chia {n_folds} fold")
    folds = group_fold_ids(meta["noc"].to_numpy(), meta[group_col].to_numpy(), n_folds, seed)
    return pd.DataFrame({"sample_id": meta["sample_id"].to_numpy(), "fold": folds})


def make_repeated_folds(
    meta: pd.DataFrame, group_col: str, n_folds: int, n_repeats: int, seed: int, grouped: bool = True
) -> pd.DataFrame:
    """Bảng [sample_id, rep0, rep1, ...]: chỉ số fold test của từng mẫu ở mỗi lần lặp.

    grouped=False chia ngẫu nhiên theo hồ sơ; chỉ dùng để đo mức lạc quan của cách chia này.
    """
    out = pd.DataFrame({"sample_id": meta["sample_id"].to_numpy()})
    for r in range(n_repeats):
        if grouped:
            out[f"rep{r}"] = make_group_kfold(meta, group_col, n_folds, seed + r)["fold"].to_numpy()
        else:
            folds = np.full(len(meta), -1)
            skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed + r)
            for k, (_, te) in enumerate(skf.split(meta, meta["noc"])):
                folds[te] = k
            out[f"rep{r}"] = folds
    return out


def donors_of(genotype_set: str) -> set[str]:
    return set(genotype_set.split("_"))


def make_donor_folds(meta: pd.DataFrame, group_col: str, n_repeats: int, seed: int) -> pd.DataFrame:
    """Mỗi fold test là một bộ hỗn hợp cùng hồ sơ đơn nguồn của một vài người; mỗi hồ sơ được test đúng một lần.

    Người có mặt trong hỗn hợp được test đơn nguồn ở fold của một bộ chứa họ, những người còn lại chia đều.
    Tập train của từng fold phải bỏ thêm mọi hồ sơ có chung người (xem noc.cv.train_test_indices).
    """
    label = meta.groupby(group_col)["noc"].first()
    mixtures, singles = sorted(label.index[label > 1]), sorted(label.index[label == 1])
    out = pd.DataFrame({"sample_id": meta["sample_id"].to_numpy()})
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + r)
        fold_of = {g: k for k, g in enumerate(rng.permutation(mixtures))}
        load = np.zeros(len(mixtures), int)
        rest = []
        for s in rng.permutation(singles):
            hosts = [fold_of[g] for g in mixtures if donors_of(s) & donors_of(g)]
            if not hosts:
                rest.append(s)
                continue
            fold_of[s] = min(hosts, key=lambda k: load[k])
            load[fold_of[s]] += 1
        for s in rest:
            fold_of[s] = int(load.argmin())
            load[fold_of[s]] += 1
        out[f"rep{r}"] = meta[group_col].map(fold_of).to_numpy()
    return out


def assert_folds_grouped(meta: pd.DataFrame, folds: pd.DataFrame, group_col: str) -> None:
    """Mỗi nhóm nằm trong đúng một fold và mỗi fold có đủ các lớp NoC."""
    merged = meta[["sample_id", "noc", group_col]].merge(folds, on="sample_id", validate="one_to_one")
    if len(merged) != len(meta):
        raise AssertionError("Bảng fold thiếu mẫu.")
    for col in [c for c in folds.columns if c.startswith("rep")]:
        if (merged.groupby(group_col)[col].nunique() > 1).any():
            raise AssertionError(f"Rò rỉ nhóm {group_col} giữa các fold ở {col}")
        if (merged.groupby(col)["noc"].nunique() < merged["noc"].nunique()).any():
            raise AssertionError(f"Có fold thiếu lớp NoC ở {col}")
