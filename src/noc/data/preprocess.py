import numpy as np
import pandas as pd


def apply_threshold(peaks: pd.DataFrame, at: float) -> pd.DataFrame:
    """Loại peak có height < AT (Analytical Threshold)."""
    return peaks[peaks["height"] >= float(at)].copy().reset_index(drop=True)


def flag_stutter(peaks: pd.DataFrame, back1: float, forward1: float, back2: float) -> pd.DataFrame:
    """Thêm cột 'is_stutter' và tỷ lệ chiều cao so với đỉnh ở allele a+1, a-1, a+2 cùng locus.

    Một đỉnh bị coi là stutter khi thấp hơn ngưỡng tỷ lệ so với đỉnh cha. Không dùng kiểu gen
    đã biết nên áp dụng được cho mẫu vụ án.
    """
    df = peaks.copy().reset_index(drop=True)
    df["allele_num"] = pd.to_numeric(df["allele"], errors="coerce")
    # Khóa số nguyên (x10) để ghép allele như 9.3 và 10.3 mà không lệch dấu phẩy động
    df["_k"] = (df["allele_num"] * 10).round()
    lookup = df.groupby(["sample_id", "locus", "_k"], sort=False)["height"].max()
    for col, shift in (("ratio_up1", 10), ("ratio_down1", -10), ("ratio_up2", 20)):
        idx = pd.MultiIndex.from_arrays([df["sample_id"], df["locus"], df["_k"] + shift])
        parent = lookup.reindex(idx).to_numpy(dtype=float)
        df[col] = np.where(np.isfinite(parent), df["height"].to_numpy(dtype=float) / parent, 0.0)
    df["is_stutter"] = (
        ((df["ratio_up1"] > 0) & (df["ratio_up1"] < back1))
        | ((df["ratio_down1"] > 0) & (df["ratio_down1"] < forward1))
        | ((df["ratio_up2"] > 0) & (df["ratio_up2"] < back2))
    )
    return df.drop(columns="_k")


def drop_loci(peaks: pd.DataFrame, loci: list) -> pd.DataFrame:
    """Loại các locus không dùng (ví dụ AMEL/Amelogenin, Y-STR...)."""
    if not loci:
        return peaks.copy()
    drop_set = {str(x).strip().upper() for x in loci}
    if "AMEL" in drop_set:
        drop_set.add("AMELOGENIN")
    mask = ~peaks["locus"].astype(str).str.strip().str.upper().isin(drop_set)
    return peaks[mask].copy().reset_index(drop=True)


def filter_samples(meta: pd.DataFrame, noc_classes: list) -> pd.DataFrame:
    """Giữ các mẫu có NoC trong noc_classes."""
    return meta[meta["noc"].isin([int(c) for c in noc_classes])].reset_index(drop=True)
