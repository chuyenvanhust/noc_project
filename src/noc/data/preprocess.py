import numpy as np
import pandas as pd


def apply_threshold(peaks: pd.DataFrame, at: float) -> pd.DataFrame:
    """Loại peak có height < AT (Analytical Threshold)."""
    return peaks[peaks["height"] >= float(at)].copy().reset_index(drop=True)


def drop_loci(peaks: pd.DataFrame, loci: list) -> pd.DataFrame:
    """Loại các locus không dùng (ví dụ AMEL/Amelogenin, Y-STR...)."""
    if not loci:
        return peaks.copy()
    drop_set = {str(x).strip().upper() for x in loci}
    if "AMEL" in drop_set:
        drop_set.add("AMELOGENIN")
    mask = ~peaks["locus"].astype(str).str.strip().str.upper().isin(drop_set)
    return peaks[mask].copy().reset_index(drop=True)


def normalize_height(peaks: pd.DataFrame, mode: str = "log1p") -> pd.DataFrame:
    """Chuẩn hóa RFU vào cột 'height_norm' và giữ nguyên cột 'height' gốc."""
    df = peaks.copy()
    h = df["height"].astype(float)
    if mode == "log1p":
        df["height_norm"] = np.log1p(np.clip(h, a_min=0.0, a_max=None))
    elif mode == "total":
        totals = df.groupby("sample_id")["height"].transform("sum").astype(float)
        df["height_norm"] = np.where(totals > 0, h / totals, 0.0)
    elif mode == "none":
        df["height_norm"] = h
    else:
        raise ValueError(f"Chế độ chuẩn hóa rfu_norm không hợp lệ: {mode}")
    return df


def filter_samples(meta: pd.DataFrame, noc_classes: list, merge_5_into_4: bool = False) -> pd.DataFrame:
    """Giữ mẫu có NoC trong noc_classes; gộp lớp >=5 vào 4 nếu merge_5_into_4=True."""
    df = meta.copy()
    if merge_5_into_4:
        df["noc"] = df["noc"].clip(upper=4)
    allowed = set(int(c) for c in noc_classes)
    df = df[df["noc"].isin(allowed)].copy().reset_index(drop=True)
    return df
