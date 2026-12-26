"""Biểu diễn C: mỗi locus là một tập đỉnh, mỗi đỉnh là một vector tương đối.

Cố ý không đưa nhãn allele vào: chỉ có 50 người cho mẫu, nên mạng nhìn thấy allele có thể nhận
ra người thay vì đếm người. Kích thước đoạn (bp) cũng bị loại, vì biết locus và kích thước là suy
ra được allele. Hai cột này trả về riêng trong `ident`, dùng cho hai mô hình SOTA (bài gốc có dùng) và
phép thử "nếu cho DeepSets thấy allele".
"""
import numpy as np
import pandas as pd

PEAK_FEATURES = [
    "log_height", "rel_locus_max", "log_rel_profile", "ratio_up1", "ratio_down1", "ratio_up2",
    "is_stutter",
]
MAX_PEAKS = 16


def build_peaksets(peaks: pd.DataFrame, sample_ids: list[str], loci: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả về (X, mask, ident): X (N, L, MAX_PEAKS, F), mask (N, L, MAX_PEAKS), ident (..., 2) = allele/10, bp/100."""
    df = peaks[peaks["locus"].isin(loci) & peaks["sample_id"].isin(sample_ids)].copy()
    h = df["height"].astype(float)
    df["log_height"] = np.log1p(h) / 10.0
    df["rel_locus_max"] = h / df.groupby(["sample_id", "locus"])["height"].transform("max")
    df["log_rel_profile"] = np.log(h / df.groupby("sample_id")["height"].transform("median")) / 5.0
    for c in ("ratio_up1", "ratio_down1", "ratio_up2"):
        df[c] = np.log1p(df[c].clip(upper=20.0))
    df["is_stutter"] = df["is_stutter"].astype(float)
    df = df.sort_values("height", ascending=False, kind="mergesort")
    rank = df.groupby(["sample_id", "locus"]).cumcount().to_numpy()
    ok = rank < MAX_PEAKS
    i = df["sample_id"].map({s: k for k, s in enumerate(sample_ids)}).to_numpy()[ok]
    j = df["locus"].map({l: k for k, l in enumerate(loci)}).to_numpy()[ok]
    X = np.zeros((len(sample_ids), len(loci), MAX_PEAKS, len(PEAK_FEATURES)), dtype=np.float32)
    mask = np.zeros(X.shape[:3], dtype=bool)
    X[i, j, rank[ok]] = df[PEAK_FEATURES].to_numpy(dtype=np.float32)[ok]
    mask[i, j, rank[ok]] = True
    ident = np.zeros((*X.shape[:3], 2), dtype=np.float32)
    ident[i, j, rank[ok]] = np.stack([df["allele_num"].fillna(0.0) / 10.0, df["size_bp"] / 100.0], 1).astype(np.float32)[ok]
    return X, mask, ident


def allele_copies(ident, mask, genotype_sets, loci, geno) -> np.ndarray:
    """Số bản sao allele thật tại mỗi đỉnh (0 = nhiễu hoặc stutter), nhãn phụ của deepNoC, chỉ dùng khi huấn luyện."""
    out = np.zeros(mask.shape, dtype=np.int64)
    copies = {}  # (người, locus, allele) -> số bản sao; đồng hợp tử có hai
    for donor, table in geno.items():
        for locus, alleles in table.items():
            for a in alleles:
                if a.replace(".", "", 1).isdigit():
                    copies[int(donor), locus, round(float(a), 1)] = 2 if len(alleles) == 1 else 1
    people = [[int(d) for d in g.split("_")] for g in genotype_sets]
    allele = np.round(ident[..., 0].astype(float) * 10, 1)
    for n, l, p in zip(*np.where(mask)):
        out[n, l, p] = sum(copies.get((d, loci[l], allele[n, l, p]), 0) for d in people[n])
    return out


def mixture_proportions(mix_ratio, n_max: int = 5) -> np.ndarray:
    """Tỷ lệ đóng góp thật, xếp giảm dần và chuẩn hóa tổng bằng 1."""
    out = np.zeros((len(mix_ratio), n_max), dtype=np.float32)
    for i, s in enumerate(mix_ratio):
        v = np.sort([float(x) for x in str(s).split(";")])[::-1]
        out[i, : len(v)] = v / v.sum()
    return out
