"""Biểu diễn B: ma trận locus x allele giữ cấu trúc điện di."""
import numpy as np
import pandas as pd


def _allele_sort_key(allele: str):
    s = str(allele).strip()
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def build_allele_index(peaks: pd.DataFrame, loci_order: list[str] | None = None) -> dict[str, list[str]]:
    """Xây dựng từ điển {locus: [danh sách allele đã sắp xếp]}.

    Nên gọi CHỈ trên tập train (hoặc từ ladder của kit) để tránh rò rỉ dữ liệu.
    Khi loci_order=None, sắp xếp locus theo kênh màu (dye) rồi kích thước bp trung vị.
    """
    if loci_order is None:
        loc_meta = (
            peaks.groupby("locus", sort=False)
            .agg(
                dye=("dye", lambda s: s.mode().iloc[0] if not s.mode().empty else "UNK"),
                med_size=("size_bp", "median"),
            )
            .reset_index()
            .sort_values(by=["dye", "med_size", "locus"], kind="mergesort")
        )
        ordered_loci = loc_meta["locus"].astype(str).tolist()
    else:
        ordered_loci = [str(l) for l in loci_order]

    allele_index: dict[str, list[str]] = {}
    grouped = {str(loc): grp for loc, grp in peaks.groupby("locus", sort=False)}
    for loc in ordered_loci:
        grp = grouped.get(loc)
        if grp is None or grp.empty:
            allele_index[loc] = []
        else:
            alleles = sorted(grp["allele"].astype(str).unique().tolist(), key=_allele_sort_key)
            allele_index[loc] = alleles
    return allele_index


def build_matrices(
    peaks: pd.DataFrame,
    allele_index: dict[str, list[str]],
    loci_order: list[str],
    sample_ids: list[str] | None = None,
    value_col: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Trả về (X, sample_ids) với X shape (N, n_loci, max_alleles), giá trị = RFU chuẩn hóa."""
    val_col = value_col or ("height_norm" if "height_norm" in peaks.columns else "height")
    ids = [str(s) for s in (sample_ids if sample_ids is not None else pd.unique(peaks["sample_id"]).tolist())]
    loci = [str(l) for l in loci_order]
    max_alleles = max((len(allele_index.get(loc, [])) for loc in loci), default=1)
    max_alleles = max(max_alleles, 1)

    X = np.zeros((len(ids), len(loci), max_alleles), dtype=np.float32)
    sid_to_i = {sid: i for i, sid in enumerate(ids)}
    loc_to_j = {loc: j for j, loc in enumerate(loci)}
    allele_maps = {
        loc: {str(a): k for k, a in enumerate(allele_index.get(loc, []))}
        for loc in loci
    }

    sids_arr = peaks["sample_id"].astype(str).values
    loci_arr = peaks["locus"].astype(str).values
    alleles_arr = peaks["allele"].astype(str).values
    vals_arr = peaks[val_col].to_numpy(dtype=np.float32)

    for sid, loc, al, val in zip(sids_arr, loci_arr, alleles_arr, vals_arr):
        i = sid_to_i.get(sid)
        if i is None:
            continue
        j = loc_to_j.get(loc)
        if j is None:
            continue
        k = allele_maps[loc].get(al)
        if k is None:
            continue
        if val > X[i, j, k]:
            X[i, j, k] = val

    return X, ids
