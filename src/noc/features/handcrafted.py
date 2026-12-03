"""Biểu diễn A: vector đặc trưng tổng hợp (chỉ dùng bảng peaks, không dùng metadata)."""
import math
import numpy as np
import pandas as pd


def _parse_allele_float(val: str) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _compute_sample_features(sub: pd.DataFrame, loci: list[str]) -> dict:
    row: dict[str, float] = {}
    counts = []

    if sub.empty:
        for loc in loci:
            row[f"n_alleles_{loc}"] = 0.0
            counts.append(0)
        row.update(
            {
                "max_alleles": 0.0,
                "mean_alleles": 0.0,
                "std_alleles": 0.0,
                "mac": 1.0,
                "n_loci_ge3": 0.0,
                "n_loci_ge4": 0.0,
                "n_loci_ge5": 0.0,
                "n_loci_ge6": 0.0,
                "n_loci_dropout": float(len(loci)),
                "n_loci_zero": float(len(loci)),
                "total_peaks": 0.0,
                "total_rfu": 0.0,
                "log_total_rfu": 0.0,
                "mean_rfu": 0.0,
                "std_rfu": 0.0,
                "median_rfu": 0.0,
                "min_rfu": 0.0,
                "max_rfu": 0.0,
                "phr_mean": 0.0,
                "phr_std": 0.0,
                "phr_median": 0.0,
                "phr_min": 0.0,
                "phr_locus_minmax_mean": 0.0,
                "degradation_slope": 0.0,
                "stutter_count": 0.0,
                "stutter_ratio": 0.0,
            }
        )
        return row

    locus_groups = {loc: grp for loc, grp in sub.groupby("locus", sort=False)}
    adj_phrs: list[float] = []
    minmax_phrs: list[float] = []
    stutter_count = 0

    for loc in loci:
        grp = locus_groups.get(loc)
        if grp is None or grp.empty:
            c = 0
        else:
            c = int(grp["allele"].nunique())
            heights = np.sort(grp["height"].to_numpy(dtype=np.float64))[::-1]
            if len(heights) >= 2:
                # Adjacent ratios smaller/larger and overall min/max ratio
                for k in range(len(heights) - 1):
                    if heights[k] > 0:
                        adj_phrs.append(float(heights[k + 1] / heights[k]))
                if heights[0] > 0:
                    minmax_phrs.append(float(heights[-1] / heights[0]))

            # Stutter proxy: allele_a at (allele_main - 1.0) with height < 0.25 * height_main
            allele_heights: dict[float, float] = {}
            for a_str, h_val in zip(grp["allele"].values, grp["height"].to_numpy(dtype=np.float64)):
                af = _parse_allele_float(a_str)
                if af is not None:
                    key = round(af, 2)
                    allele_heights[key] = max(allele_heights.get(key, 0.0), float(h_val))
            for a_val, h_val in allele_heights.items():
                parent_h = allele_heights.get(round(a_val + 1.0, 2))
                if parent_h is not None and parent_h > 0 and h_val < 0.25 * parent_h:
                    stutter_count += 1

        row[f"n_alleles_{loc}"] = float(c)
        counts.append(c)

    counts_arr = np.asarray(counts, dtype=np.float64)
    max_a = int(counts_arr.max()) if len(counts_arr) else 0
    row["max_alleles"] = float(max_a)
    row["mean_alleles"] = float(counts_arr.mean()) if len(counts_arr) else 0.0
    row["std_alleles"] = float(counts_arr.std(ddof=0)) if len(counts_arr) else 0.0
    row["mac"] = float(max(1, math.ceil(max_a / 2))) if max_a > 0 else 1.0
    row["n_loci_ge3"] = float((counts_arr >= 3).sum())
    row["n_loci_ge4"] = float((counts_arr >= 4).sum())
    row["n_loci_ge5"] = float((counts_arr >= 5).sum())
    row["n_loci_ge6"] = float((counts_arr >= 6).sum())
    row["n_loci_dropout"] = float((counts_arr <= 1).sum())
    row["n_loci_zero"] = float((counts_arr == 0).sum())

    h_all = sub["height"].to_numpy(dtype=np.float64)
    total_rfu = float(h_all.sum())
    row["total_peaks"] = float(len(h_all))
    row["total_rfu"] = total_rfu
    row["log_total_rfu"] = float(np.log1p(max(total_rfu, 0.0)))
    row["mean_rfu"] = float(h_all.mean())
    row["std_rfu"] = float(h_all.std(ddof=0))
    row["median_rfu"] = float(np.median(h_all))
    row["min_rfu"] = float(h_all.min())
    row["max_rfu"] = float(h_all.max())

    if adj_phrs:
        phr_arr = np.asarray(adj_phrs, dtype=np.float64)
        row["phr_mean"] = float(phr_arr.mean())
        row["phr_std"] = float(phr_arr.std(ddof=0))
        row["phr_median"] = float(np.median(phr_arr))
        row["phr_min"] = float(phr_arr.min())
    else:
        row["phr_mean"] = 0.0
        row["phr_std"] = 0.0
        row["phr_median"] = 0.0
        row["phr_min"] = 0.0
    row["phr_locus_minmax_mean"] = float(np.mean(minmax_phrs)) if minmax_phrs else 0.0

    # Degradation slope: linear regression of log1p(height) ~ size_bp
    sizes = sub["size_bp"].to_numpy(dtype=np.float64)
    valid_sz = sizes > 0
    if valid_sz.sum() >= 2:
        x_sz = sizes[valid_sz]
        y_rfu = np.log1p(np.clip(h_all[valid_sz], a_min=0.0, a_max=None))
        var_x = float(np.var(x_sz))
        if var_x > 1e-9:
            cov = float(np.mean((x_sz - x_sz.mean()) * (y_rfu - y_rfu.mean())))
            row["degradation_slope"] = cov / var_x
        else:
            row["degradation_slope"] = 0.0
    else:
        row["degradation_slope"] = 0.0

    row["stutter_count"] = float(stutter_count)
    row["stutter_ratio"] = float(stutter_count / max(len(h_all), 1))
    return row


def build_features(
    peaks: pd.DataFrame,
    meta: pd.DataFrame,
    loci_order: list[str] | None = None,
) -> pd.DataFrame:
    """Trả về DataFrame (index = sample_id) gồm các đặc trưng biểu diễn A.

    KHÔNG sử dụng bất kỳ cột metadata nào (template_ng, degradation, inhibitor...) làm đặc trưng.
    """
    loci = list(loci_order) if loci_order is not None else sorted(peaks["locus"].astype(str).unique().tolist())
    sample_ids = meta["sample_id"].astype(str).tolist()
    grouped = {str(sid): grp for sid, grp in peaks.groupby("sample_id", sort=False)}
    empty_df = peaks.iloc[0:0]

    rows = [_compute_sample_features(grouped.get(sid, empty_df), loci) for sid in sample_ids]
    feat_df = pd.DataFrame(rows, index=pd.Index(sample_ids, name="sample_id"))
    return feat_df.astype(np.float32)
