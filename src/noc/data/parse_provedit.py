"""Đọc dữ liệu thô PROVEDIt -> bảng peak dạng long (1 dòng = 1 peak/allele)."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

from .labels import parse_filename

# Schema mong muốn của data/interim/peaks.parquet
PEAK_COLUMNS = ["sample_id", "locus", "allele", "height", "size_bp", "dye"]
META_COLUMNS = [
    "sample_id",
    "noc",
    "kit",
    "cycles",
    "template_ng",
    "degradation",
    "inhibitor",
    "mix_ratio",
    "genotype_set",
]

_ALLELE_COL_RE = re.compile(r"^allele\s*(\d+)$", re.IGNORECASE)


def _find_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _clean_peaks_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=PEAK_COLUMNS)
    df = df.copy()
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    df["locus"] = df["locus"].astype(str).str.strip()
    df["allele"] = df["allele"].astype(str).str.strip()
    df["dye"] = df["dye"].fillna("UNK").astype(str).str.strip()
    df.loc[df["dye"] == "", "dye"] = "UNK"

    # Drop empty, NaN, and OL (out-of-ladder) calls
    invalid_alleles = {"", "nan", "none", "ol", "na"}
    df = df[~df["allele"].str.lower().isin(invalid_alleles)]

    df["height"] = pd.to_numeric(df["height"], errors="coerce")
    df["size_bp"] = pd.to_numeric(df["size_bp"], errors="coerce").fillna(0.0)
    df = df[df["height"].notna() & (df["height"] > 0)]
    return df[PEAK_COLUMNS].reset_index(drop=True)


def read_one_file(path: Path) -> pd.DataFrame:
    """Đọc 1 file kết quả gọi peak (CSV từ GeneMapper/HID) dạng wide hoặc long."""
    path = Path(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = [c.strip() for c in raw.columns]

    sample_col = _find_col(list(raw.columns), ("sample file", "sample name", "sample_id", "sample"))
    locus_col = _find_col(list(raw.columns), ("marker", "locus"))
    dye_col = _find_col(list(raw.columns), ("dye", "dye/sample peak", "color"))

    if locus_col is None:
        raise ValueError(f"Không tìm thấy cột Marker/Locus trong {path}")

    sample_series = raw[sample_col] if sample_col is not None else pd.Series([path.stem] * len(raw))
    dye_series = raw[dye_col] if dye_col is not None else pd.Series(["UNK"] * len(raw))

    # Check wide format: Allele 1..N, Size 1..N, Height 1..N
    allele_slots: list[tuple[int, str]] = []
    for c in raw.columns:
        m = _ALLELE_COL_RE.match(c)
        if m:
            allele_slots.append((int(m.group(1)), c))
    allele_slots.sort(key=lambda x: x[0])

    if allele_slots:
        col_map = {c.lower().replace(" ", ""): c for c in raw.columns}
        sample_vals = sample_series.to_numpy()
        locus_vals = raw[locus_col].to_numpy()
        dye_vals = dye_series.to_numpy()
        chunks = []
        for idx, a_col in allele_slots:
            h_col = col_map.get(f"height{idx}")
            s_col = col_map.get(f"size{idx}")
            if h_col is None:
                continue
            a_vals = raw[a_col].to_numpy()
            # Lọc nhanh ô trống trước khi tạo DataFrame (tránh phình RAM với bảng 100 cột allele)
            non_empty = (a_vals != "") & (a_vals != "OL") & (a_vals != "ol")
            if not non_empty.any():
                continue
            chunk = pd.DataFrame(
                {
                    "sample_id": sample_vals[non_empty],
                    "locus": locus_vals[non_empty],
                    "allele": a_vals[non_empty],
                    "height": raw[h_col].to_numpy()[non_empty],
                    "size_bp": raw[s_col].to_numpy()[non_empty] if s_col is not None else np.nan,
                    "dye": dye_vals[non_empty],
                }
            )
            chunks.append(chunk)
        combined = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=PEAK_COLUMNS)
        return _clean_peaks_df(combined)

    # Long format fallback
    allele_col = _find_col(list(raw.columns), ("allele",))
    height_col = _find_col(list(raw.columns), ("height", "rfu"))
    size_col = _find_col(list(raw.columns), ("size_bp", "size", "bp"))
    if allele_col is None or height_col is None:
        raise ValueError(f"Không nhận diện được cột Allele/Height trong {path}")

    long_df = pd.DataFrame(
        {
            "sample_id": sample_series.values,
            "locus": raw[locus_col].values,
            "allele": raw[allele_col].values,
            "height": raw[height_col].values,
            "size_bp": raw[size_col].values if size_col is not None else np.nan,
            "dye": dye_series.values,
        }
    )
    return _clean_peaks_df(long_df)


def parse_all(raw_dir: Path, kit: str):
    """Duyệt raw_dir, đọc các file CSV, parse nhãn PROVEDIt và lọc theo kit."""
    raw_dir = Path(raw_dir)
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file CSV nào trong {raw_dir}")

    peak_frames = []
    for f in csv_files:
        try:
            df = read_one_file(f)
        except ValueError:
            continue
        if not df.empty:
            peak_frames.append(df)

    if not peak_frames:
        return pd.DataFrame(columns=PEAK_COLUMNS), pd.DataFrame(columns=META_COLUMNS)

    peaks_all = pd.concat(peak_frames, ignore_index=True)

    meta_rows = []
    kit_filter = (kit or "").strip().lower()
    for sid in pd.unique(peaks_all["sample_id"]):
        try:
            info = parse_filename(sid)
        except ValueError:
            continue
        if kit_filter and kit_filter != "all" and info["kit"].lower() != kit_filter:
            continue
        meta_rows.append({"sample_id": sid, **info})

    if not meta_rows:
        return pd.DataFrame(columns=PEAK_COLUMNS), pd.DataFrame(columns=META_COLUMNS)

    meta_df = pd.DataFrame(meta_rows)[META_COLUMNS].drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    valid_ids = set(meta_df["sample_id"])
    peaks_df = peaks_all[peaks_all["sample_id"].isin(valid_ids)][PEAK_COLUMNS].reset_index(drop=True)
    return peaks_df, meta_df
