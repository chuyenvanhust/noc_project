"""Áp AT, loại locus, chuẩn hóa (giữ cả RFU gốc), lọc mẫu -> data/processed"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from noc.utils import io
from noc.data import preprocess as P


def main():
    cfg = io.load_config()
    interim, out = io.resolve(cfg, "interim"), io.resolve(cfg, "processed")
    peaks = pd.read_parquet(interim / "peaks.parquet")
    meta = pd.read_parquet(interim / "meta.parquet")
    d = cfg["data"]
    peaks = P.apply_threshold(peaks, d["analytical_threshold"])
    peaks = P.drop_loci(peaks, d["drop_locus"])
    meta = P.filter_samples(meta, d["noc_classes"], d["merge_5_into_4"])
    peaks = peaks[peaks["sample_id"].isin(meta["sample_id"])].reset_index(drop=True)
    peaks = P.normalize_height(peaks, d["rfu_norm"])
    peaks.to_parquet(out / "peaks.parquet", index=False)
    meta.to_parquet(out / "meta.parquet", index=False)
    print(f"Sau tiền xử lý: {len(meta)} mẫu, {len(peaks)} peaks.")


if __name__ == "__main__":
    main()
