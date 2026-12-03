"""Tạo biểu diễn A (vector) và B (ma trận) -> data/processed"""
import json
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from noc.utils import io
from noc.features import handcrafted, matrix


def main():
    cfg = io.load_config()
    proc = io.resolve(cfg, "processed")
    spl = io.resolve(cfg, "splits")
    peaks = pd.read_parquet(proc / "peaks.parquet")
    meta = pd.read_parquet(proc / "meta.parquet")

    # Tránh rò rỉ dữ liệu: xây allele_index CHỈ trên tập train nếu đã có split.csv
    split_path = spl / "split.csv"
    if split_path.exists():
        split_df = pd.read_csv(split_path)
        train_ids = set(split_df.loc[split_df["split"] == "train", "sample_id"].astype(str))
        train_peaks = peaks[peaks["sample_id"].astype(str).isin(train_ids)]
        if train_peaks.empty:
            train_peaks = peaks
    else:
        train_peaks = peaks

    idx = matrix.build_allele_index(train_peaks)
    loci_order = list(idx.keys())

    feat = handcrafted.build_features(peaks, meta, loci_order=loci_order)
    feat.to_parquet(proc / "features_A.parquet")

    X, ids = matrix.build_matrices(
        peaks,
        idx,
        loci_order=loci_order,
        sample_ids=meta["sample_id"].astype(str).tolist(),
    )
    np.savez_compressed(
        proc / "matrix_B.npz",
        X=X,
        sample_ids=np.array(ids),
        loci_order=np.array(loci_order),
        allele_index_json=np.array(json.dumps(idx)),
    )
    print(f"Features A: {feat.shape}, Matrix B: {X.shape}")


if __name__ == "__main__":
    main()
