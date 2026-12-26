"""Tạo biểu diễn A (đặc trưng), B (ma trận locus x số lần lặp), C (tập đỉnh) -> data/processed

Không biểu diễn nào học tham số từ dữ liệu, nên chạy trước bước chia fold mà không gây rò rỉ.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from noc.data.genotypes import load_known_genotypes
from noc.features import handcrafted, matrix, peakset
from noc.utils import io


def main():
    proc = io.resolve(io.load_config(), "processed")
    peaks, meta = pd.read_parquet(proc / "peaks.parquet"), pd.read_parquet(proc / "meta.parquet")
    order = peaks.groupby("locus").agg(dye=("dye", "first"), size=("size_bp", "median")).sort_values(["dye", "size"])
    loci, ids = order.index.tolist(), meta["sample_id"].tolist()
    A = handcrafted.build_features(peaks, ids, loci)
    A.to_parquet(proc / "features_A.parquet")
    handcrafted.build_features(peaks.assign(is_stutter=False), ids, loci).to_parquet(proc / "features_A_nofilter.parquet")
    B = matrix.build_matrices(peaks, ids, loci)
    C, mask, ident = peakset.build_peaksets(peaks, ids, loci)
    cfg = io.load_config()
    geno = load_known_genotypes(io.ROOT / cfg["paths"]["raw"] / cfg["source"]["known_genotypes"])
    copies = peakset.allele_copies(ident, mask, meta["genotype_set"], loci, geno)
    mixprop = peakset.mixture_proportions(meta["mix_ratio"])
    np.savez_compressed(proc / "representations.npz", B=B, C=C, C_mask=mask, C_ident=ident, copies=copies, mixprop=mixprop, loci=np.array(loci), sample_ids=np.array(ids))
    print(f"A {A.shape}, B {B.shape}, C {C.shape}")


if __name__ == "__main__":
    main()
