"""Áp AT, bỏ locus giới tính, đánh dấu stutter, bỏ hồ sơ không còn đỉnh -> data/processed"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from noc.data import preprocess as P
from noc.data.genotypes import load_known_genotypes, reference_table
from noc.utils import io


def main():
    cfg = io.load_config()
    interim, out, d = io.resolve(cfg, "interim"), io.resolve(cfg, "processed"), cfg["data"]
    peaks = pd.read_parquet(interim / "peaks.parquet")
    meta = P.filter_samples(pd.read_parquet(interim / "meta.parquet"), d["noc_classes"])
    n0 = len(meta)
    peaks = P.drop_loci(P.apply_threshold(peaks, d["analytical_threshold"]), d["drop_locus"])
    peaks = P.flag_stutter(peaks[peaks["sample_id"].isin(meta["sample_id"])], **d["stutter"])
    meta = meta[meta["sample_id"].isin(peaks["sample_id"])].reset_index(drop=True)
    peaks.to_parquet(out / "peaks.parquet", index=False)
    meta.to_parquet(out / "meta.parquet", index=False)

    # Đối chiếu với kiểu gen đã biết: chỉ để kiểm tra nhãn và làm mốc tham chiếu, không làm đặc trưng.
    geno = load_known_genotypes(io.ROOT / cfg["paths"]["raw"] / cfg["source"]["known_genotypes"])
    ref = reference_table(peaks, meta, geno)
    ref.to_parquet(out / "reference.parquet", index=False)
    print(f"{len(meta)} hồ sơ ({n0 - len(meta)} hồ sơ không còn đỉnh nào trên AT bị loại), {len(peaks)} đỉnh.")
    print(ref.groupby("noc")[["n_peaks", "n_artefact", "n_artefact_kept", "n_true_removed", "min_donor_visible"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
