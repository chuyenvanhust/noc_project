"""Bảng dòng-locus đúng như TAWSEEM đọc file PROVEDIt "Filtered": 10 đỉnh đầu theo thứ tự trong file, giữ cả OL và DYS391,
không ngưỡng 50 RFU, bỏ AMEL và Yindel (còn 22 locus)."""
import pathlib

import numpy as np
import pandas as pd

DROP = ("AMEL", "Yindel")
N = 10


def read_rows(root: pathlib.Path, sample_ids) -> dict:
    """allele, size, height [N, 22, 10] (nan = trống, allele OL = 0), ol [N, 22, 10], dye [22]."""
    use = ["Sample File", "Marker", "Dye"] + [f"{c} {i}" for i in range(1, N + 1) for c in ("Allele", "Size", "Height")]
    files = [f for f in sorted(root.rglob("*.csv")) if "GF29cycles" in str(f)]
    raw = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=use) for f in files], ignore_index=True)
    raw["Sample File"] = raw["Sample File"].str.strip()
    raw = raw[raw["Sample File"].isin(set(sample_ids)) & ~raw["Marker"].isin(DROP)].drop_duplicates(["Sample File", "Marker"])
    loci = list(dict.fromkeys(raw["Marker"]))
    dyes = raw.drop_duplicates("Marker").set_index("Marker")["Dye"][loci]
    i = raw["Sample File"].map({s: k for k, s in enumerate(sample_ids)}).to_numpy()
    j = raw["Marker"].map({l: k for k, l in enumerate(loci)}).to_numpy()
    out = {}
    for c in ("Allele", "Size", "Height"):
        v = raw[[f"{c} {k}" for k in range(1, N + 1)]]
        if c == "Allele":
            ol = np.zeros((len(sample_ids), len(loci), N), bool)
            ol[i, j] = (v == "OL").to_numpy()
            v = v.replace("OL", "0")
        a = np.full((len(sample_ids), len(loci), N), np.nan, np.float32)
        a[i, j] = v.apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        out[c.lower()] = a
    seen = np.zeros((len(sample_ids), len(loci)), bool)
    seen[i, j] = True
    return {**out, "ol": ol, "dye": pd.factorize(dyes)[0], "loci": np.array(loci), "seen": seen}


def encode(rows: dict, fit) -> np.ndarray:
    """Đặc trưng [N, 22, 72]. Trung bình để điền ô trống và min-max chỉ tính trên các hồ sơ `fit`."""
    v = np.concatenate([rows["allele"], rows["size"], rows["height"]], -1)
    miss = np.isnan(v)
    mean = np.nan_to_num(np.nanmean(v[fit].reshape(-1, v.shape[-1]), 0))
    n, L = v.shape[:2]
    cat = np.stack([np.tile(rows["dye"], (n, 1)), np.tile(np.arange(L), (n, 1))], -1)
    x = np.concatenate([np.where(miss, mean, v), miss, rows["ol"], cat], -1).astype(np.float32)
    lo, hi = x[fit].reshape(-1, x.shape[-1]).min(0), x[fit].reshape(-1, x.shape[-1]).max(0)
    return (x - lo) / np.where(hi > lo, hi - lo, 1)
