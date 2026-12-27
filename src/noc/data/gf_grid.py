"""Lưới allele theo bp cho 21 locus thường của GlobalFiler, dùng chung cho hồ sơ mô phỏng và hồ sơ thật.

Mỗi allele được đổi thành số bp của vùng lặp (9.3 với đơn vị 4 bp -> 39), nên các loại stutter
chỉ là phép dịch: lùi/tiến một đơn vị, lùi hai đơn vị, lùi 2 bp.
"""
from functools import lru_cache
import pathlib

import numpy as np
import pandas as pd

DIR = pathlib.Path(__file__).resolve().parents[3] / "configs" / "globalfiler_sim"
LOCI = ["D3S1358", "vWA", "D16S539", "CSF1PO", "TPOX", "D8S1179", "D21S11", "D18S51", "D2S441", "D19S433", "TH01",
        "FGA", "D22S1045", "D5S818", "D13S317", "D7S820", "SE33", "D10S1248", "D1S1656", "D12S391", "D2S1338"]
REPEAT = np.array([3 if l == "D22S1045" else 4 for l in LOCI])
GRID = 232
STUTTERS = ("back", "double_back", "forward", "minus_2bp")


def to_bp(allele, locus_index):
    a = np.round(np.asarray(allele, float), 1)
    whole = np.floor(a + 1e-6)
    return (whole * REPEAT[locus_index] + np.round((a - whole) * 10)).astype(int)


def shift_of(kind: str) -> np.ndarray:
    """Số bp từ allele cha đến stutter, theo từng locus."""
    return {"back": -REPEAT, "double_back": -2 * REPEAT, "forward": REPEAT, "minus_2bp": np.full(len(LOCI), -2)}[kind]


@lru_cache
def tables() -> dict:
    """allele, size, freq và tỷ lệ stutter kỳ vọng trên lưới [locus, bp]."""
    bp = np.arange(GRID)
    allele = np.stack([bp // r + (bp % r) / 10 for r in REPEAT])
    read = lambda n: pd.read_csv(DIR / f"{n}.csv", dtype=str)
    line = lambda n: read(n).set_index("Locus").loc[LOCI, ["Intercept", "Slope"]].astype(float).to_numpy()
    size = line("size")
    out = {"allele": allele, "size": size[:, :1] + size[:, 1:] * allele, "freq": np.zeros_like(allele)}
    for kind in STUTTERS:
        c = line(kind)
        out[kind] = np.clip(c[:, :1] + c[:, 1:] * allele, 0, None)
    out["minus_2bp"][[i for i, l in enumerate(LOCI) if l not in ("SE33", "D1S1656")]] = 0  # như gf_configuration()
    for name, key in (("back_exceptions", "back"), ("allele_freq", "freq")):
        t = read(name)
        a = pd.to_numeric(t["Allele"], errors="coerce")
        t = t[a.notna()]
        for i, l in enumerate(LOCI):
            v = pd.to_numeric(t[l], errors="coerce").fillna(0).to_numpy()
            idx = to_bp(a[a.notna()], i)
            keep = (v > 0) & (idx < GRID)
            out[key][i, idx[keep]] = v[keep]
    out["freq"] /= out["freq"].sum(1, keepdims=True)
    return out
