"""Kiểu gen đã biết của 50 người cho mẫu: kiểm tra nhãn và tính mốc tham chiếu MAC oracle."""
import numpy as np
import pandas as pd


def load_known_genotypes(path) -> dict[str, dict[str, set[str]]]:
    df = pd.read_excel(path, dtype=str)
    loci = [c for c in df.columns if c not in ("Research ID", "Sample ID", "Yindel", "AMEL", "DYS391")]
    return {str(int(r["Sample ID"])): {l: {a.strip() for a in str(r[l]).split(",")} for l in loci} for _, r in df.iterrows()}


def reference_table(peaks: pd.DataFrame, meta: pd.DataFrame, geno: dict) -> pd.DataFrame:
    groups = {s: g for s, g in peaks.groupby("sample_id", sort=False)}
    rows = []
    for sid, noc, gset in meta[["sample_id", "noc", "genotype_set"]].itertuples(index=False):
        donors = [str(int(d)) for d in gset.split("_")]
        if len(donors) != noc:
            raise ValueError(f"Nhãn NoC không khớp số người trong {sid}")
        true = {(l, a) for d in donors for l, al in geno[d].items() for a in al}
        g = groups[sid]
        obs = list(zip(g["locus"], g["allele"]))
        is_true = np.array([o in true for o in obs])
        stut = g["is_stutter"].to_numpy()
        seen = {o for o in obs if o in true}
        per_locus = pd.Series([l for l, _ in seen]).value_counts()
        vis = [np.mean([(l, a) in seen for l, al in geno[d].items() for a in al]) for d in donors]
        rows.append({
            "sample_id": sid, "noc": noc, "n_peaks": len(obs), "n_artefact": int((~is_true).sum()),
            "n_artefact_kept": int((~is_true & ~stut).sum()), "n_true_removed": int((is_true & stut).sum()),
            "mac_oracle": int(np.ceil(per_locus.max() / 2)) if len(per_locus) else 1,
            "min_donor_visible": float(min(vis)),
        })
    return pd.DataFrame(rows)
