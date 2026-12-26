import numpy as np
import pandas as pd

from noc.data.genotypes import reference_table
from noc.data.preprocess import flag_stutter
from noc.features.handcrafted import build_features
from noc.features.matrix import GRID_MIN, build_matrices
from noc.features.peakset import PEAK_FEATURES, build_peaksets

LOCI = ["TH01", "FGA"]


def _peaks():
    df = pd.DataFrame(
        [("s1", "TH01", "8", 1000.0, 180.0), ("s1", "TH01", "7", 60.0, 176.0), ("s1", "TH01", "9.3", 900.0, 186.0),
         ("s1", "FGA", "20", 400.0, 240.0), ("s1", "FGA", "24", 300.0, 256.0), ("s1", "FGA", "22", 200.0, 248.0)],
        columns=["sample_id", "locus", "allele", "height", "size_bp"],
    )
    return flag_stutter(df, 0.15, 0.05, 0.05)


def test_handcrafted_counts_exclude_stutter():
    f = build_features(_peaks(), ["s1", "s2"], LOCI)
    s1 = f.loc["s1"]
    assert (s1["n_alleles_TH01"], s1["n_alleles_FGA"]) == (2, 3)
    assert (s1["tac"], s1["tac_raw"], s1["n_stutter"]) == (5, 6, 1)
    assert s1["mac"] == 2
    assert s1["degradation_slope"] < 0
    assert f.loc["s2", "mac"] == 1 and np.isfinite(f.to_numpy()).all()


def test_matrix_column_means_the_same_repeat_number_at_every_locus():
    p = pd.DataFrame({"sample_id": "s", "locus": LOCI, "allele_num": [18.0, 18.0], "height": [100.0, 200.0]})
    X = build_matrices(p, ["s"], LOCI)
    assert np.where(X[0, 0])[0].tolist() == np.where(X[0, 1])[0].tolist() == [2 * (18 - GRID_MIN)]
    micro = build_matrices(p.assign(allele_num=[9.0, 9.3]), ["s"], LOCI)
    assert np.where(micro[0, 1])[0] - np.where(micro[0, 0])[0] == 1


def test_peakset_is_masked_and_hides_allele_identity():
    X, mask, allele = build_peaksets(_peaks(), ["s1"], LOCI)
    assert mask.sum() == 6 and (X[~mask] == 0).all()
    assert "allele" not in " ".join(PEAK_FEATURES)
    shifted = _peaks()
    shifted["allele"] = (shifted["allele"].astype(float) + 3).astype(str)
    shifted["allele_num"] += 3
    shifted["size_bp"] += 12  # kích thước đi theo allele, nên cũng không được lọt vào X
    X2, _, allele2 = build_peaksets(shifted, ["s1"], LOCI)
    assert np.allclose(X2, X) and not np.allclose(allele2, allele)


def test_reference_table_counts_artefacts_against_known_genotypes():
    geno = {"1": {"TH01": {"8", "9.3"}, "FGA": {"20", "24"}}, "2": {"TH01": {"8"}, "FGA": {"22", "25"}}}
    meta = pd.DataFrame({"sample_id": ["s1"], "noc": [2], "genotype_set": ["01_02"]})
    r = reference_table(_peaks(), meta, geno).iloc[0]
    assert (r["n_artefact"], r["n_artefact_kept"], r["n_true_removed"], r["mac_oracle"]) == (1, 0, 0, 2)
    assert np.isclose(r["min_donor_visible"], 2 / 3)


def test_allele_copies_and_mixture_proportions():
    from noc.features.peakset import allele_copies, mixture_proportions

    ident = np.zeros((1, 1, 4, 2), dtype=np.float32)
    ident[0, 0, :3, 0] = [1.2, 0.93, 1.5]  # allele 12, 9.3 và 15
    mask = np.array([[[True, True, True, False]]])
    geno = {"1": {"TH01": {"12"}}, "2": {"TH01": {"12", "9.3"}}}
    assert allele_copies(ident, mask, ["01_2"], ["TH01"], geno).tolist() == [[[3, 1, 0, 0]]]
    assert np.allclose(mixture_proportions(["1;3"]), [[0.75, 0.25, 0, 0, 0]])
