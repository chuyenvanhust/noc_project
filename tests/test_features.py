import numpy as np
import pandas as pd

from noc.features.handcrafted import build_features
from noc.features.matrix import build_allele_index, build_matrices


def _sample_peaks_and_meta():
    peaks = pd.DataFrame(
        {
            "sample_id": [
                "s1", "s1", "s1", "s1", "s1",
                "s2", "s2", "s2", "s2", "s2", "s2",
            ],
            "locus": [
                "D3S1358", "D3S1358", "D3S1358", "vWA", "FGA",
                "D3S1358", "D3S1358", "D3S1358", "D3S1358", "vWA", "vWA",
            ],
            "allele": [
                "14", "15", "16", "17", "21",
                "14", "15", "16", "17", "17", "18",
            ],
            "height": [
                100.0, 1000.0, 900.0, 700.0, 300.0,
                500.0, 600.0, 550.0, 450.0, 800.0, 750.0,
            ],
            "height_norm": np.log1p(
                [100.0, 1000.0, 900.0, 700.0, 300.0, 500.0, 600.0, 550.0, 450.0, 800.0, 750.0]
            ),
            "size_bp": [
                111.0, 115.0, 119.0, 168.0, 230.0,
                111.0, 115.0, 119.0, 123.0, 168.0, 172.0,
            ],
            "dye": ["B", "B", "B", "B", "G", "B", "B", "B", "B", "B", "B"],
        }
    )
    meta = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "noc": [2, 3],
            "template_ng": [0.5, 0.25],
            "degradation": ["none", "DNase_c"],
            "inhibitor": ["none", "none"],
            "mix_ratio": ["1;1", "1;1;1"],
            "genotype_set": ["1_2", "3_4_5"],
        }
    )
    return peaks, meta


def test_handcrafted_features_values_and_no_meta_leak():
    peaks, meta = _sample_peaks_and_meta()
    feat = build_features(peaks, meta)

    assert list(feat.index) == ["s1", "s2"]
    # Metadata columns must NEVER appear in features
    for forbidden in ["noc", "template_ng", "degradation", "inhibitor", "mix_ratio", "genotype_set"]:
        assert forbidden not in feat.columns

    # Check allele counts & MAC
    assert feat.loc["s1", "max_alleles"] == 3
    assert feat.loc["s1", "mac"] == 2
    assert feat.loc["s2", "max_alleles"] == 4
    assert feat.loc["s2", "mac"] == 2
    # s1 has peak 14 (height 100) right before allele 15 (height 1000) -> stutter
    assert feat.loc["s1", "stutter_count"] >= 1
    # s1 has RFU dropping from 1000@115bp to 300@230bp -> negative slope
    assert feat.loc["s1", "degradation_slope"] < 0
    # s2 has FGA with 0 alleles -> dropout count >= 1
    assert feat.loc["s2", "n_loci_dropout"] >= 1
    assert not feat.isna().any().any()


def test_matrix_representation_shape_and_unseen_allele_safety():
    peaks, meta = _sample_peaks_and_meta()
    train_peaks = peaks[peaks["sample_id"] == "s1"]
    idx = build_allele_index(train_peaks)
    loci_order = list(idx.keys())
    X, ids = build_matrices(peaks, idx, loci_order=loci_order, sample_ids=["s1", "s2"])

    assert ids == ["s1", "s2"]
    max_alleles = max(len(v) for v in idx.values())
    assert X.shape == (2, len(loci_order), max_alleles)
    assert X.dtype == np.float32
    # s2 has unseen allele "18" at vWA and "17" at D3S1358 -> safely ignored without error
    assert np.isfinite(X).all()
    assert X[0].sum() > 0
