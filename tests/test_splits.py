import pandas as pd
import pytest
from noc.data.splits import make_group_split, make_group_kfold, assert_no_leakage


def test_no_group_leakage():
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(100)],
            "noc": [1, 2, 3, 4] * 25,
            "genotype_set": [f"g{i % 20}" for i in range(100)],
        }
    )
    sp = make_group_split(meta, "genotype_set", ratios=(0.70, 0.15, 0.15), seed=42)
    assert set(sp.columns) == {"sample_id", "split"}
    assert set(sp["split"]) == {"train", "val", "test"}
    assert len(sp) == len(meta)
    assert_no_leakage(meta, sp, "genotype_set")


def test_group_kfold_no_leakage():
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(100)],
            "noc": [1, 2, 3, 4] * 25,
            "genotype_set": [f"g{i % 20}" for i in range(100)],
        }
    )
    folds = make_group_kfold(meta, "genotype_set", n_folds=5, seed=42)
    assert set(folds.columns) == {"sample_id", "fold"}
    assert len(folds) == len(meta)
    merged = meta.merge(folds, on="sample_id")
    assert (merged.groupby("genotype_set")["fold"].nunique() == 1).all()


def test_assert_no_leakage_raises_on_overlap():
    meta = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "noc": [1, 1, 2],
            "genotype_set": ["g1", "g1", "g2"],
        }
    )
    bad_sp = pd.DataFrame({"sample_id": ["s1", "s2", "s3"], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError):
        assert_no_leakage(meta, bad_sp, "genotype_set")
