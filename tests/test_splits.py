import numpy as np
import pandas as pd
import pytest

from noc.cv import train_test_indices
from noc.data.splits import assert_folds_grouped, donors_of, group_fold_ids, make_donor_folds, make_repeated_folds


def _meta():
    """Giống PROVEDIt: 50 nhóm đơn nguồn, 7 nhóm cho mỗi lớp hỗn hợp, kích thước nhóm lệch nhau."""
    rows, rng = [], np.random.default_rng(0)
    for noc in range(1, 6):
        for g in range(50 if noc == 1 else 7):
            rows += [(f"{noc}_{g}_{i}", noc, f"{noc}_{g}") for i in range(rng.integers(5, 40))]
    return pd.DataFrame(rows, columns=["sample_id", "noc", "genotype_set"])


@pytest.mark.parametrize("seed", range(5))
def test_grouped_folds_keep_groups_together_and_every_class_present(seed):
    meta = _meta()
    folds = make_repeated_folds(meta, "genotype_set", 5, 2, seed)
    assert_folds_grouped(meta, folds, "genotype_set")
    assert not folds["rep0"].equals(folds["rep1"])


def test_leaky_folds_are_rejected():
    meta = _meta()
    folds = make_repeated_folds(meta, "genotype_set", 5, 1, 0, grouped=False)
    with pytest.raises(AssertionError, match="Rò rỉ"):
        assert_folds_grouped(meta, folds, "genotype_set")


def test_group_fold_ids_is_deterministic():
    meta = _meta()
    a, b = (group_fold_ids(meta["noc"], meta["genotype_set"], 3, 7) for _ in range(2))
    assert (a == b).all()


def test_donor_split_shares_no_person_and_tests_every_profile_once():
    sets = [f"{d:02d}" for d in range(1, 21)] + ["11_12", "12_13", "14_15_16", "17_18_19", "15_16", "16_17_18"]
    meta = pd.DataFrame([(f"{g}_{i}", g.count("_") + 1, g) for g in sets for i in range(3)], columns=["sample_id", "noc", "genotype_set"])
    g, y = meta["genotype_set"].to_numpy(), meta["noc"].to_numpy() - 1
    fold = make_donor_folds(meta, "genotype_set", 1, 0)["rep0"].to_numpy()
    tested = []
    for k in np.unique(fold):
        tr, te = train_test_indices(fold, k, g, y, "donor")
        people = [set().union(*map(donors_of, set(g[i]))) for i in (tr, te)]
        assert not people[0] & people[1]
        tested += te.tolist()
    assert sorted(tested) == list(range(len(meta)))


def test_learning_curve_limits_mixture_sets_only():
    meta = _meta()
    g, y = meta["genotype_set"].to_numpy(), meta["noc"].to_numpy() - 1
    fold = make_repeated_folds(meta, "genotype_set", 5, 1, 0)["rep0"].to_numpy()
    tr, _ = train_test_indices(fold, 0, g, y, "group", max_sets=2, seed=1)
    assert [len(set(g[tr][y[tr] == c])) for c in range(5)][1:] == [2] * 4
    assert len(set(g[tr][y[tr] == 0])) == 40
