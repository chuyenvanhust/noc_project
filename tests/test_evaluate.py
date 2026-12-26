import numpy as np

from noc.evaluate.calibration import apply_temperature, expected_calibration_error, fit_temperature
from noc.evaluate.summary import bootstrap_balanced_acc, metrics, noc_adjusted_accuracy


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 4, 400)
    z = rng.normal(size=(400, 4))
    z[np.arange(400), y] += 1.5
    T = fit_temperature(z * 5, y)
    assert T > 2
    assert expected_calibration_error(apply_temperature(z * 5, T), y) < expected_calibration_error(apply_temperature(z * 5, 1), y)


def test_metrics_expose_the_majority_classifier():
    y = np.array([0] * 80 + [1, 2, 3, 4] * 5)
    m = metrics(np.tile([1.0, 0, 0, 0, 0], (100, 1)), y)
    assert np.isclose(m["accuracy"], 0.8)
    assert np.isclose(m["balanced_acc"], 0.2) and m["mixture_acc"] == 0


def test_cluster_bootstrap_is_wider_than_treating_profiles_as_independent():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 200)
    groups = np.arange(1000) // 40
    good = rng.random(25)[groups] > 0.4  # cả nhóm cùng đúng hoặc cùng sai
    probs = np.eye(5)[np.where(good, y, (y + 1) % 5)][None]
    clustered = bootstrap_balanced_acc(probs, y, groups, 500, 0)
    naive = bootstrap_balanced_acc(probs, y, np.arange(1000), 500, 0)
    assert clustered.std() > 3 * naive.std()
    assert abs(clustered.mean() - good.mean()) < 0.05


def test_noc_adjusted_accuracy_removes_composition_effect():
    y = np.array([1] * 90 + [2] * 10 + [1] * 10 + [2] * 90)
    f = np.array(["a"] * 100 + ["b"] * 100)
    correct = (y == 1).astype(float)  # chỉ phụ thuộc NoC
    assert noc_adjusted_accuracy(correct, y, f, "a", [1, 2])[0] == noc_adjusted_accuracy(correct, y, f, "b", [1, 2])[0]


def test_holm_correction_matches_a_known_example():
    from noc.evaluate.summary import holm, paired_p

    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert paired_p(np.ones(100)) == 0.01 and paired_p(np.r_[np.ones(50), -np.ones(50)]) == 1.0
