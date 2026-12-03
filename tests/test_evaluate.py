from pathlib import Path
import numpy as np
import pandas as pd
import torch

from noc.evaluate.calibration import (
    expected_calibration_error,
    apply_temperature,
    fit_temperature,
    plot_reliability,
)
from noc.evaluate.error_analysis import error_by_factor, confusion_focus
from noc.evaluate.explain import permutation_importance_features, saliency_1d
from noc.models.cnn1d import CNN1D
from noc.models.sklearn_baselines import build_random_forest


def test_calibration_temperature_and_plot(tmp_path: Path):
    rng = np.random.default_rng(42)
    y = rng.integers(0, 4, size=200)
    # Overconfident logits (scaled by 5.0)
    logits = rng.normal(0, 1.0, size=(200, 4))
    logits[np.arange(200), y] += 1.5
    overconfident_logits = logits * 5.0

    probs_before = apply_temperature(overconfident_logits, 1.0)
    ece_before = expected_calibration_error(probs_before, y)

    T = fit_temperature(overconfident_logits, y)
    assert T > 1.0
    probs_after = apply_temperature(overconfident_logits, T)
    ece_after = expected_calibration_error(probs_after, y)
    assert ece_after < ece_before

    fig_path = tmp_path / "reliability.png"
    plot_reliability(probs_after, y, fig_path, n_bins=10)
    assert fig_path.exists() and fig_path.stat().st_size > 0


def test_error_analysis_and_confusion_focus():
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(6)],
            "template_ng": [0.03, 0.1, 0.2, 0.4, 0.8, 1.0],
            "degradation": ["none", "none", "DNase_c", "DNase_c", "UV_60", "UV_60"],
            "noc": [1, 2, 3, 3, 4, 4],
        }
    )
    y_true = np.array([1, 2, 3, 3, 4, 4])
    y_pred = np.array([1, 2, 3, 4, 3, 4])

    by_deg = error_by_factor(meta, y_true, y_pred, "degradation")
    assert set(by_deg.columns) >= {"group", "n_samples", "accuracy", "error_rate"}
    assert by_deg.loc[by_deg["group"] == "none", "accuracy"].iloc[0] == 1.0

    by_tpl = error_by_factor(meta, y_true, y_pred, "template_ng")
    assert len(by_tpl) >= 2

    cf = confusion_focus(y_true, y_pred, a=3, b=4)
    assert cf["a_as_a"] == 1
    assert cf["a_as_b"] == 1
    assert cf["b_as_a"] == 1
    assert cf["b_as_b"] == 1
    assert cf["pair_accuracy"] == 0.5


def test_explainability_permutation_and_saliency():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    # Feature 0 strongly determines class
    y = (X[:, 0] > 0).astype(int)
    rf = build_random_forest(n_estimators=20, random_state=0).fit(X, y)

    imp = permutation_importance_features(rf, X, y, ["signal", "n1", "n2", "n3"], n_repeats=3, seed=0)
    assert imp.iloc[0]["feature"] == "signal"
    assert imp.iloc[0]["importance_mean"] > imp.iloc[-1]["importance_mean"]

    cnn = CNN1D(in_channels=6, n_classes=4, channels=(8,), kernel=3, dropout=0.0)
    x = torch.randn(6, 10)
    sal = saliency_1d(cnn, x, target_class=2, device="cpu")
    assert sal.shape == (6,)
    assert np.all(sal >= 0)
