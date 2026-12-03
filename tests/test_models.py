import numpy as np
import torch

from noc.models.mlp import MLP
from noc.models.cnn1d import CNN1D
from noc.models.rnn import SeqRNN
from noc.models.hybrid import HybridNet
from noc.models.registry import build_model
from noc.models.sklearn_baselines import build_random_forest, build_xgboost


def test_mlp_forward():
    m = build_model("mlp", in_dim=16, n_classes=5, hidden=(32, 16), dropout=0.2)
    out = m(torch.randn(8, 16))
    assert out.shape == (8, 5)


def test_cnn1d_both_scan_axes():
    x = torch.randn(8, 21, 14)
    m_allele = CNN1D(in_channels=21, n_classes=5, channels=(16, 32), kernel=3, dropout=0.2, scan_axis="allele")
    assert m_allele(x).shape == (8, 5)

    m_locus = CNN1D(in_channels=14, n_classes=5, channels=(16, 32), kernel=3, dropout=0.2, scan_axis="locus")
    assert m_locus(x).shape == (8, 5)


def test_rnn_gru_and_lstm():
    x = torch.randn(8, 21, 14)
    m_gru = SeqRNN(in_dim=14, n_classes=5, cell="gru", hidden=32, layers=2, bidirectional=True)
    assert m_gru(x).shape == (8, 5)

    m_lstm = SeqRNN(in_dim=14, n_classes=5, cell="lstm", hidden=32, layers=1, bidirectional=False, pool="mean")
    assert m_lstm(x).shape == (8, 5)


def test_hybrid_forward():
    m = HybridNet(feat_dim=16, in_channels=21, n_classes=5)
    out = m(torch.randn(8, 21, 14), torch.randn(8, 16))
    assert out.shape == (8, 5)


def test_sklearn_baselines_fit_and_predict():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 6))
    y = np.array([0, 1, 2, 3] * 10)

    rf = build_random_forest(n_estimators=10, random_state=42)
    rf.fit(X, y)
    assert rf.predict_proba(X).shape == (40, 4)

    xgb = build_xgboost(n_estimators=10, max_depth=3, random_state=42)
    xgb.fit(X, y)
    assert xgb.predict_proba(X).shape == (40, 4)
