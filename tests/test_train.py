from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from noc.data.dataset import NoCDataset, class_weights
from noc.models.mlp import MLP
from noc.models.hybrid import HybridNet
from noc.train import train_model, predict_proba, predict_logits


def test_train_and_predict_mlp(tmp_path: Path):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(48, 8)).astype(np.float32)
    y = np.array([0, 1, 2] * 16, dtype=np.int64)
    X[y == 1] += 2.0
    X[y == 2] -= 2.0

    train_loader = DataLoader(NoCDataset(X[:36], y[:36]), batch_size=12, shuffle=True)
    val_loader = DataLoader(NoCDataset(X[36:], y[36:]), batch_size=12, shuffle=False)

    model = MLP(in_dim=8, n_classes=3, hidden=(32, 16), dropout=0.1)
    cfg = {
        "train": {
            "epochs": 8,
            "lr": 1e-2,
            "weight_decay": 1e-4,
            "early_stopping_patience": 4,
            "device": "cpu",
        }
    }
    ckpt = tmp_path / "mlp.pt"
    cw = class_weights(y[:36], n_classes=3)
    hist = train_model(model, train_loader, val_loader, cfg, class_weights=cw, ckpt_path=ckpt)

    assert ckpt.exists()
    assert len(hist["train_loss"]) >= 1
    assert len(hist["val_macro_f1"]) == len(hist["train_loss"])

    logits = predict_logits(model, val_loader, device="cpu")
    probs = predict_proba(model, val_loader, device="cpu")
    assert logits.shape == (12, 3)
    assert probs.shape == (12, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_train_and_predict_hybrid(tmp_path: Path):
    rng = np.random.default_rng(7)
    X_b = rng.normal(size=(24, 5, 6)).astype(np.float32)
    X_a = rng.normal(size=(24, 4)).astype(np.float32)
    y = np.array([0, 1, 2] * 8, dtype=np.int64)

    train_loader = DataLoader(NoCDataset(X_b[:18], y[:18], X_aux=X_a[:18]), batch_size=6, shuffle=True)
    val_loader = DataLoader(NoCDataset(X_b[18:], y[18:], X_aux=X_a[18:]), batch_size=6, shuffle=False)

    model = HybridNet(feat_dim=4, in_channels=5, n_classes=3, channels=(8,), hidden=(16,), dropout=0.1)
    cfg = {
        "train": {
            "epochs": 3,
            "lr": 1e-2,
            "weight_decay": 1e-4,
            "early_stopping_patience": 2,
            "device": "cpu",
        }
    }
    hist = train_model(model, train_loader, val_loader, cfg)
    assert len(hist["val_loss"]) >= 1
    probs = predict_proba(model, val_loader, device="cpu")
    assert probs.shape == (6, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
