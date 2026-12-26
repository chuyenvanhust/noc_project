"""Đường cong huấn luyện của bốn mạng trên một lần chia (tách theo người, fold 0) -> outputs/tables/training_curves.csv

Chạy đủ số epoch, không dừng sớm, để thấy mạng học thuộc từ lúc nào. Không dùng tập kiểm thử.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from noc.cv import _tensors, balanced_accuracy, inner_splits, load_dataset, make_folds, train_test_indices
from noc.labels_vi import DEEP
from noc.models.registry import build_for_inputs
from noc.train import fit_balanced, predict_logits_tensors, resolve_device
from noc.utils import io
from noc.utils.seed import set_seed


def balanced_nll(z, y):
    logp = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
    nll = -logp[np.arange(len(y)), y]
    return float(np.mean([nll[y == c].mean() for c in np.unique(y)]))


def main():
    cfg = io.load_config()
    data, device = load_dataset(cfg), resolve_device(cfg["train"]["device"])
    y, groups = data["y"], data["meta"][cfg["cv"]["group_by"]].to_numpy()
    fold = make_folds(cfg, data, "donor")["rep0"].to_numpy()
    tr, _ = train_test_indices(fold, 0, groups, y, "donor")
    a, b = inner_splits(y[tr], groups[tr], cfg["cv"]["inner_folds"], cfg["seed"], True)[0]
    fit, val = tr[a], tr[b]
    A = data["A"].to_numpy()
    scaler = (A[fit].mean(0), np.where(A[fit].std(0) < 1e-6, 1.0, A[fit].std(0)))
    tcfg = dict(cfg["train"], early_stopping_patience=cfg["train"]["epochs"])
    rows = []
    for m in DEEP:
        set_seed(cfg["seed"] * 100)
        xf, xv = (_tensors(m, data, i, scaler, device) for i in (fit, val))
        model = build_for_inputs(m, xf, 5, cfg).to(device)

        def record(epoch, net):
            zf, zv = predict_logits_tensors(net, xf), predict_logits_tensors(net, xv)
            rows.append({"model": m, "epoch": epoch, "train_nll": balanced_nll(zf, y[fit]), "val_nll": balanced_nll(zv, y[val]),
                         "train_ba": balanced_accuracy(y[fit], zf.argmax(1)), "val_ba": balanced_accuracy(y[val], zv.argmax(1))})

        fit_balanced(model, xf, y[fit], xv, y[val], tcfg, tuple(torch.as_tensor(v[fit], device=device) for v in data["aux"]), record)
        print(m, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(io.resolve(cfg, "outputs") / "tables" / "training_curves.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
