"""Đánh giá nested cross-validation dùng chung cho mọi mô hình.

Fold test không tham gia chọn siêu tham số, early stopping, chuẩn hóa hay calibration.
Kết quả là xác suất out-of-fold cho từng hồ sơ, lưu ở outputs/oof/<protocol>/<model>.npz.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedKFold
import torch

from noc.data.splits import assert_folds_grouped, donors_of, group_fold_ids, make_donor_folds, make_repeated_folds
from noc.evaluate.calibration import fit_temperature
from noc.models.classical import ABLATIONS, CLASSICAL
from noc.features.peakset import PEAK_FEATURES
from noc.models.registry import build_for_inputs, representation
from noc.train import fit_balanced, predict_logits_tensors, resolve_device
from noc.utils import io
from noc.utils.seed import set_seed

# split: "random" theo hồ sơ, "group" theo bộ người, "donor" không người nào có mặt ở cả hai phía.
# max_sets: giới hạn số bộ hỗn hợp mỗi lớp trong tập huấn luyện (đường cong học tập).
PROTOCOLS = {
    "donor": dict(split="donor"),
    "group": dict(split="group"),
    "random": dict(split="random", repeats=1),
    "sets2": dict(split="group", max_sets=2),
    "sets4": dict(split="group", max_sets=4),
}


def load_dataset(cfg: dict) -> dict:
    proc = io.resolve(cfg, "processed")
    meta = pd.read_parquet(proc / "meta.parquet").reset_index(drop=True)
    feat = pd.read_parquet(proc / "features_A.parquet")
    z = np.load(proc / "representations.npz")
    assert list(feat.index) == list(meta["sample_id"]) == list(z["sample_ids"])
    C = z["C"]
    flags = np.zeros_like(C)
    flags[..., PEAK_FEATURES.index("is_stutter")] = C[..., PEAK_FEATURES.index("is_stutter")]
    return {
        "meta": meta, "y": meta["noc"].to_numpy() - 1, "A": feat,
        "A_nofilter": pd.read_parquet(proc / "features_A_nofilter.parquet"),
        "B": z["B"], "C": C, "mask": z["C_mask"], "C_noheight": flags,
        "C_allele": np.concatenate([C, z["C_ident"][..., :1]], axis=-1),
        # ba cột cuối theo thứ tự TAWSEEM cần: allele, kích thước, chiều cao
        "C_ident": np.concatenate([C[..., 1:], z["C_ident"], C[..., :1]], axis=-1),
        "aux": (z["copies"], z["mixprop"]),
    }


def make_folds(cfg: dict, data: dict, protocol: str) -> pd.DataFrame:
    p, cv = PROTOCOLS[protocol], cfg["cv"]
    repeats = p.get("repeats", cv["n_repeats"])
    if p["split"] == "donor":
        return make_donor_folds(data["meta"], cv["group_by"], repeats, cfg["seed"])
    folds = make_repeated_folds(data["meta"], cv["group_by"], cv["n_folds"], repeats, cfg["seed"], p["split"] == "group")
    if p["split"] == "group":
        assert_folds_grouped(data["meta"], folds, cv["group_by"])
    return folds


def train_test_indices(fold, k, groups, y, split: str, max_sets: int | None = None, seed: int = 0):
    """Chỉ số train/test của một fold. Với split="donor", bỏ khỏi train mọi hồ sơ có chung người với test."""
    test = fold == k
    train = ~test
    if split == "donor":
        shared = {g for g in np.unique(groups) if donors_of(g) & set().union(*(donors_of(t) for t in np.unique(groups[test])))}
        train &= ~np.isin(groups, list(shared))
    if max_sets:
        rng = np.random.default_rng(seed)
        for c in range(1, 5):
            sets = np.unique(groups[train & (y == c)])
            drop = rng.permutation(sets)[max_sets:]
            train &= ~np.isin(groups, drop)
    return np.where(train)[0], np.where(test)[0]


def inner_splits(y, groups, n: int, seed: int, grouped: bool):
    if grouped:
        f = group_fold_ids(y, groups, n, seed)
        return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n)]
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(y, y))


def class_weight_vector(y, n_classes: int = 5) -> np.ndarray:
    n = np.bincount(y, minlength=n_classes)
    return (len(y) / (np.maximum(n, 1) * (n > 0).sum()))[y]


def balanced_accuracy(y, pred) -> float:
    return float(recall_score(y, pred, average="macro", labels=np.unique(y), zero_division=0))


def _softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _fit_sk(est, X, y):
    if type(est).__name__ == "XGBClassifier":
        return est.fit(X, y, sample_weight=class_weight_vector(y))
    return est.fit(X, y)


def _run_classical_fold(name, data, tr, te, inner, seed):
    source, pick = ABLATIONS.get(name, ("A", None))
    make, cols, grid = CLASSICAL["rf" if name in ABLATIONS else name]
    table = data[source]
    cols = pick(table.columns) if pick else cols
    X = table[cols].to_numpy() if cols else table.to_numpy()
    y = data["y"]
    best = None
    for params in grid:
        oof = np.zeros((len(tr), 5))
        for a, b in inner:
            oof[b] = _fit_sk(make(seed, **params), X[tr[a]], y[tr[a]]).predict_proba(X[tr[b]])
        s = balanced_accuracy(y[tr], oof.argmax(1))
        if best is None or s > best[0]:
            best = (s, params, oof)
    model = _fit_sk(make(seed, **best[1]), X[tr], y[tr])
    log = lambda p: np.log(np.clip(p, 1e-6, 1.0))
    return log(best[2]), log(model.predict_proba(X[te])), best[0]


def _tensors(name, data, idx, scaler, device):
    rep = representation(name)
    t = lambda v: torch.as_tensor(v, device=device)
    feat = lambda: t(((data["A"].to_numpy()[idx] - scaler[0]) / scaler[1]).clip(-6, 6).astype(np.float32))
    if rep == "A":
        return (feat(),)
    if rep == "B":
        return (t(data["B"][idx]),)
    return t(data[rep][idx]), t(data["mask"][idx])


def _run_dl_fold(name, data, tr, te, inner, seed, cfg):
    """Huấn luyện một mạng cho mỗi phần chia trong, phần còn lại để early stopping; lấy trung bình logit."""
    device = resolve_device(cfg["train"]["device"])
    A, y = data["A"].to_numpy(), data["y"]
    oof, test = np.zeros((len(tr), 5)), []
    for k, (a, b) in enumerate(inner):
        set_seed(seed * 100 + k)
        fit, val = tr[a], tr[b]
        scaler = (A[fit].mean(0), np.where(A[fit].std(0) < 1e-6, 1.0, A[fit].std(0)))
        xf, xv, xt = (_tensors(name, data, i, scaler, device) for i in (fit, val, te))
        model = build_for_inputs(name, xf, 5, cfg).to(device)
        aux = tuple(torch.as_tensor(v[fit], device=device) for v in data["aux"])
        fit_balanced(model, xf, y[fit], xv, y[val], cfg["train"], aux)
        oof[b] = predict_logits_tensors(model, xv)
        test.append(predict_logits_tensors(model, xt))
    return oof, np.mean(test, 0), balanced_accuracy(y[tr], oof.argmax(1))


def run_cv(name: str, protocol: str, cfg: dict, data: dict | None = None) -> Path:
    p = PROTOCOLS[protocol]
    data = data or load_dataset(cfg)
    folds = make_folds(cfg, data, protocol)
    y, groups = data["y"], data["meta"][cfg["cv"]["group_by"]].to_numpy()
    reps = [c for c in folds.columns if c.startswith("rep")]
    probs = np.zeros((len(reps), len(y), 5), dtype=np.float32)
    raw = np.zeros_like(probs)
    inner_score, temps, secs = [], [], []
    for r, col in enumerate(reps):
        f = folds[col].to_numpy()
        for k in np.unique(f):
            seed = cfg["seed"] + 100 * r + int(k)
            tr, te = train_test_indices(f, k, groups, y, p["split"], p.get("max_sets"), seed)
            if p["split"] != "random":
                assert not set(groups[tr]) & set(groups[te])
            inner = inner_splits(y[tr], groups[tr], cfg["cv"]["inner_folds"], seed, p["split"] != "random")
            t0 = time.perf_counter()
            if name in CLASSICAL or name in ABLATIONS:
                z_in, z_te, s = _run_classical_fold(name, data, tr, te, inner, seed)
            else:
                z_in, z_te, s = _run_dl_fold(name, data, tr, te, inner, seed, cfg)
            secs.append(time.perf_counter() - t0)
            rule = name in ("majority", "mac", "mac_raw")
            T = 1.0 if rule else fit_temperature(z_in, y[tr], class_weight_vector(y[tr]))
            raw[r, te], probs[r, te] = _softmax(z_te), _softmax(z_te / T)
            inner_score.append(s)
            temps.append(T)
        print(f"{protocol}/{name} rep{r}: bal_acc={balanced_accuracy(y, probs[r].argmax(1)):.3f} "
              f"inner={np.mean(inner_score[-len(np.unique(f)):]):.3f} t={sum(secs):.0f}s", flush=True)
    out = io.resolve(cfg, "outputs") / "oof" / protocol
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.npz"
    np.savez_compressed(
        path, probs=probs, probs_raw=raw, y=y, sample_ids=data["meta"]["sample_id"].to_numpy(str),
        folds=folds[reps].to_numpy(), inner_score=inner_score, temperature=temps, seconds=secs,
    )
    return path
