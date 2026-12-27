"""Chạy 7 phương pháp trên đúng danh sách train/val/test mà smartNOC công bố.

Nguồn danh sách: https://github.com/ChenHuaLab/smartNOC (MIT), GF_cfg2.csv và GF_cfg3.csv,
rút gọn thành configs/smartnoc_splits.csv. Cấu hình mô hình giữ nguyên như ở các protocol khác.

  donor : cfg3, người trong test không có trong train/val. Val chỉ dùng để chọn siêu tham số và dừng sớm.
  random: cfg2, chia ngẫu nhiên theo hồ sơ, không có val; lựa chọn làm bằng 3-fold bên trong train.

    python scripts/05b_smartnoc_splits.py --split donor --models mac lda rf
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import noc.cv as cv
from noc.data.splits import donors_of
from noc.labels_vi import MAIN
from noc.models.classical import CLASSICAL
from noc.utils import io


def indices(data, split):
    table = pd.read_csv(ROOT / "configs" / "smartnoc_splits.csv").set_index("sample_id")
    role = table[f"split_{split}"].reindex(data["meta"]["sample_id"]).to_numpy()
    assert (table["noc"].reindex(data["meta"]["sample_id"]).dropna() == data["meta"].set_index("sample_id")["noc"].reindex(table.index).dropna().reindex(data["meta"]["sample_id"]).dropna()).all()
    return {r: np.where(role == r)[0] for r in ("train", "val", "test")}


def classical_with_val(name, data, tr, va, te, seed):
    """Chọn siêu tham số bằng val, huấn luyện chỉ trên train."""
    make, cols, grid = CLASSICAL[name]
    X = (data["A"][cols] if cols else data["A"]).to_numpy()
    y = data["y"]
    fitted = [cv._fit_sk(make(seed, **p), X[tr], y[tr]) for p in grid]
    best = max(fitted, key=lambda m: cv.balanced_accuracy(y[va], m.predict_proba(X[va]).argmax(1)))
    return best.predict_proba(X[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["donor", "random"], required=True)
    ap.add_argument("--models", nargs="+", default=MAIN)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    cfg = io.load_config()
    data = cv.load_dataset(cfg)
    y, groups, ix = data["y"], data["meta"]["genotype_set"].to_numpy(), indices(data, a.split)
    tr, va, te = ix["train"], ix["val"], ix["test"]
    if a.split == "donor":
        people = lambda i: set().union(*(donors_of(g) for g in np.unique(groups[i])))
        assert not people(te) & (people(tr) | people(va))
    out = io.resolve(cfg, "outputs") / "oof" / f"smartnoc_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        probs = []
        for s in range(a.seeds):
            seed = cfg["seed"] + 100 * s
            if a.split == "random":
                inner = cv.inner_splits(y[tr], groups[tr], cfg["cv"]["inner_folds"], seed, False)
                run = cv._run_classical_fold if name in CLASSICAL else cv._run_dl_fold
                p = cv._softmax(run(name, data, tr, te, inner, seed, *(() if name in CLASSICAL else (cfg,)))[1])
            elif name in CLASSICAL:
                p = classical_with_val(name, data, tr, va, te, seed)
            else:
                both = np.concatenate([tr, va])
                inner = [(np.arange(len(tr)), np.arange(len(tr), len(both)))]
                p = cv._softmax(cv._run_dl_fold(name, data, both, te, inner, seed, cfg)[1])
            probs.append(p)
            print(f"{a.split}/{name} seed{s}: BA={cv.balanced_accuracy(y[te], p.argmax(1)):.4f}", flush=True)
        np.savez_compressed(out / f"{name}.npz", probs=np.array(probs, np.float32), y=y[te],
                            sample_ids=data["meta"]["sample_id"].to_numpy(str)[te])


if __name__ == "__main__":
    main()
