"""Bảy phương pháp của đồ án trên đúng danh sách train/test mà tác giả deepNoC công bố (configs/deepnoc_split.csv), 4 lần.

Cách chia này KHÔNG tách người: cả 26 người và gần như mọi bộ người trong tập test đều có trong tập train.
Chỉ dùng để đặt đồ án cạnh số đã công bố; so sánh chính vẫn là protocol donor.
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.cv import _run_classical_fold, _run_dl_fold, _softmax, balanced_accuracy, inner_splits, load_dataset
from noc.labels_vi import MAIN
from noc.models.classical import CLASSICAL
from noc.utils import io

RUNS = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MAIN)
    args = ap.parse_args()
    cfg = io.load_config()
    data = load_dataset(cfg)
    y, ids = data["y"], data["meta"]["sample_id"]
    role = pd.read_csv(io.ROOT / "configs" / "deepnoc_split.csv").set_index("sample_id")["role"].reindex(ids).to_numpy()
    tr, te = np.where(role == "train")[0], np.where(role == "test")[0]
    out = io.resolve(cfg, "outputs") / "oof" / "deepnoc_paper"
    out.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        probs = []
        for seed in range(RUNS):
            inner = inner_splits(y[tr], None, cfg["cv"]["inner_folds"], seed, False)
            z = (_run_classical_fold(m, data, tr, te, inner, seed) if m in CLASSICAL else _run_dl_fold(m, data, tr, te, inner, seed, cfg))[1]
            probs.append(_softmax(z).astype(np.float32))
        np.savez_compressed(out / f"{m}.npz", probs=np.stack(probs), y=y[te], sample_ids=ids.to_numpy(str)[te])
        ba = [balanced_accuracy(y[te], p.argmax(1)) for p in probs]
        print(f"{m}: {np.mean(ba):.3f} (sd {np.std(ba):.3f})", flush=True)


if __name__ == "__main__":
    main()
