"""Tổng hợp kết quả trên cách chia của smartNOC -> benchmark/results/benchmark_smartnoc.csv"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ["mac", "lda", "rf", "cnn1d", "tawseem", "deepnoc", "deepsets"]
PUBLISHED = {"donor": 0.5058, "random": 0.9444}  # README của ChenHuaLab/smartNOC

table = pd.read_csv(ROOT / "configs" / "smartnoc_splits.csv")
rows = []
for split, ref in PUBLISHED.items():
    full = table[table[f"split_{split}"] == "test"].groupby("noc").size().to_numpy()  # số hồ sơ test của họ
    for name in MODELS:
        z = np.load(ROOT / "outputs" / "oof" / f"smartnoc_{split}" / f"{name}.npz")
        y, preds = z["y"], z["probs"].argmax(-1)
        rec = np.array([recall_score(y, p, average=None, labels=range(5), zero_division=0) for p in preds])
        have = np.bincount(y, minlength=5)
        ba = rec.mean(1)
        rows.append({"split": split, "model": name, "n_test": len(y), "n_test_published": full.sum(),
                     "ba_mean": ba.mean(), "ba_min": ba.min(), "ba_max": ba.max(),
                     # hồ sơ không có trong gói CSV được tính là đoán sai
                     "ba_missing_wrong": (rec * have / full).mean(),
                     **{f"recall_{c + 1}": rec[:, c].mean() for c in range(5)}, "smartnoc_published": ref})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "benchmark" / "results" / "benchmark_smartnoc.csv", index=False, float_format="%.4f", lineterminator="\n")
print(out.round(3).to_string(index=False))
