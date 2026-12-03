"""Chạy tất cả mô hình x nhiều seed trên CÙNG split, tổng hợp mean ± std.
Kết quả: benchmark/results/benchmark.csv và benchmark_summary.csv"""
import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import pandas as pd
from noc.utils import io

MODELS = ["mlp", "cnn1d", "rnn", "hybrid"]
BASELINES = ["mac", "rf", "xgboost"]


def main():
    cfg = io.load_config()
    seeds = [int(s) for s in cfg["seeds"]]

    # 1. Baselines (MAC, RF, XGBoost)
    baselines_mod = importlib.import_module("05_train_baselines")
    base_df = baselines_mod.run_baselines(cfg, seeds=seeds, save_artifacts=True)
    rows = base_df.to_dict(orient="records")

    # 2. Deep Learning models
    train_dl = importlib.import_module("06_train_dl")
    for m in MODELS:
        for seed in seeds:
            res = train_dl.run(m, seed, cfg)
            rows.append(
                {
                    "model": m,
                    "seed": seed,
                    **{k: v for k, v in res.items() if isinstance(v, (int, float))},
                }
            )

    df = pd.DataFrame(rows)
    out = io.ROOT / "benchmark" / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "benchmark.csv", index=False)

    num_cols = [c for c in df.columns if c not in ("model", "seed")]
    summary = df.groupby("model")[num_cols].agg(["mean", "std"])
    summary.to_csv(out / "benchmark_summary.csv")
    print(summary[["accuracy", "macro_f1", "ece", "train_time_s"]])


if __name__ == "__main__":
    main()
