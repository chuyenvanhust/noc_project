"""Baseline: MAC, Random Forest, XGBoost. Lưu kết quả vào outputs/tables/baselines.csv"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from noc.utils import io
from noc.utils.seed import set_seed
from noc.data.dataset import class_weights
from noc.models import mac, sklearn_baselines as sb
from noc.evaluate.metrics import classification_report_dict
from noc.evaluate.calibration import expected_calibration_error


def _get_classes(cfg: dict) -> list[int]:
    classes = [int(c) for c in cfg["data"]["noc_classes"]]
    if cfg["data"].get("merge_5_into_4", False):
        classes = sorted(set(min(c, 4) for c in classes))
    return sorted(set(classes))


def run_baselines(cfg: dict, seeds: list[int] | None = None, save_artifacts: bool = True) -> pd.DataFrame:
    """Chạy MAC, Random Forest và XGBoost trên cùng split, trả về bảng kết quả."""
    proc, spl, out_root = io.resolve(cfg, "processed"), io.resolve(cfg, "splits"), io.resolve(cfg, "outputs")
    feat = pd.read_parquet(proc / "features_A.parquet")
    meta = pd.read_parquet(proc / "meta.parquet")
    split_df = pd.read_csv(spl / "split.csv")

    meta["sample_id"] = meta["sample_id"].astype(str)
    split_df["sample_id"] = split_df["sample_id"].astype(str)
    feat.index = feat.index.astype(str)

    df_m = meta.merge(split_df[["sample_id", "split"]], on="sample_id", how="inner")
    feat = feat.loc[df_m["sample_id"].values]

    classes = _get_classes(cfg)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    y_all = df_m["noc"].map(class_to_idx).to_numpy(dtype=np.int64)
    X_all = feat.to_numpy(dtype=np.float32)

    tr_mask = (df_m["split"] == "train").to_numpy()
    va_mask = (df_m["split"] == "val").to_numpy()
    te_mask = (df_m["split"] == "test").to_numpy()

    X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
    X_va, y_va = X_all[va_mask], y_all[va_mask]
    X_te, y_te = X_all[te_mask], y_all[te_mask]

    locus_cols = [c for c in feat.columns if c.startswith("n_alleles_")]
    seed_list = seeds if seeds is not None else [int(cfg["seed"])]
    rows = []

    # 1. MAC (deterministic rule-based baseline)
    t0 = time.perf_counter()
    mac_preds_noc = [
        mac.predict_mac(row, max_noc=max(classes))
        for row in feat.iloc[np.where(te_mask)[0]][locus_cols].to_numpy()
    ]
    mac_infer_ms = (time.perf_counter() - t0) * 1000.0 / max(len(y_te), 1)
    mac_preds_idx = np.array(
        [class_to_idx.get(p, class_to_idx[min(classes, key=lambda c: abs(c - p))]) for p in mac_preds_noc],
        dtype=np.int64,
    )
    mac_probs = np.eye(n_classes, dtype=np.float32)[mac_preds_idx]
    mac_rep = classification_report_dict(y_te, mac_preds_idx, n_classes)
    mac_ece = expected_calibration_error(mac_probs, y_te)
    for seed in seed_list:
        rows.append(
            {
                "model": "mac",
                "seed": int(seed),
                "accuracy": mac_rep["accuracy"],
                "macro_f1": mac_rep["macro_f1"],
                "ece": mac_ece,
                "train_time_s": 0.0,
                "infer_time_ms": mac_infer_ms,
                "n_params": 0.0,
            }
        )

    cw = class_weights(y_tr, n_classes)
    sample_w_tr = cw[y_tr]
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    for seed in seed_list:
        set_seed(int(seed))

        # 2. Random Forest (tune on val)
        t0 = time.perf_counter()
        best_rf, best_rf_f1 = None, -1.0
        for max_depth, min_leaf in [(None, 1), (12, 1), (None, 2)]:
            rf = sb.build_random_forest(
                n_estimators=150,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                random_state=int(seed),
            )
            rf.fit(X_tr, y_tr)
            va_f1 = float(f1_score(y_va, rf.predict(X_va), average="macro", zero_division=0))
            if va_f1 > best_rf_f1:
                best_rf_f1 = va_f1
                best_rf = rf
        rf_train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        rf_probs = best_rf.predict_proba(X_te)
        rf_infer_ms = (time.perf_counter() - t1) * 1000.0 / max(len(y_te), 1)
        rf_pred = rf_probs.argmax(axis=1)
        rf_rep = classification_report_dict(y_te, rf_pred, n_classes)
        rows.append(
            {
                "model": "rf",
                "seed": int(seed),
                "accuracy": rf_rep["accuracy"],
                "macro_f1": rf_rep["macro_f1"],
                "ece": expected_calibration_error(rf_probs, y_te),
                "train_time_s": rf_train_s,
                "infer_time_ms": rf_infer_ms,
                "n_params": float(sum(t.tree_.node_count for t in best_rf.estimators_)),
            }
        )
        if save_artifacts and int(seed) == int(seed_list[0]):
            joblib.dump(best_rf, logs_dir / f"rf_seed{seed}.joblib")

        # 3. XGBoost (tune on val, handle imbalance via sample_weight)
        t0 = time.perf_counter()
        best_xgb, best_xgb_f1 = None, -1.0
        for max_depth, lr in [(3, 0.1), (5, 0.05)]:
            xgb = sb.build_xgboost(
                n_estimators=150,
                max_depth=max_depth,
                learning_rate=lr,
                num_class=n_classes,
                random_state=int(seed),
            )
            xgb.fit(X_tr, y_tr, sample_weight=sample_w_tr)
            va_f1 = float(f1_score(y_va, xgb.predict(X_va), average="macro", zero_division=0))
            if va_f1 > best_xgb_f1:
                best_xgb_f1 = va_f1
                best_xgb = xgb
        xgb_train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        xgb_probs = best_xgb.predict_proba(X_te)
        xgb_infer_ms = (time.perf_counter() - t1) * 1000.0 / max(len(y_te), 1)
        xgb_pred = xgb_probs.argmax(axis=1)
        xgb_rep = classification_report_dict(y_te, xgb_pred, n_classes)
        rows.append(
            {
                "model": "xgboost",
                "seed": int(seed),
                "accuracy": xgb_rep["accuracy"],
                "macro_f1": xgb_rep["macro_f1"],
                "ece": expected_calibration_error(xgb_probs, y_te),
                "train_time_s": xgb_train_s,
                "infer_time_ms": xgb_infer_ms,
                "n_params": float(best_xgb.get_params().get("n_estimators", 0)),
            }
        )

    res_df = pd.DataFrame(rows)
    if save_artifacts:
        tables_dir = out_root / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(tables_dir / "baselines.csv", index=False)
    return res_df


def main():
    cfg = io.load_config()
    set_seed(cfg["seed"])
    df = run_baselines(cfg, seeds=[int(cfg["seed"])], save_artifacts=True)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
