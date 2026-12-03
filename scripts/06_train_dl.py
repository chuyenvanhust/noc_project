"""Huấn luyện một mô hình DL: python scripts/06_train_dl.py --model cnn1d --seed 42"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from noc.utils import io
from noc.utils.seed import set_seed
from noc.data.dataset import NoCDataset, class_weights
from noc.models.registry import build_model, REP_OF_MODEL
from noc.train import resolve_device, train_model, predict_logits
from noc.evaluate.metrics import classification_report_dict
from noc.evaluate.calibration import expected_calibration_error, apply_temperature


def _get_classes(cfg: dict) -> list[int]:
    classes = [int(c) for c in cfg["data"]["noc_classes"]]
    if cfg["data"].get("merge_5_into_4", False):
        classes = sorted(set(min(c, 4) for c in classes))
    return sorted(set(classes))


def run(model_name: str, seed: int, cfg: dict) -> dict:
    """Hàm dùng chung cho script này và benchmark."""
    set_seed(int(seed))
    rep = REP_OF_MODEL[model_name]
    proc = io.resolve(cfg, "processed")
    spl = io.resolve(cfg, "splits")
    out_root = io.resolve(cfg, "outputs")

    meta = pd.read_parquet(proc / "meta.parquet")
    split_df = pd.read_csv(spl / "split.csv")
    meta["sample_id"] = meta["sample_id"].astype(str)
    split_df["sample_id"] = split_df["sample_id"].astype(str)
    df_m = meta.merge(split_df[["sample_id", "split"]], on="sample_id", how="inner")

    classes = _get_classes(cfg)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    sids = df_m["sample_id"].tolist()
    y_all = df_m["noc"].map(class_to_idx).to_numpy(dtype=np.int64)
    tr_mask = (df_m["split"] == "train").to_numpy()
    va_mask = (df_m["split"] == "val").to_numpy()
    te_mask = (df_m["split"] == "test").to_numpy()

    X_a_tr = X_a_va = X_a_te = None
    scaler_mean = scaler_scale = None
    feat_names = None

    if "A" in rep:
        feat = pd.read_parquet(proc / "features_A.parquet")
        feat.index = feat.index.astype(str)
        feat = feat.loc[sids]
        feat_names = list(feat.columns)
        X_a = feat.to_numpy(dtype=np.float32)
        scaler = StandardScaler()
        X_a_tr = scaler.fit_transform(X_a[tr_mask]).astype(np.float32)
        X_a_va = scaler.transform(X_a[va_mask]).astype(np.float32)
        X_a_te = scaler.transform(X_a[te_mask]).astype(np.float32)
        scaler_mean = scaler.mean_.astype(np.float32)
        scaler_scale = scaler.scale_.astype(np.float32)

    X_b_tr = X_b_va = X_b_te = None
    if "B" in rep:
        npz = np.load(proc / "matrix_B.npz", allow_pickle=True)
        b_ids = [str(s) for s in npz["sample_ids"].tolist()]
        b_map = {sid: i for i, sid in enumerate(b_ids)}
        order = [b_map[sid] for sid in sids]
        X_b = npz["X"][order].astype(np.float32)
        X_b_tr, X_b_va, X_b_te = X_b[tr_mask], X_b[va_mask], X_b[te_mask]

    if rep == "A":
        tr_ds = NoCDataset(X_a_tr, y_all[tr_mask])
        va_ds = NoCDataset(X_a_va, y_all[va_mask])
        te_ds = NoCDataset(X_a_te, y_all[te_mask])
    elif rep == "B":
        tr_ds = NoCDataset(X_b_tr, y_all[tr_mask])
        va_ds = NoCDataset(X_b_va, y_all[va_mask])
        te_ds = NoCDataset(X_b_te, y_all[te_mask])
    else:  # A+B
        tr_ds = NoCDataset(X_b_tr, y_all[tr_mask], X_aux=X_a_tr)
        va_ds = NoCDataset(X_b_va, y_all[va_mask], X_aux=X_a_va)
        te_ds = NoCDataset(X_b_te, y_all[te_mask], X_aux=X_a_te)

    bs = int(cfg["train"].get("batch_size", 64))
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=bs, shuffle=False)

    mcfg = dict(cfg.get("models", {}).get(model_name, {}) or {})
    if model_name == "mlp":
        model = build_model("mlp", in_dim=X_a_tr.shape[1], n_classes=n_classes, **mcfg)
    elif model_name == "cnn1d":
        scan_axis = mcfg.get("scan_axis", "allele")
        in_ch = X_b_tr.shape[1] if scan_axis == "allele" else X_b_tr.shape[2]
        model = build_model("cnn1d", in_channels=in_ch, n_classes=n_classes, **mcfg)
    elif model_name == "rnn":
        model = build_model("rnn", in_dim=X_b_tr.shape[2], n_classes=n_classes, **mcfg)
    elif model_name == "hybrid":
        scan_axis = mcfg.get("scan_axis", "allele")
        in_ch = X_b_tr.shape[1] if scan_axis == "allele" else X_b_tr.shape[2]
        model = build_model(
            "hybrid",
            feat_dim=X_a_tr.shape[1],
            in_channels=in_ch,
            n_classes=n_classes,
            **mcfg,
        )
    else:
        raise ValueError(f"Mô hình không hỗ trợ: {model_name}")

    n_params = float(sum(p.numel() for p in model.parameters()))
    cw = class_weights(y_all[tr_mask], n_classes) if cfg["train"].get("class_weights", True) else None
    ckpt_path = out_root / "checkpoints" / f"{model_name}_seed{seed}.pt"

    t0 = time.perf_counter()
    hist = train_model(model, tr_loader, va_loader, cfg, class_weights=cw, ckpt_path=ckpt_path)
    train_time_s = float(time.perf_counter() - t0)

    device = resolve_device(cfg["train"].get("device", "auto"))
    val_logits = predict_logits(model, va_loader, device=device)

    t1 = time.perf_counter()
    test_logits = predict_logits(model, te_loader, device=device)
    infer_time_ms = float((time.perf_counter() - t1) * 1000.0 / max(len(te_ds), 1))

    test_probs = apply_temperature(test_logits, 1.0)
    y_test = y_all[te_mask]
    y_pred = test_probs.argmax(axis=1)

    report = classification_report_dict(y_test, y_pred, n_classes)
    ece = expected_calibration_error(test_probs, y_test)

    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "val_logits": val_logits,
        "val_y": y_all[va_mask],
        "test_logits": test_logits,
        "test_probs": test_probs,
        "test_y": y_test,
        "test_sample_ids": np.array(np.array(sids)[te_mask]),
        "classes": np.array(classes, dtype=np.int64),
        "model_name": np.array(model_name),
        "seed": np.array(int(seed)),
        "rep": np.array(rep),
    }
    if scaler_mean is not None:
        save_dict["scaler_mean"] = scaler_mean
        save_dict["scaler_scale"] = scaler_scale
        save_dict["feature_names"] = np.array(feat_names)
    np.savez_compressed(logs_dir / f"{model_name}_seed{seed}_preds.npz", **save_dict)

    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "ece": float(ece),
        "train_time_s": train_time_s,
        "infer_time_ms": infer_time_ms,
        "n_params": n_params,
        "best_epoch": int(hist["best_epoch"]),
        "per_class_acc": report["per_class_acc"],
        "confusion_matrix": report["confusion_matrix"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mlp", "cnn1d", "rnn", "hybrid"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = io.load_config()
    res = run(args.model, args.seed if args.seed is not None else cfg["seed"], cfg)
    print(res)


if __name__ == "__main__":
    main()
