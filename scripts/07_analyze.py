"""Calibration, phân tích lỗi và giải thích mô hình -> outputs/figures, outputs/tables"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from noc.utils import io
from noc.evaluate import calibration, error_analysis, explain
from noc.models.registry import build_model
from noc.train import resolve_device


def _select_best_pred_file(out_root: pathlib.Path) -> pathlib.Path:
    logs_dir = out_root / "logs"
    pred_files = sorted(logs_dir.glob("*_preds.npz"))
    if not pred_files:
        raise FileNotFoundError(f"Không tìm thấy file dự đoán *_preds.npz trong {logs_dir}")

    bench_csv = io.ROOT / "benchmark" / "results" / "benchmark.csv"
    if bench_csv.exists():
        bdf = pd.read_csv(bench_csv)
        dl_bdf = bdf[bdf["model"].isin(["mlp", "cnn1d", "rnn", "hybrid"])]
        if not dl_bdf.empty:
            best_row = dl_bdf.sort_values("macro_f1", ascending=False).iloc[0]
            cand = logs_dir / f"{best_row['model']}_seed{int(best_row['seed'])}_preds.npz"
            if cand.exists():
                return cand

    # Fallback: chọn file có accuracy test cao nhất
    best_path, best_acc = pred_files[0], -1.0
    for p in pred_files:
        d = np.load(p, allow_pickle=True)
        acc = float((d["test_probs"].argmax(axis=1) == d["test_y"]).mean())
        if acc > best_acc:
            best_acc = acc
            best_path = p
    return best_path


def _plot_barh(names, values, title: str, xlabel: str, path: pathlib.Path, top_k: int = 15):
    names = list(names)[:top_k][::-1]
    values = list(values)[:top_k][::-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.32 * len(names))))
    ax.barh(names, values, color="#2a6f97", alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = io.load_config()
    proc = io.resolve(cfg, "processed")
    spl = io.resolve(cfg, "splits")
    out_root = io.resolve(cfg, "outputs")
    tables_dir = out_root / "tables"
    figs_dir = out_root / "figures"
    logs_dir = out_root / "logs"
    ckpt_dir = out_root / "checkpoints"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chọn mô hình DL tốt nhất để hiệu chỉnh & phân tích lỗi
    pred_path = _select_best_pred_file(out_root)
    data = np.load(pred_path, allow_pickle=True)
    best_model_name = str(data["model_name"].item())
    best_seed = int(data["seed"].item())
    classes = data["classes"].astype(int)

    val_logits, val_y = data["val_logits"], data["val_y"]
    test_logits, test_probs, test_y = data["test_logits"], data["test_probs"], data["test_y"]
    test_sids = [str(s) for s in data["test_sample_ids"].tolist()]

    # 2. Calibration: Temperature Scaling (fit T trên val) + Reliability diagrams
    ece_before = calibration.expected_calibration_error(test_probs, test_y)
    temp = calibration.fit_temperature(val_logits, val_y)
    probs_after = calibration.apply_temperature(test_logits, temp)
    ece_after = calibration.expected_calibration_error(probs_after, test_y)

    calibration.plot_reliability(
        test_probs,
        test_y,
        figs_dir / "reliability_before.png",
        title=f"Reliability Before Scaling ({best_model_name}, seed={best_seed})",
    )
    calibration.plot_reliability(
        probs_after,
        test_y,
        figs_dir / "reliability_after.png",
        title=f"Reliability After Temp Scaling T={temp:.2f} ({best_model_name})",
    )
    cal_df = pd.DataFrame(
        [
            {
                "model": best_model_name,
                "seed": best_seed,
                "temperature": temp,
                "ece_before": ece_before,
                "ece_after": ece_after,
                "ece_delta": ece_after - ece_before,
            }
        ]
    )
    cal_df.to_csv(tables_dir / "calibration_summary.csv", index=False)

    # 3. Error analysis theo yếu tố sinh học + confusion focus NoC 3 vs 4
    meta = pd.read_parquet(proc / "meta.parquet")
    meta["sample_id"] = meta["sample_id"].astype(str)
    meta_test = meta.set_index("sample_id").loc[test_sids].reset_index()

    y_true_noc = classes[test_y]
    y_pred_noc = classes[probs_after.argmax(axis=1)]

    for factor in ["template_ng", "degradation", "inhibitor", "mix_ratio", "noc"]:
        if factor in meta_test.columns:
            edf = error_analysis.error_by_factor(meta_test, y_true_noc, y_pred_noc, factor)
            edf.to_csv(tables_dir / f"error_by_{factor}.csv", index=False)

    cf = error_analysis.confusion_focus(y_true_noc, y_pred_noc, a=3, b=4)
    pd.DataFrame([cf]).to_csv(tables_dir / "confusion_focus_3v4.csv", index=False)

    # 4. Explainability A: Permutation importance trên biểu diễn A (MLP hoặc RF)
    feat_path = proc / "features_A.parquet"
    if feat_path.exists():
        feat = pd.read_parquet(feat_path)
        feat.index = feat.index.astype(str)
        X_te_a = feat.loc[test_sids].to_numpy(dtype=np.float32)
        feat_names = list(feat.columns)

        mlp_preds = sorted(logs_dir.glob("mlp_seed*_preds.npz"))
        rf_models = sorted(logs_dir.glob("rf_seed*.joblib"))
        imp_df = None
        if mlp_preds:
            md = np.load(mlp_preds[0], allow_pickle=True)
            m_seed = int(md["seed"].item())
            m_ckpt = ckpt_dir / f"mlp_seed{m_seed}.pt"
            if m_ckpt.exists() and "scaler_mean" in md:
                X_scaled = (X_te_a - md["scaler_mean"]) / np.where(md["scaler_scale"] == 0, 1.0, md["scaler_scale"])
                mcfg = dict(cfg.get("models", {}).get("mlp", {}) or {})
                mlp_model = build_model("mlp", in_dim=X_te_a.shape[1], n_classes=len(classes), **mcfg)
                mlp_model.load_state_dict(torch.load(m_ckpt, map_location="cpu", weights_only=True))
                imp_df = explain.permutation_importance_features(
                    mlp_model, X_scaled, test_y, feat_names, n_repeats=5, seed=cfg["seed"], device="cpu"
                )
        elif rf_models:
            rf_model = joblib.load(rf_models[0])
            imp_df = explain.permutation_importance_features(
                rf_model, X_te_a, test_y, feat_names, n_repeats=5, seed=cfg["seed"]
            )

        if imp_df is not None:
            imp_df.to_csv(tables_dir / "permutation_importance.csv", index=False)
            _plot_barh(
                imp_df["feature"],
                imp_df["importance_mean"],
                "Top Features by Permutation Importance (Rep A)",
                "Macro-F1 Drop",
                figs_dir / "permutation_importance.png",
            )

    # 5. Explainability B: Gradient saliency 1D theo locus (CNN1D hoặc RNN)
    mat_path = proc / "matrix_B.npz"
    if mat_path.exists():
        npz_b = np.load(mat_path, allow_pickle=True)
        b_ids = [str(s) for s in npz_b["sample_ids"].tolist()]
        b_map = {sid: i for i, sid in enumerate(b_ids)}
        X_te_b = npz_b["X"][[b_map[sid] for sid in test_sids]].astype(np.float32)
        loci_order = [str(l) for l in npz_b["loci_order"].tolist()]

        sal_model = None
        sal_label = None
        for cand_name in ["cnn1d", "rnn"]:
            ckpts = sorted(ckpt_dir.glob(f"{cand_name}_seed*.pt"))
            if ckpts:
                mcfg = dict(cfg.get("models", {}).get(cand_name, {}) or {})
                if cand_name == "cnn1d":
                    scan_axis = mcfg.get("scan_axis", "allele")
                    in_ch = X_te_b.shape[1] if scan_axis == "allele" else X_te_b.shape[2]
                    sal_model = build_model("cnn1d", in_channels=in_ch, n_classes=len(classes), **mcfg)
                else:
                    sal_model = build_model("rnn", in_dim=X_te_b.shape[2], n_classes=len(classes), **mcfg)
                sal_model.load_state_dict(torch.load(ckpts[0], map_location="cpu", weights_only=True))
                sal_label = cand_name
                break

        if sal_model is not None and len(X_te_b) > 0:
            dev = resolve_device("cpu")
            # Tính trung bình saliency theo lớp dự đoán của từng mẫu
            per_class_sal = []
            for cls_idx in range(len(classes)):
                mask = test_y == cls_idx
                if mask.any():
                    per_class_sal.append(explain.saliency_1d(sal_model, X_te_b[mask], cls_idx, device=str(dev)))
            mean_sal = np.mean(per_class_sal, axis=0) if per_class_sal else explain.saliency_1d(sal_model, X_te_b, 0)
            sal_df = pd.DataFrame({"locus": loci_order, "saliency": mean_sal}).sort_values(
                "saliency", ascending=False
            )
            sal_df.to_csv(tables_dir / "saliency_1d_loci.csv", index=False)
            _plot_barh(
                sal_df["locus"],
                sal_df["saliency"],
                f"1D Gradient Saliency by Locus ({sal_label})",
                "Mean |d logit / d x|",
                figs_dir / "saliency_1d_loci.png",
                top_k=len(loci_order),
            )

    print(
        f"Hoàn tất phân tích cho {best_model_name} (seed={best_seed}): "
        f"ECE {ece_before:.4f} -> {ece_after:.4f} (T={temp:.3f})"
    )


if __name__ == "__main__":
    main()
