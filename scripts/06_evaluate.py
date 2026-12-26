"""Tổng hợp dự đoán out-of-fold thành bảng -> benchmark/results

Mỗi mô hình được so sánh cặp với MAC (và với DeepSets) trên cùng các lần bootstrap theo bộ người.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from noc.cv import PROTOCOLS
from noc.evaluate.summary import bootstrap_balanced_acc, holm, metrics, paired_p
from noc.labels_vi import MAIN, VARIANTS
from noc.utils import io


def main():
    cfg = io.load_config()
    root, out = io.resolve(cfg, "outputs") / "oof", io.ROOT / "benchmark" / "results"
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(io.resolve(cfg, "processed") / "meta.parquet").set_index("sample_id")
    for protocol in PROTOCOLS:
        oof = {m: dict(np.load(root / protocol / f"{m}.npz")) for m in ["majority", "mac_raw", *MAIN, *VARIANTS] if (root / protocol / f"{m}.npz").exists()}
        if not oof:
            continue
        rows, boots = [], {}
        for m, d in oof.items():
            groups = meta.loc[d["sample_ids"], "genotype_set"].to_numpy()
            per_rep = pd.DataFrame([metrics(p, d["y"]) for p in d["probs"]])
            boots[m] = bootstrap_balanced_acc(d["probs"], d["y"], groups, cfg["cv"]["bootstrap"], cfg["seed"])
            low, high = np.percentile(boots[m], [2.5, 97.5])
            rows.append({"model": m, "inner_score": float(d["inner_score"].mean()), **per_rep.mean().to_dict(),
                         "balanced_acc_sd_rep": per_rep["balanced_acc"].std() if len(per_rep) > 1 else np.nan, "ci_low": low, "ci_high": high,
                         "ece_mixture_raw": np.mean([metrics(p, d["y"])["ece_mixture"] for p in d["probs_raw"]]), "seconds_per_fold": float(np.mean(d["seconds"]))})
        df = pd.DataFrame(rows).set_index("model")
        for ref in ("mac", "deepsets"):
            if ref not in oof:
                continue
            for m in df.index:
                diff = boots[m] - boots[ref]
                df.loc[m, [f"diff_{ref}_low", f"diff_{ref}_high"]] = np.percentile(diff, [2.5, 97.5])
            family = [m for m in MAIN if m in oof and m != ref]
            df.loc[family, f"p_{ref}"] = [paired_p(boots[m] - boots[ref]) for m in family]
            df.loc[family, f"p_{ref}_holm"] = holm(df.loc[family, f"p_{ref}"].to_numpy())
        df.to_csv(out / f"benchmark_{protocol}.csv", float_format="%.5f")
        cols = [c for c in ("inner_score", "balanced_acc", "ci_low", "ci_high", "diff_mac_low", "diff_mac_high", "p_mac_holm", "macro_f1", "mixture_acc", "accuracy") if c in df]
        print(f"\n== {protocol}\n" + df[cols + [f"recall_{c}" for c in range(1, 6)]].round(3).to_string())


if __name__ == "__main__":
    main()
