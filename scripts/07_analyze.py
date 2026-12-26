"""Phân tích trên dự đoán out-of-fold của protocol chính (donor: tách hẳn theo người) -> outputs/tables

Phân tích sâu dành cho DeepSets (đề xuất chính, chọn từ trước), MAC và TAWSEEM, deepNoC rút gọn (SOTA đã công bố).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from noc.cv import balanced_accuracy, load_dataset
from noc.evaluate.calibration import expected_calibration_error
from noc.evaluate.summary import mean_confusion, noc_adjusted_accuracy
from noc.labels_vi import MAIN
from noc.utils import io


def degradation_group(d: str) -> str:
    return {"none": "Không"}.get(d, d.split("_")[0])


def main():
    cfg = io.load_config()
    out = io.resolve(cfg, "outputs") / "tables"
    root = io.resolve(cfg, "outputs") / "oof" / "donor"
    best = "deepsets"
    data = load_dataset(cfg)
    meta, y = data["meta"], data["y"]
    ref = pd.read_parquet(io.resolve(cfg, "processed") / "reference.parquet").set_index("sample_id").loc[meta["sample_id"]]
    oracle = np.clip(ref["mac_oracle"].to_numpy(), 1, 5) - 1
    pd.Series({"oracle_mac_balanced_acc": balanced_accuracy(y, oracle),
               **{f"oracle_mac_recall_{c+1}": (oracle[y == c] == c).mean() for c in range(5)}}).to_csv(out / "selection.csv", header=["value"])

    models = {m: np.load(root / f"{m}.npz") for m in MAIN}
    correct = {m: (d["probs"].argmax(2) == y).mean(0) for m, d in models.items()}
    for m, d in models.items():
        pd.DataFrame(mean_confusion(d["probs"], y), index=range(1, 6), columns=range(1, 6)).to_csv(out / f"confusion_{m}.csv", float_format="%.4f")

    # Độ chính xác theo từng bộ người đóng góp
    t = meta[["noc", "genotype_set", "mix_ratio"]].assign(**correct)
    t.groupby(["noc", "genotype_set"]).agg(n=("mix_ratio", "size"), mix_ratio=("mix_ratio", "first"), **{m: (m, "mean") for m in correct}).round(4).to_csv(out / "by_genotype_set.csv")

    # Yếu tố thí nghiệm: chỉ hỗn hợp, trung bình đều qua NoC 2-5 để khỏi lẫn với cơ cấu NoC
    vis = pd.cut(ref["min_donor_visible"], [-0.01, 0.5, 0.8, 0.95, 1.0], labels=["<=50%", "50-80%", "80-95%", ">95%"]).astype(str).to_numpy()
    factors = {
        "min_donor_visible": vis,
        "degradation": meta["degradation"].map(degradation_group).to_numpy(),
        "inhibitor": np.where(meta["inhibitor"] == "none", "Không", "Humic"),
        "injection_s": meta["injection_s"].astype(str).to_numpy(),
    }
    rows = []
    for name, f in factors.items():
        for scope, classes in (("2-5", [1, 2, 3, 4]), ("3-4", [2, 3])):
            sel = np.isin(y, classes)
            for level in pd.unique(f[sel]):
                acc = {m: noc_adjusted_accuracy(correct[m][sel], y[sel], f[sel], level, classes) for m in correct}
                rows.append({"factor": name, "scope": scope, "level": level, "n": acc["mac"][1], **{m: a[0] for m, a in acc.items()}})
    pd.DataFrame(rows).to_csv(out / "by_factor.csv", index=False, float_format="%.4f")

    # Calibration trước/sau temperature scaling, riêng trên hỗn hợp và theo từng lần lặp
    rows = []
    mix = y > 0
    for m in MAIN[1:]:
        for kind in ("probs_raw", "probs"):
            P = models[m][kind]
            conf = P.max(2)
            ok = P.argmax(2) == y
            rows.append({"model": m, "stage": "sau" if kind == "probs" else "trước",
                         "ece_all": np.mean([expected_calibration_error(p, y) for p in P]),
                         "ece_mixture": np.mean([expected_calibration_error(p[mix], y[mix]) for p in P]),
                         "conf_mixture": conf[:, mix].mean(), "acc_mixture": ok[:, mix].mean(),
                         "temperature": models[m]["temperature"].mean()})
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False, float_format="%.4f")

    # Dự đoán chọn lọc: chỉ trả lời khi xác suất cao nhất đủ lớn
    P = models[best]["probs"]
    rows = []
    for thr in np.arange(0.2, 1.0, 0.05):
        keep = P.max(2)[:, mix] >= thr
        ok = (P.argmax(2) == y)[:, mix]
        rows.append({"threshold": thr, "coverage": keep.mean(), "accuracy": ok[keep].mean() if keep.any() else np.nan})
    pd.DataFrame(rows).to_csv(out / "selective.csv", index=False, float_format="%.4f")

    print(f"Đã ghi bảng vào {out}")


if __name__ == "__main__":
    main()
