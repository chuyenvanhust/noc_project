"""Bảng so sánh với SOTA dùng bảng đỉnh -> benchmark/results/sota.csv

Mỗi phương pháp có hai điểm: trên danh sách train/test của bài deepNoC (người cũ) và trên người hoàn toàn mới (protocol donor).
Hai SOTA dựng lại được kiểm định cặp với MAC và DeepSets bằng bootstrap theo bộ người; Holm trên cả bốn phép so sánh. Mốc đối chứng "chỉ học mô phỏng" là phân tích bổ sung, hiệu chỉnh riêng.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.evaluate.summary import bootstrap_balanced_acc, holm, metrics, paired_p
from noc.labels_vi import MAIN, SOTA
from noc.utils import io


def main():
    cfg = io.load_config()
    root = io.resolve(cfg, "outputs") / "oof"
    meta = pd.read_parquet(io.resolve(cfg, "processed") / "meta.parquet").set_index("sample_id")
    rows, boots = {}, {}
    for m in [*MAIN, "tree", *SOTA, "deepnoc_sim"]:
        row = {}
        paper = root / "deepnoc_paper" / f"{m}.npz"
        if paper.exists():
            d = np.load(paper)
            s = pd.DataFrame([metrics(p, d["y"]) for p in d["probs"]])
            row.update(paper_ba=s["balanced_acc"].mean(), paper_sd=s["balanced_acc"].std(), **{f"paper_recall_{k}": s[f"recall_{k}"].mean() for k in range(1, 6)})
        d = np.load(root / "donor" / f"{m}.npz")
        info = meta.loc[d["sample_ids"]]
        for tag, sel in (("new", np.ones(len(info), bool)), ("new25", info["injection_s"].to_numpy() == 25)):
            p, y, g = d["probs"][:, sel], d["y"][sel], info["genotype_set"].to_numpy()[sel]
            s = pd.DataFrame([metrics(q, y) for q in p]).mean()
            boots[m, tag] = bootstrap_balanced_acc(p, y, g, cfg["cv"]["bootstrap"], cfg["seed"])
            row[f"{tag}_ba"], row[f"{tag}_mixture"] = s["balanced_acc"], s["mixture_acc"]
            row[f"{tag}_low"], row[f"{tag}_high"] = np.percentile(boots[m, tag], [2.5, 97.5])
            row.update({f"{tag}_recall_{k}": s[f"recall_{k}"] for k in range(1, 6)})
        rows[m] = row
    df = pd.DataFrame(rows).T
    df.index.name = "model"
    for tag in ("new", "new25"):
        # Nhóm sau là phân tích bổ sung: mốc chỉ học mô phỏng được thêm sau khi đã chạy thử, nên hiệu chỉnh Holm riêng.
        for pairs in ([(m, ref) for m in SOTA for ref in ("mac", "deepsets")], [("deepnoc_sim", ref) for ref in ("mac", "deepsets", "deepnoc_goc")]):
            diff = [boots[m, tag] - boots[ref, tag] for m, ref in pairs]
            for (m, ref), d, p in zip(pairs, diff, holm(np.array([paired_p(d) for d in diff]))):
                df.loc[m, [f"{tag}_{ref}_low", f"{tag}_{ref}_high", f"{tag}_{ref}_p"]] = [*np.percentile(d, [2.5, 97.5]), p]
    df.to_csv(io.ROOT / "benchmark" / "results" / "sota.csv", float_format="%.5f")
    print(df[["paper_ba", "paper_sd", "new_ba", "new_low", "new_high", "new25_ba", "new25_low", "new25_high"]].astype(float).round(3).to_string())
    print(df.loc[[*SOTA, "deepnoc_sim"]].filter(regex="mac_|deepsets_|goc_").T.astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
