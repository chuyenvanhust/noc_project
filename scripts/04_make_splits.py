"""Tạo và kiểm tra các bảng fold cho từng protocol -> data/splits/folds_<protocol>.csv"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.cv import PROTOCOLS, load_dataset, make_folds
from noc.utils import io


def main():
    cfg = io.load_config()
    out = io.resolve(cfg, "splits")
    data = load_dataset(cfg)
    for name in PROTOCOLS:
        folds = make_folds(cfg, data, name)
        folds.to_csv(out / f"folds_{name}.csv", index=False)
        m = data["meta"].assign(fold=folds["rep0"])
        print(f"\n{name}: {len(m)} hồ sơ; số genotype_set trong fold test (rep0)")
        print(m.groupby(["fold", "noc"])["genotype_set"].nunique().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
