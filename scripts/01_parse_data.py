"""Parse PROVEDIt thô -> data/interim/peaks.parquet, meta.parquet"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.utils import io
from noc.data.parse_provedit import parse_all


def main():
    cfg = io.load_config()
    raw, interim = io.resolve(cfg, "raw"), io.resolve(cfg, "interim")
    peaks, meta = parse_all(raw, cfg["data"]["kit"])
    peaks.to_parquet(interim / "peaks.parquet", index=False)
    meta.to_parquet(interim / "meta.parquet", index=False)
    print(f"Đã parse {len(meta)} mẫu, {len(peaks)} peaks.")
    print("Phân bố NoC:\n", meta["noc"].value_counts().sort_index())


if __name__ == "__main__":
    main()
