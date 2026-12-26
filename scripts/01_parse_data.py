"""Đọc PROVEDIt thật -> data/interim. Dừng nếu file thô không khớp manifest SHA-256."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.data.parse_provedit import parse_all
from noc.data.provenance import load_manifest, verify_raw
from noc.utils import io


def main():
    cfg = io.load_config()
    raw, interim = io.ROOT / cfg["paths"]["raw"], io.resolve(cfg, "interim")
    manifest = load_manifest(io.ROOT / cfg["source"]["manifest"])
    verify_raw(raw, manifest)
    peaks, meta = parse_all(raw, cfg["data"]["kit"])
    meta["injection_s"] = meta["sample_id"].str.extract(r"(\d+)\s*sec", expand=False).astype(int)
    peaks.to_parquet(interim / "peaks.parquet", index=False)
    meta.to_parquet(interim / "meta.parquet", index=False)
    (interim / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Đã parse {len(meta)} hồ sơ, {len(peaks)} đỉnh từ {len(manifest)} file đã xác thực.")
    print(meta["noc"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
