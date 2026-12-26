"""Bảo đảm pipeline chỉ chạy trên dữ liệu PROVEDIt thật.

Mỗi file CSV trong thư mục raw phải có tên và SHA-256 khớp với manifest lập từ gói tải chính thức.
File lạ (dữ liệu giả lập, file bị sửa) làm pipeline dừng ngay.
"""
import hashlib
import json
from pathlib import Path


class ProvenanceError(RuntimeError):
    """Dữ liệu thô không khớp với bản PROVEDIt chính thức."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(raw_dir: Path) -> dict[str, str]:
    raw_dir = Path(raw_dir)
    return {p.relative_to(raw_dir).as_posix(): sha256_file(p) for p in sorted(raw_dir.rglob("*.csv"))}


def verify_raw(raw_dir: Path, manifest: dict[str, str]) -> None:
    """Dừng nếu thiếu file, thừa file hoặc nội dung khác manifest."""
    if not manifest:
        raise ProvenanceError("Manifest rỗng, không thể xác thực dữ liệu.")
    found = build_manifest(raw_dir)
    extra = sorted(set(found) - set(manifest))
    missing = sorted(set(manifest) - set(found))
    changed = sorted(k for k in set(found) & set(manifest) if found[k] != manifest[k])
    if extra or missing or changed:
        raise ProvenanceError(
            f"Dữ liệu trong {raw_dir} không phải bản PROVEDIt gốc. "
            f"File lạ: {extra}; thiếu: {missing}; nội dung khác: {changed}. "
            "Chạy lại scripts/00_download_data.py."
        )


def load_manifest(path: Path) -> dict[str, str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
