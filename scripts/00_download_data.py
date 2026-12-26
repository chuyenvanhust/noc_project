"""Tải PROVEDIt (CSV đã lọc) từ Rutgers LFTDI, kiểm tra SHA-256 rồi giải nén vào data/raw."""
import pathlib
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.data.provenance import load_manifest, sha256_file, verify_raw
from noc.utils import io


def main():
    cfg = io.load_config()
    src = cfg["source"]
    archive = io.ROOT / src["archive"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Đang tải {src['url']}")
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(src["url"], tmp)
        tmp.replace(archive)
    digest = sha256_file(archive)
    if digest != src["sha256"]:
        raise SystemExit(f"SHA-256 không khớp: {digest}. Xóa {archive} rồi tải lại.")

    target = (io.ROOT / "data" / "raw").resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if not (target / info.filename).resolve().is_relative_to(target):
                raise SystemExit(f"Đường dẫn không an toàn trong zip: {info.filename}")
        z.extractall(target)
    raw = io.ROOT / cfg["paths"]["raw"]
    verify_raw(raw, load_manifest(io.ROOT / src["manifest"]))
    print(f"Đã xác thực dữ liệu PROVEDIt gốc tại {raw}")


if __name__ == "__main__":
    main()
