from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[3]

# Console Windows dùng cp125x: in tiếng Việt khi chuyển hướng ra file sẽ gây UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def load_config(path: str = "configs/default.yaml") -> dict:
    # Khai báo UTF-8 rõ ràng: trên Windows mặc định là cp125x và không đọc được tiếng Việt.
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(cfg: dict, key: str) -> Path:
    """Trả về đường dẫn tuyệt đối cho cfg['paths'][key]."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
