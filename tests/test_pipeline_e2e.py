"""Chạy trọn 01 -> 06 trên dữ liệu đồ chơi trong thư mục tạm."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from noc.data.provenance import ProvenanceError, build_manifest
from noc.utils import io as io_mod
from synthetic_fixture import generate_dataset


def test_pipeline_end_to_end(tmp_path: Path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    raw = tmp_path / "raw"
    generate_dataset(raw, n_groups_per_noc=6, replicates_per_group=4, seed=1)
    (tmp_path / "manifest.json").write_text(json.dumps(build_manifest(raw)))

    cfg = io_mod.load_config()
    cfg["paths"] = {k: str(tmp_path / k) for k in cfg["paths"]}
    cfg["source"].update(manifest=str(tmp_path / "manifest.json"), known_genotypes="genotypes.xlsx")
    cfg["cv"].update(n_folds=2, n_repeats=2, inner_folds=2, bootstrap=50)
    cfg["train"].update(epochs=2, samples_per_epoch=64, batch_size=32, device="cpu")
    monkeypatch.setattr(io_mod, "load_config", lambda *a: cfg)
    monkeypatch.setattr(io_mod, "ROOT", tmp_path)
    (tmp_path / "benchmark" / "results").mkdir(parents=True)

    run = lambda name: importlib.import_module(name).main()
    for step in ("01_parse_data", "02_preprocess", "03_build_features"):
        run(step)

    from noc.cv import run_cv
    for model, protocol in (("majority", "group"), ("mac", "group"), ("lda", "group"), ("deepsets", "group"), ("tawseem", "group"),
                            ("deepnoc", "group"), ("mac", "donor"), ("lda", "donor"), ("lda", "sets2")):
        d = np.load(run_cv(model, protocol, cfg))
        assert d["probs"].shape == (2, len(d["y"]), 5)
        assert np.allclose(d["probs"].sum(2), 1, atol=1e-4)  # mọi hồ sơ đều có dự đoán out-of-fold
    run("06_evaluate")
    table = pd.read_csv(tmp_path / "benchmark" / "results" / "benchmark_group.csv").set_index("model")
    assert table.loc["majority", "balanced_acc"] == pytest.approx(0.2)
    assert table.loc["deepsets", "diff_deepsets_low"] == 0 and table["p_mac_holm"].dropna().between(0, 1).all()
    assert (tmp_path / "benchmark" / "results" / "benchmark_donor.csv").exists()

    # Thêm một file lạ: pipeline phải dừng ở bước đọc dữ liệu
    (raw / "extra.csv").write_text("a\n1\n")
    with pytest.raises(ProvenanceError):
        run("01_parse_data")
