"""End-to-end smoke test running synthetic generation + scripts 01..07 + benchmark."""
import importlib
import sys
from pathlib import Path
import pandas as pd
import yaml


def test_full_pipeline_end_to_end(tmp_path: Path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    scripts_dir = str(root / "scripts")
    bench_dir = str(root / "benchmark")
    for p in (scripts_dir, bench_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    cfg = {
        "seed": 42,
        "seeds": [42, 43],
        "paths": {
            "raw": str(tmp_path / "data/raw/PROVEDIt"),
            "interim": str(tmp_path / "data/interim"),
            "processed": str(tmp_path / "data/processed"),
            "splits": str(tmp_path / "data/splits"),
            "outputs": str(tmp_path / "outputs"),
        },
        "data": {
            "kit": "GlobalFiler",
            "pcr_cycles": 29,
            "analytical_threshold": 50,
            "drop_locus": ["AMEL"],
            "noc_classes": [1, 2, 3, 4, 5],
            "merge_5_into_4": False,
            "rfu_norm": "log1p",
        },
        "split": {
            "group_by": "genotype_set",
            "train": 0.65,
            "val": 0.175,
            "test": 0.175,
            "n_folds": 3,
        },
        "train": {
            "batch_size": 16,
            "epochs": 4,
            "lr": 5e-3,
            "weight_decay": 1e-4,
            "early_stopping_patience": 3,
            "class_weights": True,
            "device": "cpu",
        },
        "models": {
            "mlp": {"hidden": [32, 16], "dropout": 0.1},
            "cnn1d": {"channels": [16, 32], "kernel": 3, "dropout": 0.1, "scan_axis": "allele"},
            "rnn": {"cell": "gru", "hidden": 16, "layers": 1, "bidirectional": True, "dropout": 0.1},
            "hybrid": {"channels": [16], "hidden": [16], "dropout": 0.1},
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Monkeypatch load_config and resolve across modules to use tmp_path config
    import noc.utils.io as io_mod

    orig_load = io_mod.load_config
    orig_resolve = io_mod.resolve

    def _load(path: str = "configs/default.yaml"):
        return cfg

    def _resolve(c: dict, key: str) -> Path:
        p = Path(c["paths"][key])
        if not p.is_absolute():
            p = tmp_path / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(io_mod, "load_config", _load)
    monkeypatch.setattr(io_mod, "resolve", _resolve)
    monkeypatch.setattr(io_mod, "ROOT", tmp_path)

    # 00: generate synthetic PROVEDIt CSVs
    s00 = importlib.import_module("00_generate_synthetic")
    s00.generate_dataset(Path(cfg["paths"]["raw"]), n_groups_per_noc=6, replicates_per_group=2, seed=42)

    # 01 -> 05
    for mod_name in [
        "01_parse_data",
        "02_preprocess",
        "03_make_splits",
        "04_build_features",
        "05_train_baselines",
    ]:
        mod = importlib.reload(importlib.import_module(mod_name))
        mod.main()

    assert (tmp_path / "data/processed/features_A.parquet").exists()
    assert (tmp_path / "data/processed/matrix_B.npz").exists()
    assert (tmp_path / "outputs/tables/baselines.csv").exists()

    # 06: train all 4 DL models
    s06 = importlib.reload(importlib.import_module("06_train_dl"))
    for m in ["mlp", "cnn1d", "rnn", "hybrid"]:
        res = s06.run(m, 42, cfg)
        assert 0.0 <= res["accuracy"] <= 1.0
        assert 0.0 <= res["macro_f1"] <= 1.0
        assert 0.0 <= res["ece"] <= 1.0

    # Benchmark
    (tmp_path / "benchmark/results").mkdir(parents=True, exist_ok=True)
    bench = importlib.reload(importlib.import_module("run_benchmark"))
    bench.main()
    bench_csv = tmp_path / "benchmark/results/benchmark.csv"
    summary_csv = tmp_path / "benchmark/results/benchmark_summary.csv"
    assert bench_csv.exists() and summary_csv.exists()
    bdf = pd.read_csv(bench_csv)
    assert set(bdf["model"]) >= {"mac", "rf", "xgboost", "mlp", "cnn1d", "rnn", "hybrid"}

    # 07: analyze
    s07 = importlib.reload(importlib.import_module("07_analyze"))
    s07.main()
    assert (tmp_path / "outputs/figures/reliability_before.png").exists()
    assert (tmp_path / "outputs/figures/reliability_after.png").exists()
    assert (tmp_path / "outputs/tables/calibration_summary.csv").exists()
    assert (tmp_path / "outputs/tables/confusion_focus_3v4.csv").exists()
