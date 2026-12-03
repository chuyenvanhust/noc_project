# Full NoC Estimation Pipeline Implementation Plan

> **For agentic workers:** Follow TDD (write failing test -> verify RED -> minimal implementation -> verify GREEN) for every production module. Run full verification before completion claims.

**Goal:** Implement the complete NoC estimation pipeline (`01`–`07` + `benchmark`), all data/feature/model/evaluation modules, synthetic PROVEDIt data generator, and full pytest verification suite.

**Architecture:** Modular Python package under `src/noc/` consumed by sequential scripts `scripts/00`–`07` and `benchmark/run_benchmark.py`, driven by `configs/default.yaml` and executed inside a `uv`-managed Python 3.12 `.venv`.

**Tech Stack:** Python 3.12, PyTorch, scikit-learn, XGBoost, pandas, pyarrow, NumPy, Matplotlib, SHAP, PyYAML, tqdm, pytest.

## Global Constraints
- Zero data leakage: splits grouped by `genotype_set`, `allele_index` fit on `train` only, `StandardScaler` fit on `train` only, no metadata columns in model features.
- Preserve both raw `height` and normalized `height_norm` in `data/processed/peaks.parquet`.
- All random seeds controlled by `noc.utils.seed.set_seed`.
- Maintain existing `Makefile` targets and `configs/default.yaml` structure.

---

### Task 1: Python Environment Setup (`.venv` via `uv`)
- Update `requirements.txt` to include `pyarrow` (required by `DataFrame.to_parquet`/`read_parquet`) and update `.gitignore` to ignore `.venv/`.
- Create `.venv` with Python 3.12 via `uv venv --python 3.12 .venv` and install all dependencies via `uv pip install -r requirements.txt`.
- Verify all imports (`numpy`, `pandas`, `pyarrow`, `sklearn`, `xgboost`, `torch`, `yaml`, `matplotlib`, `tqdm`, `shap`, `pytest`).

### Task 2: Data Layer (`src/noc/data/`) — TDD
- **Tests:** `tests/test_data.py` + unskip `tests/test_splits.py`
- **Production files:**
  - `src/noc/data/labels.py` (`parse_filename`)
  - `src/noc/data/parse_provedit.py` (`read_one_file`, `parse_all`)
  - `src/noc/data/preprocess.py` (`apply_threshold`, `drop_loci`, `normalize_height`, `filter_samples`)
  - `src/noc/data/splits.py` (`make_group_split`, `make_group_kfold`, `assert_no_leakage`)
  - `src/noc/data/dataset.py` (`NoCDataset`, `class_weights`)

### Task 3: Feature Engineering (`src/noc/features/`) — TDD
- **Tests:** `tests/test_features.py`
- **Production files:**
  - `src/noc/features/handcrafted.py` (`build_features`)
  - `src/noc/features/matrix.py` (`build_allele_index`, `build_matrices`)

### Task 4: Models & Training (`src/noc/models/`, `src/noc/train.py`) — TDD
- **Tests:** unskip `tests/test_mac.py` + `tests/test_models.py` + `tests/test_train.py`
- **Production files:**
  - `src/noc/models/mac.py` (`predict_mac`)
  - `src/noc/models/sklearn_baselines.py` (`build_random_forest`, `build_xgboost`)
  - `src/noc/models/mlp.py` (`MLP`)
  - `src/noc/models/cnn1d.py` (`CNN1D`)
  - `src/noc/models/rnn.py` (`SeqRNN`)
  - `src/noc/models/hybrid.py` (`HybridNet`)
  - `src/noc/train.py` (`resolve_device`, `train_model`, `predict_logits`, `predict_proba`)

### Task 5: Evaluation & Explainability (`src/noc/evaluate/`) — TDD
- **Tests:** `tests/test_evaluate.py`
- **Production files:**
  - `src/noc/evaluate/calibration.py` (`apply_temperature`, `fit_temperature`, `plot_reliability`)
  - `src/noc/evaluate/error_analysis.py` (`error_by_factor`, `confusion_focus`)
  - `src/noc/evaluate/explain.py` (`permutation_importance_features`, `saliency_1d`)

### Task 6: Pipeline Scripts, Benchmark & Synthetic PROVEDIt Generator
- **Tests:** `tests/test_pipeline_e2e.py`
- **Files:**
  - `scripts/00_generate_synthetic.py`
  - `scripts/01_parse_data.py` .. `scripts/07_analyze.py`
  - `benchmark/run_benchmark.py`
  - `configs/default.yaml` & `Makefile` (minor compatibility updates if needed)

### Task 7: End-to-End Verification
- Run full `pytest -v tests` (all green, 0 skipped, 0 failed).
- Run complete pipeline `00` -> `01` -> `02` -> `03` -> `04` -> `05` -> `06` (all 4 DL models) -> `benchmark` -> `07` on synthetic PROVEDIt data and verify generated files, tables, figures, and metrics.
