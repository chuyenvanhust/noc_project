# Design Spec: Full NoC Estimation Pipeline (PROVEDIt)

**Date:** 2026-11-26
**Project:** `noc_project` — Number of Contributors (NoC) Estimation in STR DNA Mixtures using Classical ML & Deep Learning

## 1. Goal & Scope
Implement the complete, end-to-end NoC estimation pipeline on the PROVEDIt STR DNA mixture format:
- All 7 sequential pipeline scripts (`01_parse_data.py` through `07_analyze.py`) plus multi-seed `benchmark/run_benchmark.py`.
- Both feature representations: Representation A (handcrafted tabular vector) and Representation B (structured `locus x allele` matrix).
- All 3 baselines (`MAC`, `RandomForest`, `XGBoost`) and all 4 PyTorch DL architectures (`MLP`, `CNN1D`, `SeqRNN`, `HybridNet`).
- Probability calibration (ECE, Temperature Scaling, Reliability Diagram), biological-factor error analysis, and explainability (Permutation Importance on A, 1D Gradient Saliency on B).
- A realistic synthetic PROVEDIt GlobalFiler CSV generator (`scripts/00_generate_synthetic.py`) and comprehensive `pytest` suite to verify the full pipeline end-to-end without requiring real PROVEDIt raw files to be pre-downloaded.
- Isolated Python 3.12 virtual environment (`.venv`) managed via `uv`, installing `requirements.txt` plus `pyarrow` for Parquet support.

## 2. Global Constraints
- **Zero Data Leakage**:
  - Group-aware splits (`train`/`val`/`test` 70/15/15 and 5-fold CV) strictly grouped by `genotype_set` (sorted unique contributor IDs) and verified via `assert_no_leakage`.
  - Representation B's `allele_index` is built exclusively from `train` samples (using `data/splits/split.csv` when available) so test-only alleles never leak into model dimensions.
  - Representation A's `StandardScaler` is fit exclusively on `train` samples inside training/benchmark scripts.
  - Metadata columns (`template_ng`, `degradation`, `inhibitor`, `mix_ratio`, `kit`, `cycles`, `genotype_set`) are NEVER used as model features — only for error analysis and grouping.
- **Preserve Raw & Normalized RFU**: `preprocess.normalize_height` retains raw `height` (for absolute RFU, PHR, degradation slope, and stutter features) while adding `height_norm` (`log1p`, `total`, or `none`) for Representation B.
- **Reproducibility**: All random number generators (`random`, `numpy`, `torch`, sklearn/xgboost `random_state`) seeded through `noc.utils.seed.set_seed`.
- **Compatibility**: Keep existing public module layout, config schema in `configs/default.yaml`, and `Makefile` entry points intact.

## 3. Architecture & Module Specifications

### 3.1 Data Layer (`src/noc/data/`)
1. `labels.py`:
   - `parse_filename(filename: str) -> dict` returning keys: `noc` (int), `kit` (str), `cycles` (int), `template_ng` (float), `degradation` (str), `inhibitor` (str), `mix_ratio` (str), `genotype_set` (str).
   - Supports PROVEDIt single-source (`RD14-0003-21d1x-0.5GF-Q0.8_002.20sec.hid`) and mixture (`A02_RD14-0003-31_32-1;2-M1a-0.5GF-Q0.8_01.5sec.hid`) conventions, optional plate well prefix (`A01_`, `B12 `), and extensions (`.hid`, `.fsa`, `.csv`).
   - Kit mapping: `GF -> GlobalFiler` (default 29 cycles), `IP -> IdentifilerPlus` (28), `PP16/PP16HS -> PowerPlex16HS` (32), `PP6c -> PowerPlexFusion6C` (29).
   - Donor IDs split by `_` define `noc` and sorted canonical `genotype_set`.
   - Degradation codes: DNase `a` (control/`none`), `b..e` (`DNase_b`..`DNase_e`), UV (`U\d+`), Sonication (`S\d+`), Fragmentase (`F\d+` or `-\d+` after extract token), else `none`.
   - Inhibitor codes: Humic acid (`I\d+` -> `Humic_<n>`), else `none`.
2. `parse_provedit.py`:
   - `read_one_file(path: Path) -> pd.DataFrame`: Reads GeneMapper HID CSV (both wide `Allele 1..N`, `Size 1..N`, `Height 1..N` and long `Sample File/Marker/Allele/Size/Height` layouts). Drops empty alleles, `OL` (out-of-ladder), non-numeric/non-positive heights, and standardizes columns to `PEAK_COLUMNS = ["sample_id", "locus", "allele", "height", "size_bp", "dye"]`.
   - `parse_all(raw_dir: Path, kit: str) -> tuple[pd.DataFrame, pd.DataFrame]`: Recursively scans CSV files under `raw_dir`, parses filenames/sample IDs via `labels.parse_filename`, filters to requested `kit` (case-insensitive; `"all"` disables filter), and returns `(peaks_df[PEAK_COLUMNS], meta_df[META_COLUMNS])`.
3. `preprocess.py`:
   - `apply_threshold(peaks, at)` filters `height >= at`.
   - `drop_loci(peaks, loci)` drops loci matching case-insensitively (`AMEL`, `Amelogenin`, etc.).
   - `filter_samples(meta, noc_classes, merge_5_into_4)` merges `noc >= 4` into `4` when `merge_5_into_4=True`, then keeps rows where `noc` is in `noc_classes`.
   - `normalize_height(peaks, mode)` keeps `height` untouched and adds `height_norm`: `np.log1p(height)` for `"log1p"`, `height / sample_total_height` for `"total"`, or `height.astype(float)` for `"none"`.
4. `splits.py`:
   - `make_group_split(meta, group_col, ratios=(0.70, 0.15, 0.15), seed=42) -> pd.DataFrame`: Returns `[sample_id, split]` (`train`/`val`/`test`) using `StratifiedGroupKFold` / group-stratified assignment so no `genotype_set` crosses splits while preserving `noc` distribution.
   - `make_group_kfold(meta, group_col, n_folds=5, seed=42) -> pd.DataFrame`: Returns `[sample_id, fold]` via `StratifiedGroupKFold`.
   - `assert_no_leakage(meta, split_df, group_col) -> None`: Raises `AssertionError` if any group appears in more than one split.
5. `dataset.py`:
   - `NoCDataset(X, y, X_aux=None)`: Supports tabular `A` (`float32`), matrix `B` (`float32`), and dual `(B, A)` for `HybridNet`; returns `(x, y)` or `((x_matrix, x_feat), y)` with `y` as `torch.long`.
   - `class_weights(y, n_classes) -> np.ndarray`: Inverse class frequency weights `N / (n_present * count_c)` (1.0 for absent classes), normalized to mean 1.0.

### 3.2 Feature Engineering (`src/noc/features/`)
1. `handcrafted.py`:
   - `build_features(peaks, meta, loci_order=None) -> pd.DataFrame`: Indexed by `sample_id`, sorted deterministically. Features computed strictly from `peaks`:
     - Per-locus allele counts `n_alleles_<locus>` for all loci.
     - Aggregate allele counts: `max_alleles`, `mean_alleles`, `std_alleles`, `mac` (`ceil(max_alleles / 2)`), `n_loci_ge3`, `n_loci_ge4`, `n_loci_ge5`, `n_loci_ge6`, `n_loci_dropout` (loci with 0 or 1 allele).
     - Raw RFU stats: `total_peaks`, `total_rfu`, `mean_rfu`, `std_rfu`, `median_rfu`, `min_rfu`, `max_rfu`.
     - Peak Height Ratio (PHR) within multi-peak loci: `phr_mean`, `phr_std`, `phr_median`, `phr_min` (ratio of smaller to larger peak height for adjacent sorted heights within each locus, plus min/max ratio per locus `phr_locus_minmax_mean`).
     - Degradation slope: OLS slope of `log1p(height)` vs `size_bp` per sample (`degradation_slope`, 0.0 if < 2 peaks or zero variance).
     - Stutter proxy: count and fraction of peaks at `allele_main - 1.0` with `height < 0.25 * height_main` (`stutter_count`, `stutter_ratio`).
2. `matrix.py`:
   - `build_allele_index(peaks, loci_order=None) -> dict[str, list[str]]`: Computes sorted allele vocabulary per locus (numeric sort when parseable as float, else lexicographic), ordering loci by `(dye, median_size_bp, locus)` when `loci_order` is None.
   - `build_matrices(peaks, allele_index, loci_order, sample_ids=None, value_col="height_norm") -> tuple[np.ndarray, list[str]]`: Builds `float32` tensor `X` of shape `(N, n_loci, max_alleles)` aligned to `sample_ids`. Unseen alleles outside `allele_index` are safely ignored.

### 3.3 Models & Training (`src/noc/models/`, `src/noc/train.py`)
1. `mac.py`: `predict_mac(allele_counts_per_locus, max_noc=None) -> int`: `math.ceil(max(counts) / 2)` (returns 1 if empty/zero; clamps to `max_noc` if provided).
2. `sklearn_baselines.py`:
   - `build_random_forest(**kw)` -> `RandomForestClassifier(class_weight="balanced", n_jobs=-1, ...)`.
   - `build_xgboost(**kw)` -> `XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", ...)`.
3. `mlp.py`: `MLP(in_dim, n_classes, hidden=(256, 128), dropout=0.3)` -> `[Linear -> BatchNorm1d -> ReLU -> Dropout]` blocks + final `Linear`.
4. `cnn1d.py`: `CNN1D(in_channels, n_classes, channels=(32, 64, 128), kernel=3, dropout=0.3, scan_axis="allele")`:
   - `scan_axis="allele"`: input `(N, n_loci, n_alleles)` with `in_channels = n_loci`, conv along alleles.
   - `scan_axis="locus"`: transposes to `(N, n_alleles, n_loci)` with `in_channels = n_alleles`, conv along loci.
   - Adaptive `MaxPool1d` only when length >= 2, followed by `AdaptiveAvgPool1d(1) -> Flatten -> Dropout -> Linear`.
5. `rnn.py`: `SeqRNN(in_dim, n_classes, cell="gru", hidden=128, layers=2, bidirectional=True, dropout=0.3, pool="attention")`:
   - GRU/LSTM over locus sequence `(N, n_loci, n_alleles)` + learnable attention pooling (or mean/last) -> `Dropout -> Linear`.
6. `hybrid.py`: `HybridNet(feat_dim, in_channels, n_classes, channels=(32, 64), kernel=3, hidden=(128,), dropout=0.3, scan_axis="allele")`:
   - Parallel CNN encoder on matrix B + MLP encoder on vector A -> concat -> `Dropout -> Linear`.
7. `train.py`:
   - `resolve_device(device_cfg)` (`auto` -> `cuda` if available else `cpu`).
   - `train_model(model, train_loader, val_loader, cfg, class_weights=None, ckpt_path=None) -> dict`: CrossEntropyLoss with optional class weights, Adam optimizer (`lr`, `weight_decay`), `ReduceLROnPlateau`, early stopping on `val_macro_f1` (tie-broken by `val_loss`), restores and saves best `state_dict` to `ckpt_path`, returns history `{train_loss, val_loss, val_macro_f1, best_epoch}`.
   - `predict_logits(model, loader, device="cpu") -> np.ndarray` and `predict_proba(model, loader, device="cpu") -> np.ndarray` supporting both single-tensor and tuple `(x_matrix, x_feat)` inputs.

### 3.4 Evaluation & Explainability (`src/noc/evaluate/`)
1. `calibration.py`:
   - Keep `expected_calibration_error(probs, y_true, n_bins=15)`.
   - `apply_temperature(logits, temperature) -> np.ndarray` (numerically stable softmax of `logits / T`).
   - `fit_temperature(logits, y_val) -> float`: PyTorch LBFGS optimizing `log_T` (bounded `T in [0.05, 10.0]`) to minimize NLL on validation logits.
   - `plot_reliability(probs, y_true, path, n_bins=10, title=None)`: Saves calibration reliability diagram PNG (`Agg` backend).
2. `error_analysis.py`:
   - `error_by_factor(meta, y_true, y_pred, factor) -> pd.DataFrame`: Computes `n_samples`, `accuracy`, `error_rate` per group; auto-bins numeric `template_ng` into forensic bins (`<=0.05`, `0.05-0.125`, `0.125-0.25`, `0.25-0.5`, `>0.5` ng).
   - `confusion_focus(y_true, y_pred, a=3, b=4) -> dict`: Returns exact counts (`a_as_a`, `a_as_b`, `b_as_a`, `b_as_b`, `pair_accuracy`, `confusion_rate`).
3. `explain.py`:
   - `permutation_importance_features(model, X, y, feature_names, n_repeats=5, seed=42, device="cpu") -> pd.DataFrame`: Drops in macro-F1 when permuting each feature column (supports both sklearn `predict` and PyTorch `nn.Module`).
   - `saliency_1d(model, x, target_class, device="cpu") -> np.ndarray`: Input-gradient saliency `|d(logit[target_class])/dx|` aggregated per locus (shape `(n_loci,)`).

### 3.5 Pipeline Scripts, Benchmark & Synthetic Data
- `scripts/00_generate_synthetic.py`: Generates realistic PROVEDIt-compatible GlobalFiler GeneMapper HID CSV files (21 autosomal STR loci + AMEL, 5 dye channels, NoC 1..5, distinct `genotype_set` groups, varying `template_ng`, `degradation`, `inhibitor`, `mix_ratio`, stutter peaks, dropout, and `OL` artifacts) into `data/raw/PROVEDIt/`.
- `scripts/01_parse_data.py` .. `04_build_features.py`: Wired cleanly; `04_build_features.py` reads `data/splits/split.csv` if present so `build_allele_index` runs only on `train` peaks (zero leakage).
- `scripts/05_train_baselines.py`: Evaluates MAC, tunes & evaluates RF and XGBoost on `train`/`val`/`test`, writes `outputs/tables/baselines.csv` and saves test predictions.
- `scripts/06_train_dl.py`: `run(model_name, seed, cfg)` loads data by representation (`A`, `B`, or `A+B`), fits `StandardScaler` on `train` only, trains model, saves checkpoint `outputs/checkpoints/{model_name}_seed{seed}.pt` and predictions `outputs/logs/{model_name}_seed{seed}_preds.npz` (containing `val_logits`, `val_y`, `test_logits`, `test_probs`, `test_y`, `test_sample_ids`), returns metrics dict (`accuracy`, `macro_f1`, `ece`, `train_time_s`, `infer_time_ms`, `n_params`, `per_class_acc`, `confusion_matrix`).
- `benchmark/run_benchmark.py`: Runs `BASELINES` (`mac`, `rf`, `xgboost`) + `MODELS` (`mlp`, `cnn1d`, `rnn`, `hybrid`) across `cfg["seeds"]`, outputs `benchmark/results/benchmark.csv` and `benchmark/results/benchmark_summary.csv` (mean & std).
- `scripts/07_analyze.py`: Loads best model's saved predictions, fits Temperature Scaling on `val`, saves pre/post calibration reliability diagrams (`outputs/figures/`), error analysis tables by `template_ng`/`degradation`/`inhibitor`/`mix_ratio`/`noc`, `confusion_focus(3, 4)`, permutation importance (for MLP/RF/XGB), and 1D saliency (for CNN1D/RNN).

## 4. Verification Strategy
- Unskip and expand `tests/test_mac.py` and `tests/test_splits.py`.
- Add unit tests for `labels`, `parse_provedit`, `preprocess`, `features` (A & B + leakage check), `models` (all 4 DL + sklearn baselines), `train`, and `evaluate` (calibration, error analysis, explain).
- Add an end-to-end smoke test verifying scripts `00` -> `07` + `benchmark` run cleanly on synthetic PROVEDIt data and produce all expected artifacts.
