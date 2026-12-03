# NoC Estimation in STR DNA Mixtures (PROVEDIt) – Classical ML & Deep Learning

Dự án ước lượng số người đóng góp (**Number of Contributors – NoC**) trong hỗn hợp ADN STR theo định dạng **PROVEDIt**, so sánh 3 baseline (`MAC`, `RandomForest`, `XGBoost`) với 4 mô hình Deep Learning (`MLP`, `CNN1D`, `SeqRNN`, `HybridNet`).

## Cấu trúc
```
configs/             cấu hình (default.yaml)
data/raw/PROVEDIt/   đặt dữ liệu gốc PROVEDIt ở đây (hoặc tạo dữ liệu giả lập bằng bước 00)
data/interim/        bảng peak & metadata đã parse (peaks.parquet, meta.parquet)
data/processed/      dữ liệu đã lọc AT + chuẩn hóa + biểu diễn A (features_A.parquet) & B (matrix_B.npz)
data/splits/         file chia train/val/test và 5-fold theo nhóm genotype_set (chống data leakage)
src/noc/             mã nguồn chính (data, features, models, train, evaluate, utils)
scripts/             pipeline tuần tự 00 -> 07
benchmark/           chạy so sánh toàn bộ baseline + DL qua nhiều seed (mean ± std)
outputs/             checkpoints, logs, figures, tables
tests/               unit test và end-to-end test (pytest)
```

## Cài đặt môi trường
Môi trường `.venv` (Python 3.12) được quản lý bằng `uv`:
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```
Kích hoạt môi trường trước khi chạy (hoặc gọi trực tiếp `.venv\Scripts\python.exe`):
```powershell
.\.venv\Scripts\Activate.ps1
```

## Quy trình chạy
1. **Chuẩn bị dữ liệu**:
   - **Dữ liệu thật**: Tải bộ PROVEDIt và đặt các file CSV GeneMapper HID vào `data/raw/PROVEDIt/`.
   - **Hoặc dùng dữ liệu giả lập** để kiểm thử luồng:
     ```powershell
     python scripts/00_generate_synthetic.py
     ```
2. **Chạy pipeline tuần tự**:
   ```powershell
   python scripts/01_parse_data.py                # parse PROVEDIt -> data/interim
   python scripts/02_preprocess.py                # áp AT, loại AMEL, giữ height gốc + tạo height_norm
   python scripts/03_make_splits.py               # chia theo nhóm genotype_set + assert_no_leakage
   python scripts/04_build_features.py            # tạo biểu diễn A và B (allele_index chỉ fit trên train)
   python scripts/05_train_baselines.py           # MAC, RandomForest, XGBoost -> outputs/tables/baselines.csv
   python scripts/06_train_dl.py --model cnn1d    # mlp | cnn1d | rnn | hybrid
   python benchmark/run_benchmark.py              # chạy tất cả 7 mô hình x 5 seeds -> benchmark/results/
   python scripts/07_analyze.py                   # calibration, error analysis, permutation importance, 1D saliency
   pytest -v tests                                # chạy toàn bộ unit & e2e test
   ```
   (Hoặc dùng các lệnh tương ứng trong `Makefile`: `make synthetic`, `make parse`, `make preprocess`, `make split`, `make features`, `make baselines`, `make train MODEL=cnn1d`, `make benchmark`, `make analyze`, `make test`.)
