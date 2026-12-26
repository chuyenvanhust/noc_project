# Ước lượng số người đóng góp (NoC) trong hỗn hợp ADN STR bằng học sâu

Dự đoán số người (1–5) có ADN trong một hồ sơ STR, trên dữ liệu thật PROVEDIt GlobalFiler. Bảy phương pháp được so sánh
trên **những người mô hình chưa từng gặp**: quy tắc MAC, học máy (LDA, Random Forest) và học sâu (CNN1D, TAWSEEM, deepNoC
rút gọn, DeepSets).

## Kết quả

Balanced accuracy; đoán bừa được 0,200. Kết quả chính là cột "Tách hẳn theo người".

| Phương pháp | Tách hẳn theo người | KTC 95% | Theo bộ người | Ngẫu nhiên theo hồ sơ |
|---|---|---|---|---|
| DeepSets | 0,613 | 0,556–0,675 | 0,662 | 0,845 |
| LDA | 0,603 | 0,532–0,683 | 0,595 | 0,813 |
| MAC + lọc stutter | 0,596 | 0,565–0,626 | 0,596 | 0,596 |
| Random Forest | 0,591 | 0,526–0,672 | 0,567 | 0,864 |
| TAWSEEM | 0,582 | 0,537–0,634 | 0,589 | 0,652 |
| deepNoC rút gọn | 0,519 | 0,474–0,565 | 0,472 | 0,895 |
| CNN1D | 0,352 | 0,311–0,394 | 0,246 | 0,957 |

- DeepSets có điểm cao nhất, nhưng chênh lệch với MAC có KTC 95% từ −0,050 đến 0,089: chưa thể nói DeepSets hơn MAC.
- CNN1D đứng đầu khi chia ngẫu nhiên và đứng cuối trên người mới. Cột cuối chỉ để cho thấy mức lạc quan, không dùng làm kết quả.
- Phần hỗn hợp chỉ có 30 bộ người, nên các khoảng tin cậy rộng.
- TAWSEEM và deepNoC được dựng lại theo bài báo. deepNoC là bản rút gọn, không học trước trên hồ sơ mô phỏng, nên điểm ở
  đây không đại diện cho công cụ gốc.

Bảng đầy đủ: `benchmark/results/`. Báo cáo: `docs/Bao_cao_NoC_PROVEDIt.docx`. Slide: `slide/Slide_NoC_PROVEDIt.tex`.

## Chạy lại

```
pip install -r requirements.txt
make all        # hoặc chạy lần lượt scripts/00 -> 09
make test
```

| Bước | Việc |
|---|---|
| `00_download_data` | tải PROVEDIt, kiểm tra SHA-256 |
| `01_parse_data`, `02_preprocess` | đọc bảng đỉnh, ngưỡng 50 RFU, gắn cờ stutter |
| `03_build_features`, `04_make_splits` | các biểu diễn đầu vào, các fold |
| `05_run_cv` | nested CV, chọn `--protocol` và `--models` |
| `06_evaluate`, `07_analyze`, `07b_training_curves` | bảng, kiểm định, phân tích, đường cong huấn luyện |
| `08_figures`, `09_illustrations` | biểu đồ kết quả, hình minh họa sinh học và thuật toán |

Các protocol: `donor` (tách hẳn theo người, kết quả chính), `group` (theo bộ người), `random` (theo hồ sơ), `sets2` và
`sets4` (giới hạn số bộ người khi huấn luyện). `05_run_cv` mất khoảng ba giờ trên RTX 2050 khi chạy song song.

Báo cáo và slide lấy số từ các bảng CSV (`make docs`). Nếu kết quả đổi tới mức phần chữ không còn đúng, hai script sinh
tài liệu sẽ dừng và nêu nhận định cần viết lại. Công thức dùng chung nằm ở `docs/equations.py`. Mục lục trong Word: bấm F9
để cập nhật số trang.

Dữ liệu và cách chặn dữ liệu giả lập: xem `DATA_README.md`. Kết quả cũ nằm ở `archive/` và không còn giá trị.
