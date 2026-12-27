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
- Bảy phương pháp này chỉ học từ hồ sơ thật. TAWSEEM và deepNoC ở đây dùng quy trình huấn luyện chung, không phải của bài gốc.

### So với SOTA dựng lại đúng công thức của bài

| Phương pháp | Người đã gặp, 25 s | Người mới, 25 s | Người mới, mọi hồ sơ | KTC 95% |
|---|---|---|---|---|
| deepNoC chỉ học mô phỏng (mốc đối chứng) | 0,776 | 0,776 | 0,694 | 0,649–0,738 |
| deepNoC đầy đủ | 0,895 | 0,731 | 0,644 | 0,579–0,711 |
| DeepSets | 0,829 | 0,671 | 0,613 | 0,556–0,675 |
| MAC + lọc stutter | 0,590 | 0,620 | 0,596 | 0,565–0,626 |
| TAWSEEM theo bài gốc | – | 0,278 | 0,299 | 0,271–0,332 |

"Người đã gặp" là danh sách huấn luyện/kiểm thử mà tác giả deepNoC công bố; bài gốc đạt 0,907 ở đó.

- Mạng chỉ học mô phỏng hơn MAC và DeepSets có ý nghĩa thống kê. deepNoC đầy đủ cao hơn hai phương pháp này nhưng, khi
  tính mọi hồ sơ, chưa có ý nghĩa thống kê (p Holm = 0,24).
- Tinh chỉnh trên hồ sơ thật tăng điểm với người đã gặp nhưng giảm với người mới.
- TAWSEEM chỉ gần số công bố (khoảng 0,889 mỗi dòng locus) khi được cho số thứ tự hồ sơ; không có thì đạt 0,308.
- SOTA được dựng lại từ bài báo, không phải mã nguồn. Những chỗ thay thế trong deepNoC: Bảng 6.1 của báo cáo.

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
| `05b_pretrain_deepnoc` | học trước deepNoC đầy đủ trên hồ sơ mô phỏng (khoảng 80 phút) |
| `05c_tawseem_goc`, `05d_deepnoc_goc` | hai SOTA theo công thức của bài; deepNoC trên người mới mất khoảng 4 giờ |
| `05e_paper_split`, `06b_sota_compare` | các phương pháp trên danh sách của bài deepNoC, bảng so sánh và kiểm định |
| `06_evaluate`, `07_analyze`, `07b_training_curves` | bảng, kiểm định, phân tích, đường cong huấn luyện |
| `08_figures`, `09_illustrations` | biểu đồ kết quả, hình minh họa sinh học và thuật toán |

Các protocol: `donor` (tách hẳn theo người, kết quả chính), `group` (theo bộ người), `random` (theo hồ sơ), `sets2` và
`sets4` (giới hạn số bộ người khi huấn luyện). `05_run_cv` mất khoảng ba giờ trên RTX 2050 khi chạy song song.

Báo cáo và slide lấy số từ các bảng CSV (`make docs`). Nếu kết quả đổi tới mức phần chữ không còn đúng, hai script sinh
tài liệu sẽ dừng và nêu nhận định cần viết lại. Công thức dùng chung nằm ở `docs/equations.py`. Mục lục trong Word: bấm F9
để cập nhật số trang.

Hồ sơ mô phỏng chỉ dùng để học trước deepNoC đầy đủ; mọi điểm số đo trên hồ sơ thật (xem `DATA_README.md`). Thông số mô
phỏng trong `configs/globalfiler_sim/` lấy từ simDNAmixtures, giấy phép GPL >= 3. Kết quả cũ nằm ở `archive/` và không còn giá trị.
