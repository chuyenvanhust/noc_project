# Dữ liệu

Nguồn duy nhất: **PROVEDIt 1–5 Person CSVs Filtered** của LFTDI, Rutgers University–Camden
(https://lftdi.camden.rutgers.edu/provedit/files/). Dự án dùng phần GlobalFiler 29 chu kỳ, máy ABI 3500.

```
python scripts/00_download_data.py
```

Script tải file zip, đối chiếu SHA-256 trong `configs/default.yaml`, giải nén vào `data/raw/`, rồi đối chiếu
từng CSV với `configs/provedit_manifest.json`. Bước 01 kiểm tra lại manifest mỗi lần chạy: thừa, thiếu hoặc
khác một file là dừng.

**Không dùng dữ liệu giả lập.** Bộ sinh dữ liệu đồ chơi nằm ở `tests/synthetic_fixture.py`, chỉ ghi vào thư mục
tạm của pytest và từ chối ghi vào trong kho mã.

| Thư mục | Nội dung (không commit) |
|---|---|
| `data/raw/` | file gốc từ LFTDI |
| `data/interim/` | bảng đỉnh và metadata đã parse |
| `data/processed/` | sau ngưỡng 50 RFU, gắn cờ stutter, các biểu diễn đầu vào, bảng đối chiếu kiểu gen |
| `data/splits/` | các fold của từng protocol |

Bảng kiểu gen đã biết (`PROVEDIt_RD14-0003 GF Known Genotypes.xlsx`) dùng để kiểm tra bộ lọc, làm mốc tham
chiếu, và làm nhãn phụ khi huấn luyện deepNoC rút gọn. Nó không bao giờ là đặc trưng đầu vào.

Khi dùng dữ liệu, trích dẫn: Alfonse et al., *Forensic Science International: Genetics* 32 (2018) 62–70,
https://doi.org/10.1016/j.fsigen.2017.10.006
