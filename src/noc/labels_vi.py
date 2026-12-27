"""Tên hiển thị và thứ tự mô hình, dùng chung cho biểu đồ, báo cáo và slide."""

# Bảy phương pháp của báo cáo, chọn theo vai trò: quy tắc phổ biến, học máy, học sâu theo SOTA, đề xuất chính.
MAIN = ["mac", "lda", "rf", "cnn1d", "tawseem", "deepnoc", "deepsets"]
DEEP = MAIN[3:]
# Hai SOTA dùng bảng đỉnh, dựng lại đủ theo công thức của bài và chạy riêng (scripts/05c, 05d).
SOTA = ["tawseem_goc", "deepnoc_goc"]
VARIANTS = ["rf_counts", "rf_nofilter", "deepsets_allele", "deepsets_noheight", "deepsets_mean", "deepnoc_noaux"]

NAMES = {
    "majority": "Luôn đoán 1 người",
    "mac_raw": "MAC (không lọc stutter)",
    "mac": "MAC + lọc stutter",
    "tac": "TAC (tổng số allele)",
    "tree": "Cây quyết định",
    "logreg": "Hồi quy logistic",
    "lda": "LDA",
    "rf": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "cnn1d": "CNN1D",
    "rnn": "BiGRU",
    "deepsets": "DeepSets",
    "tawseem": "TAWSEEM",
    "deepnoc": "deepNoC rút gọn",
    "deepnoc_noaux": "deepNoC không đầu ra phụ",
    "tawseem_goc": "TAWSEEM theo bài gốc",
    "deepnoc_goc": "deepNoC đầy đủ",
    "deepnoc_sim": "deepNoC chỉ học mô phỏng",
    "rf_counts": "RF chỉ dùng số đếm",
    "rf_nofilter": "RF không lọc stutter",
    "deepsets_allele": "DeepSets thấy nhãn allele",
    "deepsets_noheight": "DeepSets bỏ chiều cao đỉnh",
    "deepsets_mean": "DeepSets bỏ phép đếm trực tiếp",
}
FAMILY = {
    **{m: "Quy tắc" for m in ("majority", "mac_raw", "mac")},
    **{m: "Học máy cổ điển" for m in ("tac", "tree", "logreg", "lda", "rf", "xgboost", "rf_counts", "rf_nofilter")},
    **{m: "Học sâu" for m in ("mlp", "cnn1d", "rnn", "deepsets", "tawseem", "deepnoc", "tawseem_goc", "deepnoc_goc", "deepnoc_sim", "deepnoc_noaux", "deepsets_allele", "deepsets_noheight", "deepsets_mean")},
}
