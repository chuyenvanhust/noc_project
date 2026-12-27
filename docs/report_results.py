"""Chương 6–8 của báo cáo: thiết kế đánh giá, kết quả, kết luận. Số liệu đọc từ các bảng CSV."""
from docx_helpers import add_bullet, add_callout, add_figure, add_formula, add_p, add_table_data
from equations import EQ
from noc.labels_vi import MAIN, NAMES
from noc.results import vn
from report_background import c


def chapter_6(doc):
    doc.add_heading("CHƯƠNG 6. THIẾT KẾ ĐÁNH GIÁ", level=1)
    doc.add_heading("6.1. Ba cách chia dữ liệu", level=2)
    add_p(doc, "Cách chia dữ liệu quyết định câu hỏi mà điểm số trả lời. Báo cáo chạy cả bảy phương pháp dưới ba cách chia, từ dễ đến khó.")
    add_figure(doc, "ill_splits.png", "Hình 6.1. Ba cách chia dữ liệu. Kết quả chính dùng cách tách hẳn theo người.")
    add_bullet(doc, "các hồ sơ của cùng một mẫu có thể nằm ở cả hai phía. Cách này chỉ dùng để đo mức lạc quan, chạy một lần 5 fold.", bold_prefix="Ngẫu nhiên theo hồ sơ: ")
    add_bullet(doc, "một tổ hợp người chỉ nằm ở một phía, nhưng từng người trong đó vẫn có thể xuất hiện ở phía kia qua một tổ hợp khác. Chạy 5 fold, lặp 3 lần.", bold_prefix="Theo bộ người: ")
    add_bullet(doc, "không người nào có mặt ở cả hai phía. Mỗi fold kiểm thử một bộ hỗn hợp cùng một số hồ sơ đơn nguồn, và mọi hồ sơ có chung người với fold đó bị bỏ khỏi tập huấn luyện. Chạy 30 fold, lặp 3 lần.", bold_prefix="Tách hẳn theo người (kết quả chính): ")
    add_p(doc, "Với $D_i$ là tập người có mặt trong hồ sơ $i$, điều kiện của cách chia chính là:")
    add_formula(doc, EQ["Donor"], "6.1")
    doc.add_heading("6.2. Huấn luyện và chọn siêu tham số", level=2)
    add_p(doc, "Bốn mạng học sâu dùng chung một quy trình: AdamW, lô 128 hồ sơ lấy mẫu cân bằng theo lớp, tối đa 80 epoch, dừng sớm sau 12 epoch không cải thiện. Trừ deepNoC rút gọn có hàm mất mát riêng (công thức 5.12), các mạng tối thiểu hóa cross-entropy trên lô $B$ hồ sơ:")
    add_formula(doc, EQ["Ce"], "6.2")
    add_p(doc, "Trong mỗi fold, tập huấn luyện được chia tiếp thành ba phần trong. Siêu tham số, thời điểm dừng và hệ số hiệu chỉnh xác suất đều chọn trên các phần này; tập kiểm thử không tham gia. Mạng học sâu được huấn luyện ba lần, mỗi lần trên hai phần, rồi lấy trung bình logit. LDA và Random Forest được huấn luyện lại một lần trên toàn bộ tập huấn luyện.")
    doc.add_heading("6.3. Thước đo", level=2)
    add_p(doc, "Khoảng 80% hồ sơ là đơn nguồn, nên accuracy thường không phản ánh khả năng xử lý hỗn hợp. Thước đo chính là balanced accuracy: trung bình tỷ lệ nhận đúng của năm lớp, với $\\mathrm{TP}_k$ là số hồ sơ lớp $k$ được đoán đúng và $N_k$ là số hồ sơ của lớp đó. Đoán bừa được 0,20.")
    add_formula(doc, EQ["Ba"], "6.3")
    add_p(doc, "Các thước đo phụ gồm: tỷ lệ đúng trung bình trên hỗn hợp (NoC 2–5), macro-F1, và tỷ lệ dự đoán lệch không quá một người. Độ khớp của xác suất đo bằng ECE, sau khi hiệu chỉnh bằng temperature scaling " + c("guo") + ":")
    add_formula(doc, EQ["Temp"], "6.4")
    add_formula(doc, EQ["Ece"], "6.5")
    add_p(doc, "Ở công thức 6.5, các dự đoán được chia thành các khoảng theo độ tự tin; $\\mathrm{acc}(b)$ và $\\mathrm{conf}(b)$ là tỷ lệ đúng và độ tự tin trung bình trong khoảng $b$.")
    doc.add_heading("6.4. Khoảng tin cậy và kiểm định", level=2)
    add_p(doc, "Các hồ sơ cùng bộ người không độc lập, nên bootstrap lấy mẫu lại theo bộ người chứ không theo hồ sơ, 2.000 lần. Mỗi phương pháp được so sánh cặp với MAC trên cùng các mẫu bootstrap. Giá trị p được hiệu chỉnh Holm cho sáu phép so sánh. DeepSets được chọn làm đề xuất chính trước khi xem kết quả của cách chia này.")
    doc.add_heading("6.5. Dựng lại hai SOTA theo bài gốc", level=2)
    add_p(doc, "TAWSEEM và deepNoC trong bảy phương pháp chính dùng chung quy trình huấn luyện ở mục 6.2, nên chưa đủ để nói về hai công cụ gốc. Vì vậy báo cáo dựng thêm hai bản theo đúng công thức của bài. Hai bản này được kiểm tra trên cách chia của chính bài đó trước, rồi mới chạy trên người mới với cùng 30 fold và 3 lần lặp như các phương pháp khác.")
    add_bullet(doc, f"dùng hồ sơ tiêm 25 giây, 72 đặc trưng cho mỗi dòng locus, 156 hồ sơ mỗi lớp, Adam với tốc độ học 0,001, lô 30 dòng, 100 epoch {c('tawseem')}.", bold_prefix="TAWSEEM theo bài gốc: ")
    add_bullet(doc, f"89 đặc trưng cho mỗi đỉnh và sáu đầu ra, đoán từ 1 đến 10 người. Mạng học trước 200 epoch trên 90.000 hồ sơ mô phỏng, rồi tinh chỉnh trên hồ sơ thật tiêm 25 giây với tốc độ học 0,00001 và lô 100 hồ sơ {c('deepnoc')}. Mỗi mạng được cập nhật 8.000 lần, bằng số lần cập nhật của bài.", bold_prefix="deepNoC đầy đủ: ")
    add_p(doc, "Bài deepNoC không công bố mã nguồn và một số thành phần, nên báo cáo phải thay thế:")
    add_table_data(doc, "Bảng 6.1. Những chỗ bản dựng lại khác deepNoC gốc.", ["Thành phần", "Bài gốc", "Bản dựng lại"],
        [["Độ rộng các tầng, trọng số các hàm mất mát", "Không công bố", "Tự chọn; các hàm mất mát có trọng số bằng nhau"],
         ["Tần suất allele", "Quần thể Úc", f"Dữ liệu FBI, nhóm Caucasian, lấy từ simDNAmixtures {c('simdna')}"],
         ["Xác suất đỉnh là allele thật", "Mạng riêng dự đoán", "Đặt bằng 1 cho mọi đỉnh"],
         ["Tỷ lệ trộn ước lượng ban đầu", "Phần mềm STRmix", "Ghép cặp các đỉnh theo chiều cao"],
         ["Nhiễu trong hồ sơ mô phỏng", "Mạng sinh (GAN)", "Chỉ có stutter, suy thoái và dao động chiều cao"],
         ["Marker", "Có marker giới tính", "Chỉ 21 locus thường, ngưỡng 50 RFU"]], col_widths=[5.0, 4.4, 6.6])
    add_p(doc, "Khoảng lượng ADN trong mô phỏng được chỉnh một lần cho chiều cao đỉnh gần với PROVEDIt. Bước này có đối chiếu chiều cao đỉnh và số đỉnh trung bình theo NoC với toàn bộ dữ liệu thật, nhưng không dùng kiểu gen của người nào. Tập kiểm thử không có hồ sơ mô phỏng.")


def main_results(doc, R):
    doc.add_heading("7.1. Kết quả trên người hoàn toàn mới", level=2)
    add_p(doc, "Mục 7.1 đến 7.8 so sánh bảy phương pháp chính, đều chỉ học từ hồ sơ thật. Hai SOTA dựng lại đúng công thức của bài được so sánh riêng ở mục 7.9.")
    p = lambda m: "–" if m == "mac" else ("< 0,01" if R.v(m, "p_mac_holm") < 0.01 else R.b(m, "p_mac_holm", d=2))
    add_table_data(doc, "Bảng 7.1. Kết quả chính (30 fold × 3 lần, tách hẳn theo người). Chênh lệch là KTC 95% của BA so với MAC.",
        ["Phương pháp", "BA", "KTC 95%", "Hỗn hợp", "Macro-F1", "Lệch ≤ 1", "Chênh so với MAC", "p (Holm)"],
        [[NAMES[m], R.b(m), R.ci(m), R.b(m, "mixture_acc"), R.b(m, "macro_f1"), R.b(m, "within_1"), "–" if m == "mac" else R.diff_ci(m), p(m)] for m in R.ranking()],
        right_cols=range(1, 8), col_widths=[3.1, 1.3, 2.5, 1.5, 1.6, 1.5, 3.2, 1.5])
    add_figure(doc, "fig_benchmark.png", "Hình 7.1. Balanced accuracy trên người chưa từng gặp.")
    add_p(doc, f"DeepSets có điểm cao nhất, {R.b('deepsets')}, nhưng chênh lệch với MAC có KTC 95% từ {R.diff_ci('deepsets')}. Khoảng này chứa 0, nên dữ liệu chưa đủ để nói DeepSets hơn MAC. LDA, Random Forest và TAWSEEM cũng không khác MAC, và không khác DeepSets, một cách có ý nghĩa thống kê.")
    add_p(doc, f"Hai mạng còn lại kém MAC rõ rệt: deepNoC rút gọn đạt {R.b('deepnoc')} và CNN1D đạt {R.b('cnn1d')}. deepNoC rút gọn có nhiều tham số nhất trong bốn mạng nhưng không cho kết quả tốt nhất: trên dữ liệu ít người như thế này, mạng lớn hơn không đồng nghĩa với tốt hơn.")
    add_callout(doc, "Accuracy dễ gây hiểu nhầm", f"Luôn đoán \"1 người\" đã có accuracy {R.b('majority', 'accuracy')}, cao hơn MAC ({R.b('mac', 'accuracy')}), dù không nhận ra hỗn hợp nào. DeepSets có accuracy {R.b('deepsets', 'accuracy')}, nhưng trên hỗn hợp chỉ đúng {R.b('deepsets', 'mixture_acc')}.")
    add_p(doc, f"Điểm bằng nhau không có nghĩa là hai phương pháp như nhau. MAC báo nhầm {vn(100 * (1 - R.v('mac', 'recall_1')), 0)}% hồ sơ một người thành hỗn hợp, còn DeepSets chỉ nhầm {vn(100 * (1 - R.v('deepsets', 'recall_1')), 1)}%. Đây là lý do macro-F1 của MAC thấp hơn ({R.b('mac', 'macro_f1')} so với {R.b('deepsets', 'macro_f1')}). Macro-F1 là thước đo phụ và không được kiểm định, nên chỉ có giá trị mô tả.")

    doc.add_heading("7.2. Mỗi phương pháp mạnh ở lớp nào", level=2)
    add_table_data(doc, "Bảng 7.2. Tỷ lệ nhận đúng theo từng NoC trên người mới.", ["Phương pháp", "NoC 1", "NoC 2", "NoC 3", "NoC 4", "NoC 5"],
        [[NAMES[m]] + [R.b(m, f"recall_{k}") for k in range(1, 6)] for m in MAIN]
        + [["MAC nếu biết đúng allele thật"] + [R.oracle(f"oracle_mac_recall_{k}") for k in range(1, 6)]],
        right_cols=range(1, 6), col_widths=[5.6, 2.1, 2.1, 2.1, 2.1, 2.1])
    add_figure(doc, "fig_confusion.png", "Hình 7.2. Ma trận nhầm lẫn, phần trăm theo hàng, trung bình ba lần lặp.", 15.5)
    add_p(doc, f"MAC tốt hơn DeepSets ở NoC 2, 3 và 4, nhưng gần như không nhận ra 5 người ({R.b('mac', 'recall_5')}), vì cần một locus có ít nhất 9 allele. Dòng cuối của Bảng 7.2 cho thấy đây là giới hạn của quy tắc chứ không phải của bộ lọc: kể cả khi biết đúng đỉnh nào là allele thật, MAC chỉ đạt BA {R.oracle()} và không nhận ra hồ sơ 5 người nào.")
    add_p(doc, f"DeepSets nhận ra {vn(100 * R.v('deepsets', 'recall_5'), 0)}% hồ sơ 5 người vì cộng bằng chứng của cả 21 locus. Đổi lại, nó hay nhầm 4 người thành 5. Phần lớn lỗi chỉ lệch một người: tỷ lệ lệch không quá một người là {R.b('deepsets', 'within_1')}, so với {R.b('mac', 'within_1')} của MAC.")
    add_figure(doc, "fig_by_genotype_set.png", "Hình 7.3. Mỗi cặp điểm là một bộ người. Kết quả dao động mạnh giữa các bộ người cùng NoC.")
    s = R.by_set[R.by_set["noc"] == 5]["deepsets"]
    add_p(doc, f"Kết quả phụ thuộc nhiều vào việc những người nào có mặt. Với NoC 5, tỷ lệ đúng của DeepSets trải từ {vn(s.min(), 2)} đến {vn(s.max(), 2)} tùy bộ người. Mỗi lớp hỗn hợp chỉ có 7–8 bộ người, nên khoảng tin cậy rộng.")


def error_analysis(doc, R, n):
    doc.add_heading(f"7.{n}. Mô hình sai khi nào", level=2)
    add_figure(doc, "fig_factors.png", "Hình 7.8. Tỷ lệ đúng trên hỗn hợp theo điều kiện, lấy trung bình đều NoC 2–5.")
    F = lambda f, l, m="deepsets": vn(R.factor.loc[(f, "2-5", l), m], 2)
    add_p(doc, f"Yếu tố ảnh hưởng mạnh nhất là người góp ít ADN nhất còn để lại bao nhiêu allele. Khi còn thấy không quá 50% allele của người đó, DeepSets chỉ đúng {F('min_donor_visible', '<=50%')}; khi còn thấy trên 95%, tỷ lệ là {F('min_donor_visible', '>95%')}. MAC có cùng xu hướng ({F('min_donor_visible', '<=50%', 'mac')} và {F('min_donor_visible', '>95%', 'mac')}). Điều này khớp với sinh học: khi allele đã rơi khỏi hồ sơ, không thuật toán nào nhìn thấy người đó.")
    add_p(doc, f"Tiêm 5 giây cho tín hiệu yếu và kết quả thấp hơn tiêm 25 giây ({F('injection_s', '5')} so với {F('injection_s', '25')}). Mẫu bị suy thoái cũng khó hơn mẫu không xử lý. Tỷ lệ allele còn thấy cần kiểu gen đã biết nên chỉ dùng để phân tích, không phải đầu vào của mô hình.")


def probabilities(doc, R, n):
    doc.add_heading(f"7.{n}. Có thể tin xác suất của mô hình đến đâu", level=2)
    c0, c1 = R.calibration.loc[("deepsets", "trước")], R.calibration.loc[("deepsets", "sau")]
    s7, s9 = R.selective.loc[0.7], R.selective.loc[0.9]
    add_figure(doc, "fig_selective.png", "Hình 7.9. DeepSets trên hỗn hợp: trả lời càng ít thì đúng càng nhiều.", 11.5)
    add_p(doc, f"DeepSets quá tự tin trên người mới. Sau hiệu chỉnh, độ tự tin trung bình trên hỗn hợp là {vn(c1['conf_mixture'], 2)} trong khi chỉ đúng {vn(c1['acc_mixture'], 2)}; ECE giảm từ {vn(c0['ece_mixture'])} xuống {vn(c1['ece_mixture'])} nhưng vẫn cao. Một nguyên nhân có thể là phần kiểm định trong chỉ tách theo bộ người, nên dễ hơn tập kiểm thử.")
    add_p(doc, f"Dù vậy, xác suất vẫn giúp xếp hạng độ chắc chắn. Nếu chỉ nhận dự đoán có xác suất từ 0,70, mô hình trả lời {vn(100 * s7['coverage'], 0)}% số hỗn hợp và đúng {vn(100 * s7['accuracy'], 0)}% trong số đó. Với ngưỡng 0,90, tỷ lệ tương ứng là {vn(100 * s9['coverage'], 0)}% và {vn(100 * s9['accuracy'], 0)}%.")


def split_effect(doc, R):
    doc.add_heading("7.3. Cách chia dữ liệu làm đảo thứ hạng", level=2)
    d = lambda m, p: R.b(m, protocol=p)
    add_table_data(doc, "Bảng 7.3. Balanced accuracy của cùng một phương pháp dưới ba cách chia.",
        ["Phương pháp", "Ngẫu nhiên theo hồ sơ", "Theo bộ người", "Tách hẳn theo người", "Giảm từ cột đầu đến cột cuối"],
        [[NAMES[m], d(m, "random"), d(m, "group"), d(m, "donor"), vn(abs(R.v(m, protocol="random") - R.v(m)))] for m in MAIN], right_cols=range(1, 5), col_widths=[4.0, 3.0, 3.0, 3.0, 3.0])
    add_figure(doc, "fig_novelty.png", "Hình 7.4. Điểm của từng phương pháp dưới ba cách chia.", 14)
    add_p(doc, f"Nếu chỉ chia ngẫu nhiên, CNN1D là phương pháp tốt nhất với {d('cnn1d', 'random')}, và deepNoC rút gọn đứng thứ hai với {d('deepnoc', 'random')}. Trên người hoàn toàn mới, hai mạng này lại đứng cuối. Mọi phương pháp có huấn luyện đều giảm điểm. MAC giữ nguyên vì không học gì từ dữ liệu.")
    add_p(doc, f"Kết quả này cùng hướng với bài smartNOC {c('smartnoc')}, trong đó điểm giảm từ 0,944 xuống 0,506 khi loại người trong tập kiểm thử khỏi tập huấn luyện. Hai nghiên cứu dùng đầu vào và cách chia khác nhau, nên không nên so trực tiếp các con số.")
    add_p(doc, f"Với cách chia theo bộ người, DeepSets đạt {d('deepsets', 'group')} và chênh lệch với MAC có KTC 95% từ {R.diff_ci('deepsets', protocol='group')}. Sau hiệu chỉnh Holm, p = {R.b('deepsets', 'p_mac_holm', 'group', 2)}, nên bằng chứng chưa đủ mạnh. Lợi thế này còn nhỏ hơn khi tách hẳn theo người. Không nên so quá kỹ hai cột cuối, vì số fold và số bộ người để huấn luyện khác nhau.")


def deep_learning(doc, R, curves):
    doc.add_heading("7.4. Mạng học sâu học thuộc như thế nào", level=2)
    add_figure(doc, "fig_training_curves.png", "Hình 7.5. Đường cong huấn luyện trên một lần chia, chạy đủ 80 epoch để minh họa. Tập kiểm định gồm các bộ người không có trong tập huấn luyện.", 16)
    last = curves.groupby("model").last()
    best = curves.loc[curves.groupby("model")["val_nll"].idxmin()].set_index("model")
    L = lambda m, k: vn(last.loc[m, k], 2)
    add_p(doc, f"Hình 7.5 cho thấy ba kiểu hành vi. CNN1D và deepNoC rút gọn học thuộc rất nhanh: cuối quá trình, balanced accuracy trên tập huấn luyện là {L('cnn1d', 'train_ba')} và {L('deepnoc', 'train_ba')}, nhưng trên bộ người mới chỉ là {L('cnn1d', 'val_ba')} và {L('deepnoc', 'val_ba')}. Mất mát kiểm định tốt nhất đạt được ngay ở epoch {best.loc['cnn1d', 'epoch']} và {best.loc['deepnoc', 'epoch']}, rồi tăng vượt mức đoán bừa.")
    add_p(doc, f"TAWSEEM thì ngược lại: mất mát trên cả hai tập đều giảm chậm và dừng ở mức cao, tức là mạng chưa khớp được cả tập huấn luyện. Một nguyên nhân có thể là mỗi lần nó chỉ nhìn một locus. DeepSets nằm ở giữa, với khoảng cách hai tập nhỏ hơn ({L('deepsets', 'train_ba')} và {L('deepsets', 'val_ba')}). Dừng sớm vì vậy là bước bắt buộc với bài toán này.")
    doc.add_heading("7.5. Thành phần nào thực sự có ích", level=2)
    x = lambda m: R.diff_ci(m, "deepsets", "group")
    add_figure(doc, "fig_ablation.png", "Hình 7.6. Thử bỏ hoặc thêm từng thành phần, chia theo bộ người.", 14)
    add_table_data(doc, "Bảng 7.4. Các biến thể của DeepSets. Chênh lệch là KTC 95% so với bản đầy đủ.", ["Biến thể", "BA", "Chênh so với bản đầy đủ"],
        [["DeepSets đầy đủ", R.b("deepsets", protocol="group"), "–"]] + [[t, R.b(m, protocol="group"), x(m)] for t, m in
         (("Cho thấy tên allele", "deepsets_allele"), ("Bỏ chiều cao đỉnh, giữ cờ stutter", "deepsets_noheight"), ("Bỏ phép đếm trực tiếp, gộp trung bình", "deepsets_mean"))],
        right_cols=[1, 2], col_widths=[7.4, 2.6, 5.0])
    add_p(doc, "Không biến thể nào khác bản đầy đủ một cách đo được. Kết quả này không ủng hộ hai lý do thiết kế ban đầu ở mục 5.7: giấu tên allele và đếm trực tiếp không tạo ra khác biệt rõ rệt. Khi bỏ phép đếm, mạng có thể vẫn suy ra số đỉnh từ chiều cao tương đối và tỷ lệ giữa các đỉnh lân cận.")
    add_p(doc, "Biến thể bỏ chiều cao vẫn đạt điểm gần như cũ, nên phần lớn thông tin mà DeepSets dùng nằm ở số đỉnh và cờ stutter. Cờ này vốn được tính từ chiều cao, nên không thể kết luận chiều cao là vô ích.")
    add_p(doc, f"Với deepNoC rút gọn, bỏ các đầu ra phụ cho {R.b('deepnoc_noaux', protocol='group')} so với {R.b('deepnoc', protocol='group')} của bản đầy đủ. Hai khoảng tin cậy chồng lên nhau nhiều, nên đầu ra phụ chưa cho thấy lợi ích khi dữ liệu chỉ có vài chục bộ người.")
    doc.add_heading("7.6. Thêm người vào dữ liệu có giúp không", level=2)
    add_figure(doc, "fig_learning_curve.png", "Hình 7.7. Điểm khi giới hạn số bộ người trong tập huấn luyện, chia theo bộ người.", 12.5)
    y = lambda m, p: R.b(m, protocol=p)
    add_p(doc, f"Khi số bộ người cho mỗi lớp hỗn hợp tăng từ 2 lên 4 rồi đến tất cả, DeepSets tăng từ {y('deepsets', 'sets2')} lên {y('deepsets', 'sets4')} và {y('deepsets', 'group')}; deepNoC rút gọn tăng từ {y('deepnoc', 'sets2')} lên {y('deepnoc', 'group')}. Random Forest gần như dừng lại ({y('rf', 'sets4')} rồi {y('rf', 'group')}). Xu hướng này gợi ý rằng mạng học sâu còn có thể tốt hơn nếu có thêm nhiều người khác nhau. Đây mới là xu hướng quan sát được trên ba điểm, chưa được kiểm định.")


def sota(doc, R, n):
    s, t = R.s, R.tawseem
    row = lambda k, col="row_acc_test": vn(t.loc[k, col])
    doc.add_heading(f"7.{n}. So với hai SOTA đã công bố", level=2)
    add_p(doc, f"Trước hết là kiểm tra bản dựng lại. Trên đúng danh sách huấn luyện và kiểm thử mà tác giả deepNoC công bố, bản dựng lại đạt {s('deepnoc_goc', 'paper_ba')}, so với 0,907 của bài. Có 734 trong 743 hồ sơ của danh sách này nằm trong dữ liệu của báo cáo. Khoảng cách nhỏ, nên bản dựng lại đủ tin cậy để đo tiếp trên người mới.")
    add_p(doc, f"TAWSEEM thì không tái lập được như vậy. Với cách chia theo dòng của bài, bản dựng lại chỉ đúng {row(('row', False))} số dòng, trong khi bài công bố khoảng 0,889. Báo cáo chỉ đạt gần mức đó ({row(('row', True))}) khi thêm số thứ tự hồ sơ vào đầu vào. Trong phép thử này các hồ sơ được xếp theo NoC, nên số thứ tự gần như cho biết đáp án. Bài có một đặc trưng tên \"profile loci\" không được định nghĩa rõ và được mô tả là tương quan mạnh nhất với NoC. Đây có thể là một dạng lộ nhãn, nhưng không có mã nguồn nên chưa thể khẳng định. Khi đo trên người mới, báo cáo không dùng số thứ tự.")
    add_table_data(doc, "Bảng 7.5. Balanced accuracy trên người đã gặp (danh sách của bài deepNoC) và trên người mới. KTC 95% ứng với cột cuối.",
        ["Phương pháp", "Đã gặp, 25 s", "Mới, 25 s", "Mới, mọi hồ sơ", "KTC 95%"],
        [[NAMES[m], "–" if m == "tawseem_goc" else s(m, "paper_ba"), s(m, "new25_ba"), s(m, "new_ba"), f"{s(m, 'new_low')}–{s(m, 'new_high')}"] for m in R.sota.drop(index="tree").sort_values("new_ba", ascending=False).index],
        right_cols=range(1, 5), col_widths=[5.2, 2.6, 2.4, 2.9, 2.9])
    add_figure(doc, "fig_sota.png", "Hình 7.10. Điểm trên người đã gặp và người mới, chỉ tính hồ sơ tiêm 25 giây. Tên in đậm là các bản dựng lại từ bài báo.", 14.5)
    pv = lambda m, col: "< 0,01" if float(R.sota.loc[m, col]) < 0.01 else s(m, col, 2)
    pair = lambda m, ref, tag: [f"{s(m, f'{tag}_{ref}_low')} đến {s(m, f'{tag}_{ref}_high')}", pv(m, f"{tag}_{ref}_p")]
    add_table_data(doc, "Bảng 7.6. Chênh lệch balanced accuracy trên người mới: KTC 95% và p sau hiệu chỉnh Holm. Ba dòng cuối là phân tích bổ sung, hiệu chỉnh riêng.",
        ["So sánh", "Mọi hồ sơ", "p", "Chỉ 25 s", "p"],
        [[f"{NAMES[m]} − {t}", *pair(m, ref, "new"), *pair(m, ref, "new25")] for m, ref, t in
         (("deepnoc_goc", "mac", "MAC"), ("deepnoc_goc", "deepsets", "DeepSets"), ("tawseem_goc", "mac", "MAC"), ("tawseem_goc", "deepsets", "DeepSets"),
          ("deepnoc_sim", "mac", "MAC"), ("deepnoc_sim", "deepsets", "DeepSets"), ("deepnoc_sim", "deepnoc_goc", "deepNoC đầy đủ"))],
        right_cols=range(1, 5), col_widths=[6.0, 3.5, 1.5, 3.5, 1.5])
    add_p(doc, f"Trên mọi hồ sơ của người mới, deepNoC đầy đủ đạt {s('deepnoc_goc', 'new_ba')}, cao hơn DeepSets ({R.b('deepsets')}) và MAC ({R.b('mac')}), nhưng cả hai chênh lệch đều chưa có ý nghĩa thống kê. Nếu chỉ tính hồ sơ tiêm 25 giây, loại hồ sơ duy nhất mạng này được tinh chỉnh, nó hơn MAC có ý nghĩa, còn so với DeepSets thì vẫn chưa. TAWSEEM theo bài gốc chỉ đạt {s('tawseem_goc', 'new_ba')}, kém cả MAC lẫn DeepSets.")
    add_p(doc, f"Kết quả đáng chú ý nhất nằm ở mốc đối chứng. Mạng deepNoC chỉ học mô phỏng, chưa thấy hồ sơ thật nào, đạt {s('deepnoc_sim', 'new_ba')} trên người mới, hơn MAC và DeepSets có ý nghĩa thống kê. Mỗi hồ sơ mô phỏng có những người khác nhau, nên mạng khó nhớ người và phải học cách đếm.")
    add_p(doc, f"Bước tinh chỉnh trên hồ sơ thật có tác dụng ngược nhau ở hai nơi. Trên người đã gặp, nó nâng điểm từ {s('deepnoc_sim', 'paper_ba')} lên {s('deepnoc_goc', 'paper_ba')}. Trên người mới, điểm lại giảm từ {s('deepnoc_sim', 'new_ba')} xuống {s('deepnoc_goc', 'new_ba')}. Mức giảm này có ý nghĩa khi tính mọi hồ sơ, nhưng chưa có ý nghĩa khi chỉ tính 25 giây. Cách giải thích hợp lý là mạng đã học thuộc một phần những người có trong tập tinh chỉnh.")
    add_p(doc, f"Hai cột điểm 25 giây cũng cho thấy vì sao không nên dừng ở danh sách của tác giả. Mạng chỉ học mô phỏng có điểm gần như nhau ở hai cột ({s('deepnoc_sim', 'paper_ba')} và {s('deepnoc_sim', 'new25_ba')}), nên hai tập kiểm thử khó tương đương. deepNoC rút gọn đạt {s('deepnoc', 'paper_ba')} trên người đã gặp, ngang bản đầy đủ, nhưng chỉ còn {s('deepnoc', 'new25_ba')} trên người mới. CNN1D giảm từ {s('cnn1d', 'paper_ba')} xuống {s('cnn1d', 'new25_ba')}. Danh sách đó không phân biệt được mạng biết đếm với mạng nhớ người.")
    add_callout(doc, "So sánh này không nói kiến trúc nào tốt hơn", "Hai bản deepNoC ở mục này được học 90.000 hồ sơ mô phỏng, còn DeepSets thì không. Báo cáo chưa thử học trước DeepSets trên cùng dữ liệu mô phỏng, nên chưa thể tách phần đóng góp của kiến trúc.")


def chapter_7(doc, R, curves):
    doc.add_heading("CHƯƠNG 7. KẾT QUẢ", level=1)
    main_results(doc, R)
    split_effect(doc, R)
    deep_learning(doc, R, curves)
    error_analysis(doc, R, 7)
    probabilities(doc, R, 8)
    sota(doc, R, 9)


def chapter_8(doc, R):
    doc.add_heading("CHƯƠNG 8. KẾT LUẬN", level=1)
    doc.add_heading("8.1. Kết luận chính", level=2)
    add_bullet(doc, f"mạng deepNoC chỉ học mô phỏng đạt {R.s('deepnoc_sim', 'new_ba')} trên người hoàn toàn mới, hơn MAC ({R.b('mac')}) và hơn đề xuất DeepSets của báo cáo ({R.b('deepsets')}) có ý nghĩa thống kê. Khi tinh chỉnh thêm trên hồ sơ thật như bài gốc, điểm còn {R.s('deepnoc_goc', 'new_ba')} và không còn hơn hai phương pháp này một cách có ý nghĩa.", bold_prefix="Học trước trên mô phỏng cho kết quả tốt nhất: ")
    add_bullet(doc, f"không phương pháp nào trong sáu phương pháp có huấn luyện hơn MAC một cách có ý nghĩa thống kê. DeepSets có điểm cao nhất trong nhóm này.", bold_prefix="Nếu chỉ học từ hồ sơ thật: ")
    add_bullet(doc, f"CNN1D đứng đầu khi chia ngẫu nhiên ({R.b('cnn1d', protocol='random')}) nhưng đứng cuối trên người mới ({R.b('cnn1d')}). Điểm đo trên người đã gặp không cho biết mô hình có đếm được người hay không.", bold_prefix="Cách chia dữ liệu quyết định kết luận: ")
    add_bullet(doc, f"MAC tốt hơn ở hồ sơ 2–4 người nhưng gần như không nhận ra 5 người. DeepSets nhận ra {vn(100 * R.v('deepsets', 'recall_5'), 0)}% hồ sơ 5 người và ít báo nhầm hồ sơ một người hơn nhiều.", bold_prefix="Hai cách đọc bổ sung cho nhau: ")
    add_bullet(doc, "mạng nhiều tham số học thuộc sau vài epoch. Số người khác nhau trong dữ liệu có vẻ là giới hạn quan trọng hơn số hồ sơ, và hồ sơ mô phỏng có thể bù một phần.", bold_prefix="Bài học về học sâu: ")
    add_p(doc, f"Trên hỗn hợp của người mới, phương pháp tốt nhất cũng chỉ đúng khoảng {vn(100 * float(R.sota['new_mixture'].max()), 0)}%. Mức này chưa đủ để thay chuyên gia.")
    doc.add_heading("8.2. Hạn chế", level=2)
    for t in ("Phần hỗn hợp chỉ có 30 bộ người, nên khoảng tin cậy rộng và khó phát hiện khác biệt nhỏ.",
              "Phần kiểm định trong chỉ tách theo bộ người, chưa tách theo từng người. Tập kiểm thử không bị lộ, nhưng siêu tham số và hệ số hiệu chỉnh được chọn trong điều kiện dễ hơn thực tế.",
              "Mạng chỉ học mô phỏng là mốc đối chứng thêm vào sau khi đã chạy thử, nên kết quả của nó cần được kiểm chứng lại trên dữ liệu khác.",
              "Hai SOTA được dựng lại từ bài báo, không phải từ mã nguồn. deepNoC có một số thành phần thay thế (Bảng 6.1), nên điểm ở đây không phải là điểm của công cụ gốc. Cách gộp locus của TAWSEEM là lựa chọn của báo cáo.",
              "NOCIt và PACE là phần mềm thương mại nên không chạy lại được; smartNOC cần tín hiệu thô nên nằm ngoài phạm vi so sánh.",
              "Mỗi mạng học sâu chính được huấn luyện trên hai phần ba tập huấn luyện rồi gộp ba mạng, còn LDA và Random Forest dùng toàn bộ tập huấn luyện.",
              "Các phép thử bỏ thành phần và đường cong dữ liệu chạy trên cách chia theo bộ người, không phải trên cách chia chính.",
              "DeepSets được phát triển trên chính PROVEDIt: phần mã hóa locus đã sửa một lần và cột kích thước bị bỏ sau các lần chạy trước. Chưa có bộ dữ liệu độc lập để kiểm chứng.",
              "Dữ liệu chỉ gồm một bộ kit và một nguồn; ngưỡng stutter dùng chung cho mọi locus."):
        add_bullet(doc, t)
    doc.add_heading("8.3. Hướng tiếp theo", level=2)
    for t in ("Kết hợp MAC với DeepSets, vì hai phương pháp mạnh ở các lớp khác nhau.",
              "Học trước DeepSets trên cùng bộ hồ sơ mô phỏng của deepNoC, để biết kiến trúc hay dữ liệu quyết định kết quả. Đồng thời tìm cách tinh chỉnh trên hồ sơ thật mà không học thuộc người.",
              "Tách phần kiểm định trong theo từng người để chọn điểm dừng và hiệu chỉnh xác suất sát thực tế hơn.",
              "Đưa tần suất allele trong quần thể vào mô hình, và kiểm chứng trên bộ kit hoặc phòng thí nghiệm khác."):
        add_bullet(doc, t)


def summary(doc, R):
    doc.add_heading("TÓM TẮT", level=1)
    add_p(doc, "Báo cáo ước lượng số người đóng góp (NoC, từ 1 đến 5) trong hồ sơ ADN STR. Bảy phương pháp được so sánh trên 10.092 hồ sơ thật của PROVEDIt GlobalFiler: quy tắc MAC, hai mô hình học máy (LDA, Random Forest) và bốn mạng học sâu (CNN1D, TAWSEEM, deepNoC rút gọn, DeepSets). Hai SOTA là TAWSEEM và deepNoC còn được dựng lại theo đúng công thức của bài. Kết quả chính đo trên những người không hề có trong tập huấn luyện. Hồ sơ mô phỏng chỉ dùng để học trước deepNoC đầy đủ; mọi điểm số đều đo trên hồ sơ thật.")
    add_bullet(doc, f"deepNoC dựng theo bài gốc đạt {R.s('deepnoc_goc', 'new_ba')}, cao hơn DeepSets nhưng chưa có ý nghĩa thống kê. Cũng mạng đó nhưng chỉ học mô phỏng đạt {R.s('deepnoc_sim', 'new_ba')}, hơn cả MAC lẫn DeepSets có ý nghĩa thống kê. TAWSEEM theo bài gốc chỉ đạt {R.s('tawseem_goc', 'new_ba')}.", bold_prefix="So với SOTA: ")
    add_bullet(doc, f"trong bảy phương pháp chỉ học từ hồ sơ thật, DeepSets có balanced accuracy cao nhất, {R.b('deepsets')} (KTC 95%: {R.ci('deepsets')}), so với {R.b('mac')} của MAC. Chênh lệch có KTC 95% từ {R.diff_ci('deepsets')}, nên chưa thể kết luận DeepSets hơn MAC.", bold_prefix="Kết quả chính: ")
    add_bullet(doc, f"CNN1D đạt {R.b('cnn1d', protocol='random')} khi chia ngẫu nhiên theo hồ sơ, nhưng chỉ {R.b('cnn1d')} trên người mới.", bold_prefix="Học thuộc là rủi ro lớn nhất: ")
    add_bullet(doc, f"DeepSets nhận ra {vn(100 * R.v('deepsets', 'recall_5'), 0)}% hồ sơ 5 người, MAC chỉ {vn(100 * R.v('mac', 'recall_5'), 1)}%. Ngược lại, MAC tốt hơn ở hồ sơ 2, 3 và 4 người.", bold_prefix="Hai cách đọc bổ sung cho nhau: ")
    add_bullet(doc, f"trên hỗn hợp của người mới, phương pháp tốt nhất chỉ đúng khoảng {vn(100 * float(R.sota['new_mixture'].max()), 0)}%, và dữ liệu hỗn hợp chỉ đến từ 30 bộ người.", bold_prefix="Giới hạn: ")
