"""Chương 1–5 của báo cáo: bài toán, cơ sở sinh học, tổng quan kĩ thuật, dữ liệu, thuật toán."""
from docx_helpers import add_bullet, add_callout, add_figure, add_formula, add_p, add_table_data
from equations import EQ

REFS = {
    "provedit": 'L. E. Alfonse et al., "A large-scale dataset of single and mixed-source short tandem repeat profiles to inform human identification strategies: PROVEDIt," Forensic Science International: Genetics, vol. 32, pp. 62–70, 2018. doi:10.1016/j.fsigen.2017.10.006.',
    "lftdi": "Laboratory for Forensic Technology Development and Integration, Rutgers University–Camden, PROVEDIt Database, https://lftdi.camden.rutgers.edu/provedit/files/.",
    "butler": "J. M. Butler, Fundamentals of Forensic DNA Typing. Academic Press, 2010.",
    "ucsc": "UCSC Genome Browser, bộ gen người GRCh38/hg38, https://genome.ucsc.edu (tra cứu tháng 12/2026).",
    "nocit": 'H. Swaminathan, C. M. Grgicak, M. Medard, and D. S. Lun, "NOCIt: A computational method to infer the number of contributors to DNA samples analyzed by STR genotyping," Forensic Science International: Genetics, vol. 16, pp. 172–180, 2015.',
    "pace": 'M. A. Marciano and J. D. Adelman, "PACE: Probabilistic Assessment for Contributor Estimation – A machine learning-based assessment of the number of contributors in DNA mixtures," Forensic Science International: Genetics, vol. 27, pp. 82–91, 2017.',
    "pacegf": 'M. A. Marciano and J. D. Adelman, "Developmental validation of PACE: Automated artifact identification and contributor estimation for use with GlobalFiler and PowerPlex Fusion 6C generated data," Forensic Science International: Genetics, vol. 43, 102140, 2019.',
    "tree": 'M. Kruijver et al., "Estimating the number of contributors to a DNA profile using decision trees," Forensic Science International: Genetics, vol. 50, 102407, 2021. doi:10.1016/j.fsigen.2020.102407.',
    "tawseem": 'H. Alotaibi, F. Alsolami, E. Abozinadah, and R. Mehmood, "TAWSEEM: A Deep-Learning-Based Tool for Estimating the Number of Unknown Contributors in DNA Profiling," Electronics, vol. 11, no. 4, 548, 2022.',
    "deepnoc": 'D. Taylor and M. A. Humphries, "deepNoC: A deep learning system to assign the number of contributors to a short tandem repeat DNA profile," Forensic Science International: Genetics, 2026. doi:10.1016/j.fsigen.2026.103434 (bản thảo: arXiv:2412.09803).',
    "smartnoc": 'M. Fu et al., "smartNOC: Estimating the number of contributors directly from raw EPG signals, and why donor-independent evaluation matters," Forensic Science International: Genetics, 2026. doi:10.1016/j.fsigen.2026.103647.',
    "rf": 'L. Breiman, "Random Forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.',
    "deepsets": 'M. Zaheer et al., "Deep Sets," in Advances in Neural Information Processing Systems 30, 2017.',
    "simdna": "M. Kruijver, simDNAmixtures: gói R mô phỏng hồ sơ ADN hỗn hợp, https://github.com/mkruijver/simDNAmixtures.",
    "guo": 'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in Proc. ICML, pp. 1321–1330, 2017.',
}


def c(*keys):
    return "[" + ", ".join(str(list(REFS).index(k) + 1) for k in keys) + "]"


def chapter_1(doc):
    doc.add_heading("CHƯƠNG 1. GIỚI THIỆU", level=1)
    doc.add_heading("1.1. Bài toán", level=2)
    add_p(doc, "Mẫu sinh học ở hiện trường, như vết máu trên tay nắm cửa hay tế bào da trên chuôi dao, thường chứa ADN của nhiều người. Từ mẫu đó, phòng thí nghiệm thu được một hồ sơ STR: danh sách các đỉnh tín hiệu, mỗi đỉnh ứng với một biến thể di truyền. Câu hỏi của báo cáo là: hồ sơ này do bao nhiêu người đóng góp?")
    add_p(doc, "Con số đó gọi là NoC (Number of Contributors). Đây là bài toán phân loại năm lớp: đầu vào là bảng đỉnh của một hồ sơ, đầu ra là NoC từ 1 đến 5 kèm xác suất.")
    doc.add_heading("1.2. Vì sao NoC quan trọng", level=2)
    add_p(doc, "Trước khi tính mức độ ủng hộ của bằng chứng (tỷ số hợp lý), chuyên gia thường phải đưa ra NoC. Nếu đoán thiếu, một người thực sự có mặt có thể bị loại nhầm. Nếu đoán thừa, kết quả kém chắc chắn hơn và tốn nhiều thời gian tính hơn.")
    doc.add_heading("1.3. Mục tiêu", level=2)
    add_bullet(doc, "Giải thích cơ sở sinh học của hồ sơ STR và vì sao đếm người từ hồ sơ này khó.")
    add_bullet(doc, "So sánh bảy phương pháp trên cùng dữ liệu thật: một quy tắc phổ biến, hai mô hình học máy và bốn mô hình học sâu, trong đó hai mô hình dựng theo các bài báo đã công bố. Sau đó so với hai SOTA được huấn luyện đúng như bài gốc.")
    add_bullet(doc, "Đo hiệu năng trên những người hoàn toàn mới, và chỉ ra mạng học sâu thực sự học được gì.")


def chapter_2(doc):
    doc.add_heading("CHƯƠNG 2. CƠ SỞ SINH HỌC", level=1)
    doc.add_heading("2.1. ADN, nhiễm sắc thể và locus", level=2)
    add_p(doc, "ADN là chuỗi xoắn kép gồm bốn loại base: A, T, C, G, trong đó A ghép với T và C ghép với G. Trong nhân tế bào người, ADN được đóng gói thành 23 cặp nhiễm sắc thể. Mỗi cặp gồm một chiếc từ cha và một chiếc từ mẹ. Một vị trí xác định trên nhiễm sắc thể gọi là locus; mỗi biến thể của trình tự tại vị trí đó gọi là allele. Vì vậy mỗi người có tối đa hai allele khác nhau ở một locus trên nhiễm sắc thể thường: hai allele khác nhau là dị hợp tử, hai allele giống nhau là đồng hợp tử.")
    doc.add_heading("2.2. STR: đoạn lặp ngắn dùng để nhận dạng người", level=2)
    add_p(doc, f"STR (Short Tandem Repeat) là đoạn ADN trong đó một đơn vị ngắn, thường dài 4 base ở các locus pháp y, lặp lại nhiều lần liên tiếp {c('butler')}. Số lần lặp khác nhau giữa người với người và được dùng làm tên allele: allele 9 có 9 lần lặp. Một số allele có đơn vị lặp không trọn vẹn, ví dụ 9.3 là 9 đơn vị đầy đủ và thêm 3 base.")
    add_figure(doc, "ill_dna.png", "Hình 2.1. Từ tế bào đến allele STR. Ví dụ ở locus TH01: người này nhận allele 6 từ cha và allele 9 từ mẹ.")
    add_p(doc, "Một locus không đủ để phân biệt mọi người, nên phòng thí nghiệm đo nhiều locus cùng lúc. Bộ kit GlobalFiler đo 24 marker, gồm 21 locus STR trên nhiễm sắc thể thường và ba marker liên quan giới tính. Báo cáo chỉ dùng 21 locus đầu, vì ba marker còn lại không tuân theo quy luật \"mỗi người tối đa hai allele\".")
    add_figure(doc, "ill_karyotype.png", f"Hình 2.2. Vị trí 21 locus trên 22 nhiễm sắc thể thường. Vị trí theo bộ gen hg38 {c('ucsc')}; tâm động vẽ gần đúng.")
    doc.add_heading("2.3. Từ mẫu ADN đến bảng đỉnh", level=2)
    add_figure(doc, "ill_workflow.png", "Hình 2.3. Quy trình tạo một hồ sơ STR. Bảng số ở bước 6 là ví dụ minh họa.", 14)
    add_p(doc, "PCR nhân bản các đoạn STR đã chọn. Mỗi chu kỳ nhân số bản sao lên gần gấp đôi, và dữ liệu trong báo cáo dùng 29 chu kỳ. Mỗi đoạn được gắn chất huỳnh quang. Trong điện di mao quản, đoạn ngắn chạy nhanh hơn đoạn dài, nên máy đo được kích thước của từng đoạn theo thời gian. Kết quả là điện di đồ: trục ngang là kích thước (bp), trục dọc là cường độ huỳnh quang (RFU). Phần mềm đổi mỗi đỉnh thành một dòng gồm locus, tên allele, chiều cao và kích thước. Mọi mô hình trong báo cáo đều bắt đầu từ bảng này.")
    add_figure(doc, "ill_epg.png", "Hình 2.4. Hai hồ sơ thật trong PROVEDIt, kênh màu xanh. Vị trí và chiều cao đỉnh là số đo thật; dạng chuông vẽ thêm để dễ nhìn.", 12)
    add_p(doc, "Hình 2.4 cho thấy tín hiệu mà mô hình cần học. Hồ sơ một người có một hoặc hai allele ở mỗi locus. Hồ sơ ba người có tới năm allele ở D16S539, nhưng cũng có locus chỉ còn hai allele. Không locus nào trong kênh này cho thấy đủ sáu allele.")
    doc.add_heading("2.4. Bốn hiện tượng làm số đỉnh sai lệch", level=2)
    add_p(doc, "Nếu ai cũng dị hợp tử và không trùng allele với người khác, hỗn hợp $K$ người sẽ có đúng $2K$ đỉnh ở mỗi locus và bài toán chỉ là phép đếm. Trên thực tế, có bốn hiện tượng làm số đỉnh thay đổi.")
    add_figure(doc, "ill_challenges.png", "Hình 2.5. Bốn hiện tượng làm số đỉnh không còn bằng hai lần số người (hình vẽ minh họa).", 12.2)
    add_bullet(doc, "nhiều người mang cùng một allele nên các đỉnh chồng lên nhau. Số đỉnh giảm nhưng đỉnh chung cao hơn, vì vậy chiều cao cũng mang thông tin.", bold_prefix="Trùng allele: ")
    add_bullet(doc, "khi PCR, enzyme đôi khi trượt một đơn vị lặp và tạo ra bản sao ngắn hơn. Kết quả là một đỉnh giả thấp nằm ngay trước đỉnh thật, dễ bị nhầm là allele của người góp ít ADN.", bold_prefix="Stutter: ")
    add_bullet(doc, "người góp quá ít ADN có đỉnh thấp dưới ngưỡng phát hiện nên không được ghi nhận.", bold_prefix="Mất allele (dropout): ")
    add_bullet(doc, "tia UV, enzyme hay thời gian làm đứt mạch ADN. Đoạn dài dễ đứt hơn, nên các locus có kích thước lớn mất tín hiệu trước.", bold_prefix="Suy thoái: ")
    add_p(doc, "Các hiện tượng này có thể bù trừ nhau, nên không công thức đếm đơn giản nào luôn đúng. Đây là lý do người ta dùng học máy.")


def chapter_3(doc):
    doc.add_heading("CHƯƠNG 3. TỔNG QUAN CÁC HƯỚNG TIẾP CẬN KĨ THUẬT", level=1)
    doc.add_heading("3.1. Bốn hướng tiếp cận", level=2)
    add_table_data(doc, "Bảng 3.1. Các hướng ước lượng NoC.", ["Hướng", "Cách đọc hồ sơ", "Ưu điểm", "Hạn chế", "Đại diện"],
        [["Quy tắc đếm", "Đếm allele ở từng locus", "Dễ giải thích, không cần huấn luyện", "Đoán thiếu khi nhiều người trùng allele", "MAC"],
         ["Mô hình xác suất", "Tính xác suất sinh ra hồ sơ với từng NoC", "Có cơ sở thống kê, dùng tần suất allele", "Chậm, cần hiệu chỉnh theo phòng thí nghiệm", f"NOCIt {c('nocit')}"],
         ["Học máy", "Tóm tắt hồ sơ thành các đặc trưng rồi phân loại", "Nhanh, cần ít dữ liệu", "Phụ thuộc đặc trưng do người thiết kế", f"PACE {c('pace', 'pacegf')}, cây quyết định {c('tree')}"],
         ["Học sâu", "Học trực tiếp từ đỉnh hoặc tín hiệu thô", "Tự tìm đặc trưng", "Cần nhiều dữ liệu, dễ học thuộc", f"TAWSEEM {c('tawseem')}, deepNoC {c('deepnoc')}, smartNOC {c('smartnoc')}"]],
        col_widths=[2.2, 3.8, 3.4, 3.4, 3.4])
    doc.add_heading("3.2. Kết quả đã công bố", level=2)
    add_table_data(doc, f"Bảng 3.2. Tỷ lệ nhận đúng theo từng NoC đã công bố trên PROVEDIt GlobalFiler, trích từ bài deepNoC {c('deepnoc')}. BA là trung bình năm lớp. Đây là số của các bài, không phải kết quả của báo cáo.",
        ["Phương pháp", "1", "2", "3", "4", "5", "BA"],
        [["deepNoC", "1,000", "1,000", "0,873", "0,882", "0,782", "0,907"], ["LDA-26", "0,925", "0,970", "0,904", "0,825", "0,806", "0,886"],
         ["NOCIt", "0,806", "0,939", "0,840", "0,825", "0,573", "0,797"], ["Cây quyết định", "0,910", "0,960", "0,819", "0,602", "0,660", "0,790"],
         ["MAC", "0,627", "0,806", "0,840", "0,583", "0,087", "0,589"]],
        col_widths=[4.0, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9], right_cols=[1, 2, 3, 4, 5, 6])
    add_p(doc, "Số của deepNoC được tính lại từ ma trận nhầm lẫn ở Bảng 2 của bài gốc. Bảng 3 của bài ghi 1,000; 0,992; 0,965; 0,911; 0,927, nhưng đó là accuracy của từng lớp so với phần còn lại, luôn cao hơn tỷ lệ nhận đúng và không so được với các dòng khác. Bốn dòng còn lại bài deepNoC lấy từ nghiên cứu của Kruijver và cộng sự " + c("tree") + ", đo trên một tập hồ sơ khác.")
    add_p(doc, f"TAWSEEM {c('tawseem')} không có trong bảng vì bài chỉ báo cáo theo từng dòng locus: đúng khoảng 0,889 số dòng, không có số theo hồ sơ. PACE-GF {c('pacegf')} cũng không có vì chỉ công bố đến 4 người. NOCIt và PACE là phần mềm thương mại nên báo cáo không chạy lại được.")
    add_p(doc, f"Bài smartNOC {c('smartnoc')} chỉ ra một vấn đề lớn hơn. Khi chia ngẫu nhiên theo hồ sơ, mô hình của họ đạt balanced accuracy 0,944, so với 0,907 của deepNoC. Khi loại những người trong tập kiểm thử khỏi tập huấn luyện, con số giảm còn 0,506. PROVEDIt chỉ có 50 người cho mẫu, nên mạng có thể nhớ từng người thay vì học cách đếm. Báo cáo này vì vậy lấy cách chia tách hẳn theo người làm kết quả chính.")
    doc.add_heading("3.3. Các phương pháp được chọn", level=2)
    add_table_data(doc, "Bảng 3.3. Bảy phương pháp và lý do chọn.", ["Phương pháp", "Nhóm", "Lý do chọn"],
        [["MAC", "Quy tắc phổ biến", "Cách làm thông dụng trong pháp y, là mốc phải vượt qua"],
         ["LDA", "Học máy", "Mô hình tuyến tính, ít tham số, hợp với dữ liệu ít người"],
         ["Random Forest", "Học máy", "Mô hình phi tuyến thông dụng trên đặc trưng tổng hợp"],
         ["CNN1D", "Học sâu", "Mạng tích chập trên chiều cao đỉnh, cùng họ với mạng đối chứng trong bài smartNOC"],
         ["TAWSEEM", "Học sâu, SOTA đã công bố", "Bài báo cho đủ cấu hình nên dựng lại được, chạy nhẹ"],
         ["deepNoC rút gọn", "Học sâu, SOTA đã công bố", "Kiến trúc có thứ bậc và đầu ra phụ; thu nhỏ để chạy trên GPU 4 GB"],
         ["DeepSets", "Học sâu, đề xuất chính", "Đếm đỉnh trực tiếp và không thấy tên allele, nên khó học thuộc người"]],
        col_widths=[3.2, 4.0, 8.8])
    add_p(doc, "Mọi mô hình được huấn luyện trên một máy cá nhân có GPU RTX 2050 (4 GB). smartNOC không được dựng lại vì cần tín hiệu điện di thô, trong khi gói dữ liệu của báo cáo chỉ có bảng đỉnh. Trong bảy phương pháp chính, deepNoC là bản rút gọn, chỉ học từ dữ liệu thật như sáu phương pháp còn lại. Để so với SOTA đúng như đã công bố, TAWSEEM và deepNoC còn được dựng lại theo đúng công thức huấn luyện của bài, kể cả bước học trước trên hồ sơ mô phỏng (mục 6.5 và 7.9).")


def chapter_4(doc):
    doc.add_heading("CHƯƠNG 4. DỮ LIỆU VÀ TIỀN XỬ LÝ", level=1)
    doc.add_heading("4.1. Dữ liệu PROVEDIt", level=2)
    add_p(doc, f"Dữ liệu là gói \"PROVEDIt 1–5 Person CSVs Filtered\" của Đại học Rutgers – Camden {c('provedit', 'lftdi')}, phần GlobalFiler 29 chu kỳ trên máy ABI 3500, với ba mức thời gian tiêm 5, 15 và 25 giây. Gói này có 10.195 hồ sơ thật. Sau ngưỡng 50 RFU, 103 hồ sơ không còn đỉnh nào nên bị loại, còn 10.092 hồ sơ và 465.699 đỉnh.")
    add_table_data(doc, "Bảng 4.1. Số hồ sơ và số bộ người sau khi lọc.",
        ["NoC", "Tiêm 5 s", "Tiêm 15 s", "Tiêm 25 s", "Tổng hồ sơ", "Bộ người"],
        [["1", "2.641", "2.735", "2.711", "8.087", "50"], ["2", "176", "176", "174", "526", "8"], ["3", "162", "162", "160", "484", "7"],
         ["4", "175", "176", "176", "527", "8"], ["5", "156", "156", "156", "468", "7"]], right_cols=[1, 2, 3, 4, 5], col_widths=[2, 2.6, 2.6, 2.6, 3, 2.8])
    add_callout(doc, "Nhiều hồ sơ nhưng ít người", "Các hồ sơ của cùng một bộ người chỉ khác nhau ở lượng ADN, thời gian tiêm và cách xử lý mẫu, nên không độc lập. Toàn bộ phần hỗn hợp chỉ đến từ 30 bộ người. Đây là giới hạn lớn nhất của dữ liệu và là lý do phải chọn cách đánh giá cẩn thận.")
    add_p(doc, "Mỗi file tải về được đối chiếu với mã SHA-256 đã ghi, sai một file là dừng. Bảy phương pháp chính chỉ học từ dữ liệu thật. Hồ sơ mô phỏng chỉ dùng ở một chỗ: học trước cho deepNoC đầy đủ (mục 6.5). Mọi điểm số trong báo cáo đều đo trên hồ sơ thật.")
    doc.add_heading("4.2. Đánh dấu stutter", level=2)
    add_p(doc, "Gọi $h_a$ là chiều cao đỉnh của allele $a$ trong một locus. Đỉnh $a$ bị đánh dấu là stutter nếu nó thấp hơn hẳn đỉnh lân cận có thể đã sinh ra nó:")
    add_formula(doc, EQ["Stutter"], "4.1")
    add_p(doc, "Ba điều kiện ứng với việc PCR trượt lùi một đơn vị lặp, trượt tới một đơn vị và trượt lùi hai đơn vị. Quy tắc này chỉ dùng chiều cao đỉnh, nên áp dụng được cho mẫu thực tế. Đối chiếu với kiểu gen thật của 50 người, số đỉnh giả còn lại giảm từ 7–10 xuống dưới 0,6 mỗi hồ sơ. Đổi lại, hỗn hợp 4 người mất trung bình 1,7 allele thật.")
    doc.add_heading("4.3. Các cách biểu diễn một hồ sơ", level=2)
    add_figure(doc, "ill_overview.png", "Hình 4.1. Cùng một bảng đỉnh được biểu diễn theo năm cách cho bảy phương pháp.")
    add_table_data(doc, "Bảng 4.2. Các biểu diễn đầu vào cho mô hình có huấn luyện.", ["Biểu diễn", "Kích thước", "Nội dung", "Thấy tên allele?"],
        [["Đặc trưng tổng hợp", "51", "Số allele từng locus, MAC, TAC, số locus có từ 3 đến 8 allele, tỷ lệ chiều cao đỉnh, độ dốc suy thoái", "Không"],
         ["Ma trận", "21 × 98", "Hàng là locus, cột là số lần lặp, giá trị là log chiều cao", "Có, qua vị trí cột"],
         ["Tập đỉnh có tên", "21 × 16 × 9", "Chiều cao, tỷ lệ với đỉnh lân cận, cờ stutter, tên allele, kích thước", "Có"],
         ["Tập đỉnh ẩn danh", "21 × 16 × 7", "Như trên nhưng bỏ tên allele và kích thước", "Không"]], col_widths=[3.2, 2.4, 7.6, 2.8])
    add_p(doc, "Kích thước đoạn cũng bị bỏ ở biểu diễn ẩn danh, vì trong một locus, biết kích thước là suy ra được allele. Lượng ADN, tỷ lệ trộn và mức suy thoái đã biết trong thí nghiệm không được đưa vào bất kỳ mô hình nào.")


def algorithm(doc, title, idea, biology, figure, caption, formulas, config, weak, width=15.2):
    doc.add_heading(title, level=2)
    add_p(doc, idea, bold_prefix="Ý tưởng. ")
    add_p(doc, biology, bold_prefix="Cách đọc dữ liệu sinh học. ")
    if figure:
        add_figure(doc, figure, caption, width)
    for text, eq, number in formulas:
        if text:
            add_p(doc, text)
        add_formula(doc, EQ[eq], number)
    add_p(doc, config, bold_prefix="Cấu hình. ")
    add_p(doc, weak, bold_prefix="Điểm yếu dự kiến. ")


def chapter_5(doc, params):
    P = lambda m: f"{params[m]:,}".replace(",", ".")
    doc.add_heading("CHƯƠNG 5. CÁC THUẬT TOÁN", level=1)
    add_p(doc, "Mỗi phần dưới đây trả lời ba câu hỏi: thuật toán dựa trên ý tưởng gì, nó nhìn thấy gì trong hồ sơ ADN, và nó có thể sai ở đâu.")
    algorithm(doc, "5.1. MAC: đếm allele ở locus đông nhất",
        "Mỗi người góp nhiều nhất hai allele ở một locus. Vì vậy một locus có 5 allele cần ít nhất 3 người.",
        "MAC đếm số allele $c_l$ ở từng locus sau khi bỏ stutter, rồi chỉ giữ locus có nhiều allele nhất. Nó bỏ qua chiều cao đỉnh và 20 locus còn lại.",
        "ill_alg_mac.png", "Hình 5.1. MAC trên ba locus ví dụ.", [("Với $l$ là chỉ số locus:", "Mac", "5.1")],
        "Không có tham số cần học. Kết quả được giới hạn trong khoảng 1 đến 5.",
        "Cần ít nhất 9 allele ở một locus mới đoán được 5 người. Điều này hiếm khi xảy ra vì nhiều người mang chung allele.", 14.5)
    algorithm(doc, "5.2. LDA: ranh giới tuyến tính giữa các nhóm NoC",
        "LDA giả định các hồ sơ cùng NoC tạo thành một đám mây dạng chuẩn trong không gian đặc trưng, và mọi đám mây có cùng hình dạng. Ranh giới giữa hai nhóm khi đó là một mặt phẳng.",
        "Hồ sơ được tóm tắt thành 51 số có ý nghĩa sinh học. Quan trọng nhất là số allele từng locus và tổng số allele (TAC). Khác với MAC, LDA kết hợp bằng chứng của cả 21 locus.",
        "ill_alg_ml.png", "Hình 5.2. LDA và Random Forest dùng chung 51 đặc trưng (các điểm và ngưỡng chỉ để minh họa).",
        [("", "Tac", "5.2"), ("Hồ sơ $\\mathbf{x}$ được gán vào lớp $k$ có điểm cao nhất, với $\\mu_k$ là trung bình của lớp và $\\pi_k = 1/5$:", "Lda", "5.3"),
         ("Ma trận hiệp phương sai được kéo về dạng đơn giản để ổn định khi các đặc trưng tương quan mạnh:", "Shrink", "5.4")],
        "Hệ số $\\alpha$ được chọn trong {0,01; 0,1; 0,4} trên phần kiểm định trong.",
        "Quan hệ giữa số allele và NoC không hoàn toàn tuyến tính, nhất là khi có dropout.")
    algorithm(doc, "5.3. Random Forest: bỏ phiếu của nhiều cây quyết định",
        f"Nhiều cây quyết định được huấn luyện trên các mẫu ngẫu nhiên của dữ liệu, rồi lấy trung bình dự đoán {c('rf')}.",
        "Mỗi nút của cây hỏi một câu có ý nghĩa sinh học, chẳng hạn \"tổng số allele có vượt 80 không?\". Nhờ vậy mô hình học được các quy tắc có điều kiện, ví dụ xét thêm tỷ lệ chiều cao khi số allele nằm ở vùng khó phân biệt.",
        None, None, [("Mỗi nút chọn câu hỏi làm giảm nhiều nhất độ lẫn lớp Gini, với $p_k$ là tỷ lệ lớp $k$ trong nút:", "Gini", "5.5"), ("Dự đoán cuối là trung bình của $T = 300$ cây:", "Rf", "5.6")],
        "Kích thước lá tối thiểu và số đặc trưng mỗi nút được chọn trên phần kiểm định trong.",
        "Cây chỉ nội suy trong vùng đã thấy, nên phụ thuộc vào những bộ người có trong tập huấn luyện.")
    algorithm(doc, "5.4. CNN1D: tìm mẫu hình trên trục số lần lặp",
        f"Mạng tích chập trượt một cửa sổ nhỏ dọc dữ liệu để tìm mẫu hình cục bộ. Bài smartNOC dùng một CNN trên chiều cao đỉnh làm mô hình đối chứng {c('smartnoc')}; CNN1D ở đây cùng họ nhưng không phải bản sao của mạng đó.",
        "Hồ sơ trở thành một ảnh: 21 hàng là locus, cột là số lần lặp, độ đậm là chiều cao đỉnh. Cửa sổ rộng 5 cột nhìn thấy các allele kề nhau, nên có thể học được dạng \"đỉnh thấp ngay trước đỉnh cao\" của stutter.",
        "ill_alg_cnn.png", "Hình 5.3. CNN1D trên một hồ sơ ba người thật.", [("Kênh $c$ tại vị trí $j$ của tầng đầu tiên:", "Cnn", "5.7")],
        f"Ba khối tích chập 32, 64 và 128 kênh, dropout 0,4, tổng cộng {P('cnn1d')} tham số.",
        "Mỗi locus có trọng số riêng và vị trí cột chính là tên allele. Mạng vì thế có thể nhớ kiểu gen của từng người trong tập huấn luyện.")
    algorithm(doc, "5.5. TAWSEEM: phân loại từng locus rồi gộp lại",
        f"TAWSEEM {c('tawseem')} dùng một mạng nhiều tầng sâu để đoán NoC từ từng locus riêng lẻ.",
        "Mỗi locus là một mẫu huấn luyện. Đầu vào gồm tối đa 10 đỉnh xếp theo kích thước, mỗi đỉnh có tên allele, kích thước và chiều cao, cùng cờ báo ô trống và mã locus. Nhờ mã locus, mạng có thể học rằng 5 đỉnh ở locus đa dạng như SE33 là bình thường với 3 người, nhưng 5 đỉnh ở TPOX lại gợi ý nhiều người hơn.",
        "ill_alg_tawseem.png", "Hình 5.4. TAWSEEM dùng chung một mạng cho mọi locus.", [("Các tầng ẩn, dùng chung cho mọi locus $l$:", "TawLayer", "5.8"), ("Dự đoán của 21 locus được gộp bằng trung bình log xác suất:", "TawPool", "5.9")],
        f"Theo Bảng 5 của bài gốc: 15 tầng ẩn, 64 nơ-ron mỗi tầng, ReLU, 7 lớp dropout 0,2; {P('tawseem')} tham số. Bài không nêu cách gộp các locus thành một hồ sơ, nên công thức 5.9 là lựa chọn của báo cáo. Allele ngoài thang đo (OL) đã bị loại từ trước, và mạng dùng chung quy trình huấn luyện với các mạng khác.",
        "Mỗi lần chỉ nhìn một locus nên không học được quan hệ giữa các locus. Mạng thấy tên allele nên có nguy cơ học thuộc.")
    algorithm(doc, "5.6. deepNoC rút gọn: đỉnh, locus, hồ sơ",
        f"deepNoC {c('deepnoc')} xử lý hồ sơ theo ba tầng giống cách chuyên gia đọc: xem từng đỉnh, rồi từng locus, rồi cả hồ sơ. Ở mỗi tầng, mạng phải trả lời thêm câu hỏi phụ, và câu trả lời được đưa ngược vào nhánh chính.",
        "Ở tầng đỉnh, mạng đoán đỉnh này chứa bao nhiêu bản sao allele: 0 là đỉnh giả, 1 là một người, 2 trở lên là trùng allele hoặc đồng hợp tử. Ở tầng locus và hồ sơ, mạng đoán tỷ lệ đóng góp của từng người. Nhãn phụ lấy từ kiểu gen thật của 50 người cho mẫu và chỉ dùng khi huấn luyện.",
        "ill_alg_deepnoc.png", "Hình 5.5. deepNoC rút gọn với ba tầng và các đầu ra phụ.",
        [("Tầng đỉnh, với $\\mathbf{x}_{lp}$ là đỉnh $p$ của locus $l$:", "NocPeak", "5.10"), ("Tầng locus và tầng hồ sơ:", "NocLocus", "5.11"), ("Hàm mất mát cộng cả đầu ra chính lẫn đầu ra phụ, dùng cross-entropy cho số đếm và sai số bình phương cho tỷ lệ:", "NocLoss", "5.12")],
        f"{P('deepnoc')} tham số, dropout 0,5 chọn trên phần kiểm định trong. Khác bài gốc ở ba điểm: không học trước trên 100.000 hồ sơ mô phỏng; bỏ tần suất allele, xác suất nhãn đỉnh và tỷ lệ trộn ước lượng sẵn vì không có công cụ tương ứng; mạng nhỏ hơn. Vì vậy điểm của bản rút gọn không đại diện cho deepNoC gốc. Bản đầy đủ được trình bày ở mục 6.5.",
        "Nhiều tham số và thấy tên allele, trong khi dữ liệu chỉ có vài chục bộ người.")
    algorithm(doc, "5.7. DeepSets: đếm trên tập đỉnh ẩn danh",
        f"Các đỉnh trong một locus là một tập hợp, không có thứ tự. DeepSets {c('deepsets')} mã hóa từng đỉnh bằng cùng một mạng rồi cộng lại, nên kết quả không phụ thuộc thứ tự. Phép cộng cũng giữ được thông tin về số lượng, đúng với bản chất của bài toán đếm người.",
        "Mạng chỉ thấy chiều cao tương đối, tỷ lệ với đỉnh lân cận và cờ stutter, không thấy tên allele hay kích thước. Nhờ vậy nó khó nhận ra một kiểu gen cụ thể hơn, và phải dựa nhiều vào những dấu hiệu chung: có bao nhiêu đỉnh, đỉnh cao thấp chênh nhau ra sao, và điều đó lặp lại ở bao nhiêu locus.",
        "ill_alg_deepsets.png", "Hình 5.6. DeepSets: từ các đỉnh đến vector locus, rồi đến NoC.",
        [("Tính bất biến với mọi hoán vị $\\pi$ của các đỉnh:", "Perm", "5.13"), ("Vector của một locus, với $n_l$ là số đỉnh, $n_l^{*}$ là số đỉnh không phải stutter và $\\mathbf{e}_l$ là vector học được cho từng locus:", "Set", "5.14"), ("Gộp 21 locus thành một dự đoán:", "SetPool", "5.15")],
        f"$\\varphi$, $\\rho$ và $g$ là các mạng hai tầng, 64 nơ-ron, dropout 0,3; tổng cộng {P('deepsets')} tham số, ít hơn deepNoC rút gọn khoảng {params['deepnoc'] / params['deepsets']:.0f} lần.",
        "Không biết allele nào hiếm, allele nào phổ biến, nên không tận dụng được tần suất allele trong quần thể.")
