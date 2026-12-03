"""Sinh báo cáo đầy đủ định dạng Word (.docx) TRẮNG ĐEN HOÀN TOÀN cho dự án NoC PROVEDIt."""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "report_figures"
OUT_DOCX = ROOT / "docs" / "Bao_cao_NoC_PROVEDIt.docx"

BLACK = RGBColor(0, 0, 0)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders_academic(table):
    """Kẻ bảng kiểu học thuật trắng đen (booktabs: trên/dưới đậm, trong mảnh xám đậm)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="666666"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number_fields(run_holder_para):
    r1 = run_holder_para.add_run("Trang ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(10)
    r1.font.color.rgb = BLACK

    for field_name, sep in [("PAGE", " / "), ("NUMPAGES", "")]:
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), field_name)
        r_fld = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        rFonts = OxmlElement("w:rFonts")
        rFonts.set(qn("w:ascii"), "Times New Roman")
        rFonts.set(qn("w:hAnsi"), "Times New Roman")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "20")
        col = OxmlElement("w:color")
        col.set(qn("w:val"), "000000")
        rPr.extend([rFonts, sz, col])
        r_fld.append(rPr)
        fld.append(r_fld)
        run_holder_para._p.append(fld)
        if sep:
            rs = run_holder_para.add_run(sep)
            rs.font.name = "Times New Roman"
            rs.font.size = Pt(10)
            rs.font.color.rgb = BLACK


def setup_document() -> Document:
    doc = Document()
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.0)
        section.different_first_page_header_footer = True

        # Header trắng đen
        hdr = section.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("Báo cáo dự án: Ước lượng NoC trong hỗn hợp ADN STR (PROVEDIt)")
        hr.font.name = "Times New Roman"
        hr.font.size = Pt(9.5)
        hr.font.italic = True
        hr.font.color.rgb = BLACK

        # Footer số trang trắng đen
        ftr = section.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_page_number_fields(fp)

    # Chuẩn hóa toàn bộ style sang Times New Roman màu đen tuyệt đối
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for lvl, sz, sb, sa in [(1, 15, 14, 8), (2, 13, 12, 6), (3, 12, 8, 4)]:
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = BLACK
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True

    return doc


def add_p(doc: Document, text: str, bold_prefix: str | None = None, italic: bool = False, align=None, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK
    return p


def add_bullet(doc: Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(3)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK
    return p


def add_formula(doc: Document, formula: str, label: str = ""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(formula)
    r.font.name = "Cambria Math"
    r.font.size = Pt(11.5)
    r.font.italic = True
    r.font.color.rgb = BLACK
    if label:
        rl = p.add_run(f"      {label}")
        rl.font.name = "Times New Roman"
        rl.font.size = Pt(11)
        rl.font.color.rgb = BLACK
    return p


def add_callout(doc: Document, title: str, body: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F5F5F5")
    set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="24" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tcBorders>"
    )
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.25
    rt = p.add_run(title + "\n")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(11.5)
    rt.font.color.rgb = BLACK
    rb = p.add_run(body)
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(11)
    rb.font.color.rgb = BLACK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_code_block(doc: Document, code_text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F7F7F7")
    set_cell_margins(cell, top=90, bottom=90, left=130, right=130)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code_text.strip("\n"))
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    r.font.color.rgb = BLACK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_table_data(doc: Document, caption: str, headers: list[str], rows: list[list[str]], col_widths=None, right_cols=None):
    right_cols = set(right_cols or [])
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(6)
    pc.paragraph_format.space_after = Pt(4)
    pc.paragraph_format.keep_with_next = True
    rc = pc.add_run(caption)
    rc.bold = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(11)
    rc.font.color.rgb = BLACK

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders_academic(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "EAEAEA")
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.font.color.rgb = BLACK

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        is_bold_row = str(row_vals[0]).startswith("**")
        for j, val in enumerate(row_vals):
            txt = str(val).replace("**", "")
            cell = row.cells[j]
            set_cell_shading(cell, "FFFFFF")
            set_cell_margins(cell, top=55, bottom=55, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(txt)
            r.bold = is_bold_row
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.color.rgb = BLACK

    if col_widths:
        for row in tbl.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Cm(w)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, filename: str, caption: str, width_cm: float = 15.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(FIG_DIR / filename), width=Cm(width_cm))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(8)
    rc = pc.add_run(caption)
    rc.italic = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)
    rc.font.color.rgb = BLACK


def build_cover_page(doc: Document):
    # Khung viền bìa trắng đen trang trọng
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.0)
    set_cell_margins(cell, top=320, bottom=320, left=260, right=260)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="double" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="double" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="double" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:right w:val="double" w:sz="12" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        )
    )

    def _cp(txt, size=12, bold=False, italic=False, sb=0, sa=6, align=WD_ALIGN_PARAGRAPH.CENTER):
        p = cell.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(sb)
        p.paragraph_format.space_after = Pt(sa)
        p.paragraph_format.line_spacing = 1.3
        r = p.add_run(txt)
        r.bold = bold
        r.italic = italic
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.font.color.rgb = BLACK
        return p

    # Xóa paragraph rỗng mặc định ở đầu cell bằng cách dùng nó cho dòng đầu
    p0 = cell.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_after = Pt(2)
    r0 = p0.add_run("ĐẠI HỌC BÁCH KHOA HÀ NỘI")
    r0.bold = True
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(14)
    r0.font.color.rgb = BLACK

    _cp("KHOA / VIỆN: [ĐIỀN TÊN KHOA / TRƯỜNG]", size=12, bold=True, sa=4)
    _cp("________________________________________", size=11, sa=40)
    _cp("BÁO CÁO ĐỒ ÁN / DỰ ÁN NGHIÊN CỨU", size=15, bold=True, sa=14)
    _cp(
        "ƯỚC LƯỢNG SỐ NGƯỜI ĐÓNG GÓP (NoC)\nTRONG HỖN HỢP ADN STR BẰNG HỌC MÁY VÀ HỌC SÂU",
        size=18,
        bold=True,
        sa=10,
    )
    _cp(
        "Thực nghiệm toàn diện trên bộ dữ liệu pháp y PROVEDIt (GlobalFiler 29 chu kỳ)",
        size=13,
        italic=True,
        sa=54,
    )

    info_lines = [
        "Sinh viên thực hiện:       [Điền họ và tên]",
        "Mã số sinh viên:           [Điền MSSV]",
        "Lớp / Chương trình:        [Điền lớp]",
        "Giảng viên hướng dẫn:      [Điền họ tên GVHD]",
        "Mã nguồn dự án:            noc_project (Python 3.12 / PyTorch / scikit-learn / XGBoost)",
    ]
    for line in info_lines:
        p = _cp(line, size=12, align=WD_ALIGN_PARAGRAPH.LEFT, sa=6)
        p.paragraph_format.left_indent = Cm(1.4)

    _cp("", size=12, sa=72)
    _cp("HÀ NỘI – NĂM 2026", size=12, bold=True, sa=4)

    doc.add_page_break()


def build_front_matter(doc: Document):
    # Mục lục
    doc.add_heading("MỤC LỤC", level=1)
    toc_items = [
        ("TÓM TẮT", ""),
        ("DANH MỤC TỪ VIẾT TẮT", ""),
        ("DANH MỤC BẢNG BIỂU VÀ HÌNH VẼ", ""),
        ("CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN", ""),
        ("   1.1. Bối cảnh pháp y và vai trò của phân tích ADN STR", ""),
        ("   1.2. Thách thức của hỗn hợp ADN nhiều người đóng góp", ""),
        ("   1.3. Hạn chế của phương pháp truyền thống (MAC) và động lực AI", ""),
        ("   1.4. Mục tiêu, câu hỏi nghiên cứu và đóng góp chính", ""),
        ("   1.5. Bố cục báo cáo", ""),
        ("CHƯƠNG 2. CƠ SỞ LÝ THUYẾT", ""),
        ("   2.1. Dấu chuẩn STR, phản ứng PCR và điện di mao quản (EPG)", ""),
        ("   2.2. Các hiện tượng sinh học gây nhiễu trong hỗn hợp ADN", ""),
        ("   2.3. Bộ kit GlobalFiler (29 chu kỳ) và 21 locus autosomal", ""),
        ("   2.4. Phát biểu toán học bài toán NoC và quy tắc MAC", ""),
        ("   2.5. Học máy cổ điển trên dữ liệu bảng: Random Forest và XGBoost", ""),
        ("   2.6. Học sâu cổ điển: MLP, 1D-CNN, BiGRU/Attention và HybridNet", ""),
        ("   2.7. Mất cân bằng lớp, chống rò rỉ dữ liệu, hiệu chỉnh xác suất và XAI", ""),
        ("CHƯƠNG 3. DỮ LIỆU PROVEDIT VÀ THIẾT KẾ PIPELINE HỆ THỐNG", ""),
        ("   3.1. Kiến trúc tổng thể Pipeline 7 bước và tổ chức mã nguồn", ""),
        ("   3.2. Bộ dữ liệu thực tế PROVEDIt GlobalFiler (6 file CSV, 10.195 mẫu)", ""),
        ("   3.3. Bước 01: Trích nhãn từ Naming Convention và tối ưu parse bảng 303 cột", ""),
        ("   3.4. Bước 02: Tiền xử lý AT = 50 RFU, lọc marker giới tính/Y và chuẩn hóa RFU kép", ""),
        ("   3.5. Bước 03: Chia tập chống rò rỉ theo genotype_set và 5-fold Group CV", ""),
        ("   3.6. Bước 04: Biểu diễn A (47 đặc trưng) và Biểu diễn B (ma trận 21 x 45)", ""),
        ("   3.7. Bước 05–06: Thiết kế 3 Baseline, 4 mô hình DL và Benchmark 5 seeds", ""),
        ("   3.8. Bước 07: Hệ thống phân tích sâu và kiểm thử tự động (26/26 pytest)", ""),
        ("CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH SÂU", ""),
        ("   4.1. Thống kê dữ liệu thực tế và phân bố tập chia Train/Val/Test", ""),
        ("   4.2. Kết quả Benchmark tổng hợp 7 mô hình x 5 seeds", ""),
        ("   4.3. Hiệu năng theo từng lớp NoC và ma trận nhầm lẫn", ""),
        ("   4.4. Phân tích chuyên sâu sự nhầm lẫn giữa NoC 3 và NoC 4", ""),
        ("   4.5. Hiệu chỉnh xác suất (ECE và Temperature Scaling)", ""),
        ("   4.6. Phân tích lỗi theo điều kiện sinh học (DNA, Humic acid, Suy thoái, Tỷ lệ trộn)", ""),
        ("   4.7. Giải thích mô hình: Permutation Importance và 1D Gradient Saliency", ""),
        ("   4.8. Thảo luận nguyên nhân Biểu diễn A vượt trội Biểu diễn B", ""),
        ("CHƯƠNG 5. KẾT LUẬN, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN", ""),
        ("TÀI LIỆU THAM KHẢO", ""),
        ("PHỤ LỤC A. CẤU HÌNH THỰC NGHIỆM (configs/default.yaml)", ""),
        ("PHỤ LỤC B. HƯỚNG DẪN CÀI ĐẶT VÀ TÁI LẬP TOÀN BỘ KẾT QUẢ", ""),
    ]
    for title, _ in toc_items:
        is_major = not title.startswith("   ")
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(title)
        r.bold = is_major
        r.font.name = "Times New Roman"
        r.font.size = Pt(11 if is_major else 10.5)
        r.font.color.rgb = BLACK

    doc.add_page_break()

    # Danh mục từ viết tắt
    doc.add_heading("DANH MỤC TỪ VIẾT TẮT", level=1)
    abbr_rows = [
        ["NoC", "Number of Contributors", "Số người đóng góp trong hỗn hợp ADN"],
        ["STR", "Short Tandem Repeats", "Đoạn lặp ngắn nối tiếp"],
        ["EPG", "Electropherogram", "Đồ thị điện di mao quản"],
        ["RFU", "Relative Fluorescence Units", "Đơn vị cường độ huỳnh quang tương đối"],
        ["AT", "Analytical Threshold", "Ngưỡng phân tích lọc nhiễu nền (50 RFU)"],
        ["PHR", "Peak Height Ratio", "Tỷ lệ cân bằng chiều cao đỉnh"],
        ["MAC", "Maximum Allele Count", "Phương pháp ước lượng NoC theo số allele cực đại"],
        ["OL", "Out-of-Ladder", "Đỉnh nằm ngoài thang allele chuẩn"],
        ["PROVEDIt", "Project Research Openness for Validation with Empirical Data", "Cơ sở dữ liệu hỗn hợp ADN thực nghiệm (ĐH Rutgers)"],
        ["GF", "GlobalFiler", "Bộ kit khuếch đại 24 marker STR (21 autosomal)"],
        ["RF / XGB", "Random Forest / XGBoost", "Rừng ngẫu nhiên / Extreme Gradient Boosting"],
        ["MLP", "Multilayer Perceptron", "Mạng nơ-ron truyền thẳng đa tầng"],
        ["CNN1D", "1D Convolutional Neural Network", "Mạng tích chập một chiều"],
        ["BiGRU", "Bidirectional Gated Recurrent Unit", "Mạng hồi quy cổng hai chiều"],
        ["ECE", "Expected Calibration Error", "Sai số hiệu chỉnh xác suất kỳ vọng"],
        ["XAI", "Explainable Artificial Intelligence", "Trí tuệ nhân tạo có khả năng giải thích"],
    ]
    add_table_data(
        doc,
        "Bảng 0.1. Danh mục các ký hiệu và từ viết tắt sử dụng trong báo cáo.",
        ["Viết tắt", "Thuật ngữ tiếng Anh", "Nghĩa tiếng Việt"],
        abbr_rows,
        col_widths=[2.5, 6.5, 7.0],
    )

    # Danh mục bảng và hình
    doc.add_heading("DANH MỤC BẢNG BIỂU VÀ HÌNH VẼ", level=1)
    add_p(doc, "Danh mục bảng biểu chính: Bảng 2.1 (24 marker của GlobalFiler), Bảng 3.1 (Cấu trúc mô-đun mã nguồn), Bảng 3.2 (Thống kê 6 file PROVEDIt GlobalFiler), Bảng 3.3 (Phân bố split chống rò rỉ), Bảng 3.4 (47 đặc trưng Biểu diễn A), Bảng 3.5 (Kiến trúc và số tham số 4 mô hình DL), Bảng 3.6 (26 kiểm thử tự động pytest), Bảng 4.1 (Tổng hợp Benchmark 7 mô hình x 5 seeds), Bảng 4.2 (Độ chính xác từng lớp NoC), Bảng 4.3 (Nhầm lẫn cặp NoC 3 vs 4), Bảng 4.4 (Hiệu chỉnh xác suất), Bảng 4.5 (Lỗi theo điều kiện sinh học), Bảng 4.6 (Top đặc trưng & Top locus quan trọng).")
    add_p(doc, "Danh mục hình vẽ chính: Hình 3.1 (Sơ đồ tổng thể Pipeline 7 bước), Hình 4.1 (Phân bố 10.195 mẫu và 80 nhóm genotype_set), Hình 4.2 (So sánh Accuracy, Macro-F1 và ECE của 7 mô hình), Hình 4.3 (Ma trận nhầm lẫn RF và MLP tốt nhất), Hình 4.4 (Reliability Diagram trước và sau Temperature Scaling), Hình 4.5 (Phân tích lỗi theo nồng độ DNA, Humic acid và suy thoái), Hình 4.6 (Permutation Importance và 1D Gradient Saliency).")

    # Tóm tắt
    doc.add_heading("TÓM TẮT", level=1)
    add_p(
        doc,
        "Ước lượng chính xác số người đóng góp (Number of Contributors – NoC) trong các mẫu hỗn hợp ADN STR là bước tiền đề quan trọng nhất trong khoa học hình sự hiện đại, ảnh hưởng trực tiếp tới kết quả giải chập kiểu gen và tính toán tỷ số hợp lý (Likelihood Ratio). Phương pháp truyền thống phổ biến nhất là đếm số allele cực đại (Maximum Allele Count – MAC) thường xuyên ước lượng thiếu khi số người đóng góp lớn hơn 2 do hiện tượng chồng lấn allele (allele sharing), mất đỉnh (dropout), suy thoái ADN và ức chế PCR, hoặc ước lượng thừa khi xuất hiện đỉnh stutter.",
    )
    add_p(
        doc,
        "Trong dự án này, chúng tôi xây dựng hoàn chỉnh một hệ thống thực nghiệm 7 bước chuẩn hóa, tái lập và chống rò rỉ dữ liệu nghiêm ngặt theo nhóm kiểu gen (genotype_set) trên toàn bộ 10.195 mẫu thực tế của bộ dữ liệu PROVEDIt GlobalFiler (29 chu kỳ, 6 file CSV ở 3 mức thời gian tiêm 5s, 15s, 25s). Hệ thống so sánh công bằng hai dạng biểu diễn dữ liệu — Biểu diễn A (47 đặc trưng pháp y thủ công) và Biểu diễn B (ma trận có cấu trúc 21 locus x 45 allele) — trên 7 mô hình gồm 3 baseline (MAC, Random Forest, XGBoost) và 4 kiến trúc Học sâu (MLP, CNN1D, BiGRU với Attention Pooling, HybridNet), lặp lại qua 5 hạt giống ngẫu nhiên (seeds 42..46).",
    )
    add_p(
        doc,
        "Kết quả thực nghiệm trên tập kiểm thử độc lập (1.703 mẫu, không rò rỉ bộ người đóng góp) cho thấy các mô hình trên Biểu diễn A vượt trội hoàn toàn quy tắc MAC (Accuracy 46,98%, Macro-F1 0,3217, ECE 0,5302): Random Forest đạt Accuracy 90,24% (± 0,32%) và Macro-F1 0,5636 (± 0,0156); MLP đạt 89,59% (± 0,71%) và Macro-F1 0,5395 (± 0,0234) với độ hiệu chỉnh xuất sắc (ECE tốt nhất 0,0119); XGBoost đạt 89,55% (± 0,12%) và ECE trung bình thấp nhất (0,0414 ± 0,0022). Ngược lại, các mạng học sâu thuần trên Biểu diễn B (CNN1D: Macro-F1 0,1805; SeqRNN: 0,1765) gặp khó khăn do tính thưa cực cao (>90% ô bằng 0) và số nhóm genotype_set giới hạn (7–8 nhóm cho mỗi lớp NoC 2..5). Phân tích lỗi và giải thích mô hình (Permutation Importance, 1D Gradient Saliency) khẳng định vai trò quyết định của số locus có >= 3 allele, đặc trưng stutter, MAC, PHR, nồng độ chất ức chế Humic acid, suy thoái siêu âm và hiện tượng nhầm lẫn giữa NoC 3 với NoC 4.",
    )
    doc.add_page_break()


def build_chapter_1(doc: Document):
    doc.add_heading("CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN", level=1)

    doc.add_heading("1.1. Bối cảnh pháp y và vai trò của phân tích ADN STR", level=2)
    add_p(
        doc,
        "Trong khoa học hình sự và giám định pháp y hiện đại, phân tích các đoạn lặp ngắn nối tiếp (Short Tandem Repeats – STR) trên nhiễm sắc thể thường là phương pháp định danh cá thể tiêu chuẩn trên toàn cầu. Nhờ độ nhạy rất cao của phản ứng khuếch đại chuỗi polymerase (PCR) kết hợp kỹ thuật điện di mao quản (Capillary Electrophoresis), các phòng thí nghiệm có thể thu được hồ sơ ADN ngay cả từ lượng dấu vết sinh học cực nhỏ như vết máu khô, nước bọt hoặc tế bào biểu bì tiếp xúc (touch DNA).",
    )
    add_p(
        doc,
        "Tuy nhiên, phần lớn mẫu hiện trường trong thực tế không phải mẫu đơn nguồn (single-source) mà là hỗn hợp ADN (DNA mixtures) chứa vật liệu di truyền của từ 2 đến 5 người (hoặc nhiều hơn). Trước khi các hệ thống giải chập kiểu gen xác suất (như STRmix, EuroForMix) có thể tính toán tỷ số hợp lý (Likelihood Ratio – LR) để đánh giá khả năng một cá thể có mặt trong mẫu hay không, hệ thống bắt buộc phải được cung cấp tham số đầu vào quan trọng nhất: số người đóng góp (Number of Contributors – NoC).",
    )
    add_callout(
        doc,
        "Tác động nghiêm trọng khi ước lượng sai NoC trong giám định pháp y:",
        "• Ước lượng thiếu (Underestimation): Có thể loại trừ nhầm người đóng góp thực sự khỏi mẫu chứng cứ hoặc làm sai lệch mạnh giá trị LR theo hướng bất lợi.\n"
        "• Ước lượng thừa (Overestimation): Làm phình không gian trạng thái tổ hợp kiểu gen, tăng độ bất định thống kê và kéo dài chi phí tính toán MCMC lên nhiều lần.",
    )

    doc.add_heading("1.2. Thách thức của hỗn hợp ADN nhiều người đóng góp", level=2)
    add_p(
        doc,
        "Nếu mỗi người đóng góp đều dị hợp tử, không trùng allele với ai và tín hiệu hoàn hảo, thì một hỗn hợp K người sẽ tạo ra đúng 2K đỉnh tại mỗi locus. Trên thực tế, ước lượng NoC là một bài toán suy luận ngược đầy thách thức do sự tương tác phi tuyến của ít nhất 5 yếu tố sinh học và kỹ thuật:",
    )
    add_bullet(doc, "Nhiều cá thể trong quần thể mang chung cùng một giá trị allele (ví dụ allele phổ biến 15, 16 tại locus D3S1358), khiến các đỉnh trùng vị trí cộng gộp chiều cao vào nhau và làm giảm số đỉnh quan sát được.", bold_prefix="Chồng lấn allele (Allele Sharing): ")
    add_bullet(doc, "Khi tổng lượng ADN thấp (<= 0,05 ng) hoặc tỷ lệ trộn rất lệch (ví dụ 1:9 hay 1:1:4:1), các đỉnh của người đóng góp phụ có thể rơi xuống dưới ngưỡng phân tích AT = 50 RFU và biến mất hoàn toàn.", bold_prefix="Mất đỉnh (Allele Dropout): ")
    add_bullet(doc, "Trong quá trình nhân bản PCR, enzyme polymerase bị trượt tạo ra các đỉnh nhiễu ở vị trí -1 đơn vị lặp so với đỉnh thật (thường chiếm 5%–15% chiều cao đỉnh chính), dễ bị nhầm với allele thật của người đóng góp phụ.", bold_prefix="Đỉnh giả (Stutter Artifacts): ")
    add_bullet(doc, "Tác động của enzyme DNase I, tia UV hoặc sóng siêu âm (Sonication) làm đứt gãy mạch ADN; các locus có kích thước đoạn (bp) lớn bị suy giảm cường độ RFU nhanh hơn nhiều so với locus nhỏ.", bold_prefix="Suy thoái ADN (Degradation): ")
    add_bullet(doc, "Các tạp chất môi trường như axit humic (Humic acid trong đất) ức chế hoạt tính polymerase, làm suy giảm chiều cao đỉnh toàn cục và tăng độ nhiễu ngẫu nhiên.", bold_prefix="Chất ức chế PCR (Inhibition): ")

    doc.add_heading("1.3. Hạn chế của phương pháp truyền thống (MAC) và động lực AI", level=2)
    add_p(
        doc,
        "Phương pháp kinh điển được áp dụng phổ biến trong nhiều thập kỷ qua là quy tắc đếm số allele cực đại (Maximum Allele Count – MAC): lấy số allele lớn nhất quan sát được trên toàn bộ các locus rồi chia 2 và làm tròn lên. Mặc dù cực kỳ đơn giản và dễ diễn giải, MAC tồn tại ba điểm yếu cố hữu: (i) chỉ dựa vào đúng một locus cực trị mà bỏ qua thông tin từ toàn bộ 20 locus còn lại; (ii) hoàn toàn bỏ qua thông tin định lượng về chiều cao đỉnh (RFU), tỷ lệ cân bằng đỉnh (PHR) và độ dốc suy thoái; (iii) đánh giá thiếu rất mạnh ở các hỗn hợp từ 3–5 người và nhạy cảm trước đỉnh stutter vượt ngưỡng.",
    )
    add_p(
        doc,
        "Sự ra đời của cơ sở dữ liệu công khai quy mô lớn PROVEDIt (Alfonse et al., 2018) với hàng chục nghìn hồ sơ hỗn hợp ADN thực nghiệm có nhãn chuẩn đã mở ra hướng tiếp cận dựa trên Học máy (Machine Learning) và Học sâu (Deep Learning). Các mô hình học từ dữ liệu có khả năng khai thác đồng thời phân bố số lượng allele trên tất cả các locus, cường độ tín hiệu RFU, tương quan PHR, mẫu hình suy thoái và stutter, đồng thời cung cấp phân phối xác suất có thể hiệu chỉnh được.",
    )

    doc.add_heading("1.4. Mục tiêu, câu hỏi nghiên cứu và đóng góp chính", level=2)
    add_p(doc, "Dự án hướng tới mục tiêu xây dựng một quy trình thực nghiệm khép kín, chuẩn hóa và tái lập để giải quyết bài toán ước lượng NoC 5 lớp (1 đến 5 người) trên dữ liệu PROVEDIt GlobalFiler, trả lời 3 câu hỏi nghiên cứu chính:")
    add_bullet(doc, "Học máy cổ điển (Random Forest, XGBoost) và Học sâu (MLP, CNN1D, SeqRNN, HybridNet) cải thiện độ chính xác, Macro-F1 và độ hiệu chỉnh xác suất (ECE) ở mức nào so với phương pháp truyền thống MAC?", bold_prefix="RQ1: ")
    add_bullet(doc, "Giữa Biểu diễn A (vector 47 đặc trưng pháp y thủ công) và Biểu diễn B (ma trận có cấu trúc 21 locus x 45 allele), biểu diễn nào phù hợp hơn trong điều kiện chia nhóm nghiêm ngặt không rò rỉ dữ liệu?", bold_prefix="RQ2: ")
    add_bullet(doc, "Mô hình thường mắc lỗi ở những điều kiện sinh học nào (nồng độ ADN, chất ức chế Humic acid, mức suy thoái, cặp NoC 3 vs 4) và các đặc trưng/locus nào chi phối quyết định dự đoán?", bold_prefix="RQ3: ")

    add_p(doc, "Các đóng góp kỹ thuật và thực nghiệm chính của dự án gồm:")
    add_bullet(doc, "Thiết kế và cài đặt hoàn chỉnh pipeline 7 bước tuần tự (01_parse_data.py đến 07_analyze.py) cùng hệ thống benchmark đa seed và 26 kiểm thử tự động (pytest), đạt 0 lỗi và không còn mục TODO.")
    add_bullet(doc, "Áp dụng cơ chế chống rò rỉ dữ liệu đa tầng: chia tập theo nhóm genotype_set có kiểm chứng tự động (assert_no_leakage), xây dựng từ điển allele của Biểu diễn B chỉ trên tập train, fit StandardScaler chỉ trên tập train và tuyệt đối không đưa metadata vào đặc trưng.")
    add_bullet(doc, "Thực nghiệm đầy đủ trên 10.195 mẫu PROVEDIt GlobalFiler thật (6 file CSV, 3 mức thời gian tiêm 5s/15s/25s) với 7 mô hình x 5 seeds (35 lượt đánh giá), tích hợp hiệu chỉnh xác suất Temperature Scaling, phân tích lỗi sinh học và giải thích mô hình (Permutation Importance, 1D Saliency).")

    doc.add_heading("1.5. Bố cục báo cáo", level=2)
    add_p(
        doc,
        "Phần còn lại của báo cáo được tổ chức như sau: Chương 2 trình bày cơ sở lý thuyết về sinh học STR, bộ kit GlobalFiler và nền tảng toán học của các mô hình học máy, học sâu, hiệu chỉnh và giải thích mô hình. Chương 3 mô tả chi tiết bộ dữ liệu PROVEDIt thực tế và thiết kế kỹ thuật từng bước trong pipeline 7 bước. Chương 4 trình bày toàn bộ kết quả thực nghiệm, so sánh benchmark 5 seeds, phân tích ma trận nhầm lẫn, hiệu chỉnh xác suất, phân tích lỗi theo yếu tố sinh học và giải thích mô hình. Chương 5 tổng kết các phát hiện chính, chỉ ra hạn chế và đề xuất hướng phát triển tiếp theo.",
    )
    doc.add_page_break()


def build_chapter_2(doc: Document):
    doc.add_heading("CHƯƠNG 2. CƠ SỞ LÝ THUYẾT", level=1)

    doc.add_heading("2.1. Dấu chuẩn STR, phản ứng PCR và điện di mao quản (EPG)", level=2)
    add_p(
        doc,
        "Đoạn lặp ngắn nối tiếp (STR) là các vùng ADN không mã hóa chứa đơn vị cơ sở dài 2–6 cặp base (phổ biến nhất là 4 cặp base – tetranucleotide) lặp liên tiếp nhau. Số lần lặp tại một vị trí xác định trên nhiễm sắc thể (locus) tạo nên giá trị allele của cá thể đó (ví dụ allele 14, 15, hoặc microvariant không nguyên như 9.3 tại locus TH01). Vì con người là sinh vật lưỡng bội, tại mỗi locus nhiễm sắc thể thường (autosomal), mỗi cá thể mang hai allele: giống nhau ở trạng thái đồng hợp tử (tạo 1 đỉnh cao trên phổ điện di) hoặc khác nhau ở trạng thái dị hợp tử (tạo 2 đỉnh có chiều cao tương đương nhau).",
    )
    add_p(
        doc,
        "Quy trình tạo dữ liệu số từ mẫu sinh học gồm ba bước: (1) Định lượng tổng khối lượng ADN bằng qPCR (Quantifiler Trio) để xác định template_ng và chỉ số suy thoái Q; (2) Khuếch đại đồng thời nhiều locus bằng Multiplex PCR (29 chu kỳ đối với GlobalFiler) có gắn thuốc nhuộm huỳnh quang; (3) Tách các đoạn ADN theo kích thước (size_bp) bằng điện di mao quản trên thiết bị ABI 3500 với thời gian tiêm xác định (5 giây, 15 giây hoặc 25 giây). Cường độ phát quang tại mỗi vị trí được phần mềm GeneMapper ID-X gọi đỉnh thành bộ thông số (locus, allele, height [RFU], size_bp, dye).",
    )

    doc.add_heading("2.2. Các hiện tượng sinh học gây nhiễu trong hỗn hợp ADN", level=2)
    add_p(
        doc,
        "Trong hỗn hợp ADN đa nguồn, mối quan hệ giữa số người đóng góp thật và hình dạng phổ điện di bị biến dạng mạnh bởi bốn cơ chế vật lý–sinh học:",
    )
    add_bullet(doc, "Khi nhiều cá thể chia sẻ chung allele a tại locus l, tín hiệu đo được xấp xỉ tổng các thành phần: h(a) = sum_k h_k(a). Hệ quả là số đỉnh quan sát giảm xuống và tỷ lệ chiều cao giữa các đỉnh trong cùng locus (Peak Height Ratio – PHR) trở nên mất cân bằng.", bold_prefix="Chồng lấn allele (Allele Sharing) và PHR: ")
    add_bullet(doc, "Do trượt mạch trong chu kỳ PCR, một đỉnh chính tại allele a có thể sinh đỉnh phụ stutter tại vị trí a - 1 với chiều cao thường nằm trong khoảng 5%–15% đỉnh chính (ngưỡng sàng lọc thực nghiệm < 25% đỉnh liền kề +1 lặp). Ở hỗn hợp tỷ lệ trộn lệch, đỉnh stutter của người đóng góp chính có chiều cao ngang bằng allele thật của người đóng góp phụ.", bold_prefix="Nhiễu Stutter: ")
    add_bullet(doc, "Nếu lượng ADN đầu vào nhỏ hoặc mẫu bị ức chế, biên độ đỉnh ngẫu nhiên rơi dưới ngưỡng phân tích AT = 50 RFU (dropout), khiến locus chỉ còn 0 hoặc 1 allele. Số lượng locus có 0–1 allele (n_loci_dropout) là chỉ báo thực nghiệm quan trọng cho mức độ mất thông tin.", bold_prefix="Allele Dropout và ngưỡng phân tích AT: ")
    add_bullet(doc, "Enzyme DNase I, bức xạ UV và siêu âm cắt đứt ngẫu nhiên mạch ADN khiến xác suất giữ nguyên đoạn dài giảm theo hàm mũ của chiều dài đoạn (size_bp), biểu diễn qua hệ số góc hồi quy âm của log(1 + height) theo size_bp (degradation_slope < 0). Axit humic ức chế Taq polymerase làm giảm tổng RFU và tăng phương sai gọi đỉnh.", bold_prefix="Suy thoái ADN và Ức chế PCR: ")

    doc.add_heading("2.3. Bộ kit GlobalFiler (29 chu kỳ) và 21 locus autosomal", level=2)
    add_p(
        doc,
        "Bộ kit GlobalFiler khuếch đại đồng thời 24 marker chia trên 5 kênh màu huỳnh quang (Blue, Green, Yellow, Red, Purple). Trong đó có 21 locus nhiễm sắc thể thường (autosomal STR) dùng chung cho cả hai giới và 3 marker giới tính/nhiễm sắc thể Y (AMEL, Yindel, DYS391). Vì các marker Y chỉ xuất hiện khi có người đóng góp nam giới, chuẩn thực hành pháp y và thiết kế hệ thống loại bỏ 3 marker này để đảm bảo tín hiệu đầu vào đồng nhất trên 21 locus autosomal (Bảng 2.1).",
    )
    add_table_data(
        doc,
        "Bảng 2.1. Phân bố 24 marker trong bộ kit GlobalFiler (29 chu kỳ, máy ABI 3500).",
        ["Kênh màu (Dye)", "Các locus autosomal giữ lại (21 locus)", "Marker loại bỏ (3 marker)"],
        [
            ["Blue (B)", "D3S1358, vWA, D16S539, CSF1PO, TPOX", "Không"],
            ["Green (G)", "D8S1179, D21S11, D18S51", "Yindel (Y-STR)"],
            ["Yellow (Y)", "D2S441, D19S433, TH01, FGA", "AMEL (giới tính X/Y)"],
            ["Red (R)", "D22S1045, D5S818, D13S317, D7S820, SE33", "Không"],
            ["Purple (P)", "D10S1248, D1S1656, D12S391, D2S1338", "DYS391 (Y-STR)"],
        ],
        col_widths=[3.2, 8.8, 4.0],
    )

    doc.add_heading("2.4. Phát biểu toán học bài toán NoC và quy tắc MAC", level=2)
    add_p(
        doc,
        "Xét tập mẫu D = {(x_i, y_i, g_i)}_{i=1..N}, trong đó x_i là biểu diễn hồ sơ điện di sau tiền xử lý của mẫu i, y_i thuộc {1, 2, ..., C} là nhãn số người đóng góp thật (C = 5), và g_i là khóa nhóm bộ kiểu gen (genotype_set). Mục tiêu của học có giám sát là học hàm dự đoán phân phối xác suất f_theta: X -> Delta^(C-1) cực tiểu hóa hàm mất mát Cross-Entropy có trọng số lớp:",
    )
    add_formula(doc, "L(θ) = - (1 / N) · Σ_{i=1..N} w_{y_i} · log f_θ(x_i)_{y_i}", "(2.1)")
    add_p(
        doc,
        "Baseline quy tắc MAC (Maximum Allele Count) ước lượng trực tiếp từ véc-tơ số allele trên L = 21 locus c_i = (c_{i,1}, ..., c_{i,L}) mà không cần huấn luyện:",
    )
    add_formula(doc, "ŷ_i^{MAC} = min( C,  max( 1,  ceil( max_{l=1..L} c_{i,l} / 2 ) ) )", "(2.2)")

    doc.add_heading("2.5. Học máy cổ điển trên dữ liệu bảng: Random Forest và XGBoost", level=2)
    add_p(
        doc,
        "Random Forest (Breiman, 2001) kết hợp B cây quyết định huấn luyện độc lập trên các tập mẫu bootstrap với tập con ngẫu nhiên đặc trưng tại mỗi nút chia nhằm giảm phương sai và chống overfitting. Mỗi nút tối ưu độ giảm chỉ số bất thuần Gini G(t) = 1 - sum_c p_{t,c}^2; xác suất dự đoán cuối là trung bình cộng xác suất trên B cây. Với dữ liệu mất cân bằng, tham số class_weight='balanced' tự động nhân trọng số nghịch đảo tần suất lớp trong hàm tiêu chí chia nút.",
    )
    add_p(
        doc,
        "XGBoost (Chen & Guestrin, 2016) xây dựng chuỗi cây quyết định cộng tính F_t(x) = F_{t-1}(x) + eta * f_t(x) dựa trên khai triển Taylor bậc hai của hàm mất mát đa lớp (multi:softprob) kèm điều chuẩn cấu trúc cây Omega(f) = gamma * T + 0.5 * lambda * ||w||^2:",
    )
    add_formula(doc, "J^{(t)} = Σ_{i=1..N} α_i [ g_i f_t(x_i) + ½ h_i f_t(x_i)^2 ] + Ω(f_t)", "(2.3)")
    add_p(
        doc,
        "Trong đó g_i, h_i là đạo hàm bậc 1 và bậc 2 theo logit dự đoán, còn alpha_i là trọng số mẫu (sample_weight) giúp cân bằng đóng góp gradient giữa lớp đa số NoC=1 và các lớp thiểu số NoC=2..5.",
    )

    doc.add_heading("2.6. Học sâu cổ điển: MLP, 1D-CNN, BiGRU/Attention và HybridNet", level=2)
    add_bullet(doc, "Gồm chuỗi tầng kết nối đầy đủ Linear -> BatchNorm1d -> ReLU -> Dropout lặp theo các chiều ẩn (256, 128) trước tầng Linear đầu ra. BatchNorm ổn định phân bố kích hoạt theo mini-batch, trong khi Dropout (p = 0,3) hạn chế overfitting khi số nhóm kiểu gen hữu hạn.", bold_prefix="Mạng nơ-ron đa tầng (MLP – Biểu diễn A): ")
    add_bullet(doc, "Xử lý trực tiếp ma trận cấu trúc X thuộc R^(L x M) bằng các bộ lọc tích chập 1D (kernel k = 3) trượt dọc trục allele (scan_axis='allele', kênh = 21 locus) hoặc dọc chuỗi locus (scan_axis='locus'), tiếp nối bởi BatchNorm, ReLU, MaxPool1d và Global Average Pooling để bất biến theo chiều dài trục allele.", bold_prefix="Mạng tích chập một chiều (CNN1D – Biểu diễn B): ")
    add_bullet(doc, "Coi mỗi locus trong 21 locus (sắp theo kênh màu và kích thước bp) là một bước thời gian với đầu vào vector M chiều. Hai tầng GRU hai chiều (BiGRU, hidden = 128 mỗi chiều) trích xuất biểu diễn ngữ cảnh h_t^{bi} thuộc R^256, sau đó tổng hợp qua cơ chế Attention Pooling học trọng số alpha_t = softmax(w_a^T h_t^{bi}) nhằm tập trung vào các locus đa hình giàu thông tin.", bold_prefix="Mạng hồi quy hai chiều (SeqRNN / BiGRU – Biểu diễn B): ")
    add_bullet(doc, "Áp dụng hợp nhất muộn (Late Fusion), nối vector biểu diễn ẩn từ nhánh CNN1D (trên Biểu diễn B) với vector ẩn từ nhánh MLP (trên Biểu diễn A) trước lớp Dropout và tầng phân loại tuyến tính.", bold_prefix="Kiến trúc đa nhánh (HybridNet – Biểu diễn A + B): ")

    doc.add_heading("2.7. Mất cân bằng lớp, chống rò rỉ dữ liệu, hiệu chỉnh xác suất và XAI", level=2)
    add_p(
        doc,
        "Bốn nguyên tắc phương pháp luận cốt lõi đảm bảo độ tin cậy khoa học của hệ thống gồm: (1) Cân bằng lớp bằng trọng số nghịch đảo tần suất w_c = N_train / (C_present * n_c); (2) Chống rò rỉ theo nhóm (Group Data Leakage) đảm bảo mọi mẫu thuộc cùng một bộ người đóng góp genotype_set chỉ nằm trong duy nhất một tập train, val hoặc test; (3) Hiệu chỉnh xác suất bằng Temperature Scaling (Guo et al., 2017) tối ưu một tham số dương T trên tập validation để cực tiểu hóa Negative Log-Likelihood (NLL) của p_hat = softmax(z / T) và đánh giá bằng Expected Calibration Error (ECE):",
    )
    add_formula(doc, "ECE = Σ_{m=1..M} (|B_m| / N) · | acc(B_m) - conf(B_m) |", "(2.4)")
    add_p(
        doc,
        "(4) Giải thích mô hình (XAI): sử dụng Permutation Importance (đo mức giảm Macro-F1 khi hoán vị ngẫu nhiên từng cột đặc trưng lặp lại nhiều lần) cho Biểu diễn A và 1D Gradient Saliency (trung bình giá trị tuyệt đối đạo hàm |d(logit_y)/dx| theo từng locus) cho Biểu diễn B.",
    )
    doc.add_page_break()


def build_chapter_3(doc: Document):
    doc.add_heading("CHƯƠNG 3. DỮ LIỆU PROVEDIT VÀ THIẾT KẾ PIPELINE HỆ THỐNG", level=1)

    doc.add_heading("3.1. Kiến trúc tổng thể Pipeline 7 bước và tổ chức mã nguồn", level=2)
    add_p(
        doc,
        "Dự án noc_project được thiết kế theo kiến trúc mô-đun hóa cao, tách biệt rõ ràng giữa thư viện lõi (src/noc/), các script thực thi tuần tự (scripts/00..07), hệ thống benchmark đa seed (benchmark/run_benchmark.py), cấu hình tập trung (configs/default.yaml) và bộ kiểm thử tự động (tests/). Hình 3.1 minh họa luồng dữ liệu toàn trình từ file CSV thô đến các bảng đánh giá và biểu đồ phân tích.",
    )
    add_figure(
        doc,
        "bw_pipeline.png",
        "Hình 3.1. Sơ đồ tổng thể Pipeline 7 bước ước lượng NoC trên dữ liệu PROVEDIt.",
        width_cm=15.4,
    )
    add_table_data(
        doc,
        "Bảng 3.1. Tổ chức các mô-đun chính trong mã nguồn dự án noc_project.",
        ["Thư mục / Tệp", "Vai trò kỹ thuật", "Thành phần chính"],
        [
            ["configs/default.yaml", "Cấu hình toàn cục", "Đường dẫn, kit, AT=50, drop_locus, split, siêu tham số, 5 seeds"],
            ["src/noc/data/", "Tầng dữ liệu & split", "labels.py, parse_provedit.py, preprocess.py, splits.py, dataset.py"],
            ["src/noc/features/", "Trích xuất đặc trưng", "handcrafted.py (Biểu diễn A), matrix.py (Biểu diễn B)"],
            ["src/noc/models/", "Định nghĩa 7 mô hình", "mac.py, sklearn_baselines.py, mlp.py, cnn1d.py, rnn.py, hybrid.py, registry.py"],
            ["src/noc/train.py", "Huấn luyện PyTorch", "resolve_device, train_model, predict_logits, predict_proba"],
            ["src/noc/evaluate/", "Đánh giá & XAI", "metrics.py, calibration.py, error_analysis.py, explain.py"],
            ["scripts/00..07", "Pipeline tuần tự", "00_generate_synthetic.py đến 07_analyze.py"],
            ["benchmark/", "So sánh đa seed", "run_benchmark.py (7 mô hình x 5 seeds -> benchmark_summary.csv)"],
            ["tests/", "Kiểm thử tự động", "8 file pytest (26 test cases gồm unit test và e2e smoke test)"],
        ],
        col_widths=[3.8, 3.8, 8.4],
    )

    doc.add_heading("3.2. Bộ dữ liệu thực tế PROVEDIt GlobalFiler (6 file CSV, 10.195 mẫu)", level=2)
    add_p(
        doc,
        "Từ kho lưu trữ chính thức PROVEDIt của phòng thí nghiệm LFTDI (Đại học Rutgers–Camden), gói PROVEDIt_1-5-Person CSVs Filtered.zip cung cấp 5 bộ dữ liệu theo tổ hợp máy điện di và bộ kit. Dự án lựa chọn trọn bộ 6 file CSV thuộc thư mục PROVEDIt_1-5-Person CSVs Filtered_3500_GF29cycles (máy ABI 3500, kit GlobalFiler 29 chu kỳ, đã lọc artifact sơ bộ), bao phủ đầy đủ 3 mức thời gian tiêm (5 giây, 15 giây, 25 giây) và cả 5 lớp NoC từ 1 đến 5 người (Bảng 3.2).",
    )
    add_table_data(
        doc,
        "Bảng 3.2. Thống kê chi tiết 6 file CSV PROVEDIt GlobalFiler 29 chu kỳ được sử dụng.",
        ["Tên tệp CSV", "Tiêm", "NoC 1", "NoC 2", "NoC 3", "NoC 4", "NoC 5", "Tổng"],
        [
            ["RD14-0003_GF_5sec_GM_SE33F_1P.csv", "5s", "2.742", "0", "0", "0", "0", "2.742"],
            ["RD14-0003_GF_15sec_GM_SE33F_1P.csv", "15s", "2.736", "0", "0", "0", "0", "2.736"],
            ["RD14-0003_GF_25sec_GM_SE33F_1P.csv", "25s", "2.712", "0", "0", "0", "0", "2.712"],
            ["RD14-0003_GF_5sec_GM_SE33F_2-5P.csv", "5s", "0", "176", "162", "175", "156", "669"],
            ["RD14-0003_GF_15sec_GM_SE33F_2-5P.csv", "15s", "0", "176", "162", "176", "156", "670"],
            ["RD14-0003_GF_25sec_GM_SE33F_2-5P.csv", "25s", "0", "174", "160", "176", "156", "666"],
            ["**Tổng cộng (6 file)**", "**3 mức**", "**8.190**", "**526**", "**484**", "**527**", "**468**", "**10.195**"],
        ],
        col_widths=[6.4, 1.4, 1.5, 1.3, 1.3, 1.3, 1.3, 1.5],
        right_cols=[2, 3, 4, 5, 6, 7],
    )

    doc.add_heading("3.3. Bước 01: Trích nhãn từ Naming Convention và tối ưu parse bảng 303 cột", level=2)
    add_p(
        doc,
        "Mỗi mẫu trong PROVEDIt mã hóa toàn bộ siêu dữ liệu thí nghiệm trực tiếp trong cột Sample File (ví dụ A02_RD14-0003-15d2U60-0.25GF-Q4.5_01.15sec.hid cho mẫu đơn nguồn hoặc RD14-0003-31_32_35-1;2;1-M2c-I15-0.5GF-Q1.2_01.15sec.hid cho hỗn hợp 3 người). Mô-đun labels.py sử dụng hệ biểu thức chính quy bóc tách chính xác 8 trường metadata: noc, kit, cycles, template_ng, degradation (DNase_b..e, UV_*, Sonication_*, Fragmentase_*, none), inhibitor (Humic_15/22/35, none), mix_ratio và genotype_set (chuỗi ID người đóng góp được sắp xếp chuẩn hóa tăng dần). Đặc biệt, quá trình kiểm thử trên dữ liệu thật phát hiện 3 mẫu mang lỗi chính tả gốc từ phòng thí nghiệm (0.09GGF thay vì 0.09GF); việc bổ sung alias GGF giúp đạt tỷ lệ parse thành công 10.195 / 10.195 mẫu (100,0%).",
    )
    add_p(
        doc,
        "Về mặt hiệu năng, các tệp CSV GeneMapper xuất ở dạng wide chứa tới 303 cột (Allele 1..100, Size 1..100, Height 1..100). Thay vì melt toàn bộ 24 triệu ô gây nghẽn bộ nhớ, parse_provedit.py lọc bỏ tức thời các ô trống và đỉnh OL (Out-of-Ladder) trên từng slot trước khi nối thành bảng dạng long (1.022.709 đỉnh sạch, lưu định dạng Parquet tại data/interim/peaks.parquet và meta.parquet).",
    )

    doc.add_heading("3.4. Bước 02: Tiền xử lý AT = 50 RFU, lọc marker giới tính/Y và chuẩn hóa RFU kép", level=2)
    add_p(
        doc,
        "Script 02_preprocess.py áp dụng ngưỡng phân tích AT = 50 RFU (loại hơn 54% đỉnh nhiễu biên độ thấp), loại bỏ 3 marker không thuộc autosomal ([AMEL, DYS391, Yindel]) để giữ đúng 21 locus autosomal, lọc giữ 5 lớp NoC [1, 2, 3, 4, 5], thu được 465.699 đỉnh chất lượng cao trên 10.195 mẫu. Quá trình chuẩn hóa áp dụng cơ chế lưu kép: cột height giữ nguyên giá trị RFU tuyệt đối (phục vụ tính tổng RFU, PHR, độ dốc suy thoái, stutter ở Biểu diễn A) và cột mới height_norm = log(1 + height) phục vụ Biểu diễn B.",
    )

    doc.add_heading("3.5. Bước 03: Chia tập chống rò rỉ theo genotype_set và 5-fold Group CV", level=2)
    add_p(
        doc,
        "Vì cùng một bộ người đóng góp được thí nghiệm ở nhiều nồng độ, mức suy thoái và 3 thời gian tiêm (5s/15s/25s), việc chia ngẫu nhiên theo dòng sẽ gây rò rỉ kiểu gen nghiêm trọng. Mô-đun splits.py gom toàn bộ mẫu theo 80 nhóm genotype_set độc lập (50 nhóm NoC=1, 8 nhóm NoC=2, 7 nhóm NoC=3, 8 nhóm NoC=4, 7 nhóm NoC=5), phân tầng theo lớp NoC ở cấp độ nhóm để chia tỷ lệ 70% / 15% / 15% (Bảng 3.3), đồng thời tạo bảng folds.csv bằng StratifiedGroupKFold (5 folds). Hàm assert_no_leakage() xác nhận không có bất kỳ genotype_set nào xuất hiện ở quá một tập.",
    )
    add_table_data(
        doc,
        "Bảng 3.3. Phân bố 10.195 mẫu PROVEDIt thực tế theo tập chia chống rò rỉ (split.csv).",
        ["Tập dữ liệu", "NoC = 1", "NoC = 2", "NoC = 3", "NoC = 4", "NoC = 5", "Tổng cộng", "Tỷ lệ"],
        [
            ["Train", "5.591", "379", "337", "384", "372", "7.063", "69,3%"],
            ["Validation", "1.192", "99", "48", "42", "48", "1.429", "14,0%"],
            ["Test", "1.407", "48", "99", "101", "48", "1.703", "16,7%"],
            ["**Tổng cộng**", "**8.190**", "**526**", "**484**", "**527**", "**468**", "**10.195**", "**100,0%**"],
        ],
        col_widths=[2.8, 1.9, 1.7, 1.7, 1.7, 1.7, 2.3, 2.2],
        right_cols=[1, 2, 3, 4, 5, 6, 7],
    )

    doc.add_heading("3.6. Bước 04: Biểu diễn A (47 đặc trưng) và Biểu diễn B (ma trận 21 x 45)", level=2)
    add_p(
        doc,
        "Script 04_build_features.py đọc split.csv từ Bước 03 để đảm bảo tính không rò rỉ ngay tại khâu xây dựng đặc trưng. Đối với Biểu diễn A (handcrafted.py), 47 đặc trưng định lượng được tính hoàn toàn từ bảng peaks (tuyệt đối không sử dụng cột metadata) như tổng hợp tại Bảng 3.4.",
    )
    add_table_data(
        doc,
        "Bảng 3.4. Chi tiết 47 đặc trưng pháp y của Biểu diễn A (features_A.parquet).",
        ["Nhóm đặc trưng", "Tên cột / Định nghĩa", "Số lượng"],
        [
            ["Đếm allele từng locus", "n_alleles_<locus> cho 21 autosomal STR của GlobalFiler", "21"],
            ["Tổng hợp số allele", "max_alleles, mean_alleles, std_alleles, mac, n_loci_ge3/4/5/6, n_loci_dropout, n_loci_zero", "10"],
            ["Thống kê RFU gốc", "total_peaks, total_rfu, log_total_rfu, mean_rfu, std_rfu, median_rfu, min_rfu, max_rfu", "8"],
            ["Cân bằng đỉnh (PHR)", "phr_mean, phr_std, phr_median, phr_min (cặp đỉnh kề), phr_locus_minmax_mean", "5"],
            ["Suy thoái & Stutter", "degradation_slope (hồi quy log1p(height) ~ size_bp), stutter_count, stutter_ratio", "3"],
            ["**Tổng cộng**", "**Ma trận đặc trưng (10.195 x 47), kiểu float32, không có giá trị NaN**", "**47**"],
        ],
        col_widths=[3.6, 10.4, 2.0],
        right_cols=[2],
    )
    add_p(
        doc,
        "Đối với Biểu diễn B (matrix.py), hàm build_allele_index() chỉ duyệt các mẫu thuộc tập train để lập danh sách allele hợp lệ cho từng locus (sắp theo giá trị số tăng dần), đồng thời sắp xếp 21 locus theo kênh màu huỳnh quang và kích thước bp trung vị. Kết quả là tensor X có kích thước (10.195, 21, 45) chứa giá trị height_norm; các allele mới xuất hiện riêng ở tập val/test được bỏ qua an toàn mà không làm thay đổi cấu trúc tensor.",
    )

    doc.add_heading("3.7. Bước 05–06: Thiết kế 3 Baseline, 4 mô hình DL và Benchmark 5 seeds", level=2)
    add_p(
        doc,
        "Bước 05 (05_train_baselines.py) đánh giá MAC (không huấn luyện), tinh chỉnh Random Forest (150 cây, class_weight='balanced', chọn max_depth và min_samples_leaf trên val) và XGBoost (150 cây histogram, sample_weight nghịch đảo tần suất lớp, chọn max_depth và learning_rate trên val). Bước 06 (06_train_dl.py) huấn luyện 4 kiến trúc PyTorch (Bảng 3.5) bằng vòng lặp dùng chung trong train.py: CrossEntropyLoss có trọng số lớp, Adam (lr = 1e-3, weight_decay = 1e-4), batch size 64, gradient clipping (max_norm = 5,0), ReduceLROnPlateau và Early Stopping (patience = 10) dựa trên Macro-F1 tập validation. Riêng các mô hình dùng Biểu diễn A (MLP, HybridNet) fit StandardScaler duy nhất trên tập train. Script benchmark/run_benchmark.py lặp toàn bộ 7 mô hình qua 5 seeds (42, 43, 44, 45, 46) để thống kê mean ± std.",
    )
    add_table_data(
        doc,
        "Bảng 3.5. Kiến trúc, đầu vào và số lượng tham số của 4 mô hình Deep Learning.",
        ["Mô hình", "Biểu diễn", "Kiến trúc chi tiết", "Số tham số"],
        [
            ["MLP", "A (47,)", "Linear(47->256)->BN->ReLU->Drop(0.3)->Linear(256->128)->BN->ReLU->Drop(0.3)->Linear(5)", "46.597"],
            ["CNN1D", "B (21, 45)", "3 khối [Conv1d(32/64/128, k=3)->BN->ReLU->MaxPool1d] -> GAP -> Drop(0.3) -> Linear(5)", "34.053"],
            ["SeqRNN", "B (21, 45)", "BiGRU 2 tầng (hidden=128, hai chiều -> 256) -> Attention Pooling -> Drop(0.3) -> Linear(5)", "432.390"],
            ["HybridNet", "A + B", "Nhánh CNN1D(32, 64) nối nhánh MLP(128) -> Drop(0.3) -> Linear(5)", "16.783"],
        ],
        col_widths=[2.3, 2.2, 9.3, 2.2],
        right_cols=[3],
    )

    doc.add_heading("3.8. Bước 07: Hệ thống phân tích sâu và kiểm thử tự động (26/26 pytest)", level=2)
    add_p(
        doc,
        "Bước 07 (07_analyze.py) tự động chọn mô hình DL có Macro-F1 cao nhất từ kết quả benchmark, fit Temperature Scaling bằng LBFGS trên val_logits, vẽ Reliability Diagram trước/sau hiệu chỉnh, tạo 5 bảng phân tích lỗi theo yếu tố sinh học, tính thống kê nhầm lẫn NoC 3 vs 4, chạy Permutation Importance trên Biểu diễn A và 1D Gradient Saliency theo 21 locus trên Biểu diễn B. Toàn bộ mã nguồn được bao phủ bởi 26 bài kiểm thử tự động trong tests/ (Bảng 3.6), tất cả đều đạt trạng thái PASS (26/26 passed trong 30,7 giây).",
    )
    add_table_data(
        doc,
        "Bảng 3.6. Tổng hợp 26 kiểm thử tự động (pytest -v tests) đã xác minh thành công.",
        ["Tệp kiểm thử", "Số test", "Phạm vi kiểm chứng"],
        [
            ["tests/test_data.py", "8", "Parse tên file đơn/hỗn hợp/lỗi 0.09GGF, đọc CSV wide/OL, tiền xử lý, Dataset & class_weights"],
            ["tests/test_splits.py", "3", "Group split không rò rỉ, Group k-fold, kiểm tra raise AssertionError khi có rò rỉ"],
            ["tests/test_features.py", "2", "Giá trị đặc trưng A (stutter, slope, dropout), cấm metadata, an toàn allele lạ ở B"],
            ["tests/test_mac.py", "2", "Quy tắc MAC cơ bản và trường hợp biên (mảng rỗng, giới hạn max_noc)"],
            ["tests/test_models.py", "5", "Forward pass MLP, CNN1D (cả 2 trục quét), SeqRNN (GRU/LSTM), HybridNet, RF & XGBoost"],
            ["tests/test_train.py", "2", "Vòng train + early stopping + checkpoint + predict_logits/proba cho MLP và HybridNet"],
            ["tests/test_evaluate.py", "3", "Temperature Scaling giảm ECE + vẽ biểu đồ, error_by_factor, confusion_focus, XAI"],
            ["tests/test_pipeline_e2e.py", "1", "Chạy thông luồng toàn bộ 00 -> 01 -> ... -> 07 + benchmark trên dữ liệu giả lập"],
            ["**Tổng cộng**", "**26**", "**26/26 PASSED (0 failed, 0 skipped)**"],
        ],
        col_widths=[4.4, 1.6, 10.0],
        right_cols=[1],
    )
    doc.add_page_break()


def build_chapter_4(doc: Document):
    doc.add_heading("CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH SÂU", level=1)

    # Đọc trực tiếp số liệu thật từ các file kết quả
    bdf = pd.read_csv(ROOT / "benchmark/results/benchmark.csv")
    stats = bdf.groupby("model")[["accuracy", "macro_f1", "ece", "train_time_s", "infer_time_ms", "n_params"]].agg(["mean", "std"])
    e_noc = pd.read_csv(ROOT / "outputs/tables/error_by_noc.csv")
    e_tpl = pd.read_csv(ROOT / "outputs/tables/error_by_template_ng.csv")
    e_inh = pd.read_csv(ROOT / "outputs/tables/error_by_inhibitor.csv")
    e_mix = pd.read_csv(ROOT / "outputs/tables/error_by_mix_ratio.csv")
    cf = pd.read_csv(ROOT / "outputs/tables/confusion_focus_3v4.csv").iloc[0]
    cal = pd.read_csv(ROOT / "outputs/tables/calibration_summary.csv").iloc[0]
    imp = pd.read_csv(ROOT / "outputs/tables/permutation_importance.csv").head(10)
    sal = pd.read_csv(ROOT / "outputs/tables/saliency_1d_loci.csv").head(10)

    doc.add_heading("4.1. Thống kê dữ liệu thực tế và phân bố tập chia Train/Val/Test", level=2)
    add_p(
        doc,
        "Hình 4.1 trực quan hóa sự phân bố của 10.195 mẫu PROVEDIt GlobalFiler theo từng lớp NoC trên 3 tập Train/Val/Test (thang logarit) và số lượng nhóm genotype_set độc lập của mỗi lớp. Có thể thấy rõ hai thách thức đặc trưng của dữ liệu pháp y thực tế: (1) Mất cân bằng lớp mạnh khi lớp đơn nguồn NoC=1 chiếm 80,3% tổng số mẫu; (2) Mặc dù mỗi lớp hỗn hợp NoC=2..5 có 468–527 mẫu, chúng chỉ xuất phát từ 7–8 bộ genotype_set độc lập. Do cơ chế chia nhóm chống rò rỉ, tập kiểm thử chỉ chứa 1–2 bộ người đóng góp hoàn toàn mới cho mỗi lớp hỗn hợp.",
    )
    add_figure(
        doc,
        "bw_data_distribution.png",
        "Hình 4.1. Phân bố 10.195 mẫu PROVEDIt GlobalFiler theo NoC, tập chia và số nhóm genotype_set độc lập.",
        width_cm=15.4,
    )

    doc.add_heading("4.2. Kết quả Benchmark tổng hợp 7 mô hình x 5 seeds", level=2)
    add_p(
        doc,
        "Bảng 4.1 và Hình 4.2 tổng hợp kết quả benchmark công bằng của toàn bộ 7 mô hình lặp lại qua 5 hạt giống ngẫu nhiên (seeds 42..46) trên cùng tập kiểm thử độc lập (1.703 mẫu, CPU 6 luồng).",
    )

    order = [
        ("rf", "Random Forest", "A (47)"),
        ("mlp", "MLP", "A (47)"),
        ("xgboost", "XGBoost", "A (47)"),
        ("hybrid", "HybridNet", "A + B"),
        ("mac", "MAC (Rule)", "A (counts)"),
        ("cnn1d", "CNN1D", "B (21x45)"),
        ("rnn", "SeqRNN (BiGRU)", "B (21x45)"),
    ]
    bench_rows = []
    for key, name, rep in order:
        r = stats.loc[key]
        row = [
            f"**{name}**" if key in ("rf", "mlp") else name,
            rep,
            f"{r[('accuracy', 'mean')]:.4f} ± {r[('accuracy', 'std')]:.4f}",
            f"{r[('macro_f1', 'mean')]:.4f} ± {r[('macro_f1', 'std')]:.4f}",
            f"{r[('ece', 'mean')]:.4f} ± {r[('ece', 'std')]:.4f}",
            f"{r[('train_time_s', 'mean')]:.2f}",
            f"{r[('infer_time_ms', 'mean')]:.3f}",
        ]
        bench_rows.append(row)

    add_table_data(
        doc,
        "Bảng 4.1. Tổng hợp kết quả Benchmark 7 mô hình x 5 seeds (mean ± std) trên tập Test thực tế (n = 1.703).",
        ["Mô hình", "Biểu diễn", "Accuracy", "Macro-F1", "ECE", "Train (s)", "Infer (ms)"],
        bench_rows,
        col_widths=[2.7, 2.0, 3.0, 3.0, 2.7, 1.3, 1.3],
        right_cols=[2, 3, 4, 5, 6],
    )
    add_figure(
        doc,
        "bw_benchmark_comparison.png",
        "Hình 4.2. So sánh Accuracy, Macro-F1 và ECE (mean ± std qua 5 seeds) giữa 7 mô hình trên PROVEDIt.",
        width_cm=15.6,
    )
    add_p(doc, "Các nhận xét định lượng nổi bật từ Bảng 4.1 và Hình 4.2:")
    add_bullet(doc, "Cả 3 mô hình trên Biểu diễn A (Random Forest: 90,24%, MLP: 89,59%, XGBoost: 89,55%) vượt xa phương pháp pháp y truyền thống MAC (46,98%) hơn 42 điểm phần trăm Accuracy và gần gấp đôi Macro-F1 (0,536–0,564 so với 0,322), đồng thời giảm sai số hiệu chỉnh ECE xuống thấp hơn 8–12 lần.")
    add_bullet(doc, "Random Forest đạt Accuracy (0,9024 ± 0,0032) và Macro-F1 (0,5636 ± 0,0156) cao nhất toàn bảng với thời gian huấn luyện chỉ 1,93 giây. XGBoost có độ ổn định cao nhất (± 0,0012 Accuracy) và ECE trung bình thấp nhất (0,0414 ± 0,0022), tốc độ suy luận nhanh nhất (0,004 ms/mẫu).")
    add_bullet(doc, "Trong nhóm Học sâu, MLP đạt hiệu năng tốt nhất (Accuracy 89,59%, Macro-F1 0,5395), bám sát Random Forest và XGBoost. HybridNet cải thiện rõ so với CNN1D thuần (Accuracy tăng từ 64,12% lên 82,09%), nhưng vẫn bị nhánh Biểu diễn B kéo giảm Macro-F1 (0,2339).")

    doc.add_heading("4.3. Hiệu năng theo từng lớp NoC và ma trận nhầm lẫn", level=2)
    add_p(
        doc,
        "Hình 4.3 đối chiếu ma trận nhầm lẫn của Random Forest và MLP tốt nhất (seed = 46, Test Accuracy = 90,3%) trên 1.703 mẫu kiểm thử; Bảng 4.2 thống kê chi tiết độ chính xác và tỷ lệ lỗi theo từng lớp NoC.",
    )
    add_figure(
        doc,
        "bw_confusion_matrix.png",
        "Hình 4.3. Ma trận nhầm lẫn (số lượng và tỷ lệ chuẩn hóa theo hàng) của Random Forest và MLP (seed=46).",
        width_cm=15.2,
    )
    noc_rows = [
        [f"NoC = {int(r['group'])}", str(int(r["n_samples"])), f"{r['accuracy']*100:.2f}%", f"{r['error_rate']*100:.2f}%"]
        for _, r in e_noc.iterrows()
    ]
    add_table_data(
        doc,
        "Bảng 4.2. Hiệu năng phân loại theo từng lớp NoC của mô hình DL tốt nhất (MLP, seed = 46).",
        ["Lớp NoC", "Số mẫu Test", "Accuracy (%)", "Error Rate (%)"],
        noc_rows,
        col_widths=[4.0, 4.0, 4.0, 4.0],
        right_cols=[1, 2, 3],
    )
    add_p(
        doc,
        "Cả Random Forest và MLP đều đạt độ chính xác gần tuyệt đối trên mẫu đơn nguồn NoC=1 (99,7%–99,8%) và rất cao trên hỗn hợp 2 người NoC=2 (87,5% ở MLP, 95,8% ở RF). Trên lớp NoC=3 (63,6%–66,7%) và NoC=5 (68,8% ở MLP), mô hình duy trì khả năng phân biệt tốt, và gần như toàn bộ sai số đều rơi vào các lớp lân cận (|y - y_hat| = 1), không có hiện tượng nhầm lẫn xa giữa mẫu 1 người và hỗn hợp 4–5 người.",
    )

    doc.add_heading("4.4. Phân tích chuyên sâu sự nhầm lẫn giữa NoC 3 và NoC 4", level=2)
    add_p(
        doc,
        "Điểm nghẽn đáng chú ý nhất trong kết quả thực nghiệm nằm ở lớp NoC=4 (Bảng 4.3): trên 101 mẫu kiểm thử NoC=4, MLP dự đoán nhầm 51 mẫu sang NoC=3 và 48 mẫu sang NoC=5 (Random Forest cũng có xu hướng tương tự: 47 mẫu sang NoC=3 và 46 mẫu sang NoC=5).",
    )
    add_table_data(
        doc,
        "Bảng 4.3. Thống kê nhầm lẫn trọng tâm cặp lớp NoC 3 vs NoC 4 (MLP, seed = 46).",
        ["Chỉ số cặp lớp (a = 3, b = 4)", "Giá trị", "Diễn giải"],
        [
            ["Thật NoC=3 đoán đúng 3 (a_as_a)", f"{int(cf['a_as_a'])} / {int(cf['a_total'])}", "63,6% mẫu 3 người được nhận diện đúng"],
            ["Thật NoC=3 đoán nhầm 4 (a_as_b)", f"{int(cf['a_as_b'])} / {int(cf['a_total'])}", "Rất ít nhầm từ 3 lên 4 (2,0%)"],
            ["Thật NoC=4 đoán nhầm 3 (b_as_a)", f"{int(cf['b_as_a'])} / {int(cf['b_total'])}", "50,5% mẫu 4 người bị đánh giá thiếu thành 3"],
            ["Thật NoC=4 đoán đúng 4 (b_as_b)", f"{int(cf['b_as_b'])} / {int(cf['b_total'])}", "Phần còn lại (48 mẫu) dịch sang NoC=5"],
            ["Pair Accuracy / Confusion Rate", f"{cf['pair_accuracy']*100:.1f}% / {cf['confusion_rate']*100:.1f}%", "Ranh giới 3–4 chồng lấn mạnh nhất toàn tập"],
        ],
        col_widths=[5.8, 3.2, 7.0],
    )
    add_p(
        doc,
        "Kiểm tra bảng error_by_mix_ratio.csv giải thích rất rõ nguyên nhân thực chứng: toàn bộ 101 mẫu NoC=4 rơi vào tập test đều mang tỷ lệ trộn lệch 1;1;4;1 (một người đóng góp trội gấp 4 lần 3 người phụ). Dưới tỷ lệ trộn này, khi suy thoái hoặc ức chế xảy ra, một người phụ dễ bị dropout tạo ra phổ giống hệt hỗn hợp 3 người; ngược lại khi có nhiều đỉnh stutter ở mức tiêm 25s, số đỉnh tăng lên giống hỗn hợp 5 người. Đây cũng là hạn chế vốn có khi số nhóm genotype_set độc lập của lớp NoC=4 chỉ có 8 nhóm trong toàn tập PROVEDIt GlobalFiler.",
    )

    doc.add_heading("4.5. Hiệu chỉnh xác suất (ECE và Temperature Scaling)", level=2)
    add_p(
        doc,
        "Hình 4.4 và Bảng 4.4 trình bày kết quả đánh giá độ tin cậy xác suất của mô hình DL tốt nhất (MLP, seed=46). Trước khi hiệu chỉnh, xác suất dự đoán của MLP đã bám rất sát đường chéo lý tưởng với ECE_before = 0,0119. Khi tối ưu tham số nhiệt độ T trên tập validation bằng LBFGS, hệ số thu được là T = 1,0396 (rất gần 1,0) và ECE_after = 0,0131. Điều này khẳng định việc sử dụng BatchNorm, Dropout 0,3 và Early Stopping đã ngăn ngừa hiệu quả hiện tượng tự tin thái quá (overconfidence) thường gặp ở mạng nơ-ron sâu.",
    )
    add_figure(
        doc,
        "bw_calibration.png",
        "Hình 4.4. Biểu đồ độ tin cậy (Reliability Diagram) của MLP (seed=46) trước và sau Temperature Scaling.",
        width_cm=15.0,
    )
    add_table_data(
        doc,
        "Bảng 4.4. Tóm tắt kết quả hiệu chỉnh xác suất bằng Temperature Scaling.",
        ["Mô hình tốt nhất", "Seed", "Nhiệt độ T (fit trên Val)", "ECE trước", "ECE sau", "Chênh lệch (Delta)"],
        [
            [
                str(cal["model"]).upper(),
                str(int(cal["seed"])),
                f"{cal['temperature']:.4f}",
                f"{cal['ece_before']:.4f}",
                f"{cal['ece_after']:.4f}",
                f"{cal['ece_delta']:+.4f}",
            ]
        ],
        col_widths=[3.2, 1.8, 3.6, 2.4, 2.4, 2.6],
        right_cols=[1, 2, 3, 4, 5],
    )

    doc.add_heading("4.6. Phân tích lỗi theo điều kiện sinh học", level=2)
    add_p(
        doc,
        "Hình 4.5 và Bảng 4.5 phân rã sai số dự đoán của mô hình theo các biến số thí nghiệm sinh học mà mô hình hoàn toàn không được phép nhìn thấy trong lúc huấn luyện (template_ng, inhibitor, degradation và mix_ratio).",
    )
    add_figure(
        doc,
        "bw_error_factors.png",
        "Hình 4.5. Độ chính xác phân loại NoC theo nồng độ DNA, chất ức chế Humic acid và mức độ suy thoái.",
        width_cm=15.6,
    )
    factor_rows = []
    for _, r in e_inh.iterrows():
        factor_rows.append(["Chất ức chế (Inhibitor)", str(r["group"]), str(int(r["n_samples"])), f"{r['accuracy']*100:.2f}%"])
    for _, r in e_tpl.iterrows():
        factor_rows.append(["Nồng độ DNA (ng)", str(r["group"]), str(int(r["n_samples"])), f"{r['accuracy']*100:.2f}%"])
    for _, r in e_mix.iterrows():
        factor_rows.append(["Tỷ lệ trộn (Mix ratio)", str(r["group"]), str(int(r["n_samples"])), f"{r['accuracy']*100:.2f}%"])
    add_table_data(
        doc,
        "Bảng 4.5. Tổng hợp độ chính xác kiểm thử theo chất ức chế, nồng độ DNA và tỷ lệ trộn.",
        ["Yếu tố sinh học", "Nhóm điều kiện", "Số mẫu Test", "Accuracy (%)"],
        factor_rows,
        col_widths=[4.6, 4.4, 3.5, 3.5],
        right_cols=[2, 3],
    )
    add_bullet(doc, "Sự hiện diện của chất ức chế Humic acid (15, 22, 35 uL) làm giảm độ chính xác rõ rệt từ 91,53% (nhóm đối chứng không ức chế) xuống còn 81,94%–85,92%, khớp trực tiếp với cơ chế ức chế khuếch đại và tăng dropout.", bold_prefix="Tác động của Humic acid: ")
    add_bullet(doc, "Sóng siêu âm cường độ cao (Sonication_30) gây sụt giảm hiệu năng mạnh nhất xuống 56,25% (n = 48), kế đến là tia UV cường độ cao UV_105 (84,62%) và enzyme DNase_d (87,91%).", bold_prefix="Tác động của suy thoái ADN: ")
    add_bullet(doc, "Các mẫu có tổng nồng độ > 0,5 ng có accuracy thấp hơn (69,61%) không phải do tín hiệu yếu mà do trong PROVEDIt nhóm tổng khối lượng cao tập trung chủ yếu ở hỗn hợp 3–5 người, còn nhóm <= 0,05 ng chủ yếu là mẫu đơn nguồn NoC=1 (99,46%).", bold_prefix="Cấu trúc phân bố theo template_ng: ")

    doc.add_heading("4.7. Giải thích mô hình: Permutation Importance và 1D Gradient Saliency", level=2)
    add_p(
        doc,
        "Để đảm bảo tính minh bạch trong ứng dụng pháp y (Explainable AI), Hình 4.6 và Bảng 4.6 trình bày 10 đặc trưng có mức ảnh hưởng lớn nhất tới Macro-F1 (Permutation Importance trên MLP/Biểu diễn A) song song với 10 locus có độ nhạy gradient lớn nhất (1D Gradient Saliency trên CNN1D/Biểu diễn B).",
    )
    add_figure(
        doc,
        "bw_explainability.png",
        "Hình 4.6. Giải thích mô hình: (a) Permutation Importance trên Biểu diễn A và (b) 1D Saliency theo locus trên Biểu diễn B.",
        width_cm=15.4,
    )
    xai_rows = []
    for k in range(10):
        ri = imp.iloc[k]
        rs = sal.iloc[k]
        xai_rows.append(
            [
                str(k + 1),
                str(ri["feature"]),
                f"{ri['importance_mean']:.4f} ± {ri['importance_std']:.4f}",
                str(rs["locus"]),
                f"{rs['saliency']:.5f}",
            ]
        )
    add_table_data(
        doc,
        "Bảng 4.6. Top 10 đặc trưng (Permutation Importance – Rep A) và Top 10 locus (1D Saliency – Rep B).",
        ["Hạng", "Đặc trưng (Biểu diễn A)", "Giảm Macro-F1", "Locus (Biểu diễn B)", "Mean Saliency"],
        xai_rows,
        col_widths=[1.4, 4.8, 3.8, 3.2, 2.8],
        right_cols=[0, 2, 4],
    )
    add_p(
        doc,
        "Kết quả giải thích cho thấy độ nhất quán sinh học rất cao: 5 đặc trưng đứng đầu Biểu diễn A đều là các chỉ báo pháp y kinh điển — n_loci_ge3 (+0,1614, số locus có ít nhất 3 allele), stutter_count (+0,1172), mac (+0,1087), n_alleles_D10S1248 (+0,1077) và stutter_ratio (+0,0997) — tiếp theo là log_total_rfu (+0,0806) và phr_locus_minmax_mean (+0,0735). Trên Biểu diễn B, các locus có saliency cao nhất (D19S433, D5S818, D1S1656, SE33, D10S1248, D21S11) đều là các locus đa hình cao hoặc ổn định của bộ kit GlobalFiler.",
    )

    doc.add_heading("4.8. Thảo luận nguyên nhân Biểu diễn A vượt trội Biểu diễn B", level=2)
    add_p(
        doc,
        "Một phát hiện khoa học đáng giá của dự án là khoảng cách hiệu năng lớn giữa nhóm mô hình trên Biểu diễn A (Macro-F1 0,536–0,564) và nhóm mô hình thuần trên Biểu diễn B (CNN1D: 0,1805; SeqRNN: 0,1765). Nguyên nhân gốc rễ gồm ba yếu tố kết hợp:",
    )
    add_bullet(doc, "Ma trận Biểu diễn B có 21 x 45 = 945 ô nhưng một mẫu chỉ chứa trung bình ~45 đỉnh sau AT = 50 RFU (> 95% phần tử bằng 0), gây loãng gradient ở tầng tích chập và hồi quy.", bold_prefix="Tính thưa cực cao của ma trận allele: ")
    add_bullet(doc, "Với mỗi lớp hỗn hợp NoC = 2..5, tập train chỉ chứa 5–6 bộ genotype_set độc lập. Khi nhìn trực tiếp vị trí từng allele cụ thể trong ma trận B, mạng CNN1D/BiGRU dễ ghi nhớ tổ hợp vị trí allele của tập train thay vì học khái niệm đếm đỉnh bất biến theo hoán vị allele, dẫn đến giảm tổng quát hóa khi gặp genotype_set mới ở tập test.", bold_prefix="Tính không bất biến hoán vị allele trước số nhóm hạn chế: ")
    add_bullet(doc, "Ngược lại, Biểu diễn A mã hóa sẵn tri thức miền pháp y có tính bất biến hoán vị (số allele mỗi locus, số locus >= 3..6 allele, MAC, PHR, stutter, độ dốc suy thoái), nén tín hiệu từ 945 ô thưa xuống 47 đặc trưng đặc giàu thông tin, giúp RF, XGBoost và MLP tổng quát hóa xuất sắc sang các bộ người đóng góp hoàn toàn mới.", bold_prefix="Lợi thế quy nạp (Inductive Bias) của Biểu diễn A: ")
    doc.add_page_break()


def build_chapter_5_and_appendix(doc: Document):
    doc.add_heading("CHƯƠNG 5. KẾT LUẬN, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN", level=1)

    doc.add_heading("5.1. Kết luận chung", level=2)
    add_p(
        doc,
        "Dự án đã hoàn thành toàn bộ mục tiêu đề ra: xây dựng thành công một hệ thống thực nghiệm hoàn chỉnh, tái lập và kiểm thử đầy đủ (26/26 pytest) cho bài toán ước lượng số người đóng góp (NoC) trong hỗn hợp ADN STR trên bộ dữ liệu thực tế PROVEDIt GlobalFiler (10.195 mẫu, 21 autosomal loci). Kết quả thực nghiệm khẳng định:",
    )
    add_bullet(doc, "Các mô hình học máy và học sâu trên Biểu diễn A (Random Forest 90,24% Accuracy / 0,5636 Macro-F1; MLP 89,59% / 0,5395; XGBoost 89,55% / 0,5361) vượt trội hoàn toàn quy tắc truyền thống MAC (46,98% / 0,3217).")
    add_bullet(doc, "Mô hình MLP trên Biểu diễn A đạt độ hiệu chỉnh xác suất rất cao (ECE tốt nhất 0,0119, T = 1,040), đủ độ tin cậy để cung cấp xác suất hậu nghiệm cho các phần mềm giải chập kiểu gen.")
    add_bullet(doc, "Phân tích lỗi và giải thích mô hình chứng minh rõ ảnh hưởng của Humic acid, suy thoái siêu âm, tỷ lệ trộn lệch ở NoC=4 và khẳng định tính hợp lý sinh học của bộ 47 đặc trưng pháp y.")

    doc.add_heading("5.2. Hạn chế hiện tại", level=2)
    add_bullet(doc, "Do tập PROVEDIt GlobalFiler chỉ có 7–8 bộ genotype_set cho mỗi lớp hỗn hợp NoC = 2..5, đánh giá trên một lần chia 70/15/15 tạo phương sai nhất định trên lớp NoC=4 (tất cả mẫu test NoC=4 rơi vào tỷ lệ trộn lệch 1;1;4;1).")
    add_bullet(doc, "Hai mô hình thuần Biểu diễn B (CNN1D và SeqRNN) chưa tối ưu được cấu trúc biểu diễn thưa nên hiệu năng còn thấp hơn đáng kể so với Biểu diễn A; trọng số lớp nghịch đảo tuyến tính trên tập mất cân bằng 15:1 làm mạng DL dừng sớm (best epoch trung bình 3–9).")
    add_bullet(doc, "Thực nghiệm mới tập trung vào bộ kit GlobalFiler (29 chu kỳ) trên máy ABI 3500.")

    doc.add_heading("5.3. Hướng phát triển tiếp theo", level=2)
    add_bullet(doc, "Mở rộng quy trình đánh giá sang 5-fold Stratified Group Cross-Validation (tận dụng trực tiếp tệp data/splits/folds.csv đã tạo sẵn) để đánh giá công bằng trên toàn bộ 80 nhóm genotype_set.")
    add_bullet(doc, "Thực hiện thêm thí nghiệm cấu hình gộp lớp 4+ (merge_5_into_4: true, bài toán 4 lớp {1, 2, 3, 4+}) để so sánh trực tiếp với các nghiên cứu pháp y chuẩn hóa.")
    add_bullet(doc, "Thiết kế lại Biểu diễn B theo hướng đặc và bất biến hoán vị (ví dụ sắp xếp các đỉnh RFU giảm dần trong từng locus kèm bộ mã hóa DeepSets hoặc Transformer theo locus) kết hợp trọng số lớp mềm (căn bậc hai nghịch đảo tần suất) và Focal Loss.")
    add_bullet(doc, "Mở rộng huấn luyện và kiểm chứng khả năng chuyển giao liên bộ kit sang Identifiler Plus (28/29 chu kỳ) và PowerPlex 16 HS (32 chu kỳ) vốn đã có sẵn trong gói PROVEDIt Filtered CSV.")

    doc.add_page_break()

    # Tài liệu tham khảo
    doc.add_heading("TÀI LIỆU THAM KHẢO", level=1)
    refs = [
        "[1] L. E. Alfonse, A. D. Garrett, D. S. Lun, K. R. Duffy, and C. M. Grgicak, \"A large-scale dataset of single and mixed-source short tandem repeat profiles to inform human identification strategies: PROVEDIt,\" Forensic Science International: Genetics, vol. 32, pp. 62–70, 2018.",
        "[2] M. A. Marciano and J. D. Adelman, \"PACE: Automated artifact identification and number of contributors estimation using machine learning,\" Forensic Science International: Genetics, vol. 27, pp. 82–91, 2017.",
        "[3] M. Kruijver, J. Curran, and T. Hicks, \"Estimating the number of contributors to a DNA mixture: A comparison of approaches,\" Forensic Science International: Genetics, 2019.",
        "[4] L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.",
        "[5] T. Chen and C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" in Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794, 2016.",
        "[6] I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning. Cambridge, MA: MIT Press, 2016.",
        "[7] K. Cho et al., \"Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,\" in Proceedings of EMNLP, pp. 1724–1734, 2014.",
        "[8] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On Calibration of Modern Neural Networks,\" in Proceedings of the 34th International Conference on Machine Learning (ICML), vol. 70, pp. 1321–1330, 2017.",
        "[9] Laboratory for Forensic Technology Development & Integration (LFTDI), Rutgers University–Camden, \"PROVEDIt Database Portal,\" https://lftdi.camden.rutgers.edu/provedit/.",
        "[10] PyTorch Foundation, \"PyTorch Documentation,\" https://pytorch.org/docs/stable/index.html.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.font.color.rgb = BLACK

    doc.add_page_break()

    # Phụ lục A
    doc.add_heading("PHỤ LỤC A. CẤU HÌNH THỰC NGHIỆM (configs/default.yaml)", level=1)
    cfg_text = (ROOT / "configs/default.yaml").read_text(encoding="utf-8")
    add_code_block(doc, cfg_text)

    # Phụ lục B
    doc.add_heading("PHỤ LỤC B. HƯỚNG DẪN CÀI ĐẶT VÀ TÁI LẬP TOÀN BỘ KẾT QUẢ", level=1)
    add_p(doc, "Toàn bộ thí nghiệm được chạy trong môi trường ảo .venv (Python 3.12.13) quản lý bởi uv. Để tái lập nguyên vẹn kết quả trên dữ liệu PROVEDIt GlobalFiler:")
    repro_cmd = """# 1. Tạo môi trường ảo Python 3.12 và cài đặt thư viện
uv venv --python 3.12 .venv
uv pip install --python .venv\\Scripts\\python.exe -r requirements.txt

# 2. Chạy toàn bộ pipeline 01 -> 07 và benchmark 5 seeds trên dữ liệu thật
.venv\\Scripts\\python.exe scripts/01_parse_data.py
.venv\\Scripts\\python.exe scripts/02_preprocess.py
.venv\\Scripts\\python.exe scripts/03_make_splits.py
.venv\\Scripts\\python.exe scripts/04_build_features.py
.venv\\Scripts\\python.exe scripts/05_train_baselines.py
.venv\\Scripts\\python.exe benchmark/run_benchmark.py
.venv\\Scripts\\python.exe scripts/07_analyze.py

# 3. Chạy kiểm thử tự động (26/26 tests)
.venv\\Scripts\\pytest.exe -v tests"""
    add_code_block(doc, repro_cmd)


def main():
    doc = setup_document()
    build_cover_page(doc)
    build_front_matter(doc)
    build_chapter_1(doc)
    build_chapter_2(doc)
    build_chapter_3(doc)
    build_chapter_4(doc)
    build_chapter_5_and_appendix(doc)
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved pure B&W Word report to: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
