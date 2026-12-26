"""Các hàm dựng trang, bảng, hình cho báo cáo Word."""
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

from latex_omml import display, inline

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "slide" / "images"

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
        st.paragraph_format.page_break_before = lvl == 1  # mỗi chương bắt đầu ở trang mới
        fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):  # font theme lấn át font.name
            fonts.attrib.pop(qn(f"w:{a}"), None)
    doc.styles["Footer"].font.size = Pt(10)
    for lvl in (1, 2):
        st = doc.styles.add_style(f"toc {lvl}", WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = normal
        st.paragraph_format.space_after = Pt(1)
        st.paragraph_format.line_spacing = 1.15
        st.paragraph_format.left_indent = Cm(0.5 * (lvl - 1))
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    return doc


def add_text(p, text: str, italic: bool = False, size: float = 12):
    """Thêm chữ vào đoạn; phần nằm giữa hai dấu $ là công thức LaTeX."""
    for k, part in enumerate(text.split("$")):
        if k % 2:
            p._p.append(inline(part))
        elif part:
            r = p.add_run(part)
            r.italic = italic
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            r.font.color.rgb = BLACK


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
    add_text(p, text, italic=italic)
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
    add_text(p, text)
    return p


def add_formula(doc: Document, tex: str, number: str | None = None):
    """Công thức LaTeX, hiển thị giữa dòng, số thứ tự sát lề phải."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    p._p.append(display(tex, number))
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
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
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

    # Giữ bảng ngắn trên một trang, không cắt hàng
    for i, row in enumerate(tbl.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if len(rows) <= 20 and i < len(rows):
            for c in row.cells:
                c.paragraphs[0].paragraph_format.keep_with_next = True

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
        "ƯỚC LƯỢNG SỐ NGƯỜI ĐÓNG GÓP (NoC)\nTRONG HỖN HỢP ADN STR BẰNG HỌC SÂU",
        size=18,
        bold=True,
        sa=10,
    )
    _cp(
        "Đánh giá trên người chưa từng gặp, với dữ liệu thật PROVEDIt",
        size=13,
        italic=True,
        sa=54,
    )

    info_lines = [
        "Sinh viên thực hiện:       [Điền họ và tên]",
        "Mã số sinh viên:           [Điền MSSV]",
        "Lớp / Chương trình:        [Điền lớp]",
        "Giảng viên hướng dẫn:      [Điền họ tên GVHD]",
        "Mã nguồn:                  noc_project",
    ]
    for line in info_lines:
        p = _cp(line, size=12, align=WD_ALIGN_PARAGRAPH.LEFT, sa=6)
        p.paragraph_format.left_indent = Cm(1.4)

    _cp("", size=12, sa=72)
    _cp("HÀ NỘI – NĂM 2026", size=12, bold=True, sa=4)

    doc.add_page_break()


def add_toc(doc: Document, entries: list[str]):
    """Trường mục lục của Word, điền sẵn tên mục; bấm F9 trong Word để có số trang."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.2

    def fld(kind):
        r = p.add_run()
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
        r._r.append(e)

    fld("begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = ' TOC \\o "1-2" \\h \\z \\u '
    p.add_run()._r.append(it)
    fld("separate")
    p.add_run("\n".join(entries))
    fld("end")
