"""Sinh báo cáo Word. Số liệu kết quả đọc từ các bảng CSV."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "docs")]

from docx.shared import Cm, Pt

import pandas as pd

from docx_helpers import add_code_block, add_p, add_table_data, add_toc, build_cover_page, setup_document
from noc.labels_vi import DEEP
from noc.results import Results
from report_background import REFS, chapter_1, chapter_2, chapter_3, chapter_4, chapter_5
from report_results import chapter_6, chapter_7, chapter_8, summary

OUT = ROOT / "docs" / "Bao_cao_NoC_PROVEDIt.docx"
ABBR = [
    ["NoC", "Number of Contributors", "Số người đóng góp"], ["STR", "Short Tandem Repeats", "Đoạn lặp ngắn nối tiếp"],
    ["RFU", "Relative Fluorescence Units", "Đơn vị huỳnh quang tương đối"], ["MAC", "Maximum Allele Count", "Số allele lớn nhất trên một locus"],
    ["TAC", "Total Allele Count", "Tổng số allele"], ["BA", "Balanced Accuracy", "Trung bình tỷ lệ nhận đúng của các lớp"],
    ["KTC", "Confidence Interval", "Khoảng tin cậy"], ["ECE", "Expected Calibration Error", "Sai số hiệu chỉnh xác suất"],
    ["RF", "Random Forest", "Rừng ngẫu nhiên"], ["LDA", "Linear Discriminant Analysis", "Phân tích biệt thức tuyến tính"],
]
def param_counts() -> dict:
    from noc.cv import _tensors, load_dataset
    from noc.models.registry import build_for_inputs
    from noc.utils import io

    cfg, idx = io.load_config(), list(range(4))
    data = load_dataset(cfg)
    n_feat = data["A"].shape[1]
    out = {}
    for m in DEEP:
        x = _tensors(m, data, idx, ([0.0] * n_feat, [1.0] * n_feat), "cpu")
        out[m] = sum(p.numel() for p in build_for_inputs(m, x, 5, cfg).parameters())
    return out


def back_matter(doc):
    doc.add_heading("TÀI LIỆU THAM KHẢO", level=1).paragraph_format.page_break_before = False
    for i, ref in enumerate(REFS.values(), 1):
        p = add_p(doc, f"[{i}] {ref}", space_after=4)
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.line_spacing = 1.2
        p.runs[0].font.size = Pt(11)
    doc.add_heading("PHỤ LỤC A. CẤU HÌNH", level=1)
    add_code_block(doc, (ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    doc.add_heading("PHỤ LỤC B. TÁI LẬP KẾT QUẢ", level=1)
    add_code_block(doc, """pip install -r requirements.txt
python scripts/00_download_data.py
python scripts/01_parse_data.py
python scripts/02_preprocess.py
python scripts/03_build_features.py
python scripts/04_make_splits.py
python scripts/05_run_cv.py --protocol donor group random
python scripts/05_run_cv.py --protocol donor group random --models majority mac_raw
python scripts/05_run_cv.py --protocol group --models deepsets_allele deepsets_noheight deepsets_mean deepnoc_noaux
python scripts/05_run_cv.py --protocol sets2 sets4 --models deepsets deepnoc rf
python scripts/05_run_cv.py --protocol donor --models tree
python scripts/05b_pretrain_deepnoc.py
python scripts/05c_tawseem_goc.py --protocol paper
python scripts/05c_tawseem_goc.py --protocol donor
python scripts/05d_deepnoc_goc.py --protocol pretrained
python scripts/05d_deepnoc_goc.py --protocol paper
python scripts/05d_deepnoc_goc.py --protocol donor
python scripts/05e_paper_split.py --models mac lda rf cnn1d tawseem deepnoc deepsets tree
python scripts/06b_sota_compare.py
python scripts/06_evaluate.py
python scripts/07_analyze.py
python scripts/07b_training_curves.py
python scripts/08_figures.py
python scripts/09_illustrations.py
python docs/generate_report_docx.py
python slide/generate_slides.py
python -m pytest -q tests""")


def main():
    R = Results()
    R.require_claims()
    curves = pd.read_csv(ROOT / "outputs" / "tables" / "training_curves.csv")
    doc = setup_document()
    build_cover_page(doc)
    add_p(doc, "", bold_prefix="MỤC LỤC")
    toc = doc.add_paragraph()
    add_table_data(doc, "Bảng 0.1. Từ viết tắt.", ["Viết tắt", "Tiếng Anh", "Nghĩa"], ABBR, col_widths=[2.4, 6.4, 7.2])
    summary(doc, R)
    chapter_1(doc)
    chapter_2(doc)
    chapter_3(doc)
    chapter_4(doc)
    chapter_5(doc, param_counts())
    chapter_6(doc)
    chapter_7(doc, R, curves)
    chapter_8(doc, R)
    back_matter(doc)
    heads = [("    " if p.style.name == "Heading 2" else "") + p.text for p in doc.paragraphs if p.style.name in ("Heading 1", "Heading 2")]
    add_toc(doc, heads)
    toc._p.addprevious(doc.paragraphs[-1]._p)  # đưa mục lục về đầu tài liệu
    toc._p.getparent().remove(toc._p)
    doc.save(str(OUT))
    print(f"Đã ghi {OUT}")


if __name__ == "__main__":
    main()
