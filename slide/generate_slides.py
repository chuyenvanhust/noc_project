"""Sinh các phần slide phụ thuộc số liệu, để số trên slide luôn khớp với các bảng CSV.

Ghi ba file: equations.tex (công thức dùng chung với báo cáo), part_message.tex và part_results.tex.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "docs")]

import pandas as pd

from equations import write_tex
from noc.labels_vi import NAMES
from noc.results import Results, vn

NOTE = "% File này do generate_slides.py sinh ra, đừng sửa tay.\n"


def table(cols, head, rows, size="\\small"):
    body = "\n".join("\t\t" + " & ".join(r) + r" \\" for r in rows)
    head = " & ".join(f"\\textbf{{{h}}}" for h in head)
    return f"\t\\centering\n\t{size}\n\t\\begin{{tabular}}{{{cols}}}\n\t\t\\toprule\n\t\t{head} \\\\\n\t\t\\midrule\n{body}\n\t\t\\bottomrule\n\t\\end{{tabular}}\n"


def frame(title, body):
    return f"\\begin{{frame}}{{{title}}}\n{body}\\end{{frame}}\n\n"


def figure(name, w=0.86, h=0.56):
    return f"\t\\centering\n\t\\includegraphics[width={w}\\textwidth,height={h}\\textheight,keepaspectratio]{{fig_{name}.png}}\n\n"


def items(*xs):
    return "\t\\begin{itemize}\n" + "".join(f"\t\t\\item {x}\n" for x in xs) + "\t\\end{itemize}\n"


def pct(x, d=0):
    return f"{vn(100 * x, d)}\\%"


def message(R) -> str:
    return NOTE + f"""	\\begin{{alertblock}}{{Thông điệp chính}}
		Trên người hoàn toàn mới, mạng deepNoC chỉ học mô phỏng tốt nhất (\\textbf{{{R.s('deepnoc_sim', 'new_ba')}}}). Nếu chỉ học hồ sơ thật, DeepSets cao nhất ({R.b('deepsets')}) nhưng chưa hơn hẳn MAC ({R.b('mac')}).
	\\end{{alertblock}}
"""


def build(R, curves) -> str:
    F = lambda f, l, m="deepsets": vn(R.factor.loc[(f, "2-5", l), m], 2)
    rnd = lambda m: R.b(m, protocol="random")
    grp = lambda m, p="group": R.b(m, protocol=p)
    last = curves.groupby("model").last()
    s7, s9, c1 = R.selective.loc[0.7], R.selective.loc[0.9], R.calibration.loc[("deepsets", "sau")]
    out = [NOTE, "\\section{Kết quả}\n\\hustsectionpage{PHẦN 4: KẾT QUẢ}\n\n"]
    out.append(frame("Chỉ học hồ sơ thật: chưa phương pháp nào hơn hẳn MAC", figure("benchmark", 0.80, 0.58)
        + items(f"DeepSets so với MAC: chênh lệch có KTC 95\\% từ {R.diff_ci('deepsets')}, nên chưa thể kết luận.",
                "CNN1D và deepNoC rút gọn kém MAC rõ rệt.")))
    out.append(frame("Accuracy cao vẫn có thể sai nhiều trên hỗn hợp", table("@{}lrrrr@{}", ["Phương pháp", "Balanced acc.", "Hỗn hợp", "Macro-F1", "Accuracy"],
        [[NAMES[m], R.b(m), R.b(m, "mixture_acc"), R.b(m, "macro_f1"), R.b(m, "accuracy")] for m in [*R.ranking(), "majority"]], "\\footnotesize")
        + "\n\t\\vspace{0.2cm}\n" + items(f"Luôn đoán ``1 người'' đạt accuracy {R.b('majority', 'accuracy')}, cao hơn MAC, dù không nhận ra hỗn hợp nào.")))
    out.append(frame("MAC mạnh ở 2--4 người, DeepSets mạnh ở 1 và 5 người", figure("confusion", 0.88, 0.52)
        + items(f"Hồ sơ 5 người: MAC đúng {pct(R.v('mac', 'recall_5'), 1)}, DeepSets đúng {pct(R.v('deepsets', 'recall_5'))}.",
                f"Kể cả khi biết đúng mọi allele thật, MAC cũng chỉ đạt {R.oracle()}.")))
    out.append(frame("Kết quả phụ thuộc nhiều vào việc ai có mặt", figure("by_genotype_set", 0.84, 0.58)
        + "\t{\\small Mỗi cặp điểm là một bộ người. Mỗi lớp hỗn hợp chỉ có 7--8 bộ, nên khoảng tin cậy rộng.}\n"))
    out.append(frame("Chia ngẫu nhiên làm đảo ngược thứ hạng", figure("novelty", 0.86, 0.56)
        + items(f"CNN1D: đứng đầu với \\textbf{{{rnd('cnn1d')}}} khi chia ngẫu nhiên, đứng cuối với \\textbf{{{R.b('cnn1d')}}} trên người mới.",
                "Cùng hướng với bài smartNOC: 0,944 xuống 0,506 \\cite{smartnoc}.")))
    out.append(frame("Mạng học sâu học thuộc chỉ sau vài epoch", figure("training_curves", 0.92, 0.50)
        + items(f"CNN1D và deepNoC rút gọn: đúng gần 100\\% trên tập huấn luyện, chỉ {vn(last.loc['cnn1d', 'val_ba'], 2)} và {vn(last.loc['deepnoc', 'val_ba'], 2)} trên bộ người mới.",
                "TAWSEEM chưa khớp được cả tập huấn luyện. Dừng sớm là bắt buộc.")))
    out.append(frame("Bỏ từng thành phần của DeepSets không làm điểm đổi rõ", figure("ablation", 0.82, 0.52)
        + items("Chưa có bằng chứng rằng giấu tên allele hay đếm trực tiếp là thứ tạo nên kết quả.",
                "Phần lớn thông tin nằm ở số đỉnh và cờ stutter.")))
    out.append(frame("Thêm người vào dữ liệu có vẻ giúp mạng học sâu", figure("learning_curve", 0.74, 0.54)
        + items(f"DeepSets: {grp('deepsets', 'sets2')} với 2 bộ người mỗi lớp, {grp('deepsets')} với toàn bộ. Random Forest gần như dừng lại.",
                "Mới là xu hướng trên ba điểm, chưa được kiểm định.")))
    out.append(frame("Khó nhất khi người góp ít ADN để lại ít allele", figure("factors", 0.92, 0.52)
        + items(f"Còn thấy không quá 50\\% allele của người yếu nhất: DeepSets đúng {F('min_donor_visible', '<=50%')}; trên 95\\%: đúng {F('min_donor_visible', '>95%')}.",
                f"Tiêm 5 giây kém hơn 25 giây: {F('injection_s', '5')} so với {F('injection_s', '25')}.")))
    out.append(frame("Chỉ trả lời khi chắc chắn thì đúng nhiều hơn", figure("selective", 0.66, 0.52)
        + items(f"Ngưỡng 0,70: trả lời {pct(s7['coverage'])} hỗn hợp, đúng {pct(s7['accuracy'])}. Ngưỡng 0,90: trả lời {pct(s9['coverage'])}, đúng {pct(s9['accuracy'])}.",
                f"DeepSets vẫn quá tự tin dù đã hiệu chỉnh \\cite{{guo2017}}: trung bình {vn(c1['conf_mixture'], 2)} trong khi chỉ đúng {vn(c1['acc_mixture'], 2)}.")))
    s = R.s
    out.append(frame("SOTA dựng lại: deepNoC khớp số công bố, TAWSEEM thì không", table("@{}lrr@{}", ["Kiểm tra trên cách chia của bài", "Công bố", "Dựng lại"],
        [["deepNoC đầy đủ, balanced accuracy theo hồ sơ", "0,907", s("deepnoc_goc", "paper_ba")],
         ["TAWSEEM, đúng theo từng dòng locus", "0,889", vn(R.tawseem.loc[("row", False), "row_acc_test"])],
         ["TAWSEEM, thêm số thứ tự hồ sơ", "", vn(R.tawseem.loc[("row", True), "row_acc_test"])]])
        + "\n\t\\vspace{0.2cm}\n" + items("deepNoC: học trước trên 90.000 hồ sơ mô phỏng, rồi tinh chỉnh trên hồ sơ thật \\cite{deepnoc}.",
                "TAWSEEM chỉ gần số công bố khi có số thứ tự hồ sơ; hồ sơ xếp theo NoC nên số này gần như cho biết đáp án. Có thể bài bị lộ nhãn, nhưng chưa thể khẳng định vì không có mã nguồn \\cite{tawseem}.")))
    out.append(frame("Trên người mới, mạng chỉ học mô phỏng đứng đầu", figure("sota", 0.80, 0.56)
        + items(f"Tính trên mọi hồ sơ: chỉ học mô phỏng {s('deepnoc_sim', 'new_ba')}, hơn MAC và DeepSets có ý nghĩa thống kê. Bản đầy đủ {s('deepnoc_goc', 'new_ba')}, chưa hơn có ý nghĩa.",
                "Tinh chỉnh trên hồ sơ thật làm tăng điểm với người đã gặp nhưng giảm với người mới: dấu hiệu học thuộc.")))
    out.append("\\section{Kết luận}\n\\hustsectionpage{PHẦN 5: KẾT LUẬN}\n\n")
    best_mix = float(R.sota["new_mixture"].max())
    out.append(frame("Kết luận", "\t\\begin{enumerate}\n" + "".join(f"\t\t\\item {x}\n" for x in (
        f"\\textbf{{Học trên mô phỏng cho kết quả tốt nhất.}} deepNoC chỉ học mô phỏng đạt {R.s('deepnoc_sim', 'new_ba')}; tinh chỉnh như bài gốc còn {R.s('deepnoc_goc', 'new_ba')}.",
        f"\\textbf{{Chỉ học hồ sơ thật thì chưa có người thắng.}} DeepSets {R.b('deepsets')}, MAC {R.b('mac')}.",
        "\\textbf{Cách chia dữ liệu quyết định kết luận.} Mạng tốt nhất trên người quen lại kém nhất trên người mới.",
        "\\textbf{MAC và DeepSets bổ sung cho nhau.} Mỗi bên mạnh ở những lớp khác nhau.",
        f"\\textbf{{Chưa thay được chuyên gia.}} Trên hỗn hợp, phương pháp tốt nhất chỉ đúng khoảng {pct(best_mix)}.")) + "\t\\end{enumerate}\n"))
    out.append(frame("Hạn chế và hướng tiếp theo", """	\\begin{columns}[T]
		\\begin{column}{0.50\\textwidth}
			\\begin{block}{Hạn chế}
				\\begin{itemize}
					\\item Hỗn hợp chỉ đến từ 30 bộ người.
					\\item SOTA dựng lại từ bài báo, deepNoC có vài phần thay thế.
					\\item Phần kiểm định trong chưa tách theo từng người.
				\\end{itemize}
			\\end{block}
		\\end{column}
		\\begin{column}{0.46\\textwidth}
			\\begin{block}{Hướng tiếp theo}
				\\begin{itemize}
					\\item Kết hợp MAC với DeepSets.
					\\item Học trước DeepSets trên cùng hồ sơ mô phỏng.
					\\item Kiểm chứng trên bộ kit hoặc phòng thí nghiệm khác.
				\\end{itemize}
			\\end{block}
		\\end{column}
	\\end{columns}
"""))
    return "".join(out)


def main():
    R = Results()
    R.require_claims()
    curves = pd.read_csv(ROOT / "outputs" / "tables" / "training_curves.csv")
    slide = ROOT / "slide"
    write_tex(slide / "equations.tex")
    (slide / "part_message.tex").write_text(message(R), encoding="utf-8", newline="\n")
    (slide / "part_results.tex").write_text(build(R, curves).replace("−", "$-$"), encoding="utf-8", newline="\n")
    print("Đã ghi equations.tex, part_message.tex, part_results.tex")


if __name__ == "__main__":
    main()
