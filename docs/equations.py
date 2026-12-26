"""Công thức LaTeX dùng chung: báo cáo Word chuyển sang OMML, slide đọc qua slide/equations.tex."""
EQ = {
    "Stutter": r"h_a < 0{,}15\, h_{a+1} \quad \text{hoặc} \quad h_a < 0{,}05\, h_{a-1} \quad \text{hoặc} \quad h_a < 0{,}05\, h_{a+2}",
    "Mac": r"\mathrm{MAC} = \min\left(5,\ \max\left(1,\ \left\lceil \frac{1}{2} \max_{l} c_l \right\rceil\right)\right)",
    "Tac": r"\mathrm{TAC} = \sum_{l=1}^{21} c_l",
    "Lda": r"\delta_k(\mathbf{x}) = \mathbf{x}^{\top} \hat{\Sigma}^{-1} \mu_k - \frac{1}{2} \mu_k^{\top} \hat{\Sigma}^{-1} \mu_k + \log \pi_k",
    "Shrink": r"\hat{\Sigma} = (1-\alpha)\, S + \alpha\, \frac{\mathrm{tr}(S)}{d}\, I",
    "Rf": r"P(k \mid \mathbf{x}) = \frac{1}{T} \sum_{t=1}^{T} P_t(k \mid \mathbf{x})",
    "Gini": r"G = 1 - \sum_{k=1}^{5} p_k^2",
    "Cnn": r"z_{c,j} = \mathrm{ReLU}\left(\mathrm{BN}\left(\sum_{l=1}^{21} \sum_{u=-2}^{2} W_{c,l,u}\, x_{l,j+u} + b_c\right)\right)",
    "TawLayer": r"\mathbf{h}_l^{(t)} = \mathrm{ReLU}\left(W^{(t)} \mathbf{h}_l^{(t-1)} + \mathbf{b}^{(t)}\right), \quad t = 1, \ldots, 15",
    "TawPool": r"P(k) = \frac{\exp(s_k)}{\sum_{j=1}^{5} \exp(s_j)}, \quad s_k = \frac{1}{21} \sum_{l=1}^{21} \log P_l(k)",
    "NocPeak": r"\mathbf{u}_{lp} = f_1(\mathbf{x}_{lp}), \quad \hat{\mathbf{c}}_{lp} = \mathrm{softmax}(A\, \mathbf{u}_{lp})",
    "NocLocus": r"\mathbf{v}_l = f_2\left([\mathbf{u}_{l1}, \hat{\mathbf{c}}_{l1}, \ldots, \mathbf{u}_{l,16}, \hat{\mathbf{c}}_{l,16}]\right), \quad \hat{\mathbf{y}} = f_3(\mathbf{v}_1, \ldots, \mathbf{v}_{21})",
    "NocLoss": r"\mathcal{L} = \mathcal{L}_{\text{NoC}} + \mathcal{L}_{\text{bản sao}} + \mathcal{L}_{\text{NoC, locus}} + \mathcal{L}_{\text{tỷ lệ, locus}} + \mathcal{L}_{\text{tỷ lệ, hồ sơ}}",
    "Set": r"\mathbf{z}_l = \rho\left(\sum_{p} \varphi(\mathbf{x}_{lp}),\ \max_{p} \varphi(\mathbf{x}_{lp}),\ n_l,\ n_l^{*},\ \mathbf{e}_l\right)",
    "SetPool": r"\hat{\mathbf{y}} = g\left(\mathrm{mean}_l\, \mathbf{z}_l,\ \max_{l} \mathbf{z}_l,\ \mathrm{std}_l\, \mathbf{z}_l\right)",
    "Perm": r"f(\mathbf{x}_{\pi(1)}, \ldots, \mathbf{x}_{\pi(n)}) = f(\mathbf{x}_1, \ldots, \mathbf{x}_n)",
    "Ce": r"\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \log P(y_i \mid \mathbf{x}_i)",
    "Donor": r"\left(\bigcup_{i \in \text{train}} D_i\right) \cap \left(\bigcup_{j \in \text{test}} D_j\right) = \varnothing",
    "Ba": r"\mathrm{BA} = \frac{1}{5} \sum_{k=1}^{5} \frac{\mathrm{TP}_k}{N_k}",
    "Temp": r"P(k) = \frac{\exp(z_k / T)}{\sum_{j=1}^{5} \exp(z_j / T)}",
    "Ece": r"\mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{n} \left| \mathrm{acc}(b) - \mathrm{conf}(b) \right|",
}


def write_tex(path):
    body = "".join(f"\\newcommand{{\\eq{k}}}{{{v}}}\n" for k, v in EQ.items())
    path.write_text("% File này do generate_slides.py sinh ra từ docs/equations.py, đừng sửa tay.\n" + body, encoding="utf-8", newline="\n")
