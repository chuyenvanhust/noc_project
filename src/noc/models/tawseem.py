"""TAWSEEM (Alotaibi et al., Electronics 2022, 11(4), 548): MLP 15 tầng x 64 nơ-ron, mỗi dòng locus là một mẫu.

Theo bài gốc: 10 đỉnh mỗi locus (allele, kích thước, chiều cao), cờ thiếu, mã locus; ReLU; 7 lớp dropout 20%; Adam.
Khác bài gốc: allele OL đã bị loại khi đọc dữ liệu; lấy mẫu cân bằng lớp và early stopping như các mạng khác;
bài không nêu cách gộp các locus thành một hồ sơ, ở đây lấy trung bình log-xác suất.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PEAKS = 10


class Tawseem(nn.Module):
    def __init__(self, n_feat: int, n_loci: int, n_classes: int, hidden: int = 64, layers: int = 15, dropout: float = 0.2, norm: bool = False):
        super().__init__()
        self.n_loci = n_loci
        mods, prev = [], 4 * N_PEAKS + n_loci
        for k in range(layers):
            mods += [nn.Linear(prev, hidden)] + ([nn.BatchNorm1d(hidden)] if norm else []) + [nn.ReLU()]
            if k % 2 == 1:  # 7 lớp dropout
                mods.append(nn.Dropout(dropout))
            prev = hidden
        self.net = nn.Sequential(*mods, nn.Linear(prev, n_classes))

    def locus_logits(self, x, mask):
        """x: (N, L, P, F), ba cột cuối là allele, kích thước, chiều cao; đỉnh cao xếp trước."""
        v, m = x[:, :, :N_PEAKS, -3:], mask[:, :, :N_PEAKS]
        size = v[..., 1].masked_fill(~m, 1e4)
        order = size.argsort(-1)  # như file PROVEDIt: Allele 1, Allele 2, ... theo kích thước tăng dần
        v, m = v.gather(2, order.unsqueeze(-1).expand_as(v)), m.gather(2, order)
        n = x.size(0)
        locus = torch.eye(self.n_loci, device=x.device).expand(n, -1, -1)
        rows = torch.cat([v.flatten(2), (~m).float(), locus], -1)
        return self.net(rows.flatten(0, 1)).view(n, self.n_loci, -1)

    def forward(self, x, mask):
        return F.log_softmax(self.locus_logits(x, mask), -1).mean(1)

    def training_loss(self, inputs, y, aux):
        return F.cross_entropy(self.locus_logits(*inputs).flatten(0, 1), y.repeat_interleave(self.n_loci))
