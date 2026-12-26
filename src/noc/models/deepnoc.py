"""deepNoC rút gọn (Taylor & Humphries, FSI: Genetics 2026; arXiv 2412.09803, mục 2.3-2.5).

Giữ từ bài gốc: thứ bậc đỉnh -> locus -> hồ sơ; đầu vào gồm locus, allele, kích thước, chiều cao, tỷ lệ stutter,
số đỉnh; các đầu ra phụ (số bản sao allele, tỷ lệ trộn) được đưa ngược vào nhánh chính; loss MSE và cross-entropy.
Khác bài gốc: không học trước trên 100.000 hồ sơ mô phỏng; bỏ tần suất allele, xác suất nhãn đỉnh và tỷ lệ
trộn ước lượng bằng STRmix vì không có công cụ tương ứng; mạng nhỏ hơn để vừa với khoảng 8.000 hồ sơ.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_COPIES = 10


def _block(i, o, dropout):
    return nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Dropout(dropout), nn.Linear(o, o), nn.ReLU())


class DeepNoC(nn.Module):
    def __init__(self, n_feat: int, n_loci: int, n_classes: int, d: int = 64, dropout: float = 0.3, max_peaks: int = 16, aux: bool = True):
        super().__init__()
        self.n_loci, self.aux = n_loci, aux
        self.peak = _block(n_feat + n_loci + 2, d, dropout)
        self.peak_copies = nn.Linear(d, MAX_COPIES + 1)
        self.peak_mix = nn.Sequential(nn.Linear(d + MAX_COPIES + 1, 16), nn.ReLU())
        self.locus = _block(16 * max_peaks, d, dropout)
        self.locus_noc = nn.Linear(d, n_classes)
        self.locus_prop = nn.Linear(d, n_classes)
        self.locus_mix = nn.Sequential(nn.Linear(d + 2 * n_classes, 32), nn.ReLU())
        self.profile = _block(32 * n_loci, 2 * d, dropout)
        self.profile_prop = nn.Linear(2 * d, n_classes)
        self.head = nn.Linear(2 * d + n_classes, n_classes)

    def outputs(self, x, mask):
        n, L, P, _ = x.shape
        m = mask.unsqueeze(-1).float()
        locus = torch.eye(L, device=x.device).view(1, L, 1, L).expand(n, L, P, L)
        n_locus = (m.sum(2, keepdim=True) / 10).expand(n, L, P, 1)
        n_profile = (m.sum((1, 2), keepdim=True) / 100).expand(n, L, P, 1)
        h = self.peak(torch.cat([x, locus, n_locus, n_profile], -1) * m) * m
        copies = self.peak_copies(h)
        h = self.peak_mix(torch.cat([h, copies.softmax(-1)], -1)) * m
        h = self.locus(h.flatten(2))
        l_noc, l_prop = self.locus_noc(h), self.locus_prop(h).softmax(-1)
        h = self.locus_mix(torch.cat([h, l_noc.softmax(-1), l_prop], -1))
        h = self.profile(h.flatten(1))
        prop = self.profile_prop(h).softmax(-1)
        return self.head(torch.cat([h, prop], -1)), copies, l_noc, l_prop, prop

    def forward(self, x, mask):
        return self.outputs(x, mask)[0]

    def training_loss(self, inputs, y, aux):
        z, copies, l_noc, l_prop, prop = self.outputs(*inputs)
        loss = F.cross_entropy(z, y)
        if not self.aux:
            return loss
        true_copies, true_prop = aux
        mask = inputs[1]
        return (loss + F.cross_entropy(copies[mask], true_copies[mask].clamp(max=MAX_COPIES))
                + F.cross_entropy(l_noc.flatten(0, 1), y.repeat_interleave(self.n_loci))
                + F.mse_loss(l_prop, true_prop.unsqueeze(1).expand_as(l_prop)) + F.mse_loss(prop, true_prop))
