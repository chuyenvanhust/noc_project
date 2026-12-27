"""deepNoC bản đầy đủ theo Taylor & Humphries (FSI: Genetics 2026; arXiv:2412.09803, mục 2.3-2.6).

Theo bài: 89 đặc trưng mỗi đỉnh; 16 tầng từ đầu vào tới NoC (ba khối chính và một nhánh ra, mỗi khối 4 tầng thu hẹp);
sáu đầu ra, bốn đầu ra ở mức đỉnh và locus đưa ngược vào nhánh chính; NoC từ 1 đến 10; MSE cho tỷ lệ, cross-entropy cho số đếm;
Adam lr 1e-5, beta1 0,5, batch 100; học trước 200 epoch trên 90.000 hồ sơ mô phỏng, tinh chỉnh 2.000 epoch trên hồ sơ thật.
Bài không nêu, ở đây tự chọn: số nơ-ron từng tầng, hàm kích hoạt, trọng số giữa các loss (đặt bằng nhau).
Thay thế vì không công bố: xác suất nhãn đỉnh đặt bằng 1; tỷ lệ trộn đầu vào ("smart start" của STRmix) ước lượng bằng
cách ghép cặp đỉnh theo chiều cao; tần suất allele của FBI thay cho nhóm Úc. AMEL, Yindel, DYS391 không dùng.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from noc.data.gf_grid import GRID, LOCI, shift_of, tables

MAX_NOC = 10
N_FEAT = 89
KINDS = ("back", "double_back", "forward", "minus_2bp")


class PeakFeatures(nn.Module):
    """(bp, chiều cao) [N, L, P] -> [N, L, P, 89], thứ tự như mục 2.4 của bài."""

    def __init__(self):
        super().__init__()
        for k, v in tables().items():
            self.register_buffer("t_" + k, torch.as_tensor(v, dtype=torch.float32), persistent=False)
        for k in KINDS:
            self.register_buffer("s_" + k, torch.as_tensor(shift_of(k)), persistent=False)

    def look(self, table, idx):
        """table [L, G] hoặc [N, L, G], tra ở idx [N, L, P]; ngoài lưới thì 0."""
        ok = (idx >= 0) & (idx < GRID)
        t = table if table.dim() == 3 else table.expand(idx.shape[0], -1, -1)
        return t.gather(2, idx.clamp(0, GRID - 1)) * ok

    @staticmethod
    def rough_proportions(h, is_stutter):
        """Tỷ lệ của 10 người giả định: mỗi locus ghép đỉnh 1-2, 3-4, ... theo chiều cao, rồi lấy trung bình các locus."""
        top = (h * ~is_stutter).sort(2, descending=True)[0][:, :, : 2 * MAX_NOC]
        top = F.pad(top, (0, max(0, 2 * MAX_NOC - top.shape[2])))
        pair = top.view(*top.shape[:2], MAX_NOC, 2).sum(3).mean(1)
        pair = pair + 1e-3 * pair.sum(1, keepdim=True).clamp(min=1)
        return pair / pair.sum(1, keepdim=True)

    def forward(self, bp, height):
        idx, h = bp.long(), height.float()
        n, L, P = h.shape
        here = (h > 0).float()
        grid = torch.zeros(n, L, GRID, device=h.device).scatter_add_(2, idx, h)
        cols = [torch.eye(L, device=h.device).view(1, L, 1, L).expand(n, L, P, L),
                torch.zeros(n, L, P, 24 - L, device=h.device)]
        cols += [v.unsqueeze(-1) for v in (self.look(self.t_allele, idx) / 100, self.look(self.t_size, idx) / 100, h / 33000,
                                           self.look(self.t_freq, idx), here)]
        is_stutter = torch.zeros_like(h, dtype=torch.bool)
        for sign in (-1, 1):  # đỉnh cha của stutter loại i, rồi stutter loại j của đỉnh cha
            for kind in KINDS:
                other = idx + sign * getattr(self, "s_" + kind).view(1, L, 1)
                oh = self.look(grid, other)
                on = (oh > 0).float()
                small, big = (h, oh) if sign < 0 else (oh, h)
                ratio = self.look(getattr(self, "t_" + kind), other if sign < 0 else idx)
                if sign < 0:
                    is_stutter |= (on > 0) & (ratio > 0) & (h < 2 * ratio * oh)
                cols.append(torch.stack([self.look(self.t_allele, other) / 100, oh / 33000, (small / big.clamp(min=1)).clamp(max=1),
                                         ratio, self.look(self.t_freq, other), torch.ones_like(h)], -1) * on.unsqueeze(-1))
        k = here.sum(2, keepdim=True)
        cols += [(k / 100).expand(n, L, P).unsqueeze(-1), (k.sum(1, keepdim=True) / 1000).expand(n, L, P).unsqueeze(-1)]
        cols.append(self.rough_proportions(h, is_stutter).view(n, 1, 1, MAX_NOC).expand(n, L, P, MAX_NOC))
        x = torch.cat(cols, -1) * here.unsqueeze(-1)
        assert x.shape[-1] == N_FEAT
        return x


def _tower(i, widths, last_relu=True):
    mods = []
    for k, o in enumerate(widths):
        mods += [nn.Linear(i, o)] + ([nn.ReLU()] if last_relu or k < len(widths) - 1 else [])
        i = o
    return nn.Sequential(*mods)


class DeepNoCFull(nn.Module):
    def __init__(self, max_peaks: int):
        super().__init__()
        L = len(LOCI)
        self.feat = PeakFeatures()
        self.peak = _tower(N_FEAT, (256, 128, 64, 32))
        self.peak_allelic = _tower(32, (64, 32, 16, 1), False)
        self.peak_copies = _tower(32, (64, 64, 32, 21), False)
        self.locus = _tower(max_peaks * (32 + 22), (512, 256, 128, 128))
        self.locus_prop = _tower(128, (128, 64, 32, MAX_NOC), False)
        self.locus_alleles = _tower(128, (128, 64, 32, 2 * MAX_NOC), False)
        self.profile = _tower(L * (128 + 3 * MAX_NOC), (512, 256, 128, 128))
        self.profile_prop = _tower(128, (128, 64, 32, MAX_NOC), False)
        self.profile_noc = _tower(128, (128, 64, 32, MAX_NOC), False)

    def outputs(self, bp, height):
        x, (n, L, P) = self.feat(bp, height), height.shape
        # ô không có đỉnh đều là vector 0 nên cho cùng một kết quả: chỉ tính một dòng (dòng 0) rồi chép ra
        at = (height > 0).flatten().nonzero().squeeze(1)
        h = self.peak(torch.cat([x.new_zeros(1, N_FEAT), x.flatten(0, 2).index_select(0, at)]))
        full = lambda v: v[:1].expand(n * L * P, -1).index_copy(0, at, v[1:]).view(n, L, P, -1)
        allelic, copies, h = full(self.peak_allelic(h).sigmoid()), full(self.peak_copies(h)), full(h)
        h = self.locus(torch.cat([h, allelic, copies.softmax(-1)], -1).flatten(2))
        l_prop, l_all = self.locus_prop(h).softmax(-1), self.locus_alleles(h)
        h = self.profile(torch.cat([h, l_prop, l_all.softmax(-1)], -1).flatten(1))
        return allelic.squeeze(-1), copies, l_prop, l_all, self.profile_prop(h).softmax(-1), self.profile_noc(h)

    def forward(self, bp, height):
        return self.outputs(bp, height)[-1]


def six_losses(out, b):
    """b: allelic, copies, locus_prop, prop, noc."""
    allelic, copies, l_prop, l_all, prop, z = out
    L = l_all.shape[1]
    return (F.mse_loss(allelic, b["allelic"].float()) + F.cross_entropy(copies.flatten(0, 2), b["copies"].long().flatten())
            + F.mse_loss(l_prop, b["locus_prop"].float())
            + F.cross_entropy(l_all.flatten(0, 1), (2 * b["noc"] - 1).repeat_interleave(L))
            + F.mse_loss(prop, b["prop"].float()) + F.cross_entropy(z, b["noc"] - 1))
