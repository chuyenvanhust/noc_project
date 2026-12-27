"""Huấn luyện K mạng độc lập cùng lúc (mỗi fold một mạng): mọi tham số có thêm chiều đầu K, không chia sẻ gì giữa các mạng."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from noc.data.gf_grid import LOCI
from noc.models.deepnoc_full import MAX_NOC, N_FEAT


class StackedLinear(nn.Module):
    def __init__(self, k: int, i: int, o: int):
        super().__init__()
        b = math.sqrt(6 / (i + o))  # Glorot, mặc định của Keras (cả hai bài đều dùng Keras/TensorFlow)
        self.weight = nn.Parameter(torch.empty(k, i, o).uniform_(-b, b))
        self.bias = nn.Parameter(torch.zeros(k, 1, o))

    def forward(self, x):  # [K, *, i]
        return torch.baddbmm(self.bias, x.flatten(1, -2), self.weight).view(*x.shape[:-1], -1)


class StackedTawseem(nn.Module):
    """15 tầng ẩn x 64 ReLU, 7 lớp dropout 20%, một tầng ra; mỗi dòng (một locus của một hồ sơ) là một mẫu."""

    def __init__(self, k: int, n_feat: int, n_classes: int = 5):
        super().__init__()
        mods, i = [], n_feat
        for layer in range(15):
            mods += [StackedLinear(k, i, 64), nn.ReLU()] + ([nn.Dropout(0.2)] if layer % 2 else [])
            i = 64
        self.net = nn.Sequential(*mods, StackedLinear(k, 64, n_classes))

    def forward(self, x):
        return self.net(x)


class StackedDeepNoC(nn.Module):
    """K bản sao của DeepNoCFull đã học trước, nhận đặc trưng đã nén: x [K, B, Q, 89] và vị trí ô slot [K, B, Q]."""

    def __init__(self, k: int, pretrained: nn.Module, max_peaks: int):
        super().__init__()
        self.slots = len(LOCI) * max_peaks
        for name, tower in pretrained.named_children():
            if name == "feat":
                continue
            mods = []
            for m in tower:
                if isinstance(m, nn.Linear):
                    s = StackedLinear(k, m.in_features, m.out_features)
                    s.weight.data = m.weight.data.t().expand(k, -1, -1).clone()
                    s.bias.data = m.bias.data.expand(k, 1, -1).clone()
                    m = s
                mods.append(m)
            setattr(self, name, nn.Sequential(*mods))

    def outputs(self, x, slot):
        K, B, Q, _ = x.shape
        h = self.peak(torch.cat([x.new_zeros(K, 1, N_FEAT), x.flatten(1, 2)], 1))

        def full(v):  # ô không có đỉnh nhận kết quả của vector 0; đỉnh đệm rơi vào ô thừa ở cuối rồi bỏ
            c = v.shape[-1]
            base = v[:, :1].unsqueeze(1).expand(K, B, self.slots + 1, c)
            return base.scatter(2, slot.unsqueeze(-1).expand(K, B, Q, c), v[:, 1:].view(K, B, Q, c))[:, :, :-1].unflatten(2, (len(LOCI), -1))

        allelic, copies, h = full(self.peak_allelic(h).sigmoid()), full(self.peak_copies(h)), full(h)
        h = self.locus(torch.cat([h, allelic, copies.softmax(-1)], -1).flatten(3))
        l_prop, l_all = self.locus_prop(h).softmax(-1), self.locus_alleles(h)
        h = self.profile(torch.cat([h, l_prop, l_all.softmax(-1)], -1).flatten(2))
        return allelic.squeeze(-1), copies, l_prop, l_all, self.profile_prop(h).softmax(-1), self.profile_noc(h)

    def losses(self, out, b):
        """Tổng của K loss, mỗi loss là trung bình trong mạng của nó, nên gradient từng mạng như khi học riêng."""
        allelic, copies, l_prop, l_all, prop, z = out
        K = z.shape[0]
        ce = lambda v, t: F.cross_entropy(v.flatten(0, -2), t.flatten())
        return K * (F.mse_loss(allelic, b["allelic"]) + ce(copies, b["copies"]) + F.mse_loss(l_prop, b["locus_prop"])
                    + ce(l_all, (2 * b["noc"] - 1).unsqueeze(-1).expand(*l_all.shape[:-1]))
                    + F.mse_loss(prop, b["prop"]) + ce(z, b["noc"] - 1))
