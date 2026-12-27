"""Mô phỏng hồ sơ GlobalFiler theo mô hình log-normal của simDNAmixtures, bản vector hóa bằng torch.

Chỉ dùng để HỌC TRƯỚC deepNoC, đúng như bài gốc. Không dùng để đánh giá, và không dùng kiểu gen của người trong PROVEDIt:
mọi kiểu gen được lấy ngẫu nhiên từ tần suất allele của quần thể.
Khác bài gốc: không qua GAN sinh điện di đồ và mạng gán nhãn đỉnh (không công bố), nên hồ sơ không có pull-up hay nhiễu nền.
"""
import math

import torch

from .gf_grid import GRID, LOCI, STUTTERS, shift_of, tables

MAX_NOC = 10
MAX_PEAKS = 32
B = 1000.0
# gf_configuration(): (shape, scale) của k2, và tỷ lệ stutter tối đa
K2 = {"back": (1.884, 7.686, 0.3), "forward": (2.144, 4.507, 0.15), "minus_2bp": (2.189, 1.431, 0.1), "double_back": (3.429, 2.032, 0.05)}
C2 = (8.45, 1.746)
LSAE_VAR = 0.019


def _gamma(shape, scale, size, dev):
    return torch.distributions.Gamma(torch.tensor(shape, device=dev), torch.tensor(1 / scale, device=dev)).sample(size)


def shifted(x, shift):
    """Dịch lưới [N, L, G] theo từng locus: giá trị ở bp chuyển tới bp + shift."""
    pos = torch.arange(GRID, device=x.device).view(1, 1, -1) - shift.view(1, -1, 1)
    ok = (pos >= 0) & (pos < GRID)
    return x.gather(2, pos.clamp(0, GRID - 1).expand_as(x)) * ok


def sample_profiles(n: int, dev, threshold: float = 50.0, template=(20.0, 4000.0), noc=None) -> dict:
    t = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in tables().items()}
    L = len(LOCI)
    noc = torch.randint(1, MAX_NOC + 1, (n,), device=dev) if noc is None else noc
    active = torch.arange(MAX_NOC, device=dev) < noc[:, None]
    lo, hi = map(math.log, template)
    dose = torch.exp(lo + (hi - lo) * torch.rand(n, MAX_NOC, device=dev)) * active
    dose = dose.sort(1, descending=True)[0]
    deg = _gamma(2.5, 1e-3, (n, MAX_NOC), dev).clamp(max=0.01)
    lsae = 10 ** (math.sqrt(LSAE_VAR) * torch.randn(n, L, device=dev))
    geno = torch.multinomial(t["freq"], n * MAX_NOC * 2, replacement=True).view(L, n, MAX_NOC, 2).permute(1, 2, 0, 3)  # N,K,L,2
    size = t["size"].expand(n, MAX_NOC, L, GRID).gather(3, geno)
    start = size.masked_fill(~active[..., None, None], 1e9).amin((1, 2, 3))
    amount = dose[..., None, None] * lsae[:, None, :, None] * torch.exp(-deg[..., None, None] * (size - start[:, None, None, None]))
    at = geno.permute(0, 2, 1, 3).flatten(2)
    expected = torch.zeros(n, L, GRID, device=dev).scatter_add_(2, at, amount.permute(0, 2, 1, 3).flatten(2))
    on = active[:, None, :, None].expand(n, L, MAX_NOC, 2).flatten(2).float()
    copies = torch.zeros_like(expected).scatter_add_(2, at, on)
    c2 = _gamma(*C2, (n, 1, 1), dev)
    noise = lambda e, var: torch.where(e > 0, e * 10 ** (torch.randn_like(e) * var.sqrt()), e)
    allelic = noise(expected, c2 / (B / expected.clamp(min=1e-6) + expected))
    stutter, cap = torch.zeros_like(allelic), torch.zeros_like(allelic)
    for kind in STUTTERS:
        shape, scale, most = K2[kind]
        k2 = _gamma(shape, scale, (n, 1, 1), dev)
        sh = torch.as_tensor(shift_of(kind), device=dev)
        e, parent = shifted(allelic * t[kind], sh), shifted(allelic, sh)
        ref = parent if kind == "back" else e
        stutter += noise(e, k2 / (B / ref.clamp(min=1e-6) + ref))
        cap = torch.maximum(cap, torch.where(e > 0, (parent.round() * most).floor(), torch.zeros_like(e)))
    height = (allelic + torch.minimum(stutter, cap)).round().clamp(max=33000)
    height = height * (height >= threshold)
    # nén: tối đa MAX_PEAKS đỉnh mỗi locus, xếp theo kích thước tăng dần
    order = (height > 0).float().mul(GRID).sub(torch.arange(GRID, device=dev) / GRID).topk(MAX_PEAKS, 2)[1]
    h = height.gather(2, order)
    locus_amount = amount.sum(3).permute(0, 2, 1)
    return {
        "bp": order.to(torch.uint8), "height": h.to(torch.int32),
        "copies": (copies.gather(2, order) * (h > 0)).to(torch.uint8),
        "allelic": (allelic.gather(2, order) / h.clamp(min=1) * (h > 0)).clamp(0, 1).half(),
        "locus_prop": (locus_amount / locus_amount.sum(2, keepdim=True)).half(),
        "prop": (dose / dose.sum(1, keepdim=True)).half(), "noc": noc,
        "n_dropped": ((height > 0).sum(2) - MAX_PEAKS).clamp(min=0).sum(1),
    }
