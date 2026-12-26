"""Mô hình trên biểu diễn C, theo thứ bậc đỉnh -> locus -> hồ sơ (ý tưởng của deepNoC, bản rút gọn)."""
import torch
import torch.nn as nn

from noc.features.peakset import PEAK_FEATURES


STUTTER = PEAK_FEATURES.index("is_stutter")


def _mlp(i: int, o: int, dropout: float) -> nn.Sequential:
    # Không dùng LayerNorm: nó chuẩn hóa mất độ lớn của tổng, tức là mất thông tin số đỉnh.
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Dropout(dropout), nn.Linear(o, o), nn.GELU())


class LocusEncoder(nn.Module):
    """DeepSets trên các đỉnh của một locus: bất biến với thứ tự đỉnh."""

    def __init__(self, n_feat: int, n_loci: int, d: int, dropout: float, counting: bool = True):
        super().__init__()
        self.counting = counting
        self.phi = _mlp(n_feat, d, dropout)
        self.locus_emb = nn.Parameter(torch.randn(n_loci, 8) * 0.02)
        self.rho = _mlp(2 * d + (10 if counting else 8), d, dropout)

    def forward(self, x, mask):
        m = mask.unsqueeze(-1).float()
        z = self.phi(x) * m
        total = z.sum(2) / (4.0 if self.counting else m.sum(2).clamp(min=1.0))  # tổng giữ được thông tin số đỉnh
        peak = z.masked_fill(m == 0, -1e4).amax(2)
        peak = torch.where(mask.any(2, keepdim=True), peak, torch.zeros_like(peak))
        n_all = m.sum(2) / 8.0
        n_clean = (m * (1.0 - x[..., STUTTER : STUTTER + 1])).sum(2) / 8.0  # số đỉnh không phải stutter
        emb = self.locus_emb.expand(x.size(0), -1, -1)
        counts = [n_all, n_clean] if self.counting else []
        return self.rho(torch.cat([total, peak, *counts, emb], dim=-1))


class DeepSetsNet(nn.Module):
    """LocusEncoder rồi gộp mean/max/std qua các locus."""

    def __init__(self, n_feat: int, n_loci: int, n_classes: int, d: int = 64, dropout: float = 0.3, counting: bool = True):
        super().__init__()
        self.enc = LocusEncoder(n_feat, n_loci, d, dropout, counting)
        self.head = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes)
        )

    def forward(self, x, mask):
        z = self.enc(x, mask)
        return self.head(torch.cat([z.mean(1), z.amax(1), z.std(1)], dim=-1))
