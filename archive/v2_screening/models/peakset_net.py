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
    """LocusEncoder rồi gộp mean/max/std qua các locus. feat_dim > 0 thì ghép thêm biểu diễn A."""

    def __init__(self, n_feat: int, n_loci: int, n_classes: int, d: int = 64, dropout: float = 0.3, feat_dim: int = 0, counting: bool = True):
        super().__init__()
        self.enc = LocusEncoder(n_feat, n_loci, d, dropout, counting)
        self.aux = _mlp(feat_dim, d, dropout) if feat_dim else None
        self.head = nn.Sequential(
            nn.Linear(3 * d + (d if feat_dim else 0), d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes)
        )

    def forward(self, x, mask, feat=None):
        z = self.enc(x, mask)
        parts = [z.mean(1), z.amax(1), z.std(1)]
        if self.aux is not None:
            parts.append(self.aux(feat))
        return self.head(torch.cat(parts, dim=-1))


class LocusTransformer(nn.Module):
    """LocusEncoder rồi self-attention giữa 21 locus, đọc ra bằng token CLS."""

    def __init__(self, n_feat: int, n_loci: int, n_classes: int, d: int = 64, heads: int = 4, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.enc = LocusEncoder(n_feat, n_loci, d, dropout)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x, mask):
        z = self.enc(x, mask)
        z = self.tr(torch.cat([self.cls.expand(z.size(0), -1, -1), z], dim=1))
        return self.head(z[:, 0])
