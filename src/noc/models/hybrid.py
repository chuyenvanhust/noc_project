import torch
import torch.nn as nn

from .cnn1d import CNN1D
from .mlp import MLP


class HybridNet(nn.Module):
    """Nhánh CNN1D cho biểu diễn B + nhánh MLP cho biểu diễn A, ghép nối trước lớp phân loại."""

    def __init__(
        self,
        feat_dim: int,
        in_channels: int,
        n_classes: int,
        channels=(32, 64),
        kernel: int = 3,
        hidden=(128,),
        dropout: float = 0.3,
        scan_axis: str = "allele",
    ):
        super().__init__()
        self.cnn = CNN1D(
            in_channels=in_channels,
            n_classes=n_classes,
            channels=channels,
            kernel=kernel,
            dropout=dropout,
            scan_axis=scan_axis,
        )
        self.mlp = MLP(
            in_dim=feat_dim,
            n_classes=n_classes,
            hidden=hidden,
            dropout=dropout,
        )
        fused_dim = self.cnn.out_dim + self.mlp.out_dim
        self.head = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(fused_dim, int(n_classes)),
        )

    def forward(self, x_matrix, x_feat):
        z_b = self.cnn.encode(x_matrix)
        z_a = self.mlp.encode(x_feat)
        return self.head(torch.cat([z_b, z_a], dim=-1))
