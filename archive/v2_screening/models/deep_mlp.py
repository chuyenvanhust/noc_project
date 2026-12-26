import torch.nn as nn


class DeepMLP(nn.Module):
    """MLP 15 tầng x 64 nơ-ron trên bảng đỉnh trải phẳng, phỏng theo TAWSEEM (Alotaibi et al., 2022).

    Khác bản gốc: phân loại theo hồ sơ thay vì theo từng dòng locus, và không dùng nhãn allele.
    """

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, layers: int = 15, dropout: float = 0.2):
        super().__init__()
        mods: list[nn.Module] = [nn.Flatten()]
        prev = in_dim
        for k in range(layers):
            mods += [nn.Linear(prev, hidden), nn.BatchNorm1d(hidden), nn.ReLU()]
            if k % 2 == 1:
                mods.append(nn.Dropout(dropout))
            prev = hidden
        mods.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)
