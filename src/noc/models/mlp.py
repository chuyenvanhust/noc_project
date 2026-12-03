import torch.nn as nn


class MLP(nn.Module):
    """MLP cho biểu diễn A (vector đặc trưng thủ công)."""

    def __init__(self, in_dim: int, n_classes: int, hidden=(256, 128), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        prev = int(in_dim)
        for h in hidden:
            h = int(h)
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(float(dropout)),
                ]
            )
            prev = h
        self.encoder = nn.Sequential(*layers)
        self.out_dim = prev
        self.head = nn.Linear(prev, int(n_classes))

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.head(self.encode(x))
