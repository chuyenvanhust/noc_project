import torch.nn as nn
import torch.nn.functional as F


class CNN1D(nn.Module):
    """CNN 1D cho biểu diễn B. Input (N, n_loci, n_alleles).

    Hỗ trợ 2 hướng quét:
      - scan_axis='allele': kênh = n_loci, trượt dọc trục allele (in_channels = n_loci)
      - scan_axis='locus' : kênh = n_alleles, trượt dọc chuỗi locus (in_channels = n_alleles)
    """

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        channels=(32, 64, 128),
        kernel: int = 3,
        dropout: float = 0.3,
        scan_axis: str = "allele",
    ):
        super().__init__()
        if scan_axis not in ("allele", "locus"):
            raise ValueError(f"scan_axis phải là 'allele' hoặc 'locus', nhận {scan_axis}")
        self.scan_axis = scan_axis

        blocks = nn.ModuleList()
        prev = int(in_channels)
        pad = int(kernel) // 2
        for c in channels:
            c = int(c)
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(prev, c, kernel_size=int(kernel), padding=pad),
                    nn.BatchNorm1d(c),
                    nn.ReLU(inplace=True),
                )
            )
            prev = c
        self.blocks = blocks
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(float(dropout))
        self.out_dim = prev
        self.head = nn.Linear(prev, int(n_classes))

    def encode(self, x):
        if self.scan_axis == "locus":
            x = x.transpose(1, 2)
        h = x
        for block in self.blocks:
            h = block(h)
            if h.size(-1) >= 2:
                h = F.max_pool1d(h, kernel_size=2, stride=2)
        h = self.pool(h).squeeze(-1)
        return h

    def forward(self, x):
        return self.head(self.dropout(self.encode(x)))
