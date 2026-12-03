import torch
import torch.nn as nn


class SeqRNN(nn.Module):
    """BiLSTM/GRU: coi mỗi locus là một bước thời gian. Input (N, n_loci, n_alleles)."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        cell: str = "gru",
        hidden: int = 128,
        layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        pool: str = "attention",
    ):
        super().__init__()
        cell_low = cell.lower()
        rnn_cls = nn.GRU if cell_low == "gru" else nn.LSTM if cell_low == "lstm" else None
        if rnn_cls is None:
            raise ValueError(f"cell phải là 'gru' hoặc 'lstm', nhận {cell}")
        if pool not in ("attention", "mean", "last"):
            raise ValueError(f"pool phải là 'attention', 'mean' hoặc 'last', nhận {pool}")

        self.pool = pool
        rnn_dropout = float(dropout) if int(layers) > 1 else 0.0
        self.rnn = rnn_cls(
            input_size=int(in_dim),
            hidden_size=int(hidden),
            num_layers=int(layers),
            batch_first=True,
            bidirectional=bool(bidirectional),
            dropout=rnn_dropout,
        )
        out_dim = int(hidden) * (2 if bidirectional else 1)
        self.out_dim = out_dim
        if pool == "attention":
            self.attn = nn.Linear(out_dim, 1)
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(out_dim, int(n_classes))

    def encode(self, x):
        seq_out, _ = self.rnn(x)  # (N, L, out_dim)
        if self.pool == "attention":
            scores = self.attn(seq_out)  # (N, L, 1)
            weights = torch.softmax(scores, dim=1)
            return (seq_out * weights).sum(dim=1)
        if self.pool == "mean":
            return seq_out.mean(dim=1)
        return seq_out[:, -1, :]

    def forward(self, x):
        return self.head(self.dropout(self.encode(x)))
