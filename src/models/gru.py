"""GRU classifier for multivariate EEG time series (input B,C,T)."""
import torch
import torch.nn as nn
from . import register


@register("gru")
class GRUClassifier(nn.Module):
    def __init__(
        self,
        in_channels,
        seq_len,
        n_classes,
        hidden=64,
        layers=2,
        dropout=0.3,
        bidirectional=True,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, n_classes),
        )

    def forward(self, x):
        # (B,C,T) -> (B,T,C): GRU learns temporal dependencies.
        x = x.transpose(1, 2)
        _, h = self.gru(x)
        if self.gru.bidirectional:
            feat = torch.cat((h[-2], h[-1]), dim=1)
        else:
            feat = h[-1]
        return self.head(feat)
