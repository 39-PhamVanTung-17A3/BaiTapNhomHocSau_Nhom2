"""FCN classifier with configurable dilation for receptive-field experiments."""
import torch.nn as nn
from . import register


@register("fcn_example")
class FCNExample(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, hidden=64, dropout=0.3, dilation=1):
        super().__init__()
        dilation = max(1, int(dilation))
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, 5, padding=2 * dilation, dilation=dilation), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2 * dilation, dilation=dilation), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)
