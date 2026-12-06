"""Temporal Convolutional Network with residual dilated causal convolutions."""
import torch
import torch.nn as nn
from . import register

class Chomp1d(nn.Module):
    def __init__(self, chomp):
        super().__init__()
        self.chomp = int(chomp)
    def forward(self, x):
        return x[:, :, :-self.chomp].contiguous() if self.chomp else x

class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.BatchNorm1d(out_ch), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.BatchNorm1d(out_ch), nn.GELU(), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.net(x) + self.downsample(x))

@register("tcn")
class TCNClassifier(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, hidden=64,
                 levels=4, kernel_size=3, dropout=0.2 , dilation_base=2):
        super().__init__()
        blocks=[]
        ch=in_channels
        for i in range(levels):
            blocks.append(TemporalBlock(ch, hidden, kernel_size,dilation_base**i , dropout))
            ch=hidden
        self.network=nn.Sequential(*blocks)
        self.head=nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                nn.Dropout(dropout), nn.Linear(hidden,n_classes))
    def forward(self,x):
        return self.head(self.network(x))
