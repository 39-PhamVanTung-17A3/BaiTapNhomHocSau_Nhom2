"""CNN independent-channel: moi kenh di qua CUNG MOT CNN thoi gian (chia se trong so),
khong tron kenh trong phan trich dac trung. Chi lop phan loai cuoi moi ghep cac kenh.

Doi chung channel-mixing la fcn_example: cung do sau, kernel (truong tiep nhan = 9), pooling,
dropout; hidden=71 de so tham so xap xi (29964 so voi 29954 khi 28 kenh, 2 lop).

fusion="concat": giu danh tinh kenh, lop tuyen tinh cuoi hoc trong so rieng cho tung kenh.
fusion="mean"  : trung binh dac trung cac kenh (bat bien voi thu tu kenh).
"""
import torch.nn as nn
from . import register


@register("cnn_ci")
class CNNChannelIndependent(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, hidden=71, dropout=0.3, fusion="concat"):
        super().__init__()
        if fusion not in ("concat", "mean"):
            raise ValueError(f"fusion khong ho tro: {fusion}")
        self.fusion = fusion
        self.encoder = nn.Sequential(
            nn.Conv1d(1, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        feat_dim = hidden * in_channels if fusion == "concat" else hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, n_classes))

    def encode(self, x):
        """(B,C,T) -> (B,C,hidden); dac trung kenh i chi phu thuoc tin hieu kenh i (o che do eval)."""
        B, C, T = x.shape
        return self.encoder(x.reshape(B * C, 1, T)).reshape(B, C, -1)

    def forward(self, x):
        z = self.encode(x)
        z = z.flatten(1) if self.fusion == "concat" else z.mean(1)
        return self.head(z)
