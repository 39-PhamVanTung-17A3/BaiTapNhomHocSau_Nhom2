"""LSTM independent-channel: moi kenh di qua CUNG MOT BiLSTM (chia se trong so, input_size=1),
khong tron kenh trong phan trich dac trung. Chi lop phan loai cuoi moi ghep cac kenh.

Doi chung channel-mixing la "lstm": cung so lop, hai chieu, dropout, cach lay trang thai cuoi;
hidden=66 de so tham so xap xi (149426 so voi 147714 khi 28 kenh, 2 lop).

fusion="concat": giu danh tinh kenh.  fusion="mean": trung binh dac trung cac kenh.
chunk: so chuoi (mau x kenh) dua vao LSTM moi lan khi eval, de khong tran bo nho.
"""
import torch
import torch.nn as nn
from . import register


@register("lstm_ci")
class LSTMChannelIndependent(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, hidden=66, layers=2, dropout=0.3,
                 fusion="concat", chunk=448):
        super().__init__()
        if fusion not in ("concat", "mean"):
            raise ValueError(f"fusion khong ho tro: {fusion}")
        self.fusion, self.chunk = fusion, chunk
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        feat_dim = 2 * hidden * (in_channels if fusion == "concat" else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, n_classes))

    def _last_state(self, s):
        _, (h, _) = self.lstm(s)
        return torch.cat((h[-2], h[-1]), dim=1)

    def encode(self, x):
        """(B,C,T) -> (B,C,2*hidden); dac trung kenh i chi phu thuoc tin hieu kenh i."""
        B, C, T = x.shape
        s = x.reshape(B * C, T, 1)
        if self.training:
            z = self._last_state(s)
        else:
            z = torch.cat([self._last_state(p) for p in s.split(self.chunk)])
        return z.reshape(B, C, -1)

    def forward(self, x):
        z = self.encode(x)
        z = z.flatten(1) if self.fusion == "concat" else z.mean(1)
        return self.head(z)
