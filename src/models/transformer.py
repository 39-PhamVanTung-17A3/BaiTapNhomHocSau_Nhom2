"""Compact Transformer encoder classifier using temporal patch tokens."""
import torch
import torch.nn as nn
from . import register

@register("transformer")
class TransformerClassifier(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, d_model=64, heads=4, layers=2, dropout=0.2, patch_size=10):
        super().__init__()
        patch_size = max(1, int(patch_size))
        # Patch embedding reduces 500 time steps to ~50 tokens, keeping attention practical.
        self.patch = nn.Conv1d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        n_tokens = max(1, seq_len // patch_size)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=4*d_model,
                                        dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))
    def forward(self, x):
        x = self.patch(x).transpose(1, 2)  # B, tokens, d_model
        x = x + self.pos[:, :x.size(1), :]
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.head(x)
