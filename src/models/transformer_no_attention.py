"""Patch-MLP baseline without self-attention.
Temporal patches are embedded by Conv1d, globally mean-pooled, then classified.
This is an attention-free pooled representation baseline, not an attention approximation.
"""
import torch.nn as nn
from . import register

@register("transformer_no_attention")
class TransformerNoAttention(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, d_model=64,
                 patch_size=10, dropout=0.2, mlp_ratio=2):
        super().__init__()
        self.patch = nn.Conv1d(in_channels, d_model,
                               kernel_size=max(1, int(patch_size)),
                               stride=max(1, int(patch_size)))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        # (B,C,T) -> (B,patches,d_model), no attention between patches
        x = self.patch(x).transpose(1, 2)
        x = self.norm(x).mean(dim=1)
        return self.head(x)
