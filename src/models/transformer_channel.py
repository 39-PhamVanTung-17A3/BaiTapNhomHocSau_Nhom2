import torch
import torch.nn as nn
from . import register


@register("transformer_channel")
class ChannelTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        seq_len,
        n_classes,
        d_model=64,
        heads=4,
        layers=2,
        dropout=0.2,
    ):
        super().__init__()

        # Mỗi kênh có một chuỗi dài seq_len; nhúng chuỗi thành một token.
        self.channel_projection = nn.Linear(seq_len, d_model)

        # Mã hóa danh tính/vị trí của từng kênh EEG.
        self.channel_embedding = nn.Parameter(
            torch.zeros(1, in_channels, d_model)
        )
        nn.init.trunc_normal_(self.channel_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        # x: (batch, channels, time)
        tokens = self.channel_projection(x)
        tokens = tokens + self.channel_embedding[:, :x.size(1), :]
        tokens = self.encoder(tokens)

        # Gộp thông tin từ các kênh rồi phân loại.
        features = tokens.mean(dim=1)
        return self.classifier(features)