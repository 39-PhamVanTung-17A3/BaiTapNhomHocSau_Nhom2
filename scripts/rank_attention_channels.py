# -*- coding: utf-8 -*-
"""Tong hop xep hang Key-channel Attention tu cac ma tran da trich xuat."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "results_attention" / "transformer_channel_1000hz_gpu_verified"
OUT_DIR = IN_DIR

rows = []
for layer in (1, 2):
    path = IN_DIR / f"attention_layer{layer}_mean.csv"
    df = pd.read_csv(path, index_col=0)
    # Trung binh theo tat ca Query channel: diem moi Key channel
    scores = df.mean(axis=0).sort_values(ascending=False)
    for rank, (channel, score) in enumerate(scores.items(), start=1):
        rows.append({
            "layer": layer,
            "rank": rank,
            "key_channel": channel,
            "mean_attention": float(score),
        })

ranking = pd.DataFrame(rows)
ranking.to_csv(OUT_DIR / "attention_key_channel_ranking.csv",
               index=False, encoding="utf-8-sig")

print("TOP 10 KEY CHANNEL - LAYER 1")
print(ranking[ranking.layer == 1].head(10).to_string(index=False))
print("\nTOP 10 KEY CHANNEL - LAYER 2")
print(ranking[ranking.layer == 2].head(10).to_string(index=False))

for layer in (1, 2):
    subset = ranking[ranking.layer == layer]
    print(f"\nC3/C4 - LAYER {layer}")
    print(subset[subset.key_channel.isin(["C3", "C4"])].to_string(index=False))

# Bieu do Top 10 moi layer
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, layer in zip(axes, (1, 2)):
    top = ranking[ranking.layer == layer].head(10).sort_values(
        "mean_attention", ascending=True
    )
    ax.barh(top.key_channel, top.mean_attention)
    ax.set_title(f"Top 10 Key channels - Layer {layer}")
    ax.set_xlabel("Mean attention weight")
    ax.set_ylabel("Key channel")
fig.tight_layout()
fig.savefig(OUT_DIR / "attention_top10_key_channels.png", dpi=220)
plt.close(fig)

print("\nDa luu:")
print(OUT_DIR / "attention_key_channel_ranking.csv")
print(OUT_DIR / "attention_top10_key_channels.png")
