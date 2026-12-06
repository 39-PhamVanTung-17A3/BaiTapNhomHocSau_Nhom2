# -*- coding: utf-8 -*-
"""Ve ban do attention trung binh 10 seed cua Channel-Transformer cho tang 1 va tang 2 (cung kieu voi make_figures_v3.py).
Chay o thu muc goc: python scripts/make_attention_layers_figure.py
-> results/report_figures/vi/attention_layer1.png, attention_layer2.png"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = next((ROOT / "results_attention").glob("*/attention_layer1_mean.csv")).parent
OUT = ROOT / "results/report_figures/vi"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})

for layer in (1, 2):
    A = pd.read_csv(SRC / f"attention_layer{layer}_mean.csv", index_col=0, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(A.values, cmap="viridis")
    ax.set_xticks(range(28), list(A.columns), fontsize=9.5, rotation=90)
    ax.set_yticks(range(28), list(A.index), fontsize=9.5)
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        if lab.get_text() in ("C3", "C4"):
            lab.set_color("red"); lab.set_fontweight("bold")
    ax.set_xlabel("Kênh được chú ý"); ax.set_ylabel("Kênh đang hỏi")
    cb = fig.colorbar(im, label="Trọng số attention trung bình", shrink=.85)
    cb.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")); cb.update_ticks()
    fig.tight_layout(); fig.savefig(OUT / f"attention_layer{layer}.png", dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)
    print(OUT / f"attention_layer{layer}.png")
