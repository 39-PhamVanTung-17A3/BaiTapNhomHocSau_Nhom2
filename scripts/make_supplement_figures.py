# -*- coding: utf-8 -*-
"""Hinh bo sung cho muc 5.7 (nhan tieng Viet, dau phay thap phan). Khong train lai.
Chay o thu muc goc: python scripts/make_supplement_figures.py
-> results/report_figures/vi/baseline_window.png (ve lai tu results/classical_baseline/grid.csv)
-> results/report_figures/vi/attention_top10.png  (tu attention_key_channel_ranking.csv)"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/report_figures/vi"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
comma = lambda nd: FuncFormatter(lambda v, _: f"{v:.{nd}f}".replace(".", ","))

# ---- accuracy cua baseline theo do dai doan cuoi W
g = pd.read_csv(ROOT / "results/classical_baseline/grid.csv")
lda = g[g.clf == "sLDA"].set_index("window_ms").sort_index()
lr = g[g.clf == "LogReg"].groupby("window_ms").cv_acc.max().sort_index()
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(lda.index, lda.cv_acc, "o-", label="sLDA – CV trên tập train")
ax.plot(lr.index, lr.values, "s-", label="LogReg (C tốt nhất) – CV trên tập train")
ax.plot(lda.index, lda.test_acc_B, "o--", color="gray", label="sLDA – test (chỉ để tham khảo)")
ax.set_xticks(list(lda.index)); ax.yaxis.set_major_formatter(comma(2))
ax.set_xlabel("Độ dài đoạn cuối được dùng W (ms)"); ax.set_ylabel("Accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "baseline_window.png", dpi=200); plt.close(fig)

# ---- top 10 kenh duoc chu y o moi tang
R = pd.read_csv(next((ROOT / "results_attention").glob("*/attention_key_channel_ranking.csv")), encoding="utf-8-sig")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, layer in zip(axes, (1, 2)):
    d = R[R.layer == layer].sort_values("rank").head(10)[::-1]
    ax.barh(d.key_channel, d.mean_attention, color="#4c72b0")
    ax.axvline(1 / 28, color="tab:red", ls="--", lw=1.2, label="Mức đều 1/28")
    ax.set_title(f"({'a' if layer == 1 else 'b'}) Tầng {layer}"); ax.set_xlabel("Trọng số attention trung bình")
    ax.xaxis.set_major_formatter(comma(2)); ax.grid(axis="x", alpha=.3); ax.legend(fontsize=9, loc="lower right")
axes[0].set_ylabel("Kênh được chú ý")
fig.tight_layout(); fig.savefig(OUT / "attention_top10.png", dpi=200); plt.close(fig)
print("ok")
