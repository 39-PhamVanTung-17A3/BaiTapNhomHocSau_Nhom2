# -*- coding: utf-8 -*-
"""Tong hop nhieu loan tren checkpoint results_gpu_verified (results/perturb_1000hz_v4) va
p (Holm) cho so sanh BiLSTM - TCN o Thi nghiem D. Khong train lai.
Chay: python scripts/perturb_v4_summary.py"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
IN, OUT = ROOT / "results/perturb_1000hz_v4", ROOT / "results/report_figures/vi"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
P = {"FCN": "fcn_1000hz_gpu_verified", "CNN-CI": "cnn_ci_1000hz_gpu_verified", "BiLSTM": "lstm_1000hz_gpu_verified",
     "BiLSTM-CI": "lstm_ci_1000hz", "Transformer": "transformer_1000hz_gpu_verified"}
COND = {"shuffle_time": "Xáo thời gian", "shuffle_time_blocks10": "Xáo khối 50 ms", "reverse_time": "Đảo thời gian",
        "shuffle_channels": "Xáo kênh", "drop_channels7": "Bỏ 7 kênh",
        "reverse_first400": "Đảo 400 ms đầu", "shuffle_first400": "Xáo 400 ms đầu",
        "zero_first400": "Xóa 400 ms đầu", "zero_last100": "Xóa 100 ms cuối"}
rows = []
for m, t in P.items():
    d = pd.read_csv(IN / f"{t}_per_seed.csv").pivot(index="seed", columns="perturbation", values="accuracy")
    for c in ["baseline", *COND]:
        delta = (d[c] - d.baseline) * 100
        p = 1.0 if c == "baseline" or np.allclose(delta, 0) else stats.ttest_rel(d[c], d.baseline).pvalue
        rows.append(dict(model=m, cond=c, acc=d[c].mean(), delta_pp=delta.mean(), p=p))
R = pd.DataFrame(rows)
R.to_csv(IN / "summary_all.csv", index=False)
acc = R.pivot(index="model", columns="cond", values="acc").loc[list(P), ["baseline", *COND]]
dl = R.pivot(index="model", columns="cond", values="delta_pp").loc[list(P), list(COND)]
pv = R.pivot(index="model", columns="cond", values="p").loc[list(P), list(COND)]
print("ACC\n", acc.round(3).to_string()); print("DELTA\n", dl.round(1).to_string()); print("P\n", pv.round(4).to_string())

main = list(COND)[:5]
M, Pv = dl[main].values, pv[main].values
fig, ax = plt.subplots(figsize=(9, 4.2))
im = ax.imshow(M, cmap="RdBu", vmin=-25, vmax=25)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.1f}{'*' if Pv[i, j] < .05 else ''}", ha="center", va="center", fontsize=10)
ax.set_xticks(range(len(main)), [COND[c] for c in main], rotation=20, ha="right"); ax.set_yticks(range(len(P)), list(P))
fig.colorbar(im, label="Thay đổi accuracy (điểm %)")
fig.tight_layout(); fig.savefig(OUT / "perturbation_heatmap_v4.png", dpi=200); plt.close(fig)

# ---- Thi nghiem D: BiLSTM - TCN, Holm tren 5 do dai
Q = ROOT / "results_gpu_verified/Q2_length_sweep"
acc_of = lambda m, L: np.array([json.load(open(Q / f"{m}_L{L}/seed{s}.json", encoding="utf-8-sig"))["test_acc"] for s in range(10)])
Ls = [50, 100, 200, 500, 1000]
for a, b in (("lstm", "tcn"), ("transformer", "transformer_no_attention")):
    diffs = [(acc_of(a, L) - acc_of(b, L)) for L in Ls]
    raw = [stats.ttest_rel(acc_of(a, L), acc_of(b, L)).pvalue for L in Ls]
    holm = multipletests(raw, method="holm")[1]
    print(f"{a} - {b}:", " | ".join(f"L{L}: {d.mean() * 100:+.1f} pp p={r:.4f} holm={h:.4f}" for L, d, r, h in zip(Ls, diffs, raw, holm)))
