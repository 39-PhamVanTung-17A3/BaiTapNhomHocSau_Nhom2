"""Ve hinh cho bao cao tu ket qua da luu (khong train lai). Chay: python scripts/make_report_figures.py"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
OUT = "results/report_figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
def accs(p, k="test_acc"):
    return np.array([json.load(open(f"{p}/seed{s}.json", encoding="utf-8-sig"))[k] for s in range(10)])
G = "results_gpu_verified/Q2_1000hz/"
# 1. Q2
Ls = [50, 100, 200, 500, 1000]
names = {"transformer": "Transformer", "transformer_no_attention": "Transformer bỏ attention", "lstm": "BiLSTM", "tcn": "TCN"}
S = pd.read_csv("results_gpu_verified/Q2_summary/Q2_summary.csv")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for m, lab in names.items():
    d = S[S.model == m].sort_values("seq_len")
    ax[0].errorbar(d.seq_len, d.test_acc_mean, yerr=d.test_acc_sd, marker="o", capsize=3, label=lab)
    ax[1].plot(d.seq_len, d.train_time_s_mean / (d.train_time_s_mean / d.sec_per_epoch_mean), marker="o", label=lab)
    ax[2].plot(d.seq_len, d.peak_mem_mb_mean, marker="o", label=lab)
for a, t in zip(ax, ["Accuracy trên test (mean ± SD, 10 seed)", "Thời gian mỗi epoch (s)", "Bộ nhớ GPU đỉnh (MB)"]):
    a.set_xscale("log"); a.set_xticks(Ls); a.set_xticklabels(Ls); a.set_xlabel("Độ dài chuỗi L"); a.set_title(t); a.grid(alpha=.3)
ax[0].axhline(.5, color="gray", ls=":", lw=1); ax[2].set_yscale("log"); ax[0].legend(fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/q2_length_sweep.png", dpi=200); plt.close(fig)
# 2. mixing vs CI
pairs = [("CNN", G + "fcn_1000hz_gpu_verified", G + "cnn_ci_1000hz_gpu_verified"),
         ("BiLSTM", G + "lstm_1000hz_gpu_verified", "results/Q2_1000hz/lstm_ci_1000hz")]
fig, ax = plt.subplots(figsize=(6, 3.8)); w = .35
for i, (n, a, b) in enumerate(pairs):
    for j, (p, lab, c) in enumerate([(a, "Trộn kênh", "tab:blue"), (b, "Kênh độc lập", "tab:orange")]):
        v = accs(p); ax.bar(i + (j - .5) * w, v.mean(), w, yerr=v.std(ddof=1), capsize=4, color=c, label=lab if i == 0 else None)
        ax.scatter(np.full(10, i + (j - .5) * w) + np.random.default_rng(j).uniform(-.08, .08, 10), v, s=10, color="k", zorder=3)
ax.set_xticks([0, 1], [p[0] for p in pairs]); ax.set_ylim(.4, .85); ax.axhline(.5, color="gray", ls=":")
ax.set_ylabel("Accuracy trên test"); ax.legend(); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/mixing_vs_ci.png", dpi=200); plt.close(fig)
# 3. perturbation heatmap
P = {"FCN": "fcn_1000hz_local", "CNN-CI": "cnn_ci_1000hz", "BiLSTM": "lstm_1000hz_gpu", "BiLSTM-CI": "lstm_ci_1000hz", "Transformer": "transformer_1000hz"}
cond = ["shuffle_time", "shuffle_time_blocks10", "reverse_time", "shuffle_channels", "drop_channels7"]
lab = ["Xáo thời gian", "Xáo khối 50 ms", "Đảo thời gian", "Xáo kênh", "Bỏ 7 kênh"]
M = np.zeros((len(P), len(cond))); Pv = np.zeros_like(M)
for i, t in enumerate(P.values()):
    d = pd.read_csv(f"results/perturb_1000hz/{t}_per_seed.csv").pivot(index="seed", columns="perturbation", values="accuracy")
    for j, c in enumerate(cond):
        M[i, j] = (d[c] - d.baseline).mean() * 100; Pv[i, j] = stats.ttest_rel(d[c], d.baseline).pvalue
fig, ax = plt.subplots(figsize=(9, 4.2))
im = ax.imshow(M, cmap="RdBu", vmin=-25, vmax=25)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i,j]:+.1f}{'*' if Pv[i,j] < .05 else ''}", ha="center", va="center", fontsize=10)
ax.set_xticks(range(len(lab)), lab, rotation=20, ha="right"); ax.set_yticks(range(len(P)), list(P)); fig.colorbar(im, label="Thay đổi accuracy (điểm %)")
fig.tight_layout(); fig.savefig(f"{OUT}/perturbation_heatmap.png", dpi=200); plt.close(fig)
pd.DataFrame(M, index=list(P), columns=cond).round(1).to_csv(f"{OUT}/perturbation_delta_pp.csv")
pd.DataFrame(Pv, index=list(P), columns=cond).round(4).to_csv(f"{OUT}/perturbation_p.csv")
print(pd.DataFrame(M, index=list(P), columns=cond).round(1)); print(pd.DataFrame(Pv, index=list(P), columns=cond).round(4))
a, b = accs(G + "lstm_1000hz_gpu_verified"), accs(G + "fcn_1000hz_gpu_verified")
print("BiLSTM-FCN %+.3f p=%.4f" % ((a - b).mean(), stats.ttest_rel(a, b).pvalue))
c = accs("results_gpu_verified/Q2_length_sweep/tcn_L500"); print("FCN-TCN %+.3f p=%.4f" % ((b - c).mean(), stats.ttest_rel(b, c).pvalue))
