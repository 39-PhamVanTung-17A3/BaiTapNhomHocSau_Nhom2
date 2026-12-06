"""Phan tich loi tren tap test (1000 Hz, 500 buoc) tu cac file seed*_preds.npz. Khong train lai.
Chay tu thu muc goc:  python scripts/error_analysis.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_bci2_1000hz, split_train_val  # noqa: E402

G = "results_gpu_verified/Q2_1000hz"
MODELS = {
    "CNN (FCN)": f"{G}/fcn_1000hz_gpu_verified",
    "CNN-CI": f"{G}/cnn_ci_1000hz_gpu_verified",
    "BiLSTM": f"{G}/lstm_1000hz_gpu_verified",
    "BiLSTM-CI": "results/Q2_1000hz/lstm_ci_1000hz",
    "Transformer": f"{G}/transformer_1000hz_gpu_verified",
    "No-attention": f"{G}/transformer_no_attention_1000hz_gpu_verified",
    "Channel-Transf.": f"{G}/transformer_channel_1000hz_gpu_verified",
}
CLASSES = ["left", "right"]
OUT = ROOT / "results" / "error_analysis"


def load_preds(folder):
    ys, preds, probs = [], [], []
    for s in range(10):
        z = np.load(ROOT / folder / f"seed{s}_preds.npz")
        ys.append(z["y_true"]); preds.append(z["y_pred"]); probs.append(z["prob"])
    assert all(np.array_equal(ys[0], y) for y in ys)
    return ys[0], np.stack(preds), np.stack(probs)


def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y = None
    P, Q = {}, {}
    for name, folder in MODELS.items():
        yt, P[name], Q[name] = load_preds(folder)
        assert y is None or np.array_equal(y, yt), name
        y = yt
    n = len(y)
    names = list(MODELS)

    # 1. confusion matrix (trung binh 10 seed) + do tin cay khi sai/dung
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, name in zip(axes.ravel(), names):
        cm = np.array([[(P[name][:, y == i] == j).sum() / 10 for j in (0, 1)] for i in (0, 1)])
        rate = cm / cm.sum(1, keepdims=True)
        conf = Q[name].max(2); wrong = P[name] != y
        rows.append(dict(model=name, accuracy=1 - wrong.mean(), recall_left=rate[0, 0], recall_right=rate[1, 1],
                         left_as_right=cm[0, 1], right_as_left=cm[1, 0],
                         conf_correct=conf[~wrong].mean(), conf_wrong=conf[wrong].mean(),
                         wrong_with_conf_over_0_9=(conf[wrong] > 0.9).mean(),
                         samples_wrong_all_seeds=int((wrong.sum(0) == 10).sum()),
                         samples_flip_between_seeds=int(((wrong.sum(0) > 0) & (wrong.sum(0) < 10)).sum())))
        ax.imshow(rate, vmin=0, vmax=1, cmap="Blues")
        for i in (0, 1):
            for j in (0, 1):
                ax.text(j, i, f"{rate[i, j]:.2f}", ha="center", va="center",
                        color="white" if rate[i, j] > 0.55 else "black")
        ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    axes.ravel()[-1].axis("off")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=150); plt.close(fig)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "error_summary.csv", index=False)

    # 2. ti le sai theo mau va do trung lap loi giua cac mo hinh
    err = pd.DataFrame({name: (P[name] != y).mean(0) for name in names})
    corr = err.corr()
    corr.to_csv(OUT / "error_correlation.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right"); ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Correlation of per-sample error rate")
    fig.tight_layout(); fig.savefig(OUT / "error_correlation.png", dpi=150); plt.close(fig)

    # kho/de: dung 6 mo hinh (bo Channel-Transf. vi gan muc ngau nhien)
    core = [m for m in names if m != "Channel-Transf."]
    mean_err = err[core].mean(1).values
    vote_wrong = (err[core] > 0.5).sum(1).values
    group = np.where(vote_wrong >= 5, "hard", np.where(vote_wrong <= 1, "easy", "mixed"))
    table = err.assign(sample=np.arange(n), true=[CLASSES[i] for i in y], mean_error_core=mean_err,
                       n_core_models_majority_wrong=vote_wrong, group=group)
    table.sort_values("mean_error_core", ascending=False).to_csv(OUT / "per_sample_errors.csv", index=False)

    # 3. dac trung tin hieu cua mau kho so voi mau de
    d = ROOT / "data"
    Xtr, ytr, Xte, yte = load_bci2_1000hz(str(d / "sp1s_aa_1000Hz.mat"), str(d / "sp1s_aa_1000Hz.mat"),
                                          str(d / "labels_data_set_iv.txt"))
    assert np.array_equal((yte == "right").astype(int), y)
    clab = [str(c[0]) for c in np.ravel(loadmat(d / "sp1s_aa_1000Hz.mat")["clab"])]
    ytr = (ytr == "right").astype(int)
    tr, _ = split_train_val(ytr, 0.2, 0)
    mu, sd = Xtr[tr].mean((0, 2), keepdims=True), Xtr[tr].std((0, 2), keepdims=True) + 1e-8
    A, B = (Xtr[tr] - mu) / sd, (Xte - mu) / sd
    cent = np.stack([A[ytr[tr] == c].mean(0) for c in (0, 1)])
    dist = np.stack([((B - cent[c]) ** 2).mean((1, 2)) for c in (0, 1)], 1)
    idx = np.arange(n)
    c3, c4 = clab.index("C3"), clab.index("C4")
    feats = pd.DataFrame(dict(
        max_peak_to_peak=np.ptp(Xte, axis=2).max(1),
        mean_channel_std=Xte.std(2).mean(1),
        abs_drift=np.abs(B[:, :, -100:].mean(2) - B[:, :, :100].mean(2)).mean(1),
        centroid_margin=dist[idx, 1 - y] - dist[idx, y],
        c3_minus_c4_last100_by_class=(B[:, c3, -100:].mean(1) - B[:, c4, -100:].mean(1)) * np.where(y == 0, 1, -1),
    ))
    hard, easy = group == "hard", group == "easy"
    fr = []
    for k in feats:
        h, e = feats[k][hard], feats[k][easy]
        u, p = stats.mannwhitneyu(h, e)
        fr.append(dict(feature=k, hard_median=np.median(h), easy_median=np.median(e),
                       cliffs_delta=2 * u / (len(h) * len(e)) - 1, p=p,
                       spearman_with_error=stats.spearmanr(feats[k], mean_err).statistic))
    fr = pd.DataFrame(fr); fr["p_holm"] = holm(fr.p)
    fr.to_csv(OUT / "hard_vs_easy_features.csv", index=False)

    # 4. mau ma tron kenh dung nhung independent-channel sai (bo phieu da so 10 seed)
    pr = []
    for mix, ci in [("CNN (FCN)", "CNN-CI"), ("BiLSTM", "BiLSTM-CI"), ("No-attention", "Transformer")]:
        a, b = err[mix].values <= 0.5, err[ci].values <= 0.5   # hoa 5-5 tinh la dung
        b01, b10 = int((a & ~b).sum()), int((~a & b).sum())
        pr.append(dict(model_a=mix, model_b=ci, both_right=int((a & b).sum()), only_a_right=b01,
                       only_b_right=b10, both_wrong=int((~a & ~b).sum()),
                       mcnemar_exact_p=stats.binomtest(b01, b01 + b10).pvalue if b01 + b10 else 1.0))
    pr = pd.DataFrame(pr); pr.to_csv(OUT / "paired_samples.csv", index=False)

    # hinh: dang song trung binh C3, C4 cua mau de va kho theo lop
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    t = np.arange(B.shape[2])
    for row, ch in zip(axes, (c3, c4)):
        for ax, cls in zip(row, (0, 1)):
            ax.plot(t, cent[cls, ch], color="black", lw=1, label="train mean")
            for g, col in (("easy", "tab:blue"), ("hard", "tab:red")):
                m = (group == g) & (y == cls)
                ax.plot(t, B[m, ch].mean(0), color=col, lw=1, label=f"test {g} (n={m.sum()})")
            ax.set_title(f"{clab[ch]} - true {CLASSES[cls]}"); ax.legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("z-score")
    fig.tight_layout(); fig.savefig(OUT / "c3_c4_easy_vs_hard.png", dpi=150); plt.close(fig)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(summary.round(3).to_string(index=False))
    print(corr.round(2).to_string())
    print("groups", pd.Series(group).value_counts().to_dict())
    for g in ("hard", "easy"):
        print(g, "by class", {CLASSES[c]: int(((group == g) & (y == c)).sum()) for c in (0, 1)})
    print("wrong by all 6 core models:", int((vote_wrong == 6).sum()))
    print(fr.round(4).to_string(index=False))
    print(pr.round(4).to_string(index=False))
    print("nearest-centroid acc:", round(float((dist.argmin(1) == y).mean()), 3))


if __name__ == "__main__":
    main()
