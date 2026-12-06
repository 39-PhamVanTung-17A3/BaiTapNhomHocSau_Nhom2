# -*- coding: utf-8 -*-
"""Ve lai (nhan tieng Viet, chu lon hon, mau thong nhat) va ve them hinh cho bao cao. Khong train lai.
Chay o thu muc goc: python scripts/make_figures_v3.py  ->  results/report_figures/vi/"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_bci2_1000hz, split_train_val  # noqa: E402

OUT = ROOT / "results/report_figures/vi"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
G = "results_gpu_verified/Q2_1000hz/"
Q2 = "results_gpu_verified/Q2_length_sweep/"


def vals(folder, key="test_acc"):
    return np.array([json.load(open(ROOT / folder / f"seed{s}.json", encoding="utf-8-sig"))[key] for s in range(10)])


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=200); plt.close(fig)


# ---- du lieu
d = ROOT / "data"
Xtr, ytr, Xte, yte = load_bci2_1000hz(str(d / "sp1s_aa_1000Hz.mat"), str(d / "sp1s_aa_1000Hz.mat"), str(d / "labels_data_set_iv.txt"))
clab = [str(c[0]) for c in np.ravel(loadmat(d / "sp1s_aa_1000Hz.mat")["clab"])]

# dang song
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for c in range(6):
    ax.plot(Xtr[0, c], lw=.9, label=clab[c])
ax.set_xlabel("Thời gian (ms)"); ax.set_ylabel("Giá trị tín hiệu thô"); ax.legend(ncol=6, fontsize=9, loc="upper center")
ax.set_ylim(top=ax.get_ylim()[1] + 25)
save(fig, "waveform.png")

# do lech chuan tung kenh
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.bar(range(28), Xtr.std(axis=(0, 2)), color=["tab:red" if c in ("C3", "C4") else "tab:blue" for c in clab])
ax.set_xticks(range(28), clab, rotation=90, fontsize=10); ax.set_ylabel("Độ lệch chuẩn"); ax.set_xlabel("Kênh (đỏ: C3, C4)")
save(fig, "channel_std.png")

# so do dien cuc
pos = {}
for names, y in ((["F3", "F1", "Fz", "F2", "F4"], 2), (["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6"], 1),
                 (["C5", "C3", "C1", "Cz", "C2", "C4", "C6"], 0), (["CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"], -1),
                 (["O1", "O2"], -2.6)):
    xs = {5: [-2, -1, 0, 1, 2], 7: [-3, -2, -1, 0, 1, 2, 3], 2: [-.8, .8]}[len(names)]
    pos.update({n: (x, y) for n, x in zip(names, xs)})
assert set(pos) == set(clab)
fig, ax = plt.subplots(figsize=(6, 5.6))
ax.add_patch(Ellipse((0, -.2), 8.2, 7.2, fill=False, ec="gray", lw=1.5))
ax.plot([-.35, 0, .35], [3.38, 3.8, 3.38], color="gray", lw=1.5)
for n, (x, y) in pos.items():
    hot = n in ("C3", "C4")
    ax.add_patch(Circle((x, y), .36, fc="#C00000" if hot else "#D9E2F3", ec="#2F5597"))
    ax.text(x, y, n, ha="center", va="center", fontsize=10, color="white" if hot else "black", fontweight="bold" if hot else "normal")
ax.text(0, 4.05, "Phía trước (mũi)", ha="center", fontsize=11)
ax.text(-3, 2.9, "Bán cầu trái", ha="center", fontsize=11); ax.text(3, 2.9, "Bán cầu phải", ha="center", fontsize=11)
ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.1, 4.4); ax.set_aspect("equal"); ax.axis("off")
save(fig, "electrodes.png")


# ---- so do kien truc
def column(ax, x, title, boxes, color, w=4.3):
    ax.text(x + w / 2, 9.75, title, ha="center", fontsize=12, fontweight="bold")
    h = 9.2 / len(boxes)
    for i, t in enumerate(boxes):
        y = 9.3 - (i + 1) * h + .17
        ax.add_patch(FancyBboxPatch((x, y), w, h - .38, boxstyle="round,pad=0.05", fc=color, ec="#404040"))
        ax.text(x + w / 2, y + (h - .38) / 2, t, ha="center", va="center", fontsize=10.5)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w / 2, y - .34), xytext=(x + w / 2, y - .03), arrowprops=dict(arrowstyle="-|>", lw=1.2))


def two_columns(name, left, right, height):
    fig, ax = plt.subplots(figsize=(7.6, height))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10.2); ax.axis("off")
    column(ax, .3, *left, "#D9E2F3"); column(ax, 5.4, *right, "#FCE4D6")
    save(fig, name)


two_columns("arch_cnn.png",
            ("FCN: trộn kênh", ["Đầu vào: 28 kênh × 500", "Conv1d k = 5, 64 bộ lọc\nmỗi bộ lọc nhìn cả 28 kênh", "Conv1d k = 5, 64 bộ lọc", "Trung bình theo thời gian\n→ vector 64 chiều", "Lớp tuyến tính → 2 lớp"]),
            ("CNN-CI: kênh độc lập", ["Tách thành 28 chuỗi 1 × 500", "Conv1d k = 5, 71 bộ lọc\nmỗi lần chỉ nhìn 1 kênh", "Conv1d k = 5, 71 bộ lọc\n(dùng chung cho 28 kênh)", "Trung bình theo thời gian\nghép 28 × 71 = 1.988 chiều", "Lớp tuyến tính → 2 lớp"]), 4.8)
two_columns("arch_lstm.png",
            ("BiLSTM: trộn kênh", ["Đầu vào: 500 bước,\nmỗi bước 28 giá trị", "BiLSTM 2 tầng, hidden 64", "Ghép trạng thái cuối\nhai chiều: 128 chiều", "Lớp tuyến tính → 2 lớp"]),
            ("BiLSTM-CI: kênh độc lập", ["28 chuỗi, 500 bước,\nmỗi bước 1 giá trị", "BiLSTM 2 tầng, hidden 66\n(dùng chung cho 28 kênh)", "Ghép 28 × 132\n= 3.696 chiều", "Lớp tuyến tính → 2 lớp"]), 4.0)
two_columns("arch_transformer.png",
            ("Transformer", ["Đầu vào: 28 × 500", "Cắt 50 patch dài 10 bước\n→ 50 token 64 chiều", "Cộng mã hóa vị trí", "2 tầng encoder\n(self-attention giữa các token)", "Trung bình 50 token", "Lớp ra → 2 lớp"]),
            ("Bỏ attention", ["Đầu vào: 28 × 500", "Cắt 50 patch dài 10 bước\n→ 50 token 64 chiều", "Không có mã hóa vị trí", "Không có self-attention\n(token không trao đổi)", "LayerNorm, trung bình 50 token", "MLP → 2 lớp"]), 5.2)

# ---- bieu do 8 mo hinh
M = [("FCN", G + "fcn_1000hz_gpu_verified", "tab:blue"), ("CNN-CI", G + "cnn_ci_1000hz_gpu_verified", "tab:blue"),
     ("TCN", Q2 + "tcn_L500", "tab:blue"), ("BiLSTM", G + "lstm_1000hz_gpu_verified", "tab:green"),
     ("BiLSTM-CI", "results/Q2_1000hz/lstm_ci_1000hz", "tab:green"), ("Transformer", G + "transformer_1000hz_gpu_verified", "tab:orange"),
     ("Bỏ attention", G + "transformer_no_attention_1000hz_gpu_verified", "tab:orange"),
     ("Channel-\nTransformer", G + "transformer_channel_1000hz_gpu_verified", "tab:orange")]
M.sort(key=lambda m: -vals(m[1]).mean())
fig, ax = plt.subplots(figsize=(7.8, 4.2))
for i, (n, f, c) in enumerate(M):
    v = vals(f)
    ax.bar(i, v.mean(), yerr=v.std(ddof=1), capsize=4, color=c, alpha=.85)
    ax.text(i, v.mean() + v.std(ddof=1) + .008, f"{v.mean():.3f}".replace(".", ","), ha="center", fontsize=10)
ax.axhline(.5, color="red", ls="--", lw=1.2)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("tab:blue", "tab:green", "tab:orange")] + [plt.Line2D([], [], color="red", ls="--")]
ax.legend(h, ["CNN", "Hồi quy", "Transformer / đối chứng", "Đoán ngẫu nhiên (0,5)"], fontsize=9, loc="upper right")
ax.set_xticks(range(len(M)), [m[0] for m in M], rotation=25, ha="right"); ax.set_ylim(.4, .85); ax.set_ylabel("Accuracy trên test")
save(fig, "bar_models.png")

# ---- macro-F1 theo do dai: CUNG MAU voi hinh accuracy
fig, ax = plt.subplots(figsize=(7, 4))
Ls = [50, 100, 200, 500, 1000]
for m, lab, c in (("transformer", "Transformer", "C0"), ("transformer_no_attention", "Transformer bỏ attention", "C1"),
                  ("lstm", "BiLSTM", "C2"), ("tcn", "TCN", "C3")):
    v = [vals(Q2 + f"{m}_L{L}", "test_f1") for L in Ls]
    ax.errorbar(Ls, [x.mean() for x in v], yerr=[x.std(ddof=1) for x in v], marker="o", capsize=3, label=lab, color=c)
ax.set_xscale("log"); ax.set_xticks(Ls, [str(L) for L in Ls]); ax.minorticks_off()
ax.set_ylim(.49, .78); ax.set_xlabel("Độ dài chuỗi L"); ax.set_ylabel("Macro-F1 trên test (mean ± SD)"); ax.grid(alpha=.3); ax.legend(fontsize=9, loc="lower left")
save(fig, "macro_f1.png")

# ---- attention
A = pd.read_csv(next((ROOT / "results_attention").glob("*/attention_layer1_mean.csv")), index_col=0, encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7.2, 6.4))
im = ax.imshow(A.values, cmap="viridis")
for axis, setter in (("x", ax.set_xticks), ("y", ax.set_yticks)):
    setter(range(28), list(A.columns), fontsize=9.5, **({"rotation": 90} if axis == "x" else {}))
for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
    if lab.get_text() in ("C3", "C4"):
        lab.set_color("red"); lab.set_fontweight("bold")
ax.set_xlabel("Kênh được chú ý"); ax.set_ylabel("Kênh đang hỏi"); fig.colorbar(im, label="Trọng số attention trung bình", shrink=.85)
save(fig, "attention_layer1.png")

# ---- phan tich loi
E = pd.read_csv(ROOT / "results/error_analysis/per_sample_errors.csv").sort_values("sample")
names = ["CNN (FCN)", "CNN-CI", "BiLSTM", "BiLSTM-CI", "Transformer", "No-attention", "Channel-Transf."]
short = ["FCN", "CNN-CI", "BiLSTM", "BiLSTM-CI", "Transformer", "Bỏ attention", "Channel-Transf."]
folders = [G + "fcn_1000hz_gpu_verified", G + "cnn_ci_1000hz_gpu_verified", G + "lstm_1000hz_gpu_verified",
           "results/Q2_1000hz/lstm_ci_1000hz", G + "transformer_1000hz_gpu_verified",
           G + "transformer_no_attention_1000hz_gpu_verified", G + "transformer_channel_1000hz_gpu_verified"]
fig, axes = plt.subplots(2, 4, figsize=(8.4, 4.8))
for ax, n, f in zip(axes.ravel(), short, folders):
    z = [np.load(ROOT / f / f"seed{s}_preds.npz") for s in range(10)]
    y = z[0]["y_true"]; P = np.stack([q["y_pred"] for q in z])
    R = np.array([[(P[:, y == i] == j).mean() for j in (0, 1)] for i in (0, 1)])
    ax.imshow(R, vmin=0, vmax=1, cmap="Blues")
    for i in (0, 1):
        for j in (0, 1):
            ax.text(j, i, f"{R[i, j]:.2f}".replace(".", ","), ha="center", va="center", color="white" if R[i, j] > .55 else "black")
    ax.set_xticks([0, 1], ["trái", "phải"]); ax.set_yticks([0, 1], ["trái", "phải"])
    ax.set_title(n, fontsize=11); ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
axes.ravel()[-1].axis("off")
save(fig, "confusion.png")

C = E[names].corr().values
fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(7), short, rotation=40, ha="right"); ax.set_yticks(range(7), short)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{C[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=9, color="white" if C[i, j] > .75 else "black")
fig.colorbar(im, label="Tương quan tỉ lệ lỗi theo mẫu", shrink=.85)
save(fig, "error_corr.png")

ytr01, yte01 = (ytr == "right").astype(int), (yte == "right").astype(int)
tr, _ = split_train_val(ytr01, 0.2, 0)
mu, sd = Xtr[tr].mean((0, 2), keepdims=True), Xtr[tr].std((0, 2), keepdims=True) + 1e-8
At, B = (Xtr[tr] - mu) / sd, (Xte - mu) / sd
group = E["group"].values
fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.4), sharex=True, sharey=True)
for row, ch in zip(axes, ("C3", "C4")):
    k = clab.index(ch)
    for ax, cls, cn in zip(row, (0, 1), ("trái", "phải")):
        ax.plot(At[ytr01[tr] == cls, k].mean(0), color="black", lw=1, label="trung bình train")
        for g, col, gl in (("easy", "tab:blue", "test dễ"), ("hard", "tab:red", "test khó")):
            m = (group == g) & (yte01 == cls)
            ax.plot(B[m, k].mean(0), color=col, lw=1, label=f"{gl} (n = {m.sum()})")
        ax.set_title(f"{ch}, nhãn thật: tay {cn}", fontsize=11); ax.legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("Thời gian (ms)")
for ax in axes[:, 0]:
    ax.set_ylabel("z-score")
save(fig, "c3c4.png")
print("da ve:", sorted(p.name for p in OUT.glob("*.png")))
