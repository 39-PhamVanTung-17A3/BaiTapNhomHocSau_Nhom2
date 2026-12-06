# -*- coding: utf-8 -*-
"""Baseline KHONG dung hoc sau tren ban 1000 Hz va so sanh voi cac mo hinh hoc sau da huan luyen.
Khong train lai mo hinh hoc sau: chi doc seed{n}_preds.npz da luu.

Dac trung: dien the trung binh cua tung kenh trong cac doan 50 ms thuoc W ms cuoi (W = 100..500).
Bo phan loai: shrinkage LDA, logistic regression (L2). Ngoai ra CSP (8-30 Hz) + LDA de doi chieu.

Hai cach chon sieu tham so (W, bo phan loai, C), deu KHONG nhin tap test:
  (A) giong mo hinh hoc sau: hoc tren 252 mau train, chon tren 64 mau validation (split_seed = 0);
  (B) 10 x 5-fold CV phan tang tren toan bo 316 mau train, roi hoc lai tren 316 mau.
Chay: python scripts/classical_baseline.py  ->  results/classical_baseline/"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from scipy.stats import binomtest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_bci2_1000hz, split_train_val  # noqa: E402

OUT = ROOT / "results/classical_baseline"; OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "results/report_figures/vi"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})

d = ROOT / "data"
Xtr, ytr, Xte, yte = load_bci2_1000hz(str(d / "sp1s_aa_1000Hz.mat"), str(d / "sp1s_aa_1000Hz.mat"),
                                      str(d / "labels_data_set_iv.txt"))
ytr = (ytr == "right").astype(int); yte = (yte == "right").astype(int)       # 0 = trai, 1 = phai (giong pipeline)
clab = [str(c[0]) for c in np.ravel(loadmat(d / "sp1s_aa_1000Hz.mat")["clab"])]
tr_idx, va_idx = split_train_val(ytr, 0.2, 0, 0, 0)

WINDOWS = [100, 200, 300, 400, 500]
CS = np.logspace(-3, 2, 11)


def feats(X, w):
    k = w // 50
    return X[:, :, -w:].reshape(len(X), X.shape[1], k, 50).mean(-1).reshape(len(X), -1)


def candidates():
    for w in WINDOWS:
        yield w, "sLDA", None, lambda: make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
        for C in CS:
            yield w, "LogReg", C, (lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)))


# ------------------------------------------------------------ luoi day du
rows = []
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
for w, name, C, make in candidates():
    Ftr, Fte = feats(Xtr, w), feats(Xte, w)
    m_a = make().fit(Ftr[tr_idx], ytr[tr_idx])
    val = m_a.score(Ftr[va_idx], ytr[va_idx])
    test_a = m_a.score(Fte, yte)
    cvs = cross_val_score(make(), Ftr, ytr, cv=cv).mean()
    test_b = make().fit(Ftr, ytr).score(Fte, yte)
    rows.append(dict(window_ms=w, clf=name, C=C, n_feats=Ftr.shape[1], val_acc=val, test_acc_A=test_a,
                     cv_acc=cvs, test_acc_B=test_b))
grid = pd.DataFrame(rows)
grid.to_csv(OUT / "grid.csv", index=False)

# chon theo validation (A) va theo CV (B); hoa thi uu tien it dac trung, C nho (mo hinh don gian hon)
def pick(df, col):
    df = df.assign(_C=df.C.fillna(0)).sort_values([col, "n_feats", "_C"], ascending=[False, True, True])
    return df.iloc[0]

selA, selB = pick(grid, "val_acc"), pick(grid, "cv_acc")


def refit(sel, X_fit, y_fit):
    make = dict(((w, n, C), mk) for w, n, C, mk in candidates() if True)
    key = (int(sel.window_ms), sel.clf, None if pd.isna(sel.C) else sel.C)
    for (w, n, C), mk in make.items():
        if w == key[0] and n == key[1] and ((C is None and key[2] is None) or (C is not None and key[2] is not None and np.isclose(C, key[2]))):
            return mk().fit(feats(X_fit, w), y_fit), w
    raise KeyError(key)

mA, wA = refit(selA, Xtr[tr_idx], ytr[tr_idx])
mB, wB = refit(selB, Xtr, ytr)
predA, predB = mA.predict(feats(Xte, wA)), mB.predict(feats(Xte, wB))
probB = mB.predict_proba(feats(Xte, wB))[:, 1]


# ------------------------------------------------------------ CSP 8-30 Hz + LDA (dac trung dao dong)
def csp_lda(Xa, ya, Xb, n_pairs=3):
    sos = butter(4, [8, 30], btype="band", fs=1000, output="sos")
    fa, fb = sosfiltfilt(sos, Xa, axis=2), sosfiltfilt(sos, Xb, axis=2)
    cov = lambda Z: np.mean([z @ z.T / np.trace(z @ z.T) for z in Z], axis=0)
    c0, c1 = cov(fa[ya == 0]), cov(fa[ya == 1])
    _, W = eigh(c0, c0 + c1)
    W = np.concatenate([W[:, :n_pairs], W[:, -n_pairs:]], axis=1)
    lv = lambda F: np.log(np.var(np.einsum("ck,nct->nkt", W, F), axis=2))
    m = LDA().fit(lv(fa), ya)
    return m.predict(lv(fb))

csp_val = (csp_lda(Xtr[tr_idx], ytr[tr_idx], Xtr[va_idx]) == ytr[va_idx]).mean()
csp_pred = csp_lda(Xtr, ytr, Xte)


# ------------------------------------------------------------ mo hinh hoc sau (du doan da luu)
G = "results_gpu_verified/Q2_1000hz"
DL = {"FCN": f"{G}/fcn_1000hz_gpu_verified", "CNN-CI": f"{G}/cnn_ci_1000hz_gpu_verified",
      "TCN": "results_gpu_verified/Q2_length_sweep/tcn_L500",
      "BiLSTM": f"{G}/lstm_1000hz_gpu_verified", "BiLSTM-CI": "results/Q2_1000hz/lstm_ci_1000hz",
      "Transformer": f"{G}/transformer_1000hz_gpu_verified",
      "Bỏ attention": f"{G}/transformer_no_attention_1000hz_gpu_verified",
      "Channel-Transformer": f"{G}/transformer_channel_1000hz_gpu_verified"}


def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


okB = predB == yte
comp = []
ens_probs = {}
for name, folder in DL.items():
    P = [np.load(ROOT / folder / f"seed{s}_preds.npz") for s in range(10)]
    assert all((p["y_true"] == yte).all() for p in P), name
    accs = np.array([(p["y_pred"] == yte).mean() for p in P])
    prob = np.mean([p["prob"][:, 1] for p in P], axis=0); ens_probs[name] = prob
    ens = (prob > 0.5).astype(int)
    vote = (np.mean([p["y_pred"] for p in P], axis=0) > 0.5).astype(int)
    b, c, p = mcnemar(okB, ens == yte)
    comp.append(dict(model=name, acc_mean=accs.mean(), acc_sd=accs.std(ddof=1), acc_max=accs.max(),
                     seeds_ge_baseline=int((accs >= okB.mean() - 1e-9).sum()),
                     ensemble_acc=(ens == yte).mean(), vote_acc=(vote == yte).mean(),
                     only_baseline_right=b, only_dl_right=c, mcnemar_p=p))
comp = pd.DataFrame(comp)
# ensemble cua 3 mo hinh hoc sau tot nhat (FCN, BiLSTM, TCN) - "kich ban tot nhat" cho hoc sau
top3 = (np.mean([ens_probs[k] for k in ("FCN", "BiLSTM", "TCN")], axis=0) > 0.5).astype(int)
b, c, p = mcnemar(okB, top3 == yte)
comp.loc[len(comp)] = dict(model="Ensemble FCN+BiLSTM+TCN", acc_mean=np.nan, acc_sd=np.nan, acc_max=np.nan,
                           seeds_ge_baseline=np.nan, ensemble_acc=(top3 == yte).mean(), vote_acc=np.nan,
                           only_baseline_right=b, only_dl_right=c, mcnemar_p=p)
comp.to_csv(OUT / "baseline_vs_deep.csv", index=False)

# mau kho / de (tu phan tich loi) -> baseline lam the nao?
pse = pd.read_csv(ROOT / "results/error_analysis/per_sample_errors.csv")
grp = dict(zip(pse["sample"], pse["group"]))
by_group = {g: float(okB[[i for i in range(100) if grp[i] == g]].mean()) for g in ("easy", "mixed", "hard")
            if any(grp[i] == g for i in range(100))}


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

summary = dict(
    A=dict(window_ms=int(selA.window_ms), clf=selA.clf, C=None if pd.isna(selA.C) else float(selA.C),
           val_acc=float(selA.val_acc), test_acc=float((predA == yte).mean())),
    B=dict(window_ms=int(selB.window_ms), clf=selB.clf, C=None if pd.isna(selB.C) else float(selB.C),
           cv_acc=float(selB.cv_acc), test_acc=float(okB.mean()), wilson95=wilson(okB.sum(), 100),
           recall_left=float(okB[yte == 0].mean()), recall_right=float(okB[yte == 1].mean())),
    CSP=dict(val_acc=float(csp_val), test_acc=float((csp_pred == yte).mean())),
    baseline_B_acc_by_group=by_group,
)

# ------------------------------------------------------------ cung baseline (B) tren ban .ts (50 buoc, 100 Hz)
from src.data import _parse_ts  # noqa: E402
Ttr, ttr = _parse_ts(str(d / "FingerMovements_TRAIN.ts")); Tte, tte = _parse_ts(str(d / "FingerMovements_TEST.ts"))
Ttr, Tte = np.asarray(Ttr, float), np.asarray(Tte, float)
ts_rows = []
for w in WINDOWS:                                    # w ms cuoi = w/10 buoc, doan 50 ms = 5 buoc
    k = w // 10
    f = lambda X: X[:, :, -k:].reshape(len(X), 28, k // 5, 5).mean(-1).reshape(len(X), -1)
    for C in CS:
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        ts_rows.append(dict(window_ms=w, C=C, n_feats=28 * k // 5, cv_acc=cross_val_score(mk(), f(Ttr), ttr, cv=cv).mean(),
                            test_acc=mk().fit(f(Ttr), ttr).score(f(Tte), tte)))
ts_grid = pd.DataFrame(ts_rows); ts_grid.to_csv(OUT / "grid_ts.csv", index=False)
s_ts = ts_grid.sort_values(["cv_acc", "n_feats", "C"], ascending=[False, True, True]).iloc[0]
summary["B_ts"] = dict(window_ms=int(s_ts.window_ms), C=float(s_ts.C), cv_acc=float(s_ts.cv_acc), test_acc=float(s_ts.test_acc),
                       test_range_all_configs=[float(ts_grid.test_acc.min()), float(ts_grid.test_acc.max())])
json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)

# ------------------------------------------------------------ hinh 1: so sanh accuracy
fig, ax = plt.subplots(figsize=(7.5, 3.8))
names = list(DL)
ax.bar(range(len(names)), comp.acc_mean[:len(names)], yerr=comp.acc_sd[:len(names)], capsize=3,
       color="#8fb3d9", label="Học sâu: trung bình ± SD (10 seed)")
ax.scatter(range(len(names)), comp.ensemble_acc[:len(names)], marker="D", color="#1f4e79", zorder=3,
           label="Học sâu: trung bình xác suất 10 seed")
ax.axhline(okB.mean(), color="tab:red", lw=1.6, label=f"Baseline tuyến tính (B): {okB.mean():.2f}")
lo, hi = wilson(okB.sum(), 100)
ax.axhspan(lo, hi, color="tab:red", alpha=.08)
ax.axhline(.5, color="gray", ls=":", lw=1)
ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
ax.set_ylabel("Accuracy test"); ax.set_ylim(.4, .95); ax.legend(fontsize=9, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "baseline_vs_deep.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------ hinh 2: accuracy theo cua so
fig, ax = plt.subplots(figsize=(7.5, 3.4))
lda = grid[grid.clf == "sLDA"].set_index("window_ms")
lr = grid[grid.clf == "LogReg"].groupby("window_ms").cv_acc.max()
ax.plot(lda.index, lda.cv_acc, "o-", label="sLDA – CV trên tập train")
ax.plot(lr.index, lr.values, "s-", label="LogReg (C tốt nhất) – CV trên tập train")
ax.plot(lda.index, lda.test_acc_B, "o--", color="gray", label="sLDA – test (chỉ để tham khảo)")
ax.set_xlabel("Độ dài đoạn cuối được dùng W (ms)"); ax.set_ylabel("Accuracy"); ax.legend(fontsize=9)
ax.set_xticks(WINDOWS)
fig.tight_layout(); fig.savefig(FIG / "baseline_window.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------ hinh 3: mau dong gop cua tung kenh (LDA, 200 ms cuoi)
w = 200
F = feats(Xtr, w); sc = StandardScaler().fit(F)
lda_m = LDA(solver="lsqr", shrinkage="auto").fit(sc.transform(F), ytr)
# pattern (Haufe et al., 2014): A = Cov(X) w  -> de dien giai hon trong so
A = np.cov(sc.transform(F).T) @ lda_m.coef_.ravel()
A = A.reshape(28, w // 50)
order = np.argsort(-np.abs(A).mean(1))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
lim = np.abs(A).max()
im = ax.imshow(A.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.set_xticks(range(28), clab, rotation=90, fontsize=9)
ax.set_yticks(range(w // 50), [f"{-w + 50 * i}…{-w + 50 * (i + 1)}" for i in range(w // 50)], fontsize=9)
ax.set_ylabel("Đoạn (ms, 0 = cuối cửa sổ)")
for t in ax.get_xticklabels():
    if t.get_text() in ("C3", "C4"): t.set_color("tab:red"); t.set_fontweight("bold")
fig.colorbar(im, ax=ax, label="Đóng góp (dương: nghiêng về tay phải)")
fig.tight_layout(); fig.savefig(FIG / "baseline_pattern.png", dpi=200); plt.close(fig)
pd.DataFrame({"channel": [clab[i] for i in order], "mean_abs_pattern": np.abs(A).mean(1)[order]}).to_csv(
    OUT / "channel_pattern_rank.csv", index=False)

print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
print(comp.round(3).to_string(index=False))
print("top channels:", [clab[i] for i in order[:8]])
