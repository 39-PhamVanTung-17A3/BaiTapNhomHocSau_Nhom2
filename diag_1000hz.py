"""Chan doan vi sao tuong quan 1000Hz vs 100Hz ~ 0 (trong khi nhan khop 100%).
Chay o thu muc goc btl_ch5:  python diag_1000hz.py
Doc .ts cuc bo (khong can aeon/internet). Sua duong dan neu ten file khac."""
import numpy as np
from scipy.io import loadmat
from src.data import _parse_ts, _to_nct, resample_time

MAT = "data/sp1s_aa_1000Hz.mat"
TS_TR, TS_TE = "data/FingerMovements_TRAIN.ts", "data/FingerMovements_TEST.ts"


def zc(x):  # z-score TUNG KENH TRONG TUNG TRIAL
    return (x - x.mean(2, keepdims=True)) / (x.std(2, keepdims=True) + 1e-8)


def pair_report(tag, a, b):
    """a, b: (N,28,T) da z-score per kenh. In: corr cung trial, top1 tren moi cap trial, tuong quan kenh."""
    diag = (a * b).mean(2).mean(1)
    fa, fb = a.reshape(len(a), -1), b.reshape(len(b), -1)
    top1 = (fa @ fb.T / fa.shape[1]).argmax(1)
    CM = np.einsum("nct,ndt->cd", a, b) / (a.shape[0] * a.shape[2])
    print(f"   {tag:34s} corr(i,i) TB={diag.mean():+.3f} | top1={np.mean(top1 == np.arange(len(a))) * 100:5.1f}% "
          f"(duy nhat {len(set(top1))}/{len(a)}) | kenh tren duong cheo={np.mean(CM.argmax(1) == np.arange(28)) * 100:3.0f}%")
    return diag.mean(), np.mean(top1 == np.arange(len(a)))


def analyze(name, X1000, A100):
    T = A100.shape[2]
    ds = resample_time(X1000, T)
    print(f"\n[{name}] 1000Hz ha mau -> {ds.shape} | ts {A100.shape}")
    for lab, Z in (("1000Hz ha mau", ds), ("ts 100Hz      ", A100)):
        m, s = Z.mean((0, 2)), Z.std((0, 2))
        print(f"   {lab}: |mean|/std (median kenh)={np.median(np.abs(m) / (s + 1e-8)):.3f}  std in [{s.min():.3g}, {s.max():.3g}]")
    a = zc(ds)
    print("   --- cac cach doc ban .ts (A = nguyen trang; con lai la gia thuyet loi xu ly) ---")
    N = len(A100)
    variants = {
        "A. nguyen trang (28,50)": A100,
        "B. reshape(50,28)->transpose": A100.reshape(N, T, 28).transpose(0, 2, 1),   # nghi UEA reshape thay vi transpose
        "C. dao nguoc thoi gian": A100[:, :, ::-1],
        "D. doi dau": -A100,
    }
    best = None
    for k, V in variants.items():
        r = pair_report(k, a, zc(np.ascontiguousarray(V)))
        if best is None or r[0] > best[1]:
            best = (k, r[0])
    print(f"   => cach doc khop nhat: {best[0]} (corr TB={best[1]:+.3f})")


if __name__ == "__main__":
    d = loadmat(MAT)
    Xtr, Xte = _to_nct(d["x_train"]), _to_nct(d["x_test"])
    Atr, _ = _parse_ts(TS_TR)
    Ate, _ = _parse_ts(TS_TE)
    analyze("train", Xtr, Atr)
    analyze("test ", Xte, Ate)
    print("""
CACH DOC:
- A cao (>0.8, top1~100%)          => cung nguon, check cu chi sai do offset/thang do. Dung binh thuong.
- B cao, A ~0                      => ban .ts bi RESHAPE sai khi UEA chuyen doi (nhan van khop). Ban 1000Hz moi la du lieu dung;
                                      khi do nen dung 1000Hz (ha mau ve 50) cho TOAN BO bai, va ghi ro trong bao cao.
- C/D cao                          => lech truc thoi gian / dau.
- tat ca ~0 va top1 thap           => hai ban khong cung cua so/xu ly: dung 1000Hz nhu bo doc lap.""")
