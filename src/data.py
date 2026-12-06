"""Du lieu FingerMovements: tai, chia train/val, chuan hoa tung kenh (chi fit tren train), doi do dai chuoi.
File nay KHONG phu thuoc torch. Quy uoc shape toan nhom: (N, C, T) = (mau, kenh, thoi gian)."""
import numpy as np
from math import gcd
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split, StratifiedKFold


# ----------------------------------------------------------------- tai du lieu
def _parse_ts(path):
    """Doc file .ts (UEA) khong can aeon. Moi dong: kenh1:kenh2:...:nhan"""
    data, labels, in_data = [], [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if not in_data:
                continue
            parts = line.split(":")
            chans = [[float(v) for v in c.split(",")] for c in parts[:-1]]
            data.append(np.array(chans, dtype=np.float32))
            labels.append(parts[-1].strip())
    return np.stack(data), np.array(labels)


def _synthetic(seed=0, n_train=316, n_test=100, C=28, T=50):
    """Du lieu gia (tin hieu yeu o vai kenh) de test pipeline khi chua co du lieu that."""
    rng = np.random.default_rng(seed)

    def make(n):
        y = rng.integers(0, 2, n)
        X = rng.normal(size=(n, C, T)).astype(np.float32)
        ramp = np.linspace(0, 1, T, dtype=np.float32)
        X[:, 8:12, :] += (0.4 * (2 * y[:, None, None] - 1)) * ramp
        return X, np.where(y == 0, "left", "right")

    (a, b), (c, d) = make(n_train), make(n_test)
    return a, b, c, d


def _load_aeon():
    from aeon.datasets import load_classification
    Xtr, ytr = load_classification("FingerMovements", split="train")
    Xte, yte = load_classification("FingerMovements", split="test")
    return np.asarray(Xtr, np.float32), np.asarray(ytr), np.asarray(Xte, np.float32), np.asarray(yte)


def _to_nct(x, n_channels=28):
    """Dua mang 3 chieu ve (N, C, T): kenh = truc co kich thuoc 28, T = truc lon hon trong 2 truc con lai."""
    x = np.asarray(x, np.float32)
    ca = [i for i, s in enumerate(x.shape) if s == n_channels]
    if len(ca) != 1:
        raise ValueError(f"Khong xac dinh duoc truc kenh trong shape {x.shape}")
    rest = [i for i in range(3) if i != ca[0]]
    t_ax = max(rest, key=lambda i: x.shape[i])
    n_ax = [i for i in rest if i != t_ax][0]
    return np.transpose(x, (n_ax, ca[0], t_ax))


def load_bci2_1000hz(train_mat, test_mat, test_labels_txt):
    """BCI Competition II, Dataset IV ban 1000 Hz (500 buoc/kenh). Mo ta chinh thuc: .mat co bien
    x_train (time x channels x trials), y_train (0=left, 1=right), x_test, clab.
    Train va test co the nam chung 1 file hoac 2 file (khi do dat train_mat = test_mat).
    Nhan test lay tu file labels_data_set_iv.txt. LUON in shape ra, phai la (316,28,500) / (100,28,500)."""
    from scipy.io import loadmat

    def get(d, name, is_x):
        keys = [k for k in d if not k.startswith("__")]
        if name in d:
            v = d[name]
            return _to_nct(v) if is_x else np.asarray(v).ravel()
        raise KeyError(f"Khong thay bien '{name}' trong .mat, cac bien co: {keys}")

    tr, te = loadmat(train_mat), loadmat(test_mat)
    Xtr, ytr = get(tr, "x_train", True), get(tr, "y_train", False)
    Xte = get(te, "x_test", True)
    if test_labels_txt:
        yte = np.loadtxt(test_labels_txt).astype(int).ravel()
    else:
        raise ValueError("Can file nhan test (labels_data_set_iv.txt)")
    assert len(ytr) == len(Xtr) and len(yte) == len(Xte), (Xtr.shape, ytr.shape, Xte.shape, yte.shape)
    # nhan goc 0/1 (0 = left, 1 = right) -> chuoi de dong bo voi ban 100 Hz
    name = lambda y: np.where(np.asarray(y).astype(int) == 0, "left", "right")
    return Xtr, name(ytr), Xte, name(yte)


def load_raw(cfg):
    src = cfg["source"]
    if src == "aeon":
        Xtr, ytr, Xte, yte = _load_aeon()
    elif src == "ts":
        d = cfg["data_dir"]
        Xtr, ytr = _parse_ts(f"{d}/FingerMovements_TRAIN.ts")
        Xte, yte = _parse_ts(f"{d}/FingerMovements_TEST.ts")
    elif src == "bci2_1000hz":
        b = cfg["bci"]
        Xtr, ytr, Xte, yte = load_bci2_1000hz(b["train_mat"], b["test_mat"], b["test_labels"])
    elif src == "synthetic":
        Xtr, ytr, Xte, yte = _synthetic()
    else:
        raise ValueError(f"source khong ho tro: {src}")
    classes = sorted(set(ytr.tolist()) | set(yte.tolist()))
    cmap = {c: i for i, c in enumerate(classes)}
    ytr = np.array([cmap[v] for v in ytr], dtype=np.int64)
    yte = np.array([cmap[v] for v in yte], dtype=np.int64)
    return Xtr, ytr, Xte, yte, classes


# ------------------------------------------------------- do dai chuoi (Q2)
def resample_time(X, L):
    """Doi do dai truc thoi gian ve L bang resample_poly (co loc chong alias khi giam mau).
    Luu y: TANG do dai tu ban 100 Hz chi la noi suy, khong them thong tin that."""
    T = X.shape[2]
    if L is None or L == T:
        return X
    g = gcd(T, L)
    return resample_poly(X, L // g, T // g, axis=2).astype(np.float32)


# ------------------------------------------------------------- chia & chuan hoa
def split_train_val(y, val_ratio=0.2, split_seed=0, n_folds=0, fold=0):
    idx = np.arange(len(y))
    if n_folds and n_folds > 1:
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=split_seed)
        tr, va = list(skf.split(idx, y))[fold]
    else:
        tr, va = train_test_split(idx, test_size=val_ratio, stratify=y, random_state=split_seed)
    return np.sort(tr), np.sort(va)


class ChannelStandardizer:
    """z-score theo tung kenh, thong ke tinh tren (mau, thoi gian) cua tap TRAIN."""

    def fit(self, X):
        self.mean = X.mean(axis=(0, 2), keepdims=True)
        self.std = X.std(axis=(0, 2), keepdims=True) + 1e-8
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


def build_arrays(cfg):
    """Tra ve dict mang numpy da chuan hoa. Split dung cfg['split_seed'] (CO DINH cho ca nhom),
    con seed cua mo hinh thay doi rieng -> chi doi khoi tao/thu tu batch, khong doi du lieu."""
    Xtr_full, ytr_full, Xte, yte, classes = load_raw(cfg)
    L = cfg.get("seq_len")
    Xtr_full, Xte = resample_time(Xtr_full, L), resample_time(Xte, L)
    tr, va = split_train_val(ytr_full, cfg["val_ratio"], cfg["split_seed"], cfg["n_folds"], cfg["fold"])
    scaler = ChannelStandardizer().fit(Xtr_full[tr])
    out = dict(
        X_train=scaler.transform(Xtr_full[tr]), y_train=ytr_full[tr],
        X_val=scaler.transform(Xtr_full[va]), y_val=ytr_full[va],
        X_test=scaler.transform(Xte), y_test=yte,
        classes=classes, n_channels=Xtr_full.shape[1], seq_len=Xtr_full.shape[2],
    )
    return out


def sanity_check_against_100hz(X1000, X100):
    """Kiem tra ban 1000 Hz khop ban 100 Hz (cung thu tu trial?). In tuong quan trung binh theo trial.
    Neu ~0 => lech thu tu/khac nguon, KHONG duoc dung chung nhan."""
    ds = resample_time(X1000, X100.shape[2])
    a = ds.reshape(len(ds), -1)
    b = X100.reshape(len(X100), -1)
    a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)
    b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-8)
    corr = (a * b).mean(1)
    return float(corr.mean()), float(np.median(corr))
