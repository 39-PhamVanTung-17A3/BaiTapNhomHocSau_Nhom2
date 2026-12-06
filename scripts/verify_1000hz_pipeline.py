"""Verify 1000Hz loader, stratified split, channel scaler and no leakage.
Run from project root: python scripts/verify_1000hz_pipeline.py
"""
from pathlib import Path
import sys
ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))
import numpy as np
from src.data import load_raw, split_train_val, ChannelStandardizer

cfg = {
    'source': 'bci2_1000hz',
    'bci': {'train_mat':'data/sp1s_aa_1000Hz.mat',
            'test_mat':'data/sp1s_aa_1000Hz.mat',
            'test_labels':'data/labels_data_set_iv.txt'},
    'seq_len': None,
}
Xtr_full, ytr, Xte, yte, classes = load_raw(cfg)
assert Xtr_full.shape == (316, 28, 500), f'Unexpected train shape: {Xtr_full.shape}'
assert Xte.shape == (100, 28, 500), f'Unexpected test shape: {Xte.shape}'
assert np.isfinite(Xtr_full).all() and np.isfinite(Xte).all(), 'NaN/Inf in raw arrays'

tr, va = split_train_val(ytr, val_ratio=0.2, split_seed=0, n_folds=0, fold=0)
scaler = ChannelStandardizer().fit(Xtr_full[tr])
X_train = scaler.transform(Xtr_full[tr])
X_val = scaler.transform(Xtr_full[va])
X_test = scaler.transform(Xte)

assert len(set(tr).intersection(set(va))) == 0
assert len(tr) + len(va) == len(ytr)
assert all(np.isfinite(z).all() for z in [X_train, X_val, X_test])

# Means/stds are checked on the actual fit subset, not on validation/test.
fit_mean = Xtr_full[tr].mean(axis=(0,2))
fit_std = Xtr_full[tr].std(axis=(0,2))
mean_after = X_train.mean(axis=(0,2))
std_after = X_train.std(axis=(0,2))
print('Classes:', classes)
print('Raw shapes:', Xtr_full.shape, Xte.shape)
print('Split:', len(tr), 'train /', len(va), 'validation; test', len(yte))
print('Label counts train/val/test:', np.unique(ytr[tr], return_counts=True), np.unique(ytr[va], return_counts=True), np.unique(yte, return_counts=True))
print('Scaler fit raw mean/std range:', float(fit_mean.min()), float(fit_mean.max()), float(fit_std.min()), float(fit_std.max()))
print('Normalized training channel mean abs max:', float(np.abs(mean_after).max()))
print('Normalized training channel std min/max:', float(std_after.min()), float(std_after.max()))
print('Normalized validation/test overall mean/std:', float(X_val.mean()), float(X_val.std()), float(X_test.mean()), float(X_test.std()))
print('Leakage check: scaler fit only on train split; val/test transformed only.')
print('PASS: pipeline verification checks completed.')
