"""Audit + EDA cho BCI Competition II Dataset IV 1000Hz.
Run from project root: python scripts/audit_1000hz.py
"""
from pathlib import Path
import sys
ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from src.data import load_bci2_1000hz

ROOT = Path('.')
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'data_audit_1000hz'
OUT.mkdir(parents=True, exist_ok=True)
MAT = DATA / 'sp1s_aa_1000Hz.mat'
LAB = DATA / 'labels_data_set_iv.txt'

Xtr, ytr, Xte, yte = load_bci2_1000hz(str(MAT), str(MAT), str(LAB))
# Keep integer labels for audit summaries; loader returns class strings.
ytr_i = (ytr == 'right').astype(int)
yte_i = (yte == 'right').astype(int)

mat = loadmat(MAT)
clab = mat.get('clab')
channel_names = []
if clab is not None:
    try:
        channel_names = [str(x[0]) if hasattr(x, '__len__') else str(x) for x in np.asarray(clab).ravel()]
    except Exception:
        channel_names = []
if len(channel_names) != Xtr.shape[1]:
    channel_names = [f'Channel_{i+1:02d}' for i in range(Xtr.shape[1])]


def report_split(name, X, y):
    finite = np.isfinite(X)
    class_vals, counts = np.unique(y, return_counts=True)
    stats = {
        'split': name, 'shape': list(X.shape), 'dtype': str(X.dtype),
        'nan_count': int(np.isnan(X).sum()), 'inf_count': int(np.isinf(X).sum()),
        'finite_fraction': float(finite.mean()),
        'global_mean': float(np.nanmean(X)), 'global_std': float(np.nanstd(X)),
        'global_min': float(np.nanmin(X)), 'global_max': float(np.nanmax(X)),
        'class_distribution': {str(k): int(v) for k, v in zip(class_vals, counts)},
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats

stats_tr = report_split('train', Xtr, ytr_i)
stats_te = report_split('test', Xte, yte_i)

# Per-channel statistics across trials and time.
rows = []
for split, X in [('train', Xtr), ('test', Xte)]:
    for c, nm in enumerate(channel_names):
        v = X[:, c, :].reshape(-1)
        rows.append({'split': split, 'channel': nm, 'mean': float(np.mean(v)),
                     'std': float(np.std(v)), 'min': float(np.min(v)),
                     'max': float(np.max(v)), 'median_abs': float(np.median(np.abs(v)))})
pd.DataFrame(rows).to_csv(OUT / 'channel_statistics.csv', index=False)

# One representative trial and channel traces; don't infer physiological meaning from these plots alone.
fig, ax = plt.subplots(figsize=(12, 5))
for c in range(min(6, Xtr.shape[1])):
    ax.plot(np.arange(Xtr.shape[2]), Xtr[0, c], label=channel_names[c])
ax.set(title='1000 Hz EEG: first training trial (first 6 channels)', xlabel='Time index', ylabel='Signal value')
ax.legend(loc='upper right', fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'waveform_first_trial.png', dpi=160); plt.close(fig)

# Channel variability across training trials.
ch_std = Xtr.std(axis=(0, 2))
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(np.arange(len(channel_names)), ch_std)
ax.set(title='Train: standard deviation by EEG channel', xlabel='Channel index', ylabel='Std')
ax.set_xticks(np.arange(len(channel_names))); ax.set_xticklabels(channel_names, rotation=90, fontsize=7)
fig.tight_layout(); fig.savefig(OUT / 'channel_std.png', dpi=160); plt.close(fig)

# Signal distribution (sampled to keep plot manageable).
rng = np.random.default_rng(123)
vals = Xtr.reshape(-1)
if vals.size > 200_000:
    vals = vals[rng.choice(vals.size, 200_000, replace=False)]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(vals, bins=100)
ax.set(title='Distribution of 1000 Hz train signal values (sampled)', xlabel='Signal value', ylabel='Count')
fig.tight_layout(); fig.savefig(OUT / 'signal_histogram.png', dpi=160); plt.close(fig)

# Labels visualization.
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Left (0)', 'Right (1)'], [int((ytr_i == 0).sum()), int((ytr_i == 1).sum())])
ax.set(title='Train label distribution', ylabel='Number of trials')
fig.tight_layout(); fig.savefig(OUT / 'train_label_distribution.png', dpi=160); plt.close(fig)

summary = {'train': stats_tr, 'test': stats_te, 'channels': channel_names,
            'sampling_rate_hz': 1000, 'nominal_timesteps': int(Xtr.shape[2]),
            'caution': 'Signal correspondence/preprocessing relative to the 100Hz version has not been established.'}
with open(OUT / 'audit_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f'\nAudit files saved to: {OUT.resolve()}')
