"""Hinh lich learning rate (tinh lai tu cong thuc CosineAnnealingLR trong src/train.py)
dat canh epoch tot nhat va epoch dung cua 240 luot chay 1000 Hz (Thi nghiem A va D).

Chay: python scripts/make_lr_schedule_figure.py
Ra:   results/report_figures/vi/lr_schedule.png, results/report_figures/lr_schedule_stats.json
"""
import glob, json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8")

LR0, T_MAX = 1e-3, 100          # DEFAULTS trong src/train.py va configs/1000hz_*.json


def lr_at(ep):
    """LR dung trong epoch ep (dem tu 1); sched.step() goi cuoi moi epoch, eta_min = 0."""
    return LR0 * (1 + math.cos(math.pi * (ep - 1) / T_MAX)) / 2


# Cac luot khong trung lap: 4 mo hinh x 5 do dai (Thi nghiem D, gom ca L = 500 cua Thi nghiem A)
# + FCN, CNN-CI, Channel-Transformer (GPU) + BiLSTM-CI.
files = glob.glob("results_gpu_verified/Q2_length_sweep/*/seed*.json")
for tag in ("fcn_1000hz_gpu_verified", "cnn_ci_1000hz_gpu_verified",
            "transformer_channel_1000hz_gpu_verified"):
    files += glob.glob(f"results_gpu_verified/Q2_1000hz/{tag}/seed*.json")
files += glob.glob("results/Q2_1000hz/lstm_ci_1000hz/seed*.json")
runs = [json.load(open(f, encoding="utf-8")) for f in files]
assert len(runs) == 240, len(runs)

best = np.array([r["best_epoch"] for r in runs])
stop = np.array([r["epochs_run"] for r in runs])
chan = np.array([r["best_epoch"] for r in runs if r["tag"].startswith("transformer_channel")])

stats = dict(
    n_runs=len(runs),
    best_min=int(best.min()), best_median=float(np.median(best)), best_max=int(best.max()),
    best_q25=float(np.percentile(best, 25)), best_q75=float(np.percentile(best, 75)),
    stop_min=int(stop.min()), stop_median=float(np.median(stop)), stop_max=int(stop.max()),
    lr_at_best_median=lr_at(np.median(best)), lr_at_stop_median=lr_at(np.median(stop)),
    lr_at_best_max=lr_at(best.max()), lr_at_stop_max=lr_at(stop.max()),
    frac_best_le_30=float((best <= 30).mean()),
    channel_transformer_best_max=int(chan.max()),
)
print(json.dumps(stats, indent=2, ensure_ascii=False))
json.dump(stats, open("results/report_figures/lr_schedule_stats.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True,
                               gridspec_kw=dict(height_ratios=[1.3, 1]))
ep = np.arange(1, T_MAX + 1)
ax1.plot(ep, [lr_at(e) * 1e3 for e in ep], color="tab:blue", lw=2)
for x, c, lab in ((np.median(best), "tab:green", "trung vị epoch tốt nhất"),
                  (np.median(stop), "tab:red", "trung vị epoch dừng")):
    ax1.axvline(x, color=c, ls="--", lw=1,
                label=f"{lab.capitalize()}: epoch {x:.0f}, LR = {lr_at(x) * 1e3:.2f}×10⁻³".replace(".", ","))
    ax2.axvline(x, color=c, ls="--", lw=1)
ax1.legend(fontsize=9, loc="upper right")
ax1.set_ylabel("Learning rate (×10⁻³)")
from matplotlib.ticker import FuncFormatter
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax1.set_ylim(0, 1.08)
ax1.grid(alpha=.3)
bins = np.arange(0.5, T_MAX + 1.5, 5)
ax2.hist(best, bins=bins, alpha=.6, color="tab:green", label="Epoch tốt nhất (checkpoint được chọn)")
ax2.hist(stop, bins=bins, alpha=.45, color="tab:red", label="Epoch dừng (dừng sớm)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Số lượt chạy")
ax2.set_xlim(0, T_MAX + 1)
ax2.legend(fontsize=9, loc="upper right")
ax2.grid(alpha=.3)
fig.tight_layout()
out = "results/report_figures/vi/lr_schedule.png"
fig.savefig(out, dpi=200)
print("saved", out)
