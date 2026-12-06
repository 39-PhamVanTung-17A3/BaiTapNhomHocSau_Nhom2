# -*- coding: utf-8 -*-
"""
Audit va tong hop JSON ket qua BTL CH5.
Khong train lai. Chay tu thu muc goc project:
python .\scripts\audit_btl_results.py
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOTS = [
    ROOT / "results",
    ROOT / "results_gpu_verified",
    ROOT / "results_temporal_depth",
]

rows = []
bad = []
for base in SEARCH_ROOTS:
    if not base.exists():
        continue
    for p in base.rglob("seed*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8-sig"))
            row = dict(d)
            row["result_dir"] = str(p.parent.relative_to(ROOT))
            row["seed_file"] = p.name
            rows.append(row)
        except Exception as e:
            bad.append((str(p), str(e)))

if not rows:
    raise SystemExit("Khong tim thay seed*.json trong cac thu muc results da khai bao.")

df = pd.DataFrame(rows)
# Loai cac JSON trung theo result_dir + seed, giu ban ghi doc duoc cuoi cung.
df = df.drop_duplicates(["result_dir", "seed_file"], keep="last")

# Inventory: so seed va tinh trang du lieu
inventory = (
    df.groupby("result_dir", dropna=False)
      .agg(
          n_json=("seed_file", "count"),
          n_seed=("seed", "nunique") if "seed" in df.columns else ("seed_file", "count"),
          acc_available=("test_acc", lambda s: int(s.notna().sum())) if "test_acc" in df.columns else ("seed_file", "count"),
          has_params=("n_params", lambda s: int(s.notna().sum())) if "n_params" in df.columns else ("seed_file", "count"),
          has_time=("train_time_s", lambda s: int(s.notna().sum())) if "train_time_s" in df.columns else ("seed_file", "count"),
          has_memory=("peak_mem_mb", lambda s: int(s.notna().sum())) if "peak_mem_mb" in df.columns else ("seed_file", "count"),
      ).reset_index()
)
inventory_path = ROOT / "results_audit_inventory.csv"
inventory.to_csv(inventory_path, index=False, encoding="utf-8-sig")

# Summary by exact result folder. Do not mix datasets/experiments from different folders.
metric_candidates = [
    "test_acc", "test_f1", "n_params", "train_time_s",
    "infer_ms_per_sample", "peak_mem_mb", "best_epoch"
]
metrics = [c for c in metric_candidates if c in df.columns]
summary_rows = []
for folder, g in df.groupby("result_dir", dropna=False):
    out = {"result_dir": folder, "n_json": len(g),
           "n_unique_seeds": g["seed"].nunique() if "seed" in g else len(g)}
    for m in metrics:
        vals = pd.to_numeric(g[m], errors="coerce").dropna()
        out[m + "_mean"] = float(vals.mean()) if len(vals) else np.nan
        out[m + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
    kinds = g["mem_kind"].dropna().astype(str).unique().tolist() if "mem_kind" in g else []
    out["mem_kind"] = ";".join(kinds)
    devices = g["device"].dropna().astype(str).unique().tolist() if "device" in g else []
    out["devices"] = ";".join(devices)
    summary_rows.append(out)

summary = pd.DataFrame(summary_rows)
summary_path = ROOT / "results_audit_summary.csv"
summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

print("\n=== INVENTORY: SO FILE THEO THU MUC ===")
print(inventory.to_string(index=False))
print("\n=== SUMMARY: MEAN +/- STD THEO TUNG THU MUC ===")
show = ["result_dir", "n_unique_seeds"]
for m in ["test_acc", "test_f1", "n_params", "train_time_s", "infer_ms_per_sample", "peak_mem_mb"]:
    if m + "_mean" in summary.columns:
        show += [m + "_mean", m + "_std"]
if "mem_kind" in summary.columns:
    show += ["mem_kind"]
print(summary[show].to_string(index=False))
print("\nSaved:", inventory_path)
print("Saved:", summary_path)
if bad:
    print("\nJSON files unreadable:", len(bad))
    for p, e in bad[:10]:
        print(p, "=>", e)
print("\nNOTE: cac folder khac nhau co the la dataset/config/device khac nhau. Khong gop chung neu chua kiem tra config.")
