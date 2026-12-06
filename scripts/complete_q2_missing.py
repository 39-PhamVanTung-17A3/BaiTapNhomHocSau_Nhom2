"""
Complete the missing Q2 LSTM runs at sequence length 1000 and rebuild
Q2 aggregate CSVs from all per-seed JSON files.

Run from the project root:
  python scripts/complete_q2_missing.py --dry-run
  python scripts/complete_q2_missing.py

The script is resume-safe: src.train.run_one skips seeds whose JSON already exists.
It also checks that each existing/completed seed has JSON, checkpoint and predictions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import load_config, run_one


MODELS = ("transformer", "transformer_no_attention", "lstm", "tcn")
LENGTHS = (50, 100, 200, 500, 1000)
SEEDS = tuple(range(10))
METRICS = (
    "test_acc", "test_f1", "train_time_s", "infer_ms_per_sample",
    "peak_mem_mb", "n_params", "best_epoch",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/1000hz_q2.json")
    p.add_argument("--out-exp", default="Q2_length_sweep_official")
    p.add_argument("--seeds", default="2-9",
                   help="Missing LSTM-L1000 seeds to run; default 2-9")
    p.add_argument("--dry-run", action="store_true",
                   help="Only audit missing runs; do not train")
    return p.parse_args()


def parse_seeds(value):
    if "-" in value and "," not in value:
        a, b = map(int, value.split("-", 1))
        return list(range(a, b + 1))
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def artifact_paths(out_dir: Path, seed: int):
    return (
        out_dir / f"seed{seed}.json",
        out_dir / f"seed{seed}_best.pt",
        out_dir / f"seed{seed}_preds.npz",
    )


def aggregate(out_root: Path):
    rows = []
    incomplete = []
    for length in LENGTHS:
        for model in MODELS:
            folder = out_root / f"{model}_L{length}"
            for seed in SEEDS:
                jp, cp, pp = artifact_paths(folder, seed)
                if not jp.exists():
                    continue
                if not cp.exists() or not pp.exists():
                    incomplete.append(
                        f"{model}_L{length}/seed{seed}: missing "
                        f"{'checkpoint' if not cp.exists() else ''}"
                        f"{' and ' if not cp.exists() and not pp.exists() else ''}"
                        f"{'predictions' if not pp.exists() else ''}"
                    )
                    continue
                with jp.open(encoding="utf-8") as f:
                    row = json.load(f)
                rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        # Stable ordering makes the result easy to compare and audit.
        df = df.sort_values(["model", "seq_len", "seed"]).reset_index(drop=True)
    out_root.mkdir(parents=True, exist_ok=True)
    per_seed = out_root / "q2_length_sweep_per_seed.csv"
    summary_path = out_root / "q2_length_sweep_summary.csv"
    df.to_csv(per_seed, index=False)

    available_metrics = [m for m in METRICS if m in df.columns]
    if not df.empty:
        summary = df.groupby(["model", "seq_len"])[available_metrics].agg(["count", "mean", "std"])