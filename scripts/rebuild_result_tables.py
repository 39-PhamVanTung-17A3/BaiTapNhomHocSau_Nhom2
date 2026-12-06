#!/usr/bin/env python
"""Rebuild Q2 and A_baseline CSV summaries from existing per-seed JSON files.
Run from the project root: python scripts/rebuild_result_tables.py
This script does not train models or modify JSON/checkpoint/prediction files.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = ["test_acc", "test_f1", "test_loss", "val_acc", "n_params",
           "train_time_s", "sec_per_epoch", "infer_ms_per_sample", "peak_mem_mb"]

def load_json_tree(folder):
    rows = []
    for path in sorted(folder.rglob("*.json")):
        if path.name.endswith("_report.json"):
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "seed" not in obj or "test_acc" not in obj:
            continue
        obj["source_json"] = str(path.relative_to(ROOT))
        rows.append(obj)
    return pd.DataFrame(rows)

def summarize(df, group_cols):
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_runs"] = len(group)
        for metric in METRICS:
            if metric in group:
                values = pd.to_numeric(group[metric], errors="coerce").dropna()
                row[metric + "_mean"] = values.mean() if len(values) else np.nan
                row[metric + "_std"] = values.std(ddof=1) if len(values) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols)

def main():
    qdir = RESULTS / "Q2_length_sweep_official"
    adir = RESULTS / "A_baseline"
    q = load_json_tree(qdir)
    a = load_json_tree(adir)
    if len(q) != 200:
        raise SystemExit(f"Q2 expected 200 JSON runs, found {len(q)}; stopping.")
    if len(a) != 120:
        raise SystemExit(f"A_baseline expected 120 JSON runs, found {len(a)}; stopping.")

    q = q.sort_values(["tag", "seed"])
    qsum = summarize(q, ["model", "seq_len"])
    q.to_csv(qdir / "q2_length_sweep_per_seed.csv", index=False)
    q.to_csv(qdir / "q2_length_sweep_partial.csv", index=False)
    qsum.to_csv(qdir / "q2_length_sweep_summary.csv", index=False)

    a = a.sort_values(["tag", "seed"])
    asum = summarize(a, ["tag"])
    a.to_csv(adir / "per_seed.csv", index=False)
    asum.to_csv(adir / "summary.csv", index=False)

    wide = a.pivot(index="seed", columns="tag", values="test_acc")
    tags = sorted(a.tag.unique())
    tests = []
    for i, left in enumerate(tags):
        for right in tags[i+1:]:
            pair = wide[[left, right]].dropna()
            stat, p = ttest_rel(pair[left], pair[right])
            tests.append({"model_a": left, "model_b": right,
                          "n_paired_seeds": len(pair),
                          "mean_acc_a": pair[left].mean(),
                          "mean_acc_b": pair[right].mean(),
                          "mean_diff_a_minus_b": (pair[left]-pair[right]).mean(),
                          "paired_t_stat": stat, "p_value": p})
    test_df = pd.DataFrame(tests)
    # Holm step-down correction, implemented locally to avoid statsmodels dependency.
    pvals = test_df["p_value"].to_numpy(dtype=float)
    order = np.argsort(pvals)
    adjusted = np.empty_like(pvals)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        candidate = (m - rank) * pvals[idx]
        running = max(running, candidate)
        adjusted[idx] = min(running, 1.0)
    test_df["p_value_holm"] = adjusted
    test_df["significant_holm_0_05"] = test_df.p_value_holm < 0.05
    test_df.to_csv(adir / "significance.csv", index=False)

    print(f"Q2: {len(q)} per-seed rows, {len(qsum)} summary groups")
    print(f"A: {len(a)} per-seed rows, {len(asum)} summary groups, {len(test_df)} pairwise tests")
    print("No model training was performed.")

if __name__ == "__main__":
    main()
