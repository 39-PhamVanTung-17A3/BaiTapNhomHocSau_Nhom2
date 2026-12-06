"""Q2 sequence-length sweep, adapted to this project's src.train API."""
import os
import sys
from pathlib import Path

# Ensure project root (parent of scripts/) is importable when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import pandas as pd
from src.train import load_config, run_one

def parse_ints(value):
    if "-" in value and "," not in value:
        start, end = map(int, value.split("-", 1))
        return list(range(start, end + 1))
    return [int(v.strip()) for v in value.split(",") if v.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/1000hz_q2.json")
    ap.add_argument("--lengths", default="50,100,200,500,1000")
    ap.add_argument("--models", default="transformer,transformer_no_attention,lstm,tcn")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--out-exp", default="Q2_length_sweep")
    args = ap.parse_args()

    lengths = parse_ints(args.lengths)
    seeds = parse_ints(args.seeds)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_rows = []

    for length in lengths:
        for model_name in models:
            tag = f"{model_name}_L{length}"
            overrides = {
                "seq_len": length,
                "model": model_name,
                "tag": tag,
                "exp_name": args.out_exp,
                "perturbations": [],
            }
            if args.epochs is not None:
                overrides["epochs"] = args.epochs
            if args.patience is not None:
                overrides["patience"] = args.patience

            cfg = load_config(args.config, overrides)
            print(f"\n=== length={length} model={model_name} seeds={seeds} ===", flush=True)

            for seed in seeds:
                result = run_one(cfg, seed, save=True, verbose=True)
                all_rows.append(result)
                print(
                    f"seed={seed} acc={result['test_acc']:.4f} "
                    f"macro_f1={result['test_f1']:.4f} "
                    f"params={result['n_params']} "
                    f"train_s={result['train_time_s']:.2f} "
                    f"infer_ms/sample={result['infer_ms_per_sample']:.4f} "
                    f"peak_mem_mb={result['peak_mem_mb']:.1f} "
                    f"({result['mem_kind']})",
                    flush=True,
                )

            output_dir = Path(cfg["out_dir"]) / args.out_exp
            output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(all_rows).to_csv(
                output_dir / "q2_length_sweep_partial.csv", index=False
            )

    final_cfg = load_config(args.config)
    output_dir = Path(final_cfg["out_dir"]) / args.out_exp
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(all_rows)
    results.to_csv(output_dir / "q2_length_sweep_per_seed.csv", index=False)

    metric_cols = [
        "test_acc", "test_f1", "train_time_s", "infer_ms_per_sample",
        "peak_mem_mb", "n_params", "best_epoch"
    ]
    summary = results.groupby(["model", "seq_len"])[metric_cols].agg(["mean", "std"])
    summary.to_csv(output_dir / "q2_length_sweep_summary.csv")
    print(f"\nSaved results to: {output_dir}", flush=True)
    print(summary.to_string(), flush=True)

if __name__ == "__main__":
    main()
