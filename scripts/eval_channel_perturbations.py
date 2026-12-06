# -*- coding: utf-8 -*-
"""
Danh gia Cross-channel dependency tren checkpoint co san.
Khong train lai. Chay tu thu muc goc project:
python .\scripts\eval_channel_perturbations.py --config .\configs\1000hz_transformer_channel_gpu_verified.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import load_config
from src.data import build_arrays
from src.models import build_model
from src.perturb import apply_perturbation, perturb_name


def eval_one(model, X, y, device, perturb=None, seed=0, batch_size=64):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    all_pred = []
    all_true = []
    with torch.no_grad():
        for start in range(0, len(y), batch_size):
            xb = torch.from_numpy(X[start:start + batch_size]).to(device)
            yb = y[start:start + batch_size]
            if perturb is not None:
                xb = apply_perturbation(xb, perturb, generator)
            pred = model(xb).argmax(dim=1).cpu().numpy()
            all_pred.append(pred)
            all_true.append(yb)
    yt = np.concatenate(all_true)
    yp = np.concatenate(all_pred)
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
        ROOT / cfg["out_dir"] / cfg["exp_name"] / cfg["tag"]
    )
    output_dir = Path(args.output_dir) if args.output_dir else (
        ROOT / "results_attention" / cfg["tag"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    use_cuda = torch.cuda.is_available() and cfg.get("device", "auto") != "cpu"
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Device:", device)
    print("Checkpoints:", checkpoint_dir)

    # Dung chinh xac pipeline chia tap va chuan hoa da dung luc train.
    data = build_arrays(cfg)
    X_test = data["X_test"]
    y_test = data["y_test"]
    n_channels, seq_len = data["n_channels"], data["seq_len"]
    n_classes = len(data["classes"])
    if n_channels != 28:
        raise ValueError(f"Expected 28 channels, got {n_channels}")

    perturbations = [
        ("baseline", None),
        ("shuffle_channels", {"kind": "shuffle_channels"}),
        ("drop_channels_7", {"kind": "drop_channels", "k": 7}),
    ]
    records = []

    for seed in seeds:
        ckpt = checkpoint_dir / f"seed{seed}_best.pt"
        if not ckpt.exists():
            print(f"Skip seed {seed}: missing {ckpt}")
            continue

        model = build_model(
            cfg["model"], n_channels, seq_len, n_classes, **cfg["model_kwargs"]
        ).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        for name, perturb in perturbations:
            # Generator tach rieng theo seed va phep bien doi, dam bao tai lap.
            result = eval_one(
                model, X_test, y_test, device,
                perturb=perturb, seed=seed + 10000, batch_size=args.batch_size
            )
            records.append({
                "seed": seed,
                "condition": name,
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
            })
            print(
                f"seed {seed:2d} | {name:20s} | "
                f"acc={result['accuracy']:.4f} | macro_f1={result['macro_f1']:.4f}"
            )

        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not records:
        raise RuntimeError("No checkpoints evaluated.")

    detail_path = output_dir / "channel_perturbation_by_seed.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "condition", "accuracy", "macro_f1"])
        writer.writeheader()
        writer.writerows(records)

    # Mean/std theo seed va muc thay doi so voi baseline cung seed.
    by_seed = {}
    for row in records:
        by_seed.setdefault(row["seed"], {})[row["condition"]] = row

    summary = []
    for condition, _ in perturbations:
        rows = [r for r in records if r["condition"] == condition]
        acc = np.array([r["accuracy"] for r in rows], dtype=float)
        f1 = np.array([r["macro_f1"] for r in rows], dtype=float)
        drops = []
        f1_drops = []
        if condition != "baseline":
            for seed, values in by_seed.items():
                if condition in values and "baseline" in values:
                    drops.append(values["baseline"]["accuracy"] - values[condition]["accuracy"])
                    f1_drops.append(values["baseline"]["macro_f1"] - values[condition]["macro_f1"])
        summary.append({
            "condition": condition,
            "n_seeds": len(rows),
            "accuracy_mean": float(acc.mean()),
            "accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "macro_f1_mean": float(f1.mean()),
            "macro_f1_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
            "accuracy_drop_vs_baseline_mean": float(np.mean(drops)) if drops else 0.0,
            "accuracy_drop_vs_baseline_std": float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0,
            "macro_f1_drop_vs_baseline_mean": float(np.mean(f1_drops)) if f1_drops else 0.0,
        })

    summary_path = output_dir / "channel_perturbation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\nSUMMARY (mean +/- std across seeds)")
    for row in summary:
        print(
            f"{row['condition']:20s} | "
            f"Acc={row['accuracy_mean']*100:.2f} +/- {row['accuracy_std']*100:.2f}% | "
            f"Macro-F1={row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f} | "
            f"Acc drop={row['accuracy_drop_vs_baseline_mean']*100:.2f} pp"
        )
    print("\nSaved:")
    print(detail_path)
    print(summary_path)
    print("\nLuu y: Shuffle giu nguyen gia tri tin hieu nhung doi vi tri kenh; Drop dat 7/28 kenh ve 0 sau chuan hoa.")


if __name__ == "__main__":
    main()
