# -*- coding: utf-8 -*-
"""
Fixed-channel ablation tren 10 checkpoint Transformer Channel.
Khong train lai. Mask kenh sau z-score (gia tri 0 = trung binh train cua kenh).
Chay:
python .\scripts\eval_fixed_channel_ablation.py --config .\configs\1000hz_transformer_channel_gpu_verified.json
"""
import argparse
import csv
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

CHANNELS = [
    "F3", "F1", "Fz", "F2", "F4", "FC5", "FC3", "FC1", "FCz", "FC2",
    "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP5",
    "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "O1", "O2"
]

# Xoa co dinh cac nhom kenh tren moi mau test.
CONDITIONS = {
    "baseline": [],
    "drop_F3_F4": ["F3", "F4"],
    "drop_C3_C4": ["C3", "C4"],
    # Top 7 theo Layer 1 Attention ranking vua tinh duoc.
    "drop_top7_layer1": ["F3", "F4", "F1", "FC3", "FC6", "CP5", "O1"],
    # Nhom 7 kenh trung tam de lam doi chieu mo ta, khong phai nhom doi chung tuong duong thong ke.
    "drop_central7": ["FC3", "FC1", "FCz", "FC2", "C3", "Cz", "C4"],
}


def evaluate(model, X, y, mask_indices, device, batch_size):
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(y), batch_size):
            xb = torch.from_numpy(X[start:start + batch_size]).to(device)
            if mask_indices:
                xb[:, mask_indices, :] = 0.0
            preds.append(model(xb).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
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
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
        ROOT / cfg["out_dir"] / cfg["exp_name"] / cfg["tag"]
    )
    out_dir = Path(args.output_dir) if args.output_dir else (
        ROOT / "results_attention" / cfg["tag"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    device = torch.device(
        "cuda" if torch.cuda.is_available() and cfg.get("device") != "cpu" else "cpu"
    )
    print("Device:", device)
    print("Checkpoint folder:", ckpt_dir)

    data = build_arrays(cfg)
    X, y = data["X_test"], data["y_test"]
    C, T, n_classes = data["n_channels"], data["seq_len"], len(data["classes"])
    if C != len(CHANNELS):
        raise ValueError(f"Expected {len(CHANNELS)} channels, got {C}")

    condition_indices = {
        name: [CHANNELS.index(ch) for ch in channels]
        for name, channels in CONDITIONS.items()
    }
    print("Fixed ablation conditions:")
    for name, channels in CONDITIONS.items():
        print(f"  {name}: {channels if channels else 'none'}")

    records = []
    for seed in seeds:
        path = ckpt_dir / f"seed{seed}_best.pt"
        if not path.exists():
            print(f"Skip seed {seed}: missing checkpoint")
            continue
        model = build_model(
            cfg["model"], C, T, n_classes, **cfg["model_kwargs"]
        ).to(device)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        for condition, indices in condition_indices.items():
            result = evaluate(model, X, y, indices, device, args.batch_size)
            records.append({
                "seed": seed,
                "condition": condition,
                "dropped_channels": ";".join(CONDITIONS[condition]),
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
            })
            print(
                f"seed {seed:2d} | {condition:20s} | "
                f"acc={result['accuracy']:.4f} | macro_f1={result['macro_f1']:.4f}"
            )
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not records:
        raise RuntimeError("No checkpoint was evaluated.")

    detail = out_dir / "fixed_channel_ablation_by_seed.csv"
    with detail.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    by_seed = {}
    for row in records:
        by_seed.setdefault(row["seed"], {})[row["condition"]] = row

    summary = []
    for condition in CONDITIONS:
        rs = [r for r in records if r["condition"] == condition]
        acc = np.array([r["accuracy"] for r in rs])
        f1 = np.array([r["macro_f1"] for r in rs])
        drops, f1drops = [], []
        if condition != "baseline":
            for values in by_seed.values():
                if condition in values and "baseline" in values:
                    drops.append(values["baseline"]["accuracy"] - values[condition]["accuracy"])
                    f1drops.append(values["baseline"]["macro_f1"] - values[condition]["macro_f1"])
        summary.append({
            "condition": condition,
            "dropped_channels": ";".join(CONDITIONS[condition]),
            "n_seeds": len(rs),
            "accuracy_mean": float(acc.mean()),
            "accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "macro_f1_mean": float(f1.mean()),
            "macro_f1_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
            "accuracy_drop_vs_baseline_pp": float(np.mean(drops) * 100) if drops else 0.0,
            "macro_f1_drop_vs_baseline": float(np.mean(f1drops)) if f1drops else 0.0,
        })

    summary_path = out_dir / "fixed_channel_ablation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\nSUMMARY (mean +/- std across seeds)")
    for r in summary:
        print(
            f"{r['condition']:20s} | Acc={r['accuracy_mean']*100:.2f} "
            f"+/- {r['accuracy_std']*100:.2f}% | "
            f"Macro-F1={r['macro_f1_mean']:.4f} +/- {r['macro_f1_std']:.4f} | "
            f"Acc drop={r['accuracy_drop_vs_baseline_pp']:+.2f} pp"
        )
    print("\nSaved:", detail)
    print("Saved:", summary_path)
    print("Interpretation: so sanh voi baseline cung seed; drop channel la dat gia tri z-score=0.")


if __name__ == "__main__":
    main()
