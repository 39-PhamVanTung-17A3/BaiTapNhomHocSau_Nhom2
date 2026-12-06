#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tong hop 200 ket qua Q2 (4 mo hinh x 5 sequence length x 10 seeds).
Chay tu thu muc goc BTL_CH5_GROUP02:
    python summarize_q2.py
"""

from pathlib import Path
import json
import math
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results_gpu_verified" / "Q2_length_sweep"
OUT_DIR = ROOT / "results_gpu_verified" / "Q2_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "transformer",
    "transformer_no_attention",
    "tcn",
    "lstm",
]
LENGTHS = [50, 100, 200, 500, 1000]
EXPECTED_SEEDS = set(range(10))


def load_results():
    rows = []
    problems = []

    for model in MODELS:
        for length in LENGTHS:
            folder = RESULT_DIR / f"{model}_L{length}"

            if not folder.exists():
                problems.append(f"Thieu thu muc: {folder}")
                continue

            found_seeds = set()
            for path in sorted(folder.glob("seed*.json")):
                try:
                    with path.open("r", encoding="utf-8") as f:
                        item = json.load(f)

                    seed = int(item["seed"])
                    found_seeds.add(seed)

                    required = [
                        "model", "seq_len", "test_acc", "test_f1",
                        "n_params", "train_time_s", "sec_per_epoch",
                        "infer_ms_per_sample", "peak_mem_mb", "device",
                    ]
                    missing = [key for key in required if key not in item]
                    if missing:
                        problems.append(
                            f"{path}: thieu truong {', '.join(missing)}"
                        )
                        continue

                    if item["device"] != "cuda":
                        problems.append(
                            f"{path}: device={item['device']} (khong phai cuda)"
                        )

                    rows.append({
                        "model": str(item["model"]),
                        "seq_len": int(item["seq_len"]),
                        "seed": seed,
                        "test_acc": float(item["test_acc"]),
                        "test_f1": float(item["test_f1"]),
                        "val_acc": float(item.get("val_acc", math.nan)),
                        "n_params": int(item["n_params"]),
                        "train_time_s": float(item["train_time_s"]),
                        "sec_per_epoch": float(item["sec_per_epoch"]),
                        "infer_ms_per_sample": float(item["infer_ms_per_sample"]),
                        "peak_mem_mb": float(item["peak_mem_mb"]),
                        "device": str(item["device"]),
                        "gpu_name": str(item.get("gpu_name", "")),
                        "best_epoch": int(item.get("best_epoch", -1)),
                        "epochs_run": int(item.get("epochs_run", -1)),
                        "mem_kind": str(item.get("mem_kind", "")),
                    })

                except Exception as exc:
                    problems.append(f"Loi doc {path}: {exc}")

            missing_seeds = EXPECTED_SEEDS - found_seeds
            extra_seeds = found_seeds - EXPECTED_SEEDS
            if missing_seeds:
                problems.append(
                    f"{model} L{length}: thieu seed {sorted(missing_seeds)}"
                )
            if extra_seeds:
                problems.append(
                    f"{model} L{length}: seed ngoai du kien {sorted(extra_seeds)}"
                )

    return pd.DataFrame(rows), problems


def mean_sd(series):
    """Mean va sample SD (ddof=1), cung cach tinh voi tong hop 10 seed."""
    return pd.Series({
        "mean": series.mean(),
        "sd": series.std(ddof=1),
    })


def make_summary(df):
    metrics = [
        "test_acc",
        "test_f1",
        "train_time_s",
        "sec_per_epoch",
        "infer_ms_per_sample",
        "peak_mem_mb",
    ]

    grouped = df.groupby(["model", "seq_len"], sort=False)
    summary_rows = []

    for (model, length), group in grouped:
        row = {
            "model": model,
            "seq_len": length,
            "n_seeds": group["seed"].nunique(),
            "n_params": int(round(group["n_params"].mean())),
        }
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def plot_metric(summary, metric, ylabel, title, filename, scale=1.0):
    plt.figure(figsize=(10, 6))
    for model in MODELS:
        part = summary[summary["model"] == model].sort_values("seq_len")
        x = part["seq_len"]
        y = part[f"{metric}_mean"] * scale
        sd = part[f"{metric}_sd"] * scale
        plt.errorbar(
            x, y, yerr=sd, marker="o", linewidth=2,
            capsize=4, label=model
        )

    plt.xlabel("Sequence length (L)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(LENGTHS)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    if not RESULT_DIR.exists():
        raise FileNotFoundError(
            f"Khong tim thay thu muc ket qua: {RESULT_DIR}\n"
            "Hay dat summarize_q2.py tai thu muc goc BTL_CH5_GROUP02."
        )

    df, problems = load_results()

    if df.empty:
        raise RuntimeError("Khong doc duoc file JSON nao.")

    raw_path = OUT_DIR / "Q2_all_seed_results.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")

    summary = make_summary(df)
    summary_path = OUT_DIR / "Q2_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n========== KIEM TRA DU LIEU Q2 ==========")
    print(f"So file JSON doc duoc: {len(df)} / 200")
    print(f"So cau hinh co du lieu: {summary.shape[0]} / 20")

    if problems:
        print("\nCAN KIEM TRA:")
        for p in problems:
            print(" -", p)
    else:
        print("Tat ca 20 cau hinh co du 10 seed (seed 0-9).")

    print("\n========== BANG TONG HOP ==========")
    display_cols = [
        "model", "seq_len", "n_seeds", "n_params",
        "test_acc_mean", "test_acc_sd",
        "test_f1_mean", "test_f1_sd",
        "train_time_s_mean", "peak_mem_mb_mean",
    ]
    print(summary[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Accuracy/F1 hien thi theo phan tram; cac CSV van giu ty le 0-1.
    plot_metric(
        summary, "test_acc", "Test accuracy (%)",
        "Q2 - Test accuracy theo sequence length",
        "Q2_accuracy_vs_length.png", scale=100.0
    )
    plot_metric(
        summary, "test_f1", "Macro-F1",
        "Q2 - Macro-F1 theo sequence length",
        "Q2_macro_f1_vs_length.png"
    )
    plot_metric(
        summary, "train_time_s", "Training time (seconds)",
        "Q2 - Training time theo sequence length",
        "Q2_training_time_vs_length.png"
    )
    plot_metric(
        summary, "peak_mem_mb", "Peak CUDA allocated memory (MB)",
        "Q2 - Peak GPU memory theo sequence length",
        "Q2_gpu_memory_vs_length.png"
    )

    print("\nDa luu cac tep tai:")
    print(f" - {raw_path}")
    print(f" - {summary_path}")
    print(f" - {OUT_DIR / 'Q2_accuracy_vs_length.png'}")
    print(f" - {OUT_DIR / 'Q2_macro_f1_vs_length.png'}")
    print(f" - {OUT_DIR / 'Q2_training_time_vs_length.png'}")
    print(f" - {OUT_DIR / 'Q2_gpu_memory_vs_length.png'}")

    if len(df) != 200 or len(summary) != 20 or problems:
        print("\nKET LUAN: Du lieu chua dat dieu kien 200/200; xem cac canh bao o tren.")
    else:
        print("\nKET LUAN: XAC NHAN DU 200/200 KET QUA HOP LE.")


if __name__ == "__main__":
    main()
