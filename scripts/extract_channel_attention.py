# -*- coding: utf-8 -*-
"""
Trich xuat attention cua Transformer Channel tu 10 checkpoint da train.
Chay tai thu muc goc BTL_CH5_GROUP02:
    python scripts/extract_channel_attention.py --config configs/1000hz_transformer_channel_gpu_verified.json

Khong train lai. Attention duoc tinh o che do eval tu trong so checkpoint.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Them thu muc goc project vao sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import load_config
from src.data import build_arrays
from src.models import build_model


# Thu tu nay can doi chieu voi clab trong file .mat neu co.
CHANNEL_NAMES = [
    "F3", "F1", "Fz", "F2", "F4",
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "O1", "O2",
]


def capture_attention(model):
    """Bat attention weights tung layer/head ma khong sua checkpoint."""
    captured = []
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
        torch.backends.mha.set_fastpath_enabled(False)

    for layer_idx, layer in enumerate(model.encoder.layers):
        mha = layer.self_attn
        original_forward = mha.forward

        def wrapped(self, query, key, value, *args, _orig=original_forward,
                    _layer_idx=layer_idx, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False
            output, weights = _orig(query, key, value, *args, **kwargs)
            if weights is not None:
                captured.append((_layer_idx, weights.detach().float().cpu()))
            return output, weights

        mha.forward = MethodType(wrapped, mha)

    return captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Duong dan config JSON")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Thu muc chua seedN_best.pt; mac dinh lay tu out_dir/exp_name/tag")
    parser.add_argument("--output-dir", default=None, help="Thu muc luu CSV/PNG")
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

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device") != "cpu" else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint folder: {ckpt_dir}")
    print(f"Output folder: {out_dir}")

    # Dung dung pipeline tai/resize/split/chuan hoa nhu luc train.
    data = build_arrays(cfg)
    X_test = torch.from_numpy(data["X_test"])
    y_test = torch.from_numpy(data["y_test"])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_test, y_test),
        batch_size=args.batch_size, shuffle=False
    )

    n_channels, seq_len, n_classes = (
        data["n_channels"], data["seq_len"], len(data["classes"])
    )
    if n_channels != 28:
        raise ValueError(f"Can 28 kenh, nhung data pipeline tra ve {n_channels}")
    names = CHANNEL_NAMES if len(CHANNEL_NAMES) == n_channels else [
        f"CH{i+1:02d}" for i in range(n_channels)
    ]

    # Tong hop: seed x layer x head x query-channel x key-channel
    all_seed_layer = []
    all_seed_head = []
    for seed in seeds:
        ckpt_path = ckpt_dir / f"seed{seed}_best.pt"
        if not ckpt_path.exists():
            print(f"Bo qua seed {seed}: khong tim thay {ckpt_path}")
            continue

        model = build_model(
            cfg["model"], n_channels, seq_len, n_classes, **cfg["model_kwargs"]
        ).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        captured = capture_attention(model)
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(device)
                _ = model(xb)

        if not captured:
            raise RuntimeError(
                "Khong thu duoc attention weights. Kiem tra fastpath/PyTorch."
            )

        # Mỗi layer chỉ được gọi một lần cho mỗi batch; ghép batch theo trục mẫu.
        layer_heads = {}
        for layer_idx, weights in captured:
            layer_heads.setdefault(layer_idx, []).append(weights)
        seed_layers = []
        for layer_idx in sorted(layer_heads):
            # (N, heads, 28, 28), trung binh tren mau test
            w = torch.cat(layer_heads[layer_idx], dim=0).numpy()
            mean_heads = w.mean(axis=0)  # (heads, 28, 28)
            seed_layers.append(mean_heads)
            for head_idx, matrix in enumerate(mean_heads):
                all_seed_head.append((seed, layer_idx + 1, head_idx + 1, matrix))
        all_seed_layer.append((seed, np.stack(seed_layers, axis=0).mean(axis=1)))
        print(f"Seed {seed}: da trich xuat {len(seed_layers)} layers")

        # Giai phong bo nho
        del model, state, captured
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not all_seed_layer:
        raise RuntimeError("Khong co checkpoint nao duoc xu ly.")

    # Trung binh theo seed, layer; giu ma tran rieng tung layer.
    n_layers = all_seed_layer[0][1].shape[0]
    for li in range(n_layers):
        stack = np.stack([entry[1][li] for entry in all_seed_layer], axis=0)
        mean_matrix = stack.mean(axis=0)
        std_matrix = stack.std(axis=0, ddof=1) if len(stack) > 1 else np.zeros_like(mean_matrix)

        pd.DataFrame(mean_matrix, index=names, columns=names).to_csv(
            out_dir / f"attention_layer{li+1}_mean.csv", encoding="utf-8-sig"
        )
        pd.DataFrame(std_matrix, index=names, columns=names).to_csv(
            out_dir / f"attention_layer{li+1}_std_across_seeds.csv", encoding="utf-8-sig"
        )

        fig, ax = plt.subplots(figsize=(13, 11))
        im = ax.imshow(mean_matrix, aspect="auto", cmap="viridis")
        ax.set_xticks(range(n_channels), names, rotation=90)
        ax.set_yticks(range(n_channels), names)
        ax.set_xlabel("Key channel (kenh duoc chu y)")
        ax.set_ylabel("Query channel (kenh dang chu y)")
        ax.set_title(f"Transformer Channel - Layer {li+1}: mean attention ({len(all_seed_layer)} seeds)")
        fig.colorbar(im, ax=ax, label="Attention weight")
        fig.tight_layout()
        fig.savefig(out_dir / f"attention_layer{li+1}_heatmap.png", dpi=220)
        plt.close(fig)

    # Ma tran trung binh gop ca layer (moi layer co trong so bang nhau).
    overall = np.mean([entry[1].mean(axis=0) for entry in all_seed_layer], axis=0)
    pd.DataFrame(overall, index=names, columns=names).to_csv(
        out_dir / "attention_all_layers_mean.csv", encoding="utf-8-sig"
    )

    # Bang thong ke tung head, tung seed de phuc vu kiem tra va phan tich.
    head_rows = []
    for seed, layer, head, matrix in all_seed_head:
        head_rows.append({
            "seed": seed, "layer": layer, "head": head,
            "mean_attention": float(matrix.mean()),
            "max_attention": float(matrix.max()),
        })
    pd.DataFrame(head_rows).to_csv(
        out_dir / "attention_head_summary.csv", index=False, encoding="utf-8-sig"
    )

    print("\nHOAN TAT.")
    print(f"So seed: {len(all_seed_layer)}")
    print(f"So kenh: {n_channels}; do dai chuoi: {seq_len}")
    print(f"Da luu ket qua tai: {out_dir}")
    print("Luu y: attention la trong so chu y hoc duoc, khong phai bang chung ket noi than kinh.")


if __name__ == "__main__":
    main()
