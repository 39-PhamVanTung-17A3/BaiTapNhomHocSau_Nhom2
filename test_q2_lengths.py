import torch
from src.models import MODELS, build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_configs = {
    "transformer": {
        "d_model": 64, "heads": 4, "layers": 2,
        "patch_size": 10, "dropout": 0.2
    },
    "transformer_no_attention": {
        "d_model": 64, "patch_size": 10,
        "dropout": 0.2, "mlp_ratio": 2
    },
    "lstm": {},
    "tcn": {
        "hidden": 64, "levels": 4,
        "kernel_size": 3, "dropout": 0.2,
        "dilation_base": 2
    }
}

lengths = [50, 100, 200, 500, 1000]

print("DEVICE:", device)
print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

for name, kwargs in model_configs.items():
    print("\n" + "=" * 65)
    print("MODEL:", name)

    for seq_len in lengths:
        model = build_model(
            name=name,
            in_channels=28,
            seq_len=seq_len,
            n_classes=2,
            **kwargs
        ).to(device)

        model.eval()
        x = torch.randn(2, 28, seq_len, device=device)

        with torch.no_grad():
            y = model(x)

        params = sum(p.numel() for p in model.parameters())

        passed = y.shape == (2, 2)
        print(
            f"Length={seq_len:4d} | "
            f"Input={tuple(x.shape)} | "
            f"Output={tuple(y.shape)} | "
            f"Params={params:,} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

        assert passed, f"Forward failed: {name}, length={seq_len}"

        del model, x, y

print("\nALL Q2 FORWARD TESTS PASSED.")
