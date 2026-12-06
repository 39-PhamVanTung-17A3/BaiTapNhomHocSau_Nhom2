import torch
from src.models import MODELS, build_model

model_configs = {
    "transformer": {
        "d_model": 64,
        "heads": 4,
        "layers": 2,
        "patch_size": 10,
        "dropout": 0.2,
    },
    "transformer_channel": {
        "d_model": 64,
        "heads": 4,
        "layers": 2,
        "dropout": 0.2,
    },
    "transformer_no_attention": {
        "d_model": 64,
        "patch_size": 10,
        "dropout": 0.2,
    },
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Registered models:", sorted(MODELS))

x = torch.randn(2, 28, 500, device=device)

for name, kwargs in model_configs.items():
    print("\n" + "=" * 55)
    print("MODEL:", name)

    model = build_model(
        name=name,
        in_channels=28,
        seq_len=500,
        n_classes=2,
        **kwargs
    ).to(device)

    model.eval()

    with torch.no_grad():
        y = model(x)

    n_params = sum(p.numel() for p in model.parameters())

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(y.shape))
    print("Parameters:", f"{n_params:,}")
    print("Forward test:", "PASS" if y.shape == (2, 2) else "FAIL")

    assert y.shape == (2, 2), f"Invalid output shape for {name}"

    del model, y

print("\nALL MODEL TESTS COMPLETED.")
