"""Registry mo hinh. Moi ban chi can tha 1 file .py vao thu muc nay, dung @register("ten").
Hop dong (bat buoc, de moi mo hinh cam vao pipeline chung):
    __init__(self, in_channels, seq_len, n_classes, **kwargs)
    forward(x): x co shape (B, C, T)  ->  logits (B, n_classes)
"""
import importlib
import pkgutil

MODELS = {}


def register(name):
    def deco(cls):
        MODELS[name] = cls
        return cls
    return deco


def build_model(name, in_channels, seq_len, n_classes, **kwargs):
    if name not in MODELS:
        raise KeyError(f"Chua co model '{name}'. Da dang ky: {sorted(MODELS)}")
    return MODELS[name](in_channels=in_channels, seq_len=seq_len, n_classes=n_classes, **kwargs)


for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")
