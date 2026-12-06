import os, random
import numpy as np


def set_seed(seed: int, deterministic: bool = True):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(pref: str = "auto"):
    import torch
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()


class MemTracker:
    """GPU: peak torch.cuda.max_memory_allocated (chinh xac).
    CPU: RSS cua process qua psutil (chi mang tinh tham khao)."""

    def __init__(self, device):
        self.device = device
        self.kind = "cuda_peak_mb" if device.type == "cuda" else "cpu_rss_mb"
        self._peak_rss = 0.0

    def start(self):
        import torch
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def poll(self):
        if self.device.type == "cpu":
            try:
                import psutil
                self._peak_rss = max(self._peak_rss, psutil.Process().memory_info().rss / 2**20)
            except ImportError:
                pass

    def peak_mb(self) -> float:
        import torch
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
        return self._peak_rss
