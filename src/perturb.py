"""Nhieu loan tai thoi diem TEST (khong train lai) cho thi nghiem B va C.
x: tensor (B, C, T). Du lieu da chuan hoa nen 0 = muc trung binh cua kenh."""
import torch


def shuffle_time(x, g):
    B, C, T = x.shape
    idx = torch.stack([torch.randperm(T, generator=g) for _ in range(B)]).to(x.device)
    return torch.gather(x, 2, idx[:, None, :].expand(B, C, T))


def shuffle_channels(x, g):
    B, C, T = x.shape
    idx = torch.stack([torch.randperm(C, generator=g) for _ in range(B)]).to(x.device)
    return torch.gather(x, 1, idx[:, :, None].expand(B, C, T))


def drop_channels(x, g, k=7):
    B, C, T = x.shape
    mask = torch.ones(B, C)
    for b in range(B):
        mask[b, torch.randperm(C, generator=g)[:k]] = 0.0
    return x * mask.to(x.device)[:, :, None]


def perturb_name(p):
    return p["kind"] + (str(p["k"]) if "k" in p else "")


def apply_perturbation(x, p, g):
    kind = p["kind"]
    if kind == "shuffle_time":
        return shuffle_time(x, g)
    if kind == "shuffle_channels":
        return shuffle_channels(x, g)
    if kind == "drop_channels":
        return drop_channels(x, g, p.get("k", 7))
    raise ValueError(f"perturbation khong ho tro: {kind}")
