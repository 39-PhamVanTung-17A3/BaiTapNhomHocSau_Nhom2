"""Chay 1 lan train/eval (1 model, 1 seed) theo cung mot quy trinh cho moi mo hinh."""
import copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

from .data import build_arrays
from .models import build_model
from .perturb import apply_perturbation, perturb_name
from .utils import MemTracker, count_params, get_device, set_seed, sync

DEFAULTS = dict(
    exp_name="baseline", source="aeon", data_dir=None,
    bci=dict(train_mat=None, test_mat=None, test_labels=None),
    seq_len=None, val_ratio=0.2, split_seed=0, n_folds=0, fold=0,
    batch_size=32, epochs=100, patience=20, lr=1e-3, weight_decay=1e-2,
    label_smoothing=0.0, grad_clip=1.0, scheduler="cosine", device="auto",
    out_dir="results", model="fcn_example", tag=None, model_kwargs={}, perturbations=[],
)


def load_config(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    cfg["tag"] = cfg["tag"] or cfg["model"]
    return cfg


def _loader(X, y, bs, shuffle, g=None):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, generator=g, drop_last=False)


@torch.no_grad()
def evaluate(model, loader, device, perturb=None, g=None):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        x = x.to(device)
        if perturb is not None:
            x = apply_perturbation(x, perturb, g)
        logits.append(model(x).float().cpu())
        ys.append(y)
    logits, y = torch.cat(logits), torch.cat(ys)
    pred = logits.argmax(1)
    return dict(
        loss=F.cross_entropy(logits, y).item(),
        acc=(pred == y).float().mean().item(),
        f1=float(f1_score(y.numpy(), pred.numpy(), average="macro")),
        pred=pred.numpy(), prob=logits.softmax(1).numpy(), y=y.numpy(),
    )


def run_one(cfg, seed, save=True, verbose=True):
    out_dir = os.path.join(cfg["out_dir"], cfg["exp_name"], cfg["tag"])
    json_path = os.path.join(out_dir, f"seed{seed}.json")
    if save and os.path.exists(json_path):  # chay lai se bo qua (resume)
        with open(json_path, encoding="utf-8") as f:
            return json.load(f)

    set_seed(seed)
    device = get_device(cfg["device"])
    mem = MemTracker(device)
    mem.start()

    d = build_arrays(cfg)
    g = torch.Generator().manual_seed(seed)
    tr_loader = _loader(d["X_train"], d["y_train"], cfg["batch_size"], True, g)
    va_loader = _loader(d["X_val"], d["y_val"], 256, False)
    te_loader = _loader(d["X_test"], d["y_test"], 256, False)

    model = build_model(cfg["model"], d["n_channels"], d["seq_len"], len(d["classes"]),
                        **cfg["model_kwargs"]).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
             if cfg["scheduler"] == "cosine" else None)

    best, best_state, best_epoch, bad = (-1.0, 1e9), None, 0, 0
    epoch_times, epochs_run = [], 0
    for ep in range(1, cfg["epochs"] + 1):
        sync(device)
        t0 = time.perf_counter()
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y, label_smoothing=cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
        if sched:
            sched.step()
        sync(device)
        epoch_times.append(time.perf_counter() - t0)
        mem.poll()
        epochs_run = ep

        v = evaluate(model, va_loader, device)
        score = (v["acc"], -v["loss"])           # chon epoch theo val acc, hoa thi val loss thap hon
        if score > (best[0], -best[1]):
            best, best_epoch, bad = (v["acc"], v["loss"]), ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
        if verbose and ep % 10 == 0:
            print(f"  [{cfg['tag']} s{seed}] ep{ep} val_acc={v['acc']:.3f} best={best[0]:.3f}@{best_epoch}")

    model.load_state_dict(best_state)             # test CHI duoc dung 1 lan, voi epoch tot nhat tren val
    sync(device)
    t0 = time.perf_counter()
    te = evaluate(model, te_loader, device)
    sync(device)
    infer_ms = (time.perf_counter() - t0) * 1000 / len(d["y_test"])

    res = dict(
        exp_name=cfg["exp_name"],
        tag=cfg["tag"],
        model=cfg["model"],
        seed=seed,

        # Thong tin moi truong chay
        device=str(device),
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        gpu_name=(
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),

        # Thong tin mo hinh
        seq_len=d["seq_len"],
        n_params=n_params,
        best_epoch=best_epoch,
        epochs_run=epochs_run,

        # Ket qua danh gia
        val_acc=best[0],
        test_acc=te["acc"],
        test_f1=te["f1"],
        test_loss=te["loss"],

        # Thoi gian va bo nho
        train_time_s=float(sum(epoch_times)),
        sec_per_epoch=float(np.mean(epoch_times)),
        infer_ms_per_sample=infer_ms,
        peak_mem_mb=mem.peak_mb(),
        mem_kind=mem.kind,
    )
    for p in cfg["perturbations"]:
        pg = torch.Generator().manual_seed(seed)
        res[f"test_acc__{perturb_name(p)}"] = evaluate(model, te_loader, device, p, pg)["acc"]

    if save:
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, f"seed{seed}_preds.npz"),
                            y_true=te["y"], y_pred=te["pred"], prob=te["prob"])
        torch.save(best_state, os.path.join(out_dir, f"seed{seed}_best.pt"))
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    return res
