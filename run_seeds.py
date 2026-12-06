"""Vi du:
  python run_seeds.py --config configs/base.json --model fcn_example --seeds 0-9
  python run_seeds.py --config configs/base.json --model fcn_example --tag fcn_k3 \
      --override '{"model_kwargs": {"hidden": 32}, "exp_name": "B_receptive"}' --seeds 0-9
  python run_seeds.py --config configs/base.json --source synthetic --epochs 3 --seeds 0-1   # test nhanh
"""
import argparse, json
import numpy as np
from src.train import load_config, run_one


def parse_seeds(s):
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--source")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seq_len", type=int)
    ap.add_argument("--override", default="{}", help="JSON ghi de config")
    a = ap.parse_args()

    ov = json.loads(a.override)
    for k in ("model", "tag", "source", "epochs", "seq_len"):
        if getattr(a, k) is not None:
            ov[k] = getattr(a, k)
    cfg = load_config(a.config, ov)

    accs = []
    for s in parse_seeds(a.seeds):
        r = run_one(cfg, s)
        accs.append(r["test_acc"])
        print(f"seed {s}: val={r['val_acc']:.3f} test_acc={r['test_acc']:.3f} f1={r['test_f1']:.3f} "
              f"params={r['n_params']} t/ep={r['sec_per_epoch']:.2f}s mem={r['peak_mem_mb']:.0f}MB")
    print(f"==> {cfg['tag']}: test acc = {np.mean(accs):.4f} ± {np.std(accs, ddof=1) if len(accs) > 1 else 0:.4f} (n={len(accs)})")
