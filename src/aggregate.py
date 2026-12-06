"""Gop ket qua: python -m src.aggregate results/A_baseline --ref fcn_example"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats


def load_results(root):
    rows = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(root, "**", "seed*.json"), recursive=True)]
    return pd.DataFrame(rows)


def fmt(x, nd=4):
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{nd}f}"


def summarize(df):
    rows = []
    for (tag, L), g in df.groupby(["tag", "seq_len"]):
        r = dict(tag=tag, seq_len=L, n_seeds=len(g), acc=fmt(g.test_acc), f1=fmt(g.test_f1),
                 params=int(g.n_params.iloc[0]), sec_per_epoch=f"{g.sec_per_epoch.mean():.3f}",
                 infer_ms=f"{g.infer_ms_per_sample.mean():.3f}", peak_mem_mb=f"{g.peak_mem_mb.mean():.0f}")
        for c in [c for c in g.columns if c.startswith("test_acc__")]:
            r[c.replace("test_acc__", "acc_")] = fmt(g[c])
        rows.append(r)
    return pd.DataFrame(rows)


def compare(df, ref):
    """Welch t-test + Mann-Whitney so voi mo hinh ref (cung seq_len). Luu y: n nho -> than trong."""
    out = []
    for L, g in df.groupby("seq_len"):
        a = g[g.tag == ref].test_acc.values
        if len(a) < 2:
            continue
        for tag, h in g.groupby("tag"):
            if tag == ref:
                continue
            b = h.test_acc.values
            out.append(dict(seq_len=L, model=tag, ref=ref, diff_mean=b.mean() - a.mean(),
                            welch_p=stats.ttest_ind(b, a, equal_var=False).pvalue,
                            mwu_p=stats.mannwhitneyu(b, a).pvalue))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--ref")
    a = ap.parse_args()
    df = load_results(a.root)
    s = summarize(df)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(s.to_string(index=False))
    s.to_csv(os.path.join(a.root, "summary.csv"), index=False)
    if a.ref:
        c = compare(df, a.ref)
        print(c.to_string(index=False))
        c.to_csv(os.path.join(a.root, "significance.csv"), index=False)
