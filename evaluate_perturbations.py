"""Evaluate saved checkpoints on controlled test-time perturbations without retraining.
Usage: python scripts/evaluate_perturbations.py --config configs/1000hz_q2.json --model fcn_example --tag fcn_1000hz --seeds 0-9
"""
import argparse, os, json
import numpy as np
import pandas as pd
import torch
from src.train import load_config, _loader, evaluate
from src.data import build_arrays
from src.models import build_model
from src.utils import get_device


def parse_seeds(s):
    if '-' in s and ',' not in s:
        a,b=s.split('-'); return list(range(int(a),int(b)+1))
    return [int(x) for x in s.split(',')]

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default='results/perturbation_eval')
    a=ap.parse_args()
    cfg=load_config(a.config, {'model':a.model,'tag':a.tag})
    d=build_arrays(cfg)
    loader=_loader(d['X_test'], d['y_test'], 256, False)
    device=get_device(cfg['device'])
    perturbations=[{'kind':'shuffle_time'}, {'kind':'shuffle_channels'}, {'kind':'drop_channels','k':7}]
    rows=[]
    base=os.path.join(cfg['out_dir'],cfg['exp_name'],cfg['tag'])
    for seed in parse_seeds(a.seeds):
        ck=os.path.join(base,f'seed{seed}_best.pt')
        if not os.path.isfile(ck):
            print(f'SKIP seed {seed}: missing checkpoint {ck}')
            continue
        model=build_model(cfg['model'],d['n_channels'],d['seq_len'],len(d['classes']),**cfg['model_kwargs']).to(device)
        state=torch.load(ck,map_location=device,weights_only=True)
        model.load_state_dict(state)
        model.eval()
        row={'model':cfg['model'],'tag':cfg['tag'],'seed':seed}
        # Fixed seed per seed and perturbation, for reproducibility
        for p in perturbations:
            g=torch.Generator().manual_seed(seed+1000)
            r=evaluate(model,loader,device,p,g)
            name=p['kind']+(str(p['k']) if 'k' in p else '')
            row['acc_'+name]=r['acc']; row['f1_'+name]=r['f1']
        rows.append(row)
        print(row)
    if rows:
        os.makedirs(a.out,exist_ok=True)
        df=pd.DataFrame(rows); df.to_csv(os.path.join(a.out,f'{a.tag}_per_seed.csv'),index=False)
        metrics=[c for c in df.columns if c.startswith('acc_') or c.startswith('f1_')]
        summary=[]
        for c in metrics:
            x=df[c].dropna()
            summary.append({'metric':c,'n':len(x),'mean':x.mean(),'std':x.std(ddof=1) if len(x)>1 else 0})
        pd.DataFrame(summary).to_csv(os.path.join(a.out,f'{a.tag}_summary.csv'),index=False)
        print(pd.DataFrame(summary).to_string(index=False))
