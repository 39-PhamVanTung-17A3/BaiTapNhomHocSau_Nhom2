"""Test-only perturbation evaluation for trained 1000Hz models. No retraining."""
import argparse, os, json, time, sys
# Ensure project root is on sys.path when invoked as `python scripts/script.py` on Windows.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
from src.train import load_config
from src.data import build_arrays
from src.models import build_model

PERTS = ['baseline','shuffle_time','reverse_time','shuffle_time_blocks10','shuffle_channels','drop_channels7']
# Kiem tra gia thuyet "dao thoi gian gay hai vi doan cuoi (giau thong tin) bi dua len dau":
# chi tac dong len 400 buoc dau, giu nguyen 100 buoc cuoi; hoac xoa (dat ve 0) 400 buoc dau.
EXTRA = ['reverse_first400','shuffle_first400','zero_first400','zero_last100']

def perturb(x, kind, seed):
    # x: B,C,T, normalized data. Reproducible per batch/seed.
    B,C,T=x.shape
    if kind=='baseline': return x
    g=torch.Generator(device='cpu').manual_seed(seed)
    if kind=='shuffle_time':
        idx=torch.stack([torch.randperm(T,generator=g) for _ in range(B)]).to(x.device)
        return torch.gather(x,2,idx[:,None,:].expand(B,C,T))
    if kind=='reverse_time': return x.flip(-1)
    if kind=='shuffle_time_blocks10':
        n_blocks=10
        # block permutation; pad only if T not divisible (this dataset's T=500 is divisible)
        if T % n_blocks: raise ValueError(f'T={T} not divisible by {n_blocks}')
        block=T//n_blocks
        idx=torch.stack([torch.randperm(n_blocks,generator=g) for _ in range(B)]).to(x.device)
        idx=(idx[:,:,None]*block+torch.arange(block,device=x.device)[None,None,:]).reshape(B,T)
        return torch.gather(x,2,idx[:,None,:].expand(B,C,T))
    if kind in ('reverse_first400','shuffle_first400','zero_first400','zero_last100'):
        K=T-100
        x=x.clone()
        if kind=='reverse_first400': x[:,:,:K]=x[:,:,:K].flip(-1)
        elif kind=='shuffle_first400':
            idx=torch.stack([torch.randperm(K,generator=g) for _ in range(B)]).to(x.device)
            x[:,:,:K]=torch.gather(x[:,:,:K],2,idx[:,None,:].expand(B,C,K))
        elif kind=='zero_first400': x[:,:,:K]=0
        else: x[:,:,K:]=0
        return x
    if kind=='shuffle_channels':
        idx=torch.stack([torch.randperm(C,generator=g) for _ in range(B)]).to(x.device)
        return torch.gather(x,1,idx[:,:,None].expand(B,C,T))
    if kind=='drop_channels7':
        mask=torch.ones(B,C)
        for b in range(B): mask[b,torch.randperm(C,generator=g)[:min(7,C)]]=0
        return x*mask.to(x.device)[:,:,None]
    raise ValueError(kind)

@torch.no_grad()
def eval_model(model, X, y, device, kind, seed, batch=128):
    model.eval(); preds=[]; probs=[]
    for start in range(0,len(y),batch):
        xb=torch.from_numpy(X[start:start+batch]).to(device)
        xb=perturb(xb,kind,seed+start)
        logits=model(xb).float().cpu()
        preds.extend(logits.argmax(1).numpy().tolist())
        probs.extend(logits.softmax(1).numpy().tolist())
    return accuracy_score(y,preds), f1_score(y,preds,average='macro'), np.asarray(preds), np.asarray(probs)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--tag',required=True)
    ap.add_argument('--seeds',default='0-9')
    ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--out',default='results/perturb_1000hz')
    ap.add_argument('--model_dir',default=None,help='thu muc chua seed{n}_best.pt (mac dinh: out_dir/exp_name/tag)')
    ap.add_argument('--extra',action='store_true',help='them cac phep nhieu loan trong EXTRA')
    args=ap.parse_args()
    if '-' in args.seeds:
        a,b=map(int,args.seeds.split('-',1)); seeds=range(a,b+1)
    else: seeds=[int(s) for s in args.seeds.split(',')]
    cfg=load_config(args.config, {'model':args.model,'tag':args.tag})
    d=build_arrays(cfg); device=torch.device('cuda' if cfg.get('device','auto')=='cuda' and torch.cuda.is_available() else ('cuda' if cfg.get('device','auto')=='auto' and torch.cuda.is_available() else 'cpu'))
    results=[]
    model_dir=args.model_dir or os.path.join(cfg['out_dir'],cfg['exp_name'],args.tag)
    perts=PERTS+(EXTRA if args.extra else [])
    for seed in seeds:
        ckpt=os.path.join(model_dir,f'seed{seed}_best.pt')
        if not os.path.exists(ckpt): raise FileNotFoundError(ckpt)
        model=build_model(args.model,d['n_channels'],d['seq_len'],len(d['classes']),**cfg.get('model_kwargs',{})).to(device)
        state=torch.load(ckpt,map_location=device,weights_only=True)
        model.load_state_dict(state)
        for kind in perts:
            acc,f1,pred,prob=eval_model(model,d['X_test'],d['y_test'],device,kind,seed*10000+123)
            results.append(dict(model=args.model,tag=args.tag,seed=seed,perturbation=kind,accuracy=float(acc),macro_f1=float(f1)))
            print(f'{args.tag} seed{seed} {kind}: acc={acc:.4f} f1={f1:.4f}')
        del model
    os.makedirs(args.out,exist_ok=True)
    import pandas as pd
    df=pd.DataFrame(results)
    raw=os.path.join(args.out,f'{args.tag}_per_seed.csv'); df.to_csv(raw,index=False)
    summary=df.groupby(['model','perturbation']).agg(acc_mean=('accuracy','mean'),acc_sd=('accuracy','std'),f1_mean=('macro_f1','mean'),f1_sd=('macro_f1','std'),n=('seed','count')).reset_index()
    summary.to_csv(os.path.join(args.out,f'{args.tag}_summary.csv'),index=False)
    print('\nSUMMARY\n',summary.to_string(index=False))
if __name__=='__main__': main()
