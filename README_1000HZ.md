# FingerMovements 1000 Hz — Q2 pipeline

Run all commands from project root (`btl_ch5/btl_ch5`).

## 1. Audit / EDA

```powershell
python scripts/audit_1000hz.py
```
Outputs in `results/data_audit_1000hz/`: JSON summary, per-channel statistics CSV and figures.

## 2. Verify loader and preprocessing

```powershell
python scripts/verify_1000hz_pipeline.py
```
The verification checks shapes, finite values, stratified split, scaler fit on training split only, and normalized train-channel statistics.

## 3. Quick pipeline smoke test (1 seed, 3 epochs)

```powershell
python run_seeds.py --config configs/1000hz_q2.json --model fcn_example --tag smoke_1000hz --seeds 0 --epochs 3 --override "{`"out_dir`":`"results_smoke`",`"patience`":3}"
```

## 4. Baseline run (10 seeds)

```powershell
python run_seeds.py --config configs/1000hz_q2.json --model fcn_example --tag fcn_1000hz --seeds 0-9
```

This is a **pipeline smoke/baseline run**, not a completed Q2 comparison. For Q2, compare models under the same split and preprocessing, report multiple seeds, and do not attribute differences to sequence length alone until dataset/preprocessing comparability is established.

## Notes
- The MAT file is loaded for both train and test arrays; test labels come from `labels_data_set_iv.txt`.
- `seq_len: null` retains the native 500 timesteps.
- Standardization is fitted on the train subset after the fixed stratified validation split, then applied to validation and test.
- The current source correspondence between 1000 Hz and 100 Hz has not been established by the earlier correlation diagnostic.
