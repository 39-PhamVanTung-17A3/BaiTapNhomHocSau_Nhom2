# Remaining Q2 1000Hz experiments

## Official runs (after smoke tests)
Run each model independently; results are saved in its own tag folder and existing seeds are skipped.

```powershell
python run_seeds.py --config configs/1000hz_lstm.json --model lstm --tag lstm_1000hz --seeds 0-9
python run_seeds.py --config configs/1000hz_transformer.json --model transformer --tag transformer_1000hz --seeds 0-9
```

## Test-time perturbation evaluation (no retraining)
After the model's checkpoints for seeds 0-9 exist:

```powershell
python scripts/evaluate_perturbations.py --config configs/1000hz_q2.json --model fcn_example --tag fcn_1000hz --seeds 0-9
python scripts/evaluate_perturbations.py --config configs/1000hz_lstm.json --model lstm --tag lstm_1000hz --seeds 0-9
python scripts/evaluate_perturbations.py --config configs/1000hz_transformer.json --model transformer --tag transformer_1000hz --seeds 0-9
```

Perturbations are applied to normalized test samples only, without retraining:
- `shuffle_time`: random permutation of time indices within each sample
- `shuffle_channels`: random permutation of channels within each sample
- `drop_channels7`: zero 7 channels within each sample

Outputs: `results/perturbation_eval/<tag>_per_seed.csv` and `<tag>_summary.csv`.

## Aggregation
```powershell
python -m src.aggregate results/Q2_1000hz --ref fcn_1000hz
```

Caution: the 1000Hz dataset's signal provenance and correspondence to the 100Hz FingerMovements dataset have not yet been verified. Do not frame them as a controlled sampling-rate comparison until that is resolved.
