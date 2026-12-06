# Q2 1000Hz LSTM and Transformer add-on

Copy/merge these additions into the project root. Do not replace existing pipeline files.

- `src/models/lstm.py`: bidirectional LSTM classifier
- `src/models/transformer.py`: compact Transformer encoder using 10-sample temporal patches (500 samples -> about 50 tokens)
- `configs/1000hz_lstm.json`
- `configs/1000hz_transformer.json`

Run shape/registration checks first:

```powershell
python -c "import torch; from src.models import build_model,MODELS; x=torch.randn(4,28,500); print(sorted(MODELS)); [print(n,build_model(n,28,500,2)(x).shape) for n in ['lstm','transformer']]"
```

Then run smoke tests (3 epochs, CPU):

```powershell
python -c "from src.train import load_config,run_one; cfg=load_config('configs/1000hz_lstm.json',{'tag':'smoke_lstm','out_dir':'results_smoke','epochs':3,'patience':3,'batch_size':16,'device':'cpu'}); print(run_one(cfg,0,save=False,verbose=True))"
python -c "from src.train import load_config,run_one; cfg=load_config('configs/1000hz_transformer.json',{'tag':'smoke_transformer','out_dir':'results_smoke','epochs':3,'patience':3,'batch_size':16,'device':'cpu'}); print(run_one(cfg,0,save=False,verbose=True))"
```

Only after both smoke tests succeed, run each model for 10 seeds:

```powershell
python run_seeds.py --config configs/1000hz_lstm.json --model lstm --tag lstm_1000hz --seeds 0-9
python run_seeds.py --config configs/1000hz_transformer.json --model transformer --tag transformer_1000hz --seeds 0-9
```

This is an exploratory 1000Hz benchmark branch. Do not claim a controlled comparison of 100Hz vs 1000Hz until signal provenance and preprocessing correspondence are verified.
