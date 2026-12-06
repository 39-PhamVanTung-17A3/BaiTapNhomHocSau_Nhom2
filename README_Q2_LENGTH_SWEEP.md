# Q2 — Does attention help as sequence length increases?

## Architectures
- `transformer`: existing temporal patch Transformer with self-attention.
- `transformer_no_attention`: patch embedding + mean pooling + MLP head; no self-attention.
- `lstm`: existing BiLSTM.
- `tcn`: residual causal dilated temporal convolution network.

## Sequence lengths
Default: 50, 100, 200, 500, 1000. The 1000-step input is upsampled/interpolated
from the available 500-step BCI2 signal. It does not create new physiological
information and must be described as interpolation, not a new 1000-sample recording.

## Protocol
Uses the existing `src.data.build_arrays` pipeline, fixed stratified train/validation
split (`split_seed=0`), train-only channel standardization, same test set, same seeds,
and the existing early-stopping/checkpoint logic. Each (model, length) gets a unique
tag so checkpoints/results do not overwrite each other.

## Run
1. Copy `src/models/transformer_no_attention.py` and `src/models/tcn.py` into project `src/models/`.
2. Copy `scripts/run_q2_length_sweep.py` and `scripts/smoke_test_q2.py` into project `scripts/`.
3. Run smoke test:
   `python scripts/smoke_test_q2.py`
4. If all four models complete and produce `results/Q2_smoke_test/q2_length_sweep_per_seed.csv`,
   run the full experiment:
   `python scripts/run_q2_length_sweep.py --lengths 50,100,200,500,1000 --seeds 0-9`

## Important interpretation
The experiment compares sequence length after resampling a fixed source recording.
Downsampling uses anti-alias filtering via `resample_poly`; upsampling is interpolation.
Report runtime/memory as measured on the same machine/device. CUDA peak memory and
CPU RSS may have different meanings depending on the existing MemTracker implementation.
Do not claim a benefit from attention solely from accuracy: consider the length-wise
accuracy/F1 trend and computational cost.
