# CNN channel-mixing vs independent-channel (BCI Competition II, Data set IV, 1000 Hz, T=500)

10 seed, cung split (split_seed=0), cung config huan luyen. Train lai ca hai tren cung mot may (CPU).
Mo hinh: fcn_example (tron kenh) va cnn_ci (src/models/cnn_ci.py, fusion=concat).

| Chi so | FCN channel-mixing | CNN independent-channel |
|---|---|---|
| So tham so | 29954 | 29964 |
| Test accuracy | 0.683 ± 0.024 | 0.586 ± 0.043 |
| Test macro F1 | 0.680 ± 0.023 | 0.583 ± 0.045 |
| Val accuracy | 0.745 ± 0.022 | 0.645 ± 0.033 |
| Giay / epoch | 0.79 | 14.5 |

Hieu test accuracy (CI - mixing): -0.097, paired bootstrap CI95 [-0.127, -0.067], paired t-test p=0.0002, Wilcoxon p=0.002.

## Nhieu loan tai test (accuracy; * = khac baseline, paired t-test p<0.05, chua hieu chinh da so sanh)

| Nhieu loan | FCN channel-mixing | CNN independent-channel |
|---|---|---|
| baseline | 0.683 | 0.586 |
| shuffle_time | 0.678 | 0.567 |
| shuffle_time_blocks10 | 0.681 | 0.587 |
| reverse_time | 0.681 | 0.584 |
| shuffle_channels | 0.506* | 0.510* |
| drop_channels7 | 0.590* | 0.552 |

Du lieu per-seed: results/Q2_1000hz/{fcn_1000hz_local,cnn_ci_1000hz}/ va results/perturb_1000hz/.
Gioi han: test chi 100 mau; khong tune sieu tham so; muc giam cua cnn_ci nho hon mot phan vi baseline da gan 0.5.
