"""Kiem tra file 1000 Hz. Chay: python check_1000hz.py
Can trong thu muc data/: sp1s_aa_1000Hz.mat, labels_data_set_iv.txt, FingerMovements_TRAIN.ts, FingerMovements_TEST.ts"""
import numpy as np
from scipy.io import loadmat
from src.data import load_bci2_1000hz, _parse_ts, sanity_check_against_100hz

MAT = "data/sp1s_aa_1000Hz.mat"
LAB = "data/labels_data_set_iv.txt"

d = loadmat(MAT)
print("Cac bien trong .mat:", {k: getattr(v, "shape", None) for k, v in d.items() if not k.startswith("__")})

a, ya, b, yb = load_bci2_1000hz(MAT, MAT, LAB)
print("\nSau khi doc: train", a.shape, " test", b.shape, "(ky vong (316,28,500) va (100,28,500))")

x, y = _parse_ts("data/FingerMovements_TRAIN.ts")
xt, yt = _parse_ts("data/FingerMovements_TEST.ts")
print("\nTuong quan voi ban 100 Hz (trung binh, trung vi):")
print("  train:", sanity_check_against_100hz(a, x))
print("  test :", sanity_check_against_100hz(b, xt))
print("\nTi le nhan khop ban 100 Hz:")
print("  train:", float((ya == y).mean()), " test:", float((yb == yt).mean()))
