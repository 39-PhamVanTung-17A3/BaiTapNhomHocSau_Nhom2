Q2 SCRIPT IMPORT FIX

Replace the existing scripts/run_q2_length_sweep.py with the file in this ZIP.
It inserts the project root into sys.path before importing src.train.

Keep the model files from the previous Q2_length_sweep_addon.zip:
- src/models/transformer_no_attention.py
- src/models/tcn.py

Then run from the project root:
python scripts/smoke_test_q2.py

If you have not copied smoke_test_q2.py yet, copy it from the previous addon.
