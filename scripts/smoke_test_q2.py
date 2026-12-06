"""Quick architecture/data-pipeline check; does not replace full experiment."""
import subprocess, sys
cmd=[sys.executable,"scripts/run_q2_length_sweep.py",
     "--lengths","50","--models","transformer,transformer_no_attention,lstm,tcn",
     "--seeds","0","--epochs","2","--patience","2","--out-exp","Q2_smoke_test"]
raise SystemExit(subprocess.call(cmd))
