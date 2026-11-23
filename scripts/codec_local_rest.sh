#!/usr/bin/env bash
# Remaining codec jobs on the local 3070 (Kaggle queue stalled). Run via wsl_run.sh.
D=runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec
I=configs/m2_oracle_bistro_int.yaml
E=configs/m2_oracle_bistro_ext.yaml
python scripts/codec_job_e78.py $I --trajectory fast_turn --dec $D
python scripts/codec_job_e9.py $I --trajectory fast_turn --dec $D
python scripts/codec_job_e9.py $I --trajectory static --dec $D
python scripts/codec_job_e9.py $E --trajectory fast_turn_c1 --pack data/seq/bistro_exterior_c1 --dec $D
