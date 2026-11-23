#!/usr/bin/env bash
set -e
D=runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec
python scripts/codec_job_e78.py configs/m2_oracle_bistro_int.yaml --trajectory slow_forward --dec $D
python scripts/codec_job_e78.py configs/m2_oracle_bistro_int.yaml --trajectory fast_turn --dec $D
