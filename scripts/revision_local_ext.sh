#!/usr/bin/env bash
# Local 3070 runs of the revision job for the exterior turns (Kaggle queue for account 3 was blocked). Run via wsl_run.sh.
set -e
D=runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec
C=configs/m2_oracle_bistro_ext.yaml
python scripts/revision_job.py $C --trajectory fast_turn --pack data/seq/bistro_exterior --dec $D
python scripts/revision_job.py $C --trajectory fast_turn_b --pack data/seq/bistro_exterior_ftb --dec $D
python scripts/revision_job.py $C --trajectory fast_turn_c1 --pack data/seq/bistro_exterior_c1 --dec $D
