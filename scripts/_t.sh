source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src
python scripts/mem_peak.py
nvidia-smi --query-gpu=name,clocks.max.memory,clocks.max.sm --format=csv
