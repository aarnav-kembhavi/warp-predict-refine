source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/tests
python scripts/kernel_gate.py > $PWD/runs/_kernel_gate_stdout.txt 2>&1
