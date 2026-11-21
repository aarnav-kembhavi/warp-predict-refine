source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser:$PWD/scripts
python scripts/move1_latency.py --only full_stack_trt --tag _trttest > runs/_trt3_stdout.txt 2>&1
