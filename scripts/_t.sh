source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser:$PWD/scripts
python scripts/unet_diag.py 2>&1 | grep -v -i warn | tail -32
