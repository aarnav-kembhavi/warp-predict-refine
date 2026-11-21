source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser:$PWD/scripts
GATEA_ROOT=data/rgbx_c1 GATEA_NAME=gate_a_demod_rgbx_c1 python scripts/gate_a_demod.py configs/x_gdec.yaml > runs/_gatea_c1_stdout.txt 2>&1
tail -2 runs/_gatea_c1_stdout.txt | cut -c1-200
