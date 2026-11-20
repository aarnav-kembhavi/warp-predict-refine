source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser
python scripts/unet_accel.py configs/m2_speed.yaml --variants eager,eager_fused,compile_default_fused,compile_ro_fused_cl,compile_mat_fused > runs/_unet_accel2_stdout.txt 2>&1
