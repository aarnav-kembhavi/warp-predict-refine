source ~/miniforge3/etc/profile.d/conda.sh
conda install -y -n gs -c nvidia/label/cuda-12.1.0 nsight-compute 2>&1 | tail -8
ls ~/miniforge3/envs/gs/bin | grep -i ncu; ls ~/miniforge3/envs/gs | head -20
