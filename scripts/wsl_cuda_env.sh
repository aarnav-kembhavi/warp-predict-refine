# Source me: nvcc 12.1 (from conda env `gs`) for torch 2.5.1+cu121 extensions in env `wpr`.
export CUDA_HOME="$HOME/miniforge3/envs/gs"
export PATH="$HOME/miniforge3/envs/wpr/bin:$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.6"
