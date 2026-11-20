#!/bin/bash
# Local gsplat environment (WSL, 3070): python 3.10, torch 2.4.1+cu121, gsplat v1.5.3 (prebuilt wheel), nvcc via conda for fused-ssim.
set -x
CONDA=$HOME/miniforge3/bin/conda
$CONDA create -y -n gs python=3.10 || exit 1
P=$HOME/miniforge3/envs/gs/bin
$CONDA install -y -n gs -c "nvidia/label/cuda-12.1.1" cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-nvtx cuda-cccl || exit 2
$P/pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121 || exit 3
$P/pip install "gsplat==1.5.3+pt24cu121" --index-url https://docs.gsplat.studio/whl/pt24cu121 --extra-index-url https://pypi.org/simple || exit 4
$P/pip install remotezip tyro viser "imageio[ffmpeg]" scikit-learn tensorly piexif "torchmetrics[image]" lpips opencv-python-headless tensorboard pyyaml matplotlib ninja scipy splines "numpy<2" || exit 5
export PATH=$HOME/miniforge3/envs/gs/bin:$PATH CUDA_HOME=$HOME/miniforge3/envs/gs TORCH_CUDA_ARCH_LIST=8.6
$P/pip install --no-build-isolation git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787 git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5 git+https://github.com/harry7557558/fused-bilagrid@90f9788e57d3545e3a033c1038bb9986549632fe || exit 6
echo SETUP_DONE
