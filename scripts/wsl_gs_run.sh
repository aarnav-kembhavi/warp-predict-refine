#!/bin/bash
# run a command in the local gsplat env (conda env gs)
export PATH=$HOME/miniforge3/envs/gs/bin:/usr/bin:/bin:/usr/lib/wsl/lib
export CUDA_HOME=$HOME/miniforge3/envs/gs
cd "$(dirname "$0")/.." && exec "$@"
