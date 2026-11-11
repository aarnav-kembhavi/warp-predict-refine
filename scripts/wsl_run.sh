#!/usr/bin/env bash
# Runs a command inside the `wpr` env from the repo root.
# Usage (from Windows): wsl -d Ubuntu -- bash /mnt/c/PROJECTS/PAGPCGVR/scripts/wsl_run.sh python -m pytest
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV="$HOME/miniforge3/envs/wpr"
export PATH="$ENV/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export WPR_MODELS="${WPR_MODELS:-$HOME/wpr_models}"
export PYTHONPATH="$REPO/src:$REPO/third_party/FrameDiffuser${PYTHONPATH:+:$PYTHONPATH}"
# NVRTC shipped as a pip wheel, needed by CuPy RawKernel/RawModule.
NVRTC_DIR="$(ls -d "$ENV"/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib 2>/dev/null || true)"
if [ -n "$NVRTC_DIR" ]; then export LD_LIBRARY_PATH="$NVRTC_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
cd "$REPO"
exec "$@"
