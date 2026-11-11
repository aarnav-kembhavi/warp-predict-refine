#!/usr/bin/env bash
# Installs Python dependencies into the `wpr` env. Run after setup_miniforge.sh.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/miniforge3/envs/wpr/bin/python"

"$PY" -m pip install --upgrade pip
# FrameDiffuser README asks for the cu121 build.
"$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
"$PY" -m pip install -r "$REPO/requirements.txt"
"$PY" -m pip install -e "$REPO" --no-deps
"$PY" -m pip freeze > "$REPO/requirements.lock.txt"
echo "deps installed"
