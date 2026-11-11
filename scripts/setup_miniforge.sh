#!/usr/bin/env bash
# Installs Miniforge into ~/miniforge3 (no sudo) and creates the bare `wpr` env.
# Run inside WSL2 Ubuntu 22.04. Idempotent.
set -euo pipefail

PREFIX="$HOME/miniforge3"
if [ ! -x "$PREFIX/bin/conda" ]; then
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/miniforge.sh" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash "$tmp/miniforge.sh" -b -p "$PREFIX"
  rm -rf "$tmp"
fi

if [ ! -d "$PREFIX/envs/wpr" ]; then
  "$PREFIX/bin/conda" create -y -n wpr python=3.10 pip
fi

"$PREFIX/envs/wpr/bin/python" --version
echo "miniforge + wpr env ready"
