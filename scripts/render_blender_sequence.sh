#!/usr/bin/env bash
# Phase 0C: render a raw G-buffer sequence of Sponza with Blender.
# Usage: render_blender_sequence.sh <name> <trajectory> <frames> <eye x y z> <forward x y z> [device]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
NAME="$1"; TRAJ="$2"; FRAMES="$3"
EYE=("$4" "$5" "$6"); FWD=("$7" "$8" "$9"); DEV="${10:-CUDA}"
POSES="data/trajectories/$NAME.json"
OUT="data/gbuffers/raw/$NAME"

bash scripts/wsl_run.sh python scripts/make_poses.py --trajectory "$TRAJ" \
  --eye "${EYE[@]}" --forward "${FWD[@]}" --frames "$FRAMES" --out "$POSES"
"$HOME/blender/blender" --background --python scripts/blender_export_gbuffer.py -- \
  --gltf data/assets/Sponza/glTF/Sponza.gltf --poses "$POSES" --out "$OUT" \
  --final-samples 64 --device "$DEV" 2>&1 | grep -E '^\[(info|warn)\]|Traceback|Error:' | grep -v 'Not freed' || true
ls "$OUT" | wc -l
