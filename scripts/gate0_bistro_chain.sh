#!/usr/bin/env bash
# Gate 0 Part 3 on the replacement assets (PROVISIONAL, overnight 2026-11-12):
#  1. render 30 frames of Bistro exterior (street view picked by scripts/blender_pick_views.py)
#  2. 0C depth scale sweep, Bistro interior (Hillside) and exterior (DowntownWest)
#  3. 30 frame viewing runs on both, and the regenerated docs/img/gate0_frames.png
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
RAW=data/gbuffers/raw/bistro_exterior_slow_forward_30
if [ ! -f "$RAW/meta.json" ]; then
  bash scripts/wsl_run.sh python scripts/make_poses.py --trajectory slow_forward \
    --eye -18.46 2.07 4.48 --forward 0.92 0.0 0.38 --frames 30 --out data/trajectories/bistro_exterior_slow_forward_30.json
  "$HOME/blender/blender" --background --python scripts/blender_export_gbuffer.py -- \
    --gltf data/assets/bistro/extracted/Bistro_v5_2/BistroExterior.fbx --material-fixup bistro \
    --poses data/trajectories/bistro_exterior_slow_forward_30.json --out "$RAW" \
    --final-samples 64 --final-first-only --device CUDA 2>&1 | grep -E '^\[info\] (bistro|wrote)|Traceback|Error:' | grep -v 'Not freed'
fi
echo "=== sweep interior"; bash scripts/py.sh scripts/perturb_conventions.py configs/p0c_bistro_int.yaml
echo "=== sweep exterior"; bash scripts/py.sh scripts/perturb_conventions.py configs/p0c_bistro_ext.yaml
echo "=== viewing interior"; bash scripts/py.sh scripts/run_sequence.py configs/p0_hillside_bistro_int.yaml --tag gate0
echo "=== viewing exterior"; bash scripts/py.sh scripts/run_sequence.py configs/p0_downtownwest_bistro_ext.yaml --tag gate0
INT=$(ls -d runs/*_p0_hillside_bistro_int_gate0 | tail -1)
EXT=$(ls -d runs/*_p0_downtownwest_bistro_ext_gate0 | tail -1)
echo "=== sheet from $INT $EXT"
bash scripts/py.sh scripts/gate0_sheet.py docs/img/gate0_frames.png "$INT" "$EXT"
echo "=== done $(date +%H:%M)"
