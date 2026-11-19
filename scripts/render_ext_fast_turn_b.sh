#!/usr/bin/env bash
# Replication trajectory: a second outdoor fast_turn from a different part of the street (see docs/SESSION_LOG.md,
# "Step 4.2"). Same code path, turn rate, length, resolution and Blender settings as scripts/render_ext_pack.sh.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
SCENE=bistro_exterior
FBX=data/assets/bistro/extracted/Bistro_v5_2/BistroExterior.fbx
N=150
name=${1:-fast_turn_b}
traj=${2:-fast_turn}
read -r ex ey ez fx fy fz <<< "${3:--34.458248138427734 2.070592164993286 -51.51851272583008 0.7071067690849304 0.0 -0.7071067690849304}"
poses="data/trajectories/${SCENE}_${name}_${N}.json"
raw="data/gbuffers/raw/${SCENE}_${name}_${N}"
out="data/seq/${SCENE}/${name}"
bash scripts/wsl_run.sh python scripts/make_poses.py --trajectory "$traj" \
  --eye "$ex" "$ey" "$ez" --forward "$fx" "$fy" "$fz" --frames "$N" --out "$poses"
if [ ! -f "$raw/meta.json" ]; then
  "$HOME/blender/blender" --background --python scripts/blender_export_gbuffer.py -- \
    --gltf "$FBX" --material-fixup bistro --poses "$poses" --out "$raw" \
    --final-samples 64 --final-first-only --device "${DEV:-CUDA}" 2>&1 \
    | grep -E '^\[(info|warn)\]|Traceback|Error:' | grep -vE 'Not freed|has no Principled|frame [0-9]+ done' || true
fi
test -f "$raw/meta.json" || { echo "render failed: $raw"; exit 1; }
if [ ! -f "$out/meta.json" ]; then
  bash scripts/wsl_run.sh python scripts/export_sequence_pack.py "$raw" "$out"     --scene "$SCENE" --trajectory "$name" --set "convention.depth_far=400.0"
fi
du -sh "$out"
