#!/usr/bin/env bash
# Render the standard sequence pack (TEAM_PLAN.md Section 5) from Blender and convert it to the
# docs/INTERFACES.md v1 format: one scene, slow forward / fast turn / static, 150 frames each.
#
# Scene: Amazon Lumberyard Bistro interior (CC BY 4.0, docs/ASSETS.md). Fetch it first:
#   bash scripts/wsl_run.sh python scripts/fetch_assets.py bistro
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
SCENE=bistro_interior
FBX=data/assets/bistro/extracted/Bistro_v5_2/BistroInterior.fbx
N=150
DEV="${DEV:-CUDA}"
DEPTH_FAR=400.0   # FDConvention chosen in Phase 0C

# name  trajectory  eye(x y z)  forward(x y z)   -- world frame: glTF, +Y up, metres
SPECS=(
  "slow_forward slow_forward 1.0 1.85 -4.0 1 0 0"
  "fast_turn fast_turn 1.0 1.85 -4.0 1 0 0"
  "static static 5.7 1.85 3.0 0 0 -1"
)
for spec in "${SPECS[@]}"; do
  read -r name traj ex ey ez fx fy fz <<< "$spec"
  poses="data/trajectories/${SCENE}_${name}_${N}.json"
  raw="data/gbuffers/raw/${SCENE}_${name}_${N}"
  out="data/seq/${SCENE}/${name}"
  bash scripts/wsl_run.sh python scripts/make_poses.py --trajectory "$traj" \
    --eye "$ex" "$ey" "$ez" --forward "$fx" "$fy" "$fz" --frames "$N" --out "$poses"
  if [ ! -f "$raw/meta.json" ]; then
    "$HOME/blender/blender" --background --python scripts/blender_export_gbuffer.py -- \
      --gltf "$FBX" --material-fixup bistro --poses "$poses" --out "$raw" \
      --final-samples 64 --final-first-only --device "$DEV" 2>&1 \
      | grep -E '^\[(info|warn)\]|Traceback|Error:' | grep -vE 'Not freed|has no Principled|frame [0-9]+ done' || true
  fi
  test -f "$raw/meta.json" || { echo "render failed: $raw"; exit 1; }
  if [ ! -f "$out/meta.json" ]; then
    bash scripts/wsl_run.sh python scripts/export_sequence_pack.py "$raw" "$out" \
      --scene "$SCENE" --trajectory "$name" --set "convention.depth_far=$DEPTH_FAR"
  fi
done
du -sh "data/seq/${SCENE}" "data/seq/${SCENE}"/*
