#!/usr/bin/env bash
# Phase 0B measurement chain: fp16 profile, fp32 profile, seed noise floor, 30 frame viewing run.
# Each step is its own logged run under runs/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
for step in \
  "scripts/profile_baseline.py configs/p0_hillside_sponza_fp16.yaml" \
  "scripts/profile_baseline.py configs/p0_hillside_sponza_fp32.yaml" \
  "scripts/noise_floor.py configs/p0_hillside_sponza_fp16.yaml" \
  "scripts/run_sequence.py configs/p0_hillside_sponza_fp16.yaml --tag gate0"; do
  echo "=== $step  ($(date +%H:%M:%S))"
  bash scripts/py.sh $step | grep -v -E 'No LoRA keys'
  echo "=== exit ${PIPESTATUS[0]}  ($(date +%H:%M:%S))"
done
