#!/usr/bin/env bash
# Track E queue: from-noise oracle on all three trajectories, then the closed-loop static test.
# Run from the repo root inside WSL:  bash scripts/track_e_queue.sh
# One failing job does not stop the rest. Everything is logged to runs/track_e_queue_<time>.log.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
CFG=configs/gate3_bistro_int.yaml
SLOW=runs/2026-11-12_171239_gate3_bistro_int_slow_forward
FAST=runs/2026-11-12_185406_gate3_bistro_int_fast_turn
STATIC=runs/2026-11-12_193951_gate3_bistro_int_static
LOG=runs/track_e_queue_$(date +%Y%m%d_%H%M%S).log

{
  for GATE in "$STATIC" "$SLOW" "$FAST"; do
    echo "=== track_e_oracle $GATE ==="
    bash scripts/wsl_run.sh python scripts/track_e_oracle.py "$CFG" "$GATE" || echo "FAILED: track_e_oracle $GATE"
  done
  echo "=== static_mode_closed_loop $STATIC ==="
  bash scripts/wsl_run.sh python scripts/static_mode_closed_loop.py "$CFG" "$STATIC" || echo "FAILED: static_mode_closed_loop"
  echo "=== queue done ==="
} 2>&1 | tee "$LOG"
echo "log: $LOG"
