#!/usr/bin/env bash
# Overnight 2026-11-12 GPU chain (PROVISIONAL): Gate 3 runs on the three pack trajectories, analysis,
# then the oracle preview with a stride chosen so that it ends before the 09:00 hard stop.
# Every trajectory is attempted at most twice (overnight rule: a step that fails twice is skipped).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
CFG=configs/gate3_bistro_int.yaml
HARD_STOP=$(date -d "09:00" +%s)
DIRS=()
for traj in slow_forward fast_turn static; do
  if [ "$(date +%s)" -ge "$HARD_STOP" ]; then echo "=== hard stop reached, not starting $traj"; break; fi
  for attempt in 1 2; do
    echo "=== gate3 $traj attempt $attempt $(date +%H:%M)"
    resume=""
    last=$(ls -d runs/*_gate3_bistro_int_"$traj" 2>/dev/null | tail -1)
    if [ "$attempt" = 2 ] && [ -n "$last" ]; then resume="--resume $last"; fi
    bash scripts/py.sh scripts/gate3_run.py "$CFG" --trajectory "$traj" $resume && break
    echo "=== gate3 $traj attempt $attempt FAILED $(date +%H:%M)"
  done
  d=$(ls -d runs/*_gate3_bistro_int_"$traj" 2>/dev/null | tail -1)
  [ -n "$d" ] && DIRS+=("$d")
done
echo "=== analysis $(date +%H:%M): ${DIRS[*]}"
bash scripts/py.sh scripts/gate3_analyze.py docs/gate3 "${DIRS[@]}" || echo "=== analysis FAILED"

# Oracle preview: about 9 s per frame (N = 2+4+6+8+10 steps plus 5 fixed costs). Leave 10 min margin.
now=$(date +%s)
budget=$(( HARD_STOP - now - 600 ))
need1=$(( 3 * 149 * 9 ))
if [ "$budget" -le 600 ]; then echo "=== no time left for the oracle preview"; exit 0; fi
stride=1
while [ $(( need1 / stride )) -gt "$budget" ] && [ "$stride" -lt 10 ]; do stride=$(( stride + 1 )); done
echo "=== oracle preview $(date +%H:%M), budget ${budget}s, stride $stride"
bash scripts/py.sh scripts/oracle_preview.py "$CFG" "${DIRS[@]}" --stride "$stride" || echo "=== oracle FAILED"
echo "=== chain done $(date +%H:%M)"
