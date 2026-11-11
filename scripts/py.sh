#!/usr/bin/env bash
# Convenience: run a Python script in the wpr env with library chatter filtered out.
# Usage (from Windows): wsl -d Ubuntu -- bash /mnt/c/PROJECTS/PAGPCGVR/scripts/py.sh scripts/<name>.py args...
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TQDM_DISABLE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
bash "$HERE/wsl_run.sh" python -W ignore "$@" 2>&1 \
  | grep --line-buffered -v -E 'should be kept in float32|were passed to ControlNetModelEx|^\s*$|deprecate\(|load_state_dict|No LoRA keys'
exit "${PIPESTATUS[0]}"
