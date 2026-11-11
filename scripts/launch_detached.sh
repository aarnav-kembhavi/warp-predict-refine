#!/usr/bin/env bash
# Launch a repo script detached from the calling terminal, logging to ~/wpr_logs/<name>.log.
# Usage: launch_detached.sh <name> <script> [args...]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
name="$1"; shift
mkdir -p "$HOME/wpr_logs"
cd "$REPO"
setsid nohup bash "$@" > "$HOME/wpr_logs/$name.log" 2>&1 < /dev/null &
echo "launched pid $! -> ~/wpr_logs/$name.log"
