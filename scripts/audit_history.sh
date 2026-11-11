#!/usr/bin/env bash
# Audit the full git history before making the repo public.
# Prints: every path ever committed (with largest blob size), large blobs, binary/asset/weight files,
# and matches for secrets, personal paths, usernames and email addresses in any committed version.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"

echo "== commits"
git log --all --format='%h %an <%ae> | %cn <%ce> | %s'

echo; echo "== every path ever committed, with largest blob size (bytes)"
git rev-list --objects --all \
  | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
  | awk '$1=="blob"{ if ($3>max[$4]) max[$4]=$3 } END{ for (p in max) printf "%10d  %s\n", max[p], p }' \
  | sort -k2

echo; echo "== blobs over 500 kB"
git rev-list --objects --all \
  | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
  | awk '$1=="blob" && $3>500000 {print $3, $4}'

echo; echo "== asset / weight / data / binary file types in history"
git rev-list --objects --all | awk 'NF>1{print $2}' | sort -u \
  | grep -iE '\.(png|jpg|jpeg|exr|gltf|glb|bin|fbx|obj|usd|zip|safetensors|ckpt|pt|pth|npy|npz|mp4)$' || echo "(none)"

echo; echo "== submodule pointers"
git ls-tree -r HEAD | awk '$2=="commit"'

grep_hist() {
  # $1 label, $2 extended regex. Searches every committed version of every file.
  echo; echo "== $1"
  local hits
  hits=$(git grep -I -n -i -E "$2" $(git rev-list --all) -- . ':!third_party' 2>/dev/null \
    | sed -E 's/^[0-9a-f]{40}:/  /' | sort -u)
  if [ -n "$hits" ]; then echo "$hits"; else echo "(none)"; fi
}
grep_hist "token / key patterns" '(gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY|api[_-]?key|secret|password|bearer)'
grep_hist "email addresses" '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
grep_hist "personal paths / usernames" '(/home/[a-z]|C:\\Users|C:/Users|/mnt/c/Users|kembh|aarnav)'
grep_hist "machine specific temp paths" '(AppData|scratchpad|claude\\\\|/tmp/)'
