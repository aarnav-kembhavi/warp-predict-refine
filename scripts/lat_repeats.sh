#!/usr/bin/env bash
# Closeout step 3: >= 5 repeated latency runs (separate processes), group order rotated each repeat. LOCAL RTX 3070, nothing else on the GPU.
cd /mnt/c/PROJECTS/PAGPCGVR
source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser:$PWD/scripts
run() { # tag, args...
  tag=$1; shift
  python scripts/move1_latency.py --tag "_$tag" "$@" > runs/_lat_${tag}_stdout.txt 2>&1
  grep -E "^(B0|k3_ft|full_stack)" runs/_lat_${tag}_stdout.txt | cut -c1-200
}
for r in 1 2 3 4 5; do
  order=(A B C)
  case $r in 2) order=(B C A);; 3) order=(C A B);; 4) order=(A C B);; 5) order=(B A C);; esac
  for g in "${order[@]}"; do
    free=$(powershell.exe -c "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" | tr -d '\r')
    if [ "${free:-9}" -lt 4 ]; then wsl.exe -u root -- bash -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; fi
    case $g in
      A) run rep${r}A --only B0,k3_ft --no-instrumented;;
      B) run rep${r}B --only full_stack;;
      C) run rep${r}C --only full_stack_trt;;
    esac
  done
done
echo ALLDONE
