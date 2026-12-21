#!/bin/bash
# L32-SY-MLA: compiles the joint_matrix probe cases for a Battlemage target (compile only) and prints which ones crash the offline compiler.  bash jm_probe.sh [target]
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
here=$(cd "$(dirname "$0")" && pwd)
tgt=${1:-intel_gpu_bmg_g31}
for c in 12 13 14; do
  icpx -fsycl -fsycl-targets=$tgt -O3 -DCASE=$c "$here/jm_probe.cpp" -o /tmp/l32_jm_probe_$c > /tmp/l32_jm_probe_$c.txt 2>&1
  echo "case $c rc=$? segv=$(grep -c Segm /tmp/l32_jm_probe_$c.txt) errors=$(grep -c 'error' /tmp/l32_jm_probe_$c.txt)"
done
