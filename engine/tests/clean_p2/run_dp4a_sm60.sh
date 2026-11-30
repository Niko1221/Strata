#!/bin/bash
# P-1: the clean dp4a header against the sm_60 checks (run on a Pascal box with CUDA 12, from the directory that holds engine/ and terminal/).
#   p1/new = dp4a_clean.hpp installed as strata/kernels/dp4a.hpp;  p1/old = the current dp4a.hpp (a compiled black box, only copied).
set -e
export PATH=/usr/local/cuda/bin:$PATH
mkdir -p p1/new/strata/kernels p1/old/strata/kernels
cp engine/include/strata/kernels/dp4a_clean.hpp p1/new/strata/kernels/dp4a.hpp
cp engine/include/strata/kernels/dp4a.hpp p1/old/strata/kernels/dp4a.hpp
for v in old new; do
  nvcc -O3 -arch=sm_60 -Ip1/$v terminal/tools/sm60_dp4a_check.cu -o p1/check_$v
  nvcc -O3 -arch=sm_60 -Ip1/$v terminal/tools/sm60_dp4a_alias_check.cu -o p1/alias_$v
done
for i in 1 2 3 4 5 6; do
  for v in old new; do
    echo "== $v run $i"
    ./p1/check_$v | grep -E "mismatch|speedup"
  done
done
for v in old new; do echo "== alias $v"; ./p1/alias_$v; done
for a in sm_61 sm_70 sm_86; do
  nvcc -O3 -arch=$a -Ip1/new -c terminal/tools/sm60_dp4a_check.cu -o p1/chk_$a.o && echo "compile $a ok"
done
