#!/bin/bash
# MODE=build compiles only (no GPU lock needed), MODE=run runs only, unset does both.
# P-9 on p620 (HIP gfx1201): builds iqdot_test (old header, new header via a shim) and iqdot_clean_bench (both), runs the tests, then
# interleaved old/new bench pairs.  Run from the directory that holds engine/ (the p9 work folder); needs the GPU lock for the runs
# (the caller submits it with --lock gpu).  usage: p9_hip_build_run.sh [pairs] [dots to compare]
R=/data/Strata/.venv/lib/python3.12/site-packages/_rocm_sdk_devel; V=/data/Strata/.venv/lib/python3.12/site-packages
export HIP_PLATFORM=amd ROCM_PATH=$R HIP_PATH=$R LD_LIBRARY_PATH=$V/_rocm_sdk_core/lib:$V/_rocm_sdk_libraries_gfx120X_all/lib:$V/_rocm_sdk_devel/lib
BC=$R/amdgcn/bitcode; [ -d "$BC" ] || BC=$R/lib/llvm/amdgcn/bitcode; [ -d "$BC" ] || BC=$R/llvm/amdgcn/bitcode
SP=$PWD/engine/src/split
INC=$PWD/engine/include
mkdir -p p9/shim p9/bin
printf '#include "iqdot_hip_clean.cuh"\n' > p9/shim/iqdot_hip.cuh
build() {   # name source shim(0|1)
  local sh=""
  [ "$3" = "1" ] && sh="-I$PWD/p9/shim"
  nice -n 19 $R/llvm/bin/clang++ -x hip --rocm-path=$R --rocm-device-lib-path=$BC -O3 -DNDEBUG -std=c++17 --offload-arch=gfx1201 -fPIE -fno-caret-diagnostics \
    -DFNX_27B=0 -DFNX_ARCH=1201 -DFNX_HIP=1 -DFNX_HOSTRING=1 -DFNX_NCARD=4 -DGGML_USE_HIP=1 -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
    -include $SP/src/hip/fnx_hip.h -include $INC/strata/hip_compat/cuda_runtime.h \
    $sh -I$SP/src/hip -I$SP/src -I$SP/tools -I$INC/strata/hip_compat -I$INC \
    $2 -o p9/bin/$1 -L$R/lib -lamdhip64 -Wl,-rpath,$R/lib 2>&1 | grep -E "error" -A2 | cut -c1-300 | head -30
  ls -la p9/bin/$1 | cut -c1-120
}
[ "$MODE" = run ] || build test_old $SP/tools/iqdot_test.cu 0
[ "$MODE" = run ] || build test_new $SP/tools/iqdot_test.cu 1
[ "$MODE" = run ] || build bench_old $SP/tools/iqdot_clean_bench.cu 0
[ "$MODE" = run ] || build bench_new $SP/tools/iqdot_clean_bench.cu 1
[ "$MODE" = build ] && exit 0
echo "=== old header"; ./p9/bin/test_old ${2:-1048576}
echo "=== clean header"; ./p9/bin/test_new ${2:-1048576}
PAIRS=${1:-7}
for i in $(seq 1 $PAIRS); do
  if [ $((i % 2)) -eq 1 ]; then
    echo "pair $i old"; ./p9/bin/bench_old 4096 9; echo "pair $i new"; ./p9/bin/bench_new 4096 9
  else
    echo "pair $i new"; ./p9/bin/bench_new 4096 9; echo "pair $i old"; ./p9/bin/bench_old 4096 9
  fi
done
