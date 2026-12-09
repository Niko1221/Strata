#!/bin/bash
# l32sy_vis.sh: build and run the SYCL picture encoder test (ling32_vision_gpu_test) on a Linux box with oneAPI DPC++ and an Intel GPU (the A750 box p1006).
#   python phaseA-tests/ling32/sycl/tools/l32sy_push.py <worktree> NAME --lock none -- "bash engine/src/ling32/sycl/tools/l32sy_vis.sh build"
#   python phaseA-tests/ling32/sycl/tools/l32sy_push.py <worktree> NAME --lock gpu  -- "bash engine/src/ling32/sycl/tools/l32sy_vis.sh run [test args]"
# env: L32SY_VISDATA (default ~/l32sy-vis: models/Ling-3.2-Air-Vision.strata, data/golden, data/images), L32SY_TARGETS (default spir64 = JIT), L32SY_JOBS
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
cd "$root" || exit 2
mode=${1:-build}
bld=${L32SY_BLD:-bld}
data=${L32SY_VISDATA:-$HOME/l32sy-vis}
if [ "$mode" = build ]; then
  cmake -S engine/src/ling32 -B "$bld" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DLING32_SYCL=ON \
        "-DLING32_SYCL_TARGETS=${L32SY_TARGETS:-spir64}" "-DPython3_EXECUTABLE=${L32SY_FIX_PY:-$HOME/l32sy/venv/bin/python}" 2>&1 | tail -3
  cmake --build "$bld" -j "${L32SY_JOBS:-8}" --target ling32_vision_gpu_test -- -k 0 2>&1 | grep -E "error|FAILED|undefined reference|warning: (variable|unused|implicit)" | cut -c1-300 | head -100
  ls -la "$bld/ling32_vision_gpu_test" 2>&1 | tail -1
else
  shift
  export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}
  stdbuf -oL "$bld/ling32_vision_gpu_test" "$data/models/Ling-3.2-Air-Vision.strata" "$data/data/golden" "$data/data/images" "$@" 2>&1
fi
