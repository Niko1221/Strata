#!/bin/bash
# Linux build + test of the SYCL Ling engine (dev loop on the Arc A750 box p1006, also fine on any Linux box with oneAPI DPC++ and an Intel GPU).
#   ltest.py p1006 --wt <worktree> --name NAME -- "bash engine/src/ling32/sycl/tools/l32sy_build.sh"            (build only)
#   jobq.py submit p1006 --name NAME --lock gpu -- "bash ~/t027/w/NAME/engine/src/ling32/sycl/tools/l32sy_build.sh test ling32_kernel_test"
# modes: build (default) | test REGEX  (ctest -R REGEX on the GPU; REGEX like "make_fixture|kernel_test")
# env: L32SY_FIX_PY (python with numpy + zstandard, default ~/l32sy/venv/bin/python), L32SY_TARGETS (default spir64 = JIT), L32SY_JOBS
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
cd "$root" || exit 2
mode=${1:-build}
bld=${L32SY_BLD:-bld}
if [ "$mode" = build ]; then
  cmake -S engine/src/ling32 -B "$bld" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DLING32_SYCL=ON \
        "-DLING32_SYCL_TARGETS=${L32SY_TARGETS:-spir64}" "-DPython3_EXECUTABLE=${L32SY_FIX_PY:-$HOME/l32sy/venv/bin/python}" 2>&1 | tail -3
  cmake --build "$bld" -j "${L32SY_JOBS:-8}" -- -k 0 2>&1 | grep -E "error|FAILED|undefined reference|warning: (variable|unused|implicit)" | cut -c1-300 | head -100
  ls -la "$bld/strata-ling32" 2>&1 | tail -1
else
  export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}
  ctest --test-dir "$bld" -R "${2:-kernel_test}" --output-on-failure 2>&1 | tail -${L32SY_TAIL:-80}
fi
