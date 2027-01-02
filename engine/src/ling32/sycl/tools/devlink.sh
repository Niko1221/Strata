#!/bin/bash
# L32-SY-MLA: bash engine/src/ling32/sycl/tools/devlink.sh  - configures a bmg_g31-only build dir, compiles only the mla_exp object, then runs the AOT device link of that one object (fast IGC crash check, seconds instead of minutes)
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
cd "$(cd "$(dirname "$0")/../../../../.." && pwd)" || exit 2
bld=bld_dl
cmake -S engine/src/ling32 -B $bld -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DLING32_SYCL=ON -DLING32_SYCL_TARGETS=intel_gpu_bmg_g31 -DPython3_EXECUTABLE=$HOME/l32sy/venv/bin/python 2>&1 | tail -1
ninja -C $bld CMakeFiles/ling32_gpu.dir/sycl/ling32_sy_k_mla_exp.cpp.o 2>&1 | grep -E "error|FAILED" | cut -c1-300 | head -20
cd $bld
icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-link CMakeFiles/ling32_gpu.dir/sycl/ling32_sy_k_mla_exp.cpp.o -o /tmp/l32_mlaexp_devlink.o > /tmp/l32_mlaexp_dl.txt 2>&1
echo "devlink rc=$?"
grep -nE 'warning|rror|Segm|Retry' /tmp/l32_mlaexp_dl.txt | sed -e 's/strata::ling32::gpu::(anonymous namespace):://g' | cut -c1-400 | head -20
