#!/bin/bash
# L32-SY-MLA: bash engine/src/ling32/sycl/tools/devlink2.sh "<extra -D flags>" [target, default intel_gpu_bmg_g31]
# compiles only ling32_sy_k_mla_exp.cpp with the given defines (the flags of the CMake build dir bld_dl, made by devlink.sh) and runs the AOT device link of that object: a seconds-long crash check of IGC / ocloc
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
cd "$(cd "$(dirname "$0")/../../../../.." && pwd)" || exit 2
bld=bld_dl
defs="$1"
tgt=${2:-intel_gpu_bmg_g31}
obj=CMakeFiles/ling32_gpu.dir/sycl/ling32_sy_k_mla_exp.cpp.o
cmd=$(ninja -C $bld -t commands $obj | tail -1)
cmd=${cmd/-o $obj/-o /tmp/l32x_variant.o}
( cd $bld && eval "$cmd $defs" ) 2>&1 | grep -E "error" | cut -c1-300 | head -5
( cd $bld && icpx -fsycl -fsycl-targets=$tgt -fsycl-link /tmp/l32x_variant.o -o /tmp/l32x_variant_link.o > /tmp/l32x_variant_dl.txt 2>&1; echo "defs [$defs] devlink rc=$?" )
grep -cE "Segm" /tmp/l32x_variant_dl.txt
