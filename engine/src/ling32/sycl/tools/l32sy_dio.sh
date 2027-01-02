#!/bin/bash
# O_DIRECT into Level Zero host memory probe (build + run on the Linux dev box); see l32sy_dio_probe.cpp
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
cd "$(dirname "$0")/../../../../.." || exit 2
mkdir -p bld
icpx -fsycl -O1 engine/src/ling32/sycl/tools/l32sy_dio_probe.cpp -o bld/l32sy_dio_probe 2>&1 | grep -E "error" | head
timeout 60 bld/l32sy_dio_probe "${1:-$HOME/l32sy/fix/ling32_fixture.strata}"
df -T "${1:-$HOME/l32sy/fix}" | tail -1
