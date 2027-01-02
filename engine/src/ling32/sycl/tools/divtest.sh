#!/bin/bash
# compiles divtest.cpp with several floating-point flag sets and runs each on the GPU
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
cd "$(dirname "$0")" || exit 2
mkdir -p /tmp/l32sy_div_$$ && cd /tmp/l32sy_div_$$ || exit 2
src=$(dirname "$OLDPWD")/tools/divtest.cpp
[ -f "$src" ] || src="$OLDPWD/divtest.cpp"
run() {
  name=$1; shift
  echo "== $name: $*"
  icpx -fsycl -O3 "$@" "$src" -o div_$name 2>&1 | grep -E "error" | head -3
  ./div_$name 2>&1 | tail -2
}
run default
run precise -ffp-model=precise
run precisediv -ffp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
run backend -ffp-model=precise -foffload-fp32-prec-div "-Xsycl-target-backend=spir64" "-options -cl-fp32-correctly-rounded-divide-sqrt"
run strict -ffp-model=strict
run nofast -fno-fast-math -ffp-contract=off
cd / && rm -rf /tmp/l32sy_div_$$
