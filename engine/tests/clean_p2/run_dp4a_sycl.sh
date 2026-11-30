#!/bin/bash
# P-1 SYCL: run from the directory that holds engine/ (Intel box with oneAPI).
# dpct.hpp defines DPCT_COMPATIBILITY_TEMP as 900 unconditionally, so the software branch is exercised from a copy of the header
# whose condition is forced true.
set -e
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || true
mkdir -p p1s/new/strata/kernels p1s/sw/strata/kernels
cp engine/sycl/include/strata/kernels/dp4a_clean.hpp p1s/new/strata/kernels/dp4a.hpp
sed 's/^#if defined(DPCT_COMPATIBILITY_TEMP) && (DPCT_COMPATIBILITY_TEMP < 610)/#if 1/' engine/sycl/include/strata/kernels/dp4a_clean.hpp > p1s/sw/strata/kernels/dp4a.hpp
grep -c '^#if 1' p1s/sw/strata/kernels/dp4a.hpp
INC=engine/sycl/include
icpx -fsycl -O2 -w -Ip1s/new -I$INC engine/tests/clean_p2/dp4a_sycl_test.cpp -o p1s/dp4a_hw
icpx -fsycl -O2 -w -Ip1s/sw -I$INC engine/tests/clean_p2/dp4a_sycl_test.cpp -o p1s/dp4a_sw
./p1s/dp4a_hw
./p1s/dp4a_sw
