#!/bin/bash
# L32-SY-MLA: bash engine/src/ling32/sycl/tools/kda_a750.sh  (after l32sy_build.sh build): the KDA chunk-scan checks on the A750 box: ctest of the kernel / model / forward / kda tests, then the forward tests with the chunk
# path forced (--kda-seq 4) for every scan mode (STRATA_L32_KDA_SEQ = 0 one column per lane, 4 / 8 the scan split over the value columns).
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
cd "$(cd "$(dirname "$0")/../../../../.." && pwd)/bld" || exit 2
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
ctest -R 'make|kernel_test|model_test|forward_test|kda_test' 2>&1 | tail -22
ids=5,17,100,42,7,300,12,9,33,2,64,201
for m in 0 4 8; do
  echo "===== forward wide --kda-seq 4, scan mode $m"
  STRATA_L32_KDA_SEQ=$m ./ling32_forward_test ling32_wide.strata ref_wide $ids --kda-seq 4 2>&1 | grep -E "logits vs|token-by-token|PASS|FAIL" | cut -c1-200
  echo "===== forward f32 --kda-seq 4, scan mode $m"
  STRATA_L32_KDA_SEQ=$m ./ling32_forward_test ling32_fixture.strata ref $ids --kda-seq 4 2>&1 | grep -E "logits vs|token-by-token|PASS|FAIL" | cut -c1-200
done
echo "===== forward q8 --kda-seq 4, scan mode 8"
STRATA_L32_KDA_SEQ=8 ./ling32_forward_test ling32_fixture.strata ref $ids --q8 --kda-seq 4 2>&1 | grep -E "logits vs|token-by-token|PASS|FAIL" | cut -c1-200
