#!/bin/bash
# L32-SY-MLA: bash engine/src/ling32/sycl/tools/fwd_exp_a750.sh  (inside a built tree, bld/): forward tests f32 / q8 / wide with the expanded-form MLA prefill ON (--mla-exp --kda-seq 4: the 12-token fixture prompt
# takes the prefill path) next to the same runs without it, in the plain-loop mode of a device without XMX (STRATA_L32_MLA_EXP_MODE=1; on a Battlemage the joint_matrix kernel runs and the variable is not needed).
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
cd "$(cd "$(dirname "$0")/../../../../.." && pwd)/bld" || exit 2
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
ctest -R 'make_fixture|make_ref|make_wide|make_wide_ref' 2>&1 | tail -3
ids=5,17,100,42,7,300,12,9,33,2,64,201
export STRATA_L32_MLA_EXP_MODE=${STRATA_L32_MLA_EXP_MODE:-1}
run() {   # label fixture refdir extra...
  label=$1; fx=$2; rf=$3; shift 3
  echo "===== forward $label"
  ./ling32_forward_test $fx $rf $ids "$@" 2>&1 | grep -E "layer [0-9]+ \(MLA|logits vs|token-by-token|PASS|FAIL|not available" | cut -c1-200
}
run "f32 --kda-seq 4 (absorbed MLA, control)" ling32_fixture.strata ref --kda-seq 4
run "f32 --kda-seq 4 --mla-exp" ling32_fixture.strata ref --kda-seq 4 --mla-exp
run "q8 --kda-seq 4 --mla-exp" ling32_fixture.strata ref --q8 --kda-seq 4 --mla-exp
run "wide --kda-seq 4 (control)" ling32_wide.strata ref_wide --kda-seq 4
run "wide --kda-seq 4 --mla-exp" ling32_wide.strata ref_wide --kda-seq 4 --mla-exp
