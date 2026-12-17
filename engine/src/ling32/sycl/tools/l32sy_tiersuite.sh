#!/bin/bash
# the whole tier lane on the dev box in one job (gpu lock):  l32sy_push.py <wt> NAME --lock gpu -- "bash engine/src/ling32/sycl/tools/l32sy_tiersuite.sh"
# build, 11 tier shapes on the narrow and the wide fixture (host + device-side slab checks), the tier regressions of ctest (MTP tiers, spec spans, MTP auto, lazy KV growth), every spec-span leg
t=engine/src/ling32/sycl/tools
bash $t/l32sy_build.sh build || exit 1
bash $t/l32sy_build.sh test 'make_wide' >/dev/null
bash $t/l32sy_tierbox.sh fixtures >/dev/null
bash $t/l32sy_tierbox.sh tiercheck-all 2>&1 | grep -E "^PASS|^FAIL|SUMMARY" | cut -c1-200
bash $t/l32sy_tierbox.sh tiercheck-all "$HOME/l32sy/fix/ling32_wide.strata" 2>&1 | grep -E "^PASS|^FAIL|SUMMARY" | cut -c1-200
L32SY_TAIL=${L32SY_TAIL:-60} bash $t/l32sy_build.sh test "${L32SY_REGEX:-mtp_tier|spec_span|mtp_auto|kv_grow}"
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
"$HOME/l32sy/venv/bin/python" -I $t/l32sy_spec_legs.py bld/strata-ling32 bld/ling32_wide.strata bld/ling32_wide_mtp.strata bld/spec_legs
