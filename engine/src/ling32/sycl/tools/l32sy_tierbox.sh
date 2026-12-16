#!/bin/bash
# Tier-store lane of the SYCL Ling port (Linux dev box, Intel GPU).  Run from the copied tree like l32sy_build.sh:
#   ltest.py p1006 --wt <wt> --name X -- "bash engine/src/ling32/sycl/tools/l32sy_tierbox.sh probe-build"
#   jobq.py submit p1006 --name Y --lock gpu -- "bash ~/t027/w/X/engine/src/ling32/sycl/tools/l32sy_tierbox.sh probe-run 8 8"
# modes: probe-build | probe-run MAXHOSTGIB MAXDEVGIB | fixtures | tiercheck | memory
#   probe-run: env of the caller passes through (UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 ...)
#   fixtures: the narrow and the wide fixture (+ MTP sidecar) in $L32SY_FIXDIR (default ~/l32sy/fix)
#   tiercheck: the store test driver (bld/ling32_sy_tier_check) on the fixture in several tier shapes
set +u
. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
cd "$root" || exit 2
mode=${1:-probe-build}
bld=${L32SY_BLD:-bld}
py=${L32SY_FIX_PY:-$HOME/l32sy/venv/bin/python}
fix=${L32SY_FIXDIR:-$HOME/l32sy/fix}
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}
case "$mode" in
  memory)
    free -m | head -3
    ulimit -l
    grep -E "MemTotal|MemAvailable|HugePages_Total|Hugepagesize" /proc/meminfo
    ;;
  probe-build)
    mkdir -p "$bld"
    icpx -fsycl -O2 engine/src/ling32/sycl/tools/l32sy_probe.cpp -o "$bld/l32sy_probe" 2>&1 | grep -E "error|warning" | head -20
    ls -la "$bld/l32sy_probe"
    ;;
  probe-run)
    timeout 600 "$bld/l32sy_probe" "${2:-8}" "${3:-8}"
    ;;
  fixtures)
    mkdir -p "$fix"
    "$py" -I engine/tests/ling32/ling32_pyref.py make-fixture "$fix/ling32_fixture.strata" 2>&1 | tail -2
    "$py" -I engine/tests/ling32/ling32_pyref.py make-fixture "$fix/ling32_wide.strata" --wide 2>&1 | tail -2
    "$py" -I engine/tests/ling32/ling32_pyref.py make-mtp-fixture "$fix/ling32_wide_mtp.strata" --wide 2>&1 | tail -2
    ls -la "$fix"
    ;;
  tiercheck)
    shift
    exec "$bld/ling32_sy_tier_check" "$@"
    ;;
  tiercheck-all)
    # every tier shape on the fixture (E = 64 experts, 4 MoE layers): one line per run, then the totals.  Extra env of the caller passes through (STRATA_L32_PIN_FAIL=1 ...).
    file=${2:-$fix/ling32_fixture.strata}
    npass=0; nfail=0
    for shape in "--vr 16 --rr 48 --dyn 24 --zc 0" "--vr 16 --rr 48 --dyn 24 --zc 1" "--vr 0 --rr 64 --dyn 24 --zc 0" "--vr 0 --rr 64 --dyn 24 --zc 1" "--vr 0 --rr 64 --dyn 8 --zc 0 --pf 0" \
                 "--vr 8 --rr 8 --dyn 12 --ring 8 --zc 0" "--vr 8 --rr 8 --dyn 12 --ring 8 --zc 1" "--vr 0 --rr 0 --dyn 6 --ring 6 --zc 0" "--vr 0 --rr 0 --dyn 6 --ring 6 --zc 1" \
                 "--vr 4 --rr 0 --dyn 24 --ring 16 --zc 1 --pf 0" "--vr 4 --rr 12 --dyn 10 --ring 10 --zc 1 --noisy 0"; do
      out=$(timeout "${L32SY_RUN_TIMEOUT:-300}" "$bld/ling32_sy_tier_check" "$file" $shape --fwds "${L32SY_FWDS:-12}" 2>&1)
      rc=$?
      host=$(echo "$out" | grep "STRATA_L32_TIER_CHECK compared" | sed 's/.*compared/compared/')
      dev=$(echo "$out" | grep "device-side check")
      if [ $rc -eq 0 ] && echo "$host" | grep -q " 0 wrong"; then r=PASS; npass=$((npass+1)); else r=FAIL; nfail=$((nfail+1)); fi
      echo "$r rc=$rc [$shape] | $host | $dev"
      if [ $r = FAIL ]; then echo "$out" | tail -${L32SY_FAILTAIL:-25}; fi
    done
    echo "TIERCHECK SUMMARY: $npass pass, $nfail fail ($file)"
    [ $nfail -eq 0 ]
    ;;
  *) echo "unknown mode $mode"; exit 2 ;;
esac
