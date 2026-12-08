#!/bin/bash
# Release checks of the built Linux SYCL package, the ones the owner's hand-off lists (HANDOFF 4.2):
#   package_engine.py --verify, binary_deps.py, the highest GLIBC symbol version of every ELF, `env -i` --version / --features, the version.
# usage: verify_pkg.sh <repo> <package folder> <results dir> <expected version>      (run on the runner host; the python tools run in the build image when docker is there)
set -uo pipefail
REPO=$(cd "${1:?repo}" && pwd); P=$(cd "${2:?package folder}" && pwd); RES=${3:?results}; WANT=${4:?version}
mkdir -p "$RES"
IMG=strata-ci/sycl-u2204:oneapi2026.1-v2
OUT="$RES/verify.txt"; : > "$OUT"
log() { echo "$*" | tee -a "$OUT"; }
fail=0
chk() { if [ "$2" = ok ]; then log "PASS $1"; else log "FAIL $1 ($3)"; fail=1; fi; }

log "package: $P"
log "payload files: $(find "$P" -type f | wc -l)"
log "== package_engine.py --verify (in the build image)"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO":/src:ro -v "$P":/pkg:ro -w /src "$IMG" python3 tools/packaging/package_engine.py --verify /pkg > "$RES/package_verify.txt" 2>&1
rc=$?; tail -n 5 "$RES/package_verify.txt" | sed 's/^/    /' | tee -a "$OUT"
[ $rc -eq 0 ] && chk "package_engine.py --verify" ok || chk "package_engine.py --verify" bad "rc=$rc"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO":/src:ro -v "$P":/pkg:ro -w /src "$IMG" python3 tools/packaging/binary_deps.py /pkg > "$RES/binary_deps.txt" 2>&1
rc=$?; tail -n 5 "$RES/binary_deps.txt" | sed 's/^/    /' | tee -a "$OUT"
[ $rc -eq 0 ] && chk "binary_deps.py" ok || chk "binary_deps.py" bad "rc=$rc"

log "== highest GLIBC symbol version per ELF (objdump -T), ceiling 2.35"
worst=0; worst_f=""
: > "$RES/glibc_max.txt"
while IFS= read -r f; do
  if head -c 4 "$f" 2>/dev/null | grep -q 'ELF'; then
    v=$(docker run --rm -v "$P":/pkg:ro "$IMG" bash -c "objdump -T '/pkg/${f#$P/}' 2>/dev/null | grep -o 'GLIBC_[0-9.]*' | sort -u -V | tail -1" 2>/dev/null)
    echo "${f#$P/} ${v:-none}" >> "$RES/glibc_max.txt"
  fi
done < <(find "$P" -type f)
sort -k2 -V "$RES/glibc_max.txt" | tail -n 4 | tee -a "$OUT"
top=$(awk '{print $2}' "$RES/glibc_max.txt" | grep GLIBC_ | sort -V | tail -1)
log "highest in the package: ${top:-none}"
for b in strata strata-q4-lite; do log "$b: $(grep "^$b " "$RES/glibc_max.txt" | awk '{print $2}')"; done
if [ -n "$top" ] && [ "$(printf '%s\n' "$top" GLIBC_2.35 | sort -V | tail -1)" = GLIBC_2.35 ]; then chk "glibc ceiling <= 2.35 ($top)" ok; else chk "glibc ceiling <= 2.35" bad "$top"; fi

log "== env -i on this host (no oneAPI environment)"
v1=$(env -i "$P/strata" --version 2>&1 | head -1); log "strata --version: $v1"
v2=$(env -i "$P/strata-q4-lite" --version 2>&1 | head -1); log "strata-q4-lite --version: $v2"
f2=$(env -i "$P/strata-q4-lite" --features 2>&1 | head -1); log "strata-q4-lite --features: $f2"
g1=$(env -i "$P/strata" --geometry 2>&1 | head -1); log "strata --geometry: $g1"
case "$v1" in *"$WANT"*) chk "strata --version has $WANT" ok ;; *) chk "strata --version has $WANT" bad "$v1" ;; esac
[ "$v2" = "strata-q4-lite $WANT" ] && chk "strata-q4-lite --version" ok || chk "strata-q4-lite --version" bad "$v2"
case "$f2" in *strata_tiers*"version=$WANT"*) chk "strata-q4-lite --features (strata_tiers, $WANT)" ok ;; *) chk "strata-q4-lite --features" bad "$f2" ;; esac
[ "$g1" = q4_lite ] && chk "strata --geometry q4_lite" ok || chk "strata --geometry q4_lite" bad "$g1"
log "== build id / manifest"
cat "$P/BUILD.json" 2>/dev/null | tee -a "$OUT"; echo | tee -a "$OUT"
grep -E '"(version|backend|archs|platform|build_id|features)"' "$P/engine-component.json" 2>/dev/null | tee -a "$OUT"
log "VERIFY_FAILS=$fail"
exit $fail
