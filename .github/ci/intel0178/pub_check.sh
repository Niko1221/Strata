#!/bin/bash
# Post-publish check of the Linux Intel attach (feed sequence 154) on the real B70: the PUBLIC assets only.
#   A  Control 0.1.77 (public tarball) + the 0.1.74 q4_lite engine users have: `strata update --check` against the real feed
#   B  `strata update`: Control 0.1.77 -> 0.1.78 only
#   C  Control 0.1.78 (the one step B installed): `update --check`: the AOT engine is offered
#   D  `strata update`: the engine 0.1.74 -> 0.1.78 (sha256 against the published file, bytes against the feed's archive)
#   E  the Control's own server with that engine: UD-Q4_K_XL plain, UD-Q4_K_XL Auto, Compact Auto, two chat requests each (answer text, tok/s)
# Models: the ones already in the runner's cache (run 48086061813).  Nothing is downloaded but the public release assets.  A sandboxed home; no file of the runner host's own Strata is used.
# usage: pub_check.sh <results dir>
set -uo pipefail
RES=${1:?results dir}; mkdir -p "$RES"
CACHE="$HOME/strata-ci-cache"; CIDIR="$(cd "$(dirname "$0")" && pwd)"
BASE=https://github.com/Niko1221/Strata/releases/download/v0.2.29
SB="${RUNNER_TEMP:-/tmp}/pub0178"; rm -rf "$SB"; mkdir -p "$SB/home" "$SB/comps/control" "$SB/comps/shapes/q4_lite/engine"
COMPS="$SB/comps"
sbenv() { env STRATA_HOME="$SB/home" HOME="$SB/home" XDG_DATA_HOME="$SB/home" XDG_CONFIG_HOME="$SB/home" XDG_CACHE_HOME="$SB/home" STRATA_COMPONENTS_DIR="$COMPS" STRATA_APP_VERSION=0.2.29 \
  STRATA_PROFILE_DIR="$SB/home/profiles" STRATA_RUNTIME_DIR="$SB/home/runtime" STRATA_STATE_DIR="$SB/home/state" PYTHONDONTWRITEBYTECODE=1 "$@"; }
res() { echo "RESULT $1 [$2] $3"; echo "RESULT $1 [$2] $3" >> "$RES/pub-results.txt"; }

echo "=== the card this runner has (sysfs, read only)"
for c in /sys/class/drm/card[0-9]*; do case "$c" in *-*) continue;; esac; echo "$c vendor $(cat $c/device/vendor 2>/dev/null) device $(cat $c/device/device 2>/dev/null)"; done | tee "$RES/sysfs-cards.txt"

echo "=== 0. the starting state: Control 0.1.77 (public tarball) and the q4_lite 0.1.74 engine of the live release"
curl -fL -sS --retry 5 --connect-timeout 30 -o "$SB/c77.tar.gz" "$BASE/strata-control-0.1.77-linux-x86_64.tar.gz" || { res FAIL 0 "download of Control 0.1.77 failed"; exit 1; }
got=$(sha256sum "$SB/c77.tar.gz" | cut -d' ' -f1)
[ "$got" = 211d41214fe31399e2e84acf320ce56c974bf5eb5c000853a5e55165f6c9bc82 ] || { res FAIL 0 "Control 0.1.77 sha256 $got"; exit 1; }
mkdir -p "$COMPS/control/0.1.77"; tar -xzf "$SB/c77.tar.gz" -C "$COMPS/control/0.1.77"
printf '{"version": "0.1.77", "folder": "0.1.77"}' > "$COMPS/control/active.json"
C77="$COMPS/control/0.1.77"; PY77="$C77/python/bin/python3.12"
echo "Control 0.1.77: $(cat "$C77/VERSION") commit $(cat "$C77/COMMIT"); python: $($PY77 -V 2>&1)"
bash "$CIDIR/fetch_live.sh" "$CACHE" 2>&1 | grep "q4lite-0.1.74" | head -2
cp -a "$CACHE/live/q4lite-0.1.74-aab7ddf53221" "$COMPS/shapes/q4_lite/engine/0.1.74-linux-x86_64-sycl"
echo "engine 0.1.74 installed: $(ls "$COMPS/shapes/q4_lite/engine/0.1.74-linux-x86_64-sycl" | head -5 | tr '\n' ' ')"

echo "=== A. Control 0.1.77: strata update --check (the real feed)"
sbenv "$PY77" "$C77/strata.py" update --check --components-dir "$COMPS" --app-version 0.2.29 > "$RES/A-check-077.txt" 2>&1; echo "exit $?"
grep -v "^           - " "$RES/A-check-077.txt" | head -40
if grep -q "Control  0.1.77: available (0.1.78)" "$RES/A-check-077.txt" && grep -q "Engine for q4_lite   0.1.74 is up to date" "$RES/A-check-077.txt" && ! grep -q "0.1.78 linux-x86_64-sycl-port" "$RES/A-check-077.txt"; then
  res PASS A "Control 0.1.77: update to 0.1.78 available; engine q4_lite 0.1.74 up to date (the AOT engine is not offered to a Control 0.1.77)"; else res FAIL A "unexpected check text"; fi
grep -c "sequence 154" "$RES/A-check-077.txt" | sed 's/^/feed lines saying sequence 154: /'

echo "=== B. Control 0.1.77: strata update"
sbenv "$PY77" "$C77/strata.py" update --yes --components-dir "$COMPS" --app-version 0.2.29 > "$RES/B-update-077.txt" 2>&1; echo "exit $?"
cat "$RES/B-update-077.txt" | head -30
echo "active.json: $(cat "$COMPS/control/active.json")"; ls "$COMPS/control" "$COMPS/shapes/q4_lite/engine"
if grep -q "Control 0.1.77 -> 0.1.78   updated" "$RES/B-update-077.txt" && grep -q '"version": "0.1.78"' "$COMPS/control/active.json" && [ ! -d "$COMPS/shapes/q4_lite/engine/0.1.78-linux-x86_64-sycl-port" ]; then
  res PASS B "Control 0.1.77 -> 0.1.78 installed (active.json: $(cat "$COMPS/control/active.json" | cut -c1-120)); the engine was not touched"; else res FAIL B "update did not give Control 0.1.78 only"; fi
C78="$COMPS/control/0.1.78"; PY78="$C78/python/bin/python3.12"
echo "Control 0.1.78: $(cat "$C78/VERSION" 2>&1) commit $(cat "$C78/COMMIT" 2>&1); archive sha in active.json above"

echo "=== C. Control 0.1.78: strata update --check"
sbenv "$PY78" "$C78/strata.py" update --check --components-dir "$COMPS" --app-version 0.2.29 > "$RES/C-check-078.txt" 2>&1; echo "exit $?"
grep -v "^           - " "$RES/C-check-078.txt" | head -40
if grep -q "Engine for q4_lite   update available: 0.1.74 -> 0.1.78 (229 MB)" "$RES/C-check-078.txt" && grep -q "Control  0.1.78: current" "$RES/C-check-078.txt"; then
  res PASS C "Control 0.1.78: engine q4_lite 0.1.74 -> 0.1.78 (229 MB) offered on this card"; else res FAIL C "the AOT engine is not offered (see C-check-078.txt)"; fi

echo "=== D. Control 0.1.78: strata update (engine)"
sbenv "$PY78" "$C78/strata.py" update --yes --components-dir "$COMPS" --app-version 0.2.29 > "$RES/D-update-078.txt" 2>&1; echo "exit $?"
cat "$RES/D-update-078.txt" | head -30
E="$COMPS/shapes/q4_lite/engine/0.1.78-linux-x86_64-sycl-port"
curl -fL -sS --retry 5 --connect-timeout 30 -o "$SB/aot.tar.gz" "$BASE/strata-q4-lite-0.1.78-linux-x86_64-sycl-port.tar.gz" || echo "download of the published engine archive failed"
asha=$(sha256sum "$SB/aot.tar.gz" | cut -d' ' -f1); asize=$(stat -c %s "$SB/aot.tar.gz")
echo "published engine archive: $asize bytes sha256 $asha"
mkdir -p "$SB/aotx"; tar -xzf "$SB/aot.tar.gz" -C "$SB/aotx"
diff -r "$E" "$SB/aotx" > "$RES/D-diff.txt" 2>&1; drc=$?
echo "diff -r installed engine vs the published archive's files: rc $drc"; head -5 "$RES/D-diff.txt"
echo "installed manifest: $(grep -E '"(min_runtime|variant|version|build_id)"' "$E/engine-component.json" | tr -d '\n ')"
echo "programs: $(env -i "$E/strata" --version 2>&1 | head -1); $(env -i "$E/strata-q4-lite" --version 2>&1 | head -1)"
if grep -q "updated from 0.1.74 to 0.1.78" "$RES/D-update-078.txt" && [ "$asha" = e2e370a967284575e27f59c70a8861b6220d60abcd22f00eacde55dbcd47fe2c ] && [ "$asize" = 229060956 ] && [ $drc -eq 0 ]; then
  res PASS D "engine 0.1.74 -> 0.1.78 installed; published archive sha256 $asha ($asize B) = the expected one; installed files identical to it"; else res FAIL D "engine update or hash check failed (see D-update-078.txt, D-diff.txt)"; fi

echo "=== E. the Control's own server (Control 0.1.78 as installed) + the engine as installed"
SHIM="$SB/shim"; mkdir -p "$SHIM"; ln -sfn "$C78" "$SHIM/terminal"
export STRATA_SRC="$SHIM" STRATA_CI_CACHE="$CACHE" ONEAPI_DEVICE_SELECTOR=level_zero:gpu
PORT=8095
cell() { # kind variant data-name
  local KIND=$1 VAR=$2 LABEL="$1 $2"
  local OUT="$RES/chat-$KIND-$VAR"; mkdir -p "$OUT"
  STRATA_DATA_NAME=data "$PY78" -I "$CIDIR/control_cfg.py" "$KIND" "$VAR" "$E" "$OUT/cfg.json" "$PORT" 2>&1 | tail -2 || { res FAIL "E $LABEL" "no config"; return; }
  [ -f "$OUT/cfg.json" ] || { res FAIL "E $LABEL" "no config"; return; }
  local HB="$CACHE/home"; mkdir -p "$HB"
  env STRATA_HOME="$HB" HOME="$HB" XDG_DATA_HOME="$HB" XDG_CONFIG_HOME="$HB" XDG_CACHE_HOME="$HB" PYTHONDONTWRITEBYTECODE=1 \
    "$PY78" "$SHIM/terminal/serve/server.py" --engine strata --config "$OUT/cfg.json" --port "$PORT" --host 127.0.0.1 --offline > "$OUT/server.log" 2>&1 &
  local SPID=$! ok=0 i h code
  for i in $(seq 1 150); do
    kill -0 $SPID 2>/dev/null || break
    code=$(curl -s -o "$OUT/models.json" -w '%{http_code}' --noproxy '*' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)
    h=$(curl -s --noproxy '*' "http://127.0.0.1:$PORT/health" 2>/dev/null | head -c 200)
    case "$h" in *'"status"'*ok*|*ready*) ok=1; break ;; esac
    [ "$code" = 200 ] && grep -q '"id"' "$OUT/models.json" 2>/dev/null && [ -n "$h" ] && { ok=1; break; }
    sleep 6
  done
  echo "[$LABEL] server ready=$ok after about $((i*6)) s"
  local model; model=$(grep -o '"id": *"[^"]*"' "$OUT/models.json" 2>/dev/null | head -1 | sed 's/.*: *"//; s/"$//')
  local n=0 answered=0 q
  for q in "What is the capital of France? Answer in one short sentence." "Name three primary colors, comma separated."; do
    n=$((n+1))
    curl -s --noproxy '*' --max-time 600 -H 'Content-Type: application/json' \
      -d "$(printf '{"model":"%s","messages":[{"role":"user","content":"%s"}],"max_tokens":48,"temperature":0}' "${model:-qwen4}" "$q")" \
      "http://127.0.0.1:$PORT/v1/chat/completions" > "$OUT/chat$n.json" 2> "$OUT/chat$n.err"
    echo "[$LABEL] request $n: $q"
    "$PY78" -I "$CIDIR/pub_ans.py" "$OUT/chat$n.json" && answered=$((answered+1))
    kill -0 $SPID 2>/dev/null || { echo "[$LABEL] server is gone after request $n"; break; }
  done
  kill -0 $SPID 2>/dev/null && { kill $SPID; wait $SPID 2>/dev/null; } || wait $SPID 2>/dev/null
  echo "[$LABEL] engine argv: $(tr -d '\n' < "$OUT/cfg.json" | grep -o '"args": *\[[^]]*\]' | tr -s ' ' | cut -c1-600)"
  grep -i -E "drafting|mtp|spec" "$OUT/server.log" | head -4 | cut -c1-200
  if [ "$answered" = 2 ] && grep -q "Paris" "$OUT/chat1.json"; then res PASS "E $LABEL" "2 of 2 chat requests answered, the first one says Paris (ready=$ok)"; else res FAIL "E $LABEL" "$answered of 2 answered (ready=$ok)"; fi
  sleep 3
}
cell ud plain
cell ud auto
cell compact auto
echo "=== summary"; cat "$RES/pub-results.txt"
rm -rf "$SB"
grep -q "^RESULT FAIL" "$RES/pub-results.txt" && exit 1
exit 0
