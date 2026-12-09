#!/bin/bash
# INSIDE the jammy chroot (started by build_appimage.sh; never run it by hand on a machine you care about).
#
#   chroot_build.sh prep      stages 1-3 of the app build: Control check, host npm build, Harness + node copied into the resources
#   chroot_build.sh tauri     stage 4: `tauri build --bundles appimage` (the bundling step stops at linuxdeploy when the chroot has no /proc;
#                             build_appimage.sh knows that and finishes on the host)
#
# Environment (set by build_appimage.sh): COMMIT, AV (app version), CV (Control version), JOBS.
# Layout: /work/appimg/{appsrc,in,target,out}; Rust in /opt/rust, full node in /opt/nodefull.
# The source tree, the staged Control and the inputs were put in place by the HOST stages (a chroot has no /proc and an older Python).
set -eo pipefail
W=/work/appimg
R=$W/appsrc
RS=app/desktop/src-tauri/resources
: "${COMMIT:?}" "${AV:?}" "${CV:?}"
step() { echo "=== $(date +%T) $*"; }

RB=$(ls -d /opt/rust/rustup/toolchains/*/bin 2>/dev/null | head -1)
[ -x "$RB/cargo" ] || { echo "ABORT: no Rust toolchain in /opt/rust (stage rust)"; exit 2; }
# no /proc in the chroot: $ORIGIN does not resolve, so rustc's own libraries are named explicitly
export LD_LIBRARY_PATH=$(dirname "$RB")/lib
export RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo
export PATH=/root/.cache/tauri:/opt/nodefull/bin:$RB:/usr/local/bin:/usr/bin:/bin
export HOME=/root APPIMAGE_EXTRACT_AND_RUN=1 NO_STRIP=1 LDAI_RUNTIME_FILE=$W/in/runtime-x86_64 CARGO_TARGET_DIR=$W/target CARGO_BUILD_JOBS=${JOBS:-16}
export DEBIAN_FRONTEND=noninteractive STRATA_COMMIT=$COMMIT
# rustc 1.90+ links with its own lld wrapper, which needs /proc/self/exe (no /proc in the chroot): use GNU ld
export RUSTFLAGS="-C link-arg=-fuse-ld=bfd"
# the main linuxdeploy (the gtk plugin script calls it by $LINUXDEPLOY); only when tauri has already cached it
LD=$(ls /root/.cache/tauri/linuxdeploy-*-x86_64.AppImage 2>/dev/null | head -1 || true)
[ -n "$LD" ] && export LINUXDEPLOY=$LD

[ -f $R/BUILD_ID ] && [ -f $R/$RS/control/VERSION ] || { echo "ABORT: source and Control are not staged (stages source, control)"; exit 2; }
cd $R

case "${1:-}" in
prep)
  cv=$(grep -m1 "^version" app/desktop/src-tauri/Cargo.toml); echo "$cv"
  [ "$cv" = "version = \"$AV\"" ] || { echo "ABORT: Cargo.toml is not $AV"; exit 6; }
  step "[1] Control staged on the host: check"
  python3 app/desktop/scripts/stage-control.py --check > $W/control-check.log 2>&1 || { tail -20 $W/control-check.log; exit 6; }
  sv=$(cat $RS/control/VERSION); sc=$(cat $RS/control/COMMIT); echo "staged control: VERSION=$sv COMMIT=$sc"
  [ "$sv" = "$CV" ] && [ "$sc" = "$COMMIT" ] || { echo "ABORT: staged control mismatch"; exit 6; }
  grep -q "strata $AV (build $CV;" $W/control-check.log || { echo "ABORT: stage-control --check does not say strata $AV (build $CV"; tail -5 $W/control-check.log; exit 6; }
  step "[2] host npm"
  (cd app/host && npm ci --no-audit --no-fund 2>&1 | tail -3 && npm run build 2>&1 | tail -5)
  (cd app/desktop && npm ci --no-audit --no-fund 2>&1 | tail -3)
  step "[3] harness + node"
  rm -rf $RS/harness $RS/node; cp -a $W/in/staged $RS/harness; cp -a $W/in/node $RS/node
  # the Harness must be the pinned one (commit, three patches, patched bytes): app/desktop/harness-pin.json
  python3 tools/packaging/check_harness_bundle.py --platform linux $RS/harness || { echo "ABORT: the staged Harness is not the pinned one"; exit 8; }
  for e in $(ls -A $RS/engine-bundle 2>/dev/null | grep -v '^.gitignore$'); do rm -rf "$RS/engine-bundle/$e"; done
  "$RS/node/node" --version
  echo "PREP-DONE"
  ;;
tauri)
  [ -d $R/app/desktop/node_modules ] && [ -f $R/$RS/node/node ] || { echo "ABORT: prep has not run"; exit 2; }
  step "[4] tauri AppImage -j$CARGO_BUILD_JOBS"
  cd app/desktop
  rm -rf $W/out; mkdir -p $W/out
  set +e
  npx tauri build --verbose --bundles appimage > $W/tauri-$(date +%H%M%S).log 2>&1
  rc=$?
  set -e
  L=$(ls -t $W/tauri-*.log | head -1)
  tail -12 "$L" | cut -c1-220
  echo "TAURI-RC=$rc"
  exit 0
  ;;
*) echo "usage: $0 prep | tauri"; exit 2;;
esac
