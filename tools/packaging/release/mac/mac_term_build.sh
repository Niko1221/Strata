#!/bin/bash
# mac_term_build.sh: the unsigned Terminal archive (strata-terminal-<control version>-darwin-arm64.tar.gz) and a Mac Control preview, from the release source tgz, on a Mac.
#
#   usage: EXPECT_TREE=<64-hex whole-tree hash of the release commit> bash mac_term_build.sh <commit 40hex> <source tgz> <its sha256> <app version> <control version>
#   env:   WORK        work folder, must not exist yet (default $HOME/strata-release-mac/term-<commit12>)
#          GATE_SRC    gate_src.py (default: next to this script's parent folder)
#          TERM_CACHE  an existing package_terminal.py download cache (the pinned CPython and wheels, verified by their hashes), optional
#          PYBIN       python3 to run the packagers with (default python3)
#
# The source tgz is the `git archive` of the release commit made by stage_src.py (it embeds the commit id). Steps: the tgz sha256 and its embedded commit are checked,
# the tree is extracted and GATE-SRC (commit + whole-tree hash) must say GATE-SRC-OK BEFORE anything is written into it, BUILD_ID is written, package_terminal.py builds
# the archive for darwin-arm64, then the archive is unpacked and checked (VERSION, COMMIT, `strata --version` in a clean environment), and a Mac Control preview is packed from
# it with feed_tool.py pack-control. The owner signs and notarises the archive on this Mac with tools/packaging/mac/sign-and-notarize.sh; the PC then makes the real Control
# from the SIGNED Terminal (mac_intake.py). One build at a time on a small Mac; take the machine's own lock first.
set -eo pipefail
C=${1:?usage: EXPECT_TREE=... bash mac_term_build.sh <commit> <tgz> <sha256> <app version> <control version>}
TGZ=${2:?source tgz}; SHA=${3:?tgz sha256}; PV=${4:?app version}; V=${5:?control version}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GATE_SRC=${GATE_SRC:-$HERE/../gate_src.py}
PYBIN=${PYBIN:-python3}
W=${WORK:-$HOME/strata-release-mac/term-${C:0:12}}
[ ! -e "$W" ] || { echo "ABORT: $W exists (use a new WORK)"; exit 2; }
echo "== term $C start $(date)"
s=$(shasum -a 256 "$TGZ" | cut -d' ' -f1); [ "$s" = "$SHA" ] || { echo "ABORT: tgz checksum differs"; exit 2; }
e=$( (gzip -dc "$TGZ" || true) | git get-tar-commit-id 2>/dev/null ); [ "$e" = "$C" ] || { echo "ABORT: embedded commit != $C"; exit 2; }
export STRATA_COMMIT=$C
S=$W/src
mkdir -p "$S" "$W/term-out" "$W/ctl-out"
tar -xzf "$TGZ" -C "$S"
# GATE-SRC: no GATE-SRC-OK, no build
"$PYBIN" -I "$GATE_SRC" "$S" --expect "${EXPECT_TREE:?EXPECT_TREE=<64-hex tree hash>}" --frozen "$C" || { echo "ABORT: GATE-SRC"; exit 4; }
echo "${C:0:12}" > "$S/BUILD_ID"
cd "$S"
CACHE=()
if [ -n "${TERM_CACHE:-}" ]; then mkdir -p "$W/term-cache"; cp -R "$TERM_CACHE/." "$W/term-cache/"; CACHE=(--cache "$W/term-cache"); fi
t0=$(date +%s)
nice -n 19 "$PYBIN" tools/packaging/package_terminal.py --out "$W/term-out" --target darwin-arm64 "${CACHE[@]}" --commit "$C" > "$W/term-build.log" 2>&1 || { tail -n 20 "$W/term-build.log"; echo "TERMINAL BUILD FAILED"; exit 6; }
echo "package_terminal.py done in $(( $(date +%s) - t0 )) s"
tail -n 8 "$W/term-build.log" | cut -c1-240
T=$W/term-out/strata-terminal-$V-darwin-arm64.tar.gz
[ -f "$T" ] || { echo "MISSING $T"; ls -la "$W/term-out"; exit 6; }
echo "GATE-BIN --- Terminal: $T $(ls -l "$T" | awk '{print $5}') B sha256 $(shasum -a 256 "$T" | cut -d' ' -f1)"
P=$W/term-pack; mkdir -p "$P"; tar -xzf "$T" -C "$P"
PTOP=$(ls -d "$P"/*/ | head -1); PTOP=${PTOP%/}
echo "__pycache__ folders: $(find "$PTOP" -name __pycache__ -type d | wc -l | tr -d ' ')"
( cd "$S" && "$PYBIN" tools/packaging/feed_tool.py pack-control "$PTOP" --version "$V" --platform macos-arm64 --format tar.gz --out "$W/ctl-out" --url-prefix= ) 2>&1 | tail -6
X=$W/term-chk; mkdir -p "$X/u" "$X/home" "$X/tmp"
tar -xzf "$T" -C "$X/u"
TOP=$(ls -d "$X/u"/*/ | head -1); TOP=${TOP%/}
echo "VERSION $(cat "$TOP/VERSION")  COMMIT $(cat "$TOP/COMMIT")"
[ "$(cat "$TOP/COMMIT")" = "$C" ] || { echo "ABORT: COMMIT mismatch"; exit 8; }
[ "$(cat "$TOP/VERSION")" = "$V" ] || { echo "ABORT: VERSION mismatch"; exit 8; }
VL=$( cd "$X" && env -i HOME="$X/home" TMPDIR="$X/tmp" PATH=/usr/bin:/bin:/usr/sbin:/sbin "$TOP/bin/strata" --version 2>&1 | head -3 )
echo "$VL"
case "$VL" in "strata $PV (build $V;"*) echo "Terminal version ok ($PV / $V)";; *) echo "ABORT: Terminal --version mismatch: $VL"; exit 8;; esac
CT=$W/ctl-out/strata-control-$V-macos-arm64.tar.gz
[ -f "$CT" ] || { echo "NO CONTROL PREVIEW"; exit 7; }
echo "Control preview: $CT $(ls -l "$CT" | awk '{print $5}') B sha256 $(shasum -a 256 "$CT" | cut -d' ' -f1)"
echo "TERM-END rc=0 $(date +%T)"
