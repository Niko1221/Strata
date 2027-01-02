#!/usr/bin/env bash
# Make the three non-public inputs of the AppImage build as deterministic compressed files, and print their manifest numbers.
#
#   pack_inputs.sh <staged harness dir> <base node dir or node binary> <runtime-x86_64 file> <out dir>
#
# Run it on the box that holds the staged Harness (the machine where tools/packaging/check_harness_bundle.py passed on it).
# Output: <out>/harness-stage.tar.gz, <out>/runtime-x86_64 (copied) and <out>/inputs.sum with, for each input, the numbers that belong
# into inputs.manifest.json: files, bytes, tree digest, sha256 of the archive. The tree digest is the sha256 of the lines
# "<sha256>  ./<relative path>\n" of every regular file in byte order of the path (same recipe as gate_src.py), links are listed as
# "L  ./<path> -> <target>\n" so a changed link changes the digest. It does not depend on timestamps, owners or the archive format.
# The archive is packed with --sort=name, a fixed mtime and numeric owner 0, so a second run gives the same bytes.
set -eu
H=${1:?staged harness dir}; N=${2:?base node dir or binary}; R=${3:?runtime-x86_64}; O=${4:?out dir}
[ -d "$H" ] || { echo "no harness dir $H"; exit 2; }
mkdir -p "$O"
digest() { # <dir>  -> "files bytes treedigest"
  python3 -I "$(dirname "$0")/tree_digest.py" "$1"
}
echo "harness: $(digest "$H")"
tar --sort=name --mtime='2026-01-01 00:00:00' --owner=0 --group=0 --numeric-owner -C "$(dirname "$H")" -cf - "$(basename "$H")" | gzip -n -6 > "$O/harness-stage.tar.gz"
cp "$R" "$O/runtime-x86_64"
if [ -d "$N" ]; then NB="$N/node"; else NB="$N"; fi
cp "$NB" "$O/node"
{
  echo "harness-stage files/bytes/tree: $(digest "$H")"
  echo "harness-stage.tar.gz sha256 $(sha256sum "$O/harness-stage.tar.gz" | cut -d' ' -f1) bytes $(stat -c %s "$O/harness-stage.tar.gz")"
  echo "node sha256 $(sha256sum "$O/node" | cut -d' ' -f1) bytes $(stat -c %s "$O/node")"
  echo "runtime-x86_64 sha256 $(sha256sum "$O/runtime-x86_64" | cut -d' ' -f1) bytes $(stat -c %s "$O/runtime-x86_64")"
} | tee "$O/inputs.sum"
