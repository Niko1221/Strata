#!/bin/sh
# Build the Rust front end and put it where the launchers and the terminal archive find it.
#
#   terminal/crates/strata-cli/build.sh          # cargo build --release, then copy to terminal/bin/strata-native
#
# The binary is not committed: a source checkout without it keeps using the Python CLI (the launchers fall back).
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
cargo build --release --manifest-path "$here/Cargo.toml" "$@"
src="$here/target/release/strata"
name=strata-native
if [ -f "$src.exe" ]; then src="$src.exe"; name=strata-native.exe; fi
dst="$here/../../bin/$name"
cp "$src" "$dst"
chmod +x "$dst" 2>/dev/null || true
echo "$dst"
