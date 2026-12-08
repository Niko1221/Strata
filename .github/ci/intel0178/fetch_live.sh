#!/bin/bash
# The Linux Intel packages LIVE users run (the feed of v0.2.29): download, verify the sha256 of the feed, extract.  usage: fetch_live.sh <cache dir>
set -euo pipefail
C="${1:?cache}/live"; mkdir -p "$C"
get() { # name url sha256
  local name="$1" url="$2" sha="$3" f="$C/$1.tar.gz"
  if [ ! -f "$f" ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$sha" ]; then curl -fL -sS --retry 5 --connect-timeout 30 -o "$f" "$url"; fi
  got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$sha" ] || { echo "FAIL $name: sha256 $got, feed says $sha"; exit 1; }
  rm -rf "$C/$name"; mkdir -p "$C/$name"; tar -xzf "$f" -C "$C/$name"
  echo "live package $name: sha256 $got; programs: $(find "$C/$name" -maxdepth 2 -type f \( -name strata -o -name strata-q4-lite \) | tr '\n' ' ')"
}
get q4lite-0.1.74-aab7ddf53221 https://github.com/Niko1221/Strata/releases/download/v0.2.26/strata-q4-lite-0.1.74-linux-x86_64-sycl.tar.gz 4a1a2d774dc95cc918c828c34cce89a78477ebb1d6757915f6f1de59b26e4c5a
get engine-0.1.73-5fc48465d8f7 https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-linux-x86_64-sycl.tar.gz 753c8b052b244387c746947045c07a2d773f33614039d4f63ca831910d4da013
