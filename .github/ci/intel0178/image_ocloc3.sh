#!/bin/bash
# Runs INSIDE a container of the v2 build image (ubuntu:22.04 + oneAPI 2026.1.1): adds Intel's OWN packages of the device compiler for the AOT build of bmg-g31:
#   intel-igc-core-2 + intel-igc-opencl-2 2.41.5 (intel-graphics-compiler v2.41.5), intel-ocloc 26.35.39758.10 + libigdgmm12 22.10.0 (compute-runtime 26.35.39758.10), from their GitHub releases.
# Those .deb files need glibc >= 2.38 and libstdc++ >= 13, which ubuntu:22.04 (glibc 2.35, the ceiling of the shipped package) does not have, so they cannot be apt-installed there.  They are unpacked (dpkg -x) into a PRIVATE
# prefix /opt/neo together with Ubuntu 24.04's own libc6 / libstdc++6 / libgcc-s1 / libzstd1 / zlib1g, and /usr/bin/ocloc is a two-line script that runs that ocloc with that prefix's loader.  The prefix holds only the device
# compiler; nothing of it goes into the package (the package's libraries come from oneAPI in /opt/intel/oneapi and the 22.04 system).  Nothing of the runner host is used.
# The last step compiles one OpenCL kernel for bmg-g31: the image is only kept when that works.
set -eu
export DEBIAN_FRONTEND=noninteractive
export SSL_CERT_FILE=/ci-ca.crt CURL_CA_BUNDLE=/ci-ca.crt REQUESTS_CA_BUNDLE=/ci-ca.crt
IGC=https://github.com/intel/intel-graphics-compiler/releases/download/v2.41.5
CR=https://github.com/intel/compute-runtime/releases/download/26.35.39758.10
W=/tmp/neo; rm -rf "$W"; mkdir -p "$W/debs" "$W/noble" /opt/neo; cd "$W/debs"
for f in "$IGC/intel-igc-core-2_2.41.5+22716_amd64.deb" "$IGC/intel-igc-opencl-2_2.41.5+22716_amd64.deb" "$CR/intel-ocloc_26.35.39758.10-0_amd64.deb" "$CR/libigdgmm12_22.10.0_amd64.deb"; do
  curl -fL -sS --retry 5 --connect-timeout 30 -o "$(basename "$f")" "$f"
done
sha256sum *.deb
# the four sha256 values are the ones the releases list (compute-runtime ww35.sum for ocloc; the IGC release page for igc)
echo "c64bff586edf2bd9b49f3e4c9c2be25e05c43466e4dafa2a2c3948d498c736b7  intel-ocloc_26.35.39758.10-0_amd64.deb" | sha256sum -c -
# Ubuntu 24.04's runtime libraries those programs need
printf 'deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://archive.ubuntu.com/ubuntu noble main\ndeb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://archive.ubuntu.com/ubuntu noble-updates main\n' > "$W/noble.list"
APT="-o Dir::State::lists=$W/lists -o Dir::Etc::sourcelist=$W/noble.list -o Dir::Etc::sourceparts=/dev/null -o Dir::Cache=$W/cache -o APT::Architecture=amd64"
mkdir -p "$W/lists/partial" "$W/cache/archives/partial"
apt-get $APT update -qq
cd "$W/noble"
apt-get $APT download libc6 libstdc++6 libgcc-s1 libzstd1 zlib1g
ls -l
for d in "$W/noble"/*.deb "$W/debs"/*.deb; do dpkg-deb -x "$d" /opt/neo; done
ls /opt/neo/usr/lib/x86_64-linux-gnu/libocloc.so /opt/neo/usr/local/lib/libigc.so.2 /opt/neo/usr/local/lib/libigdfcl.so.2
OCLOC=$(ls /opt/neo/usr/bin/ocloc* | head -1)
LD=$(find /opt/neo -name "ld-linux-x86-64.so.2" ! -type l | head -1); echo "loader $LD"; test -x "$LD"
printf '#!/bin/sh\nexec %s --library-path /opt/neo/usr/lib/x86_64-linux-gnu:/opt/neo/lib/x86_64-linux-gnu:/opt/neo/usr/local/lib %s "$@"\n' "$LD" "$OCLOC" > /usr/bin/ocloc
chmod +x /usr/bin/ocloc
printf 'neo: igc 2.41.5 + ocloc 26.35.39758.10 + libigdgmm 22.10.0 from the GitHub releases, run with the glibc / libstdc++ of Ubuntu noble in /opt/neo\n' > /opt/neo/README
printf '__kernel void k(__global int* a){a[get_global_id(0)] = 1;}\n' > /tmp/t.cl
ocloc compile -file /tmp/t.cl -device bmg-g31 -out_dir /tmp/o 2>&1 | tail -n 4
ls /tmp/o
rm -rf "$W" /var/lib/apt/lists/*
echo "image_ocloc3: done"
