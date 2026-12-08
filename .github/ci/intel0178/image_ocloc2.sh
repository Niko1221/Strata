#!/bin/bash
# Runs INSIDE a container of the v2 build image (ubuntu:22.04 + oneAPI 2026.1.1): installs Intel's OWN packages of the device compiler for the AOT build of bmg-g31:
#   intel-igc-core-2 + intel-igc-opencl-2 2.41.5 (intel-graphics-compiler v2.41.5) and intel-ocloc 26.35.39758.10 + libigdgmm12 22.10.0 (compute-runtime 26.35.39758.10), from their GitHub releases.
# No host libraries, no loader wrapper.  The last step compiles one OpenCL kernel for bmg-g31 with the installed ocloc: the image is only kept when that works.
set -eu
export DEBIAN_FRONTEND=noninteractive
export SSL_CERT_FILE=/ci-ca.crt CURL_CA_BUNDLE=/ci-ca.crt REQUESTS_CA_BUNDLE=/ci-ca.crt
IGC=https://github.com/intel/intel-graphics-compiler/releases/download/v2.41.5
CR=https://github.com/intel/compute-runtime/releases/download/26.35.39758.10
W=/tmp/neo; mkdir -p "$W"; cd "$W"
for f in "$IGC/intel-igc-core-2_2.41.5+22716_amd64.deb" "$IGC/intel-igc-opencl-2_2.41.5+22716_amd64.deb" "$CR/intel-ocloc_26.35.39758.10-0_amd64.deb" "$CR/libigdgmm12_22.10.0_amd64.deb"; do
  curl -fL -sS --retry 5 --connect-timeout 30 -o "$(basename "$f" | sed 's/%2B/+/g')" "$f"
done
ls -l
sha256sum *.deb
for d in *.deb; do echo "-- $d"; dpkg-deb -f "$d" Package Version Depends; done
printf 'Acquire::https::CaInfo "/ci-ca.crt";\n' > /etc/apt/apt.conf.d/99ci-ca
apt-get update -qq
apt-get install -y -qq --no-install-recommends ./libigdgmm12_22.10.0_amd64.deb ./intel-igc-core-2_*.deb ./intel-igc-opencl-2_*.deb ./intel-ocloc_*.deb
rm -rf /var/lib/apt/lists/* "$W"
command -v ocloc; dpkg -l | grep -E "intel-igc|intel-ocloc|libigdgmm" | awk '{print $2, $3}'
printf '__kernel void k(__global int* a){a[get_global_id(0)] = 1;}\n' > /tmp/t.cl
ocloc compile -file /tmp/t.cl -device bmg-g31 -out_dir /tmp/o 2>&1 | tail -n 4
ls /tmp/o
echo "image_ocloc2: done"
