#!/bin/bash
# Runs INSIDE a container of the v2 build image: adds ocloc (needed by AOT=bmg-g31,spir64 of build_sycl_port_linux.sh).
set -eu
export DEBIAN_FRONTEND=noninteractive
export SSL_CERT_FILE=/ci-ca.crt CURL_CA_BUNDLE=/ci-ca.crt REQUESTS_CA_BUNDLE=/ci-ca.crt PIP_CERT=/ci-ca.crt
ls /opt/intel/oneapi/compiler/latest/bin 2>/dev/null | grep -i -E 'ocloc|opencl-aot' || echo "no ocloc in the oneAPI compiler bin"
if command -v ocloc >/dev/null; then echo "ocloc already on PATH"; ocloc --version || true; exit 0; fi
curl -fsSL https://repositories.intel.com/gpu/intel-graphics.key | gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu jammy unified" > /etc/apt/sources.list.d/intel-gpu-jammy.list
apt-get update -qq
apt-get install -y -qq --no-install-recommends intel-ocloc
rm -rf /var/lib/apt/lists/*
command -v ocloc
ocloc --version || true
ocloc compile --help 2>&1 | head -3 || true
echo "image_ocloc: done"
