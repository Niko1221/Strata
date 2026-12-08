#!/bin/bash
# Runs INSIDE a fresh ubuntu:22.04 container (see image.sh): the release build image of the Linux Intel SYCL package.
# ubuntu:22.04 = glibc 2.35 ceiling; oneAPI DPC++ 2026.1 + oneMKL (the compiler line the 0.1.74 / hand-off Linux packages used); Level Zero headers; cmake, ninja, patchelf, zstandard from pip.
# The corporate proxy of the runner re-signs TLS, so every client is pointed at the host's CA bundle, mounted at /ci-ca.crt (not part of the committed image).
set -eu
export DEBIAN_FRONTEND=noninteractive
export SSL_CERT_FILE=/ci-ca.crt CURL_CA_BUNDLE=/ci-ca.crt REQUESTS_CA_BUNDLE=/ci-ca.crt PIP_CERT=/ci-ca.crt
test -s /ci-ca.crt
printf 'Acquire::https::CaInfo "/ci-ca.crt";\nAcquire::Retries "5";\n' > /etc/apt/apt.conf.d/99ci-ca
apt-get update -qq
apt-get install -y -qq --no-install-recommends curl gnupg ca-certificates build-essential git python3 python3-pip python3-venv pkg-config xz-utils unzip file binutils zlib1g-dev ocl-icd-libopencl1
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor > /usr/share/keyrings/oneapi.gpg
echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneapi.list
apt-get update -qq
apt-get install -y -qq --no-install-recommends intel-oneapi-compiler-dpcpp-cpp-2026.1 intel-oneapi-mkl-devel-2026.1
apt-get install -y -qq --no-install-recommends libze-dev libze1 || echo "note: libze-dev not in the 22.04 archive (the build finds the headers in oneAPI)"
pip3 install --no-cache-dir cmake ninja patchelf zstandard
rm -rf /var/lib/apt/lists/*
ls /opt/intel/oneapi
bash -c '. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; icpx --version | head -2'
ldd --version | head -1
echo "image_install: done"
