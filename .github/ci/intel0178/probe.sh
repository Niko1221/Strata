#!/bin/bash
# What the Intel runner has: container runtime, oneAPI, glibc, disk, memory, GPU.  Read only.
set +e
echo "== who / where"
whoami; echo "HOME=$HOME"; echo "RUNNER_TEMP=${RUNNER_TEMP:-unset}"; echo "PWD=$PWD"
echo "== container runtimes"
docker --version 2>&1 | head -2
docker info --format '{{.ServerVersion}} {{.Driver}} root={{.DockerRootDir}}' 2>&1 | head -3
podman --version 2>&1 | head -2
id | head -1
echo "== os / glibc"
. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME"; uname -r
ldd --version | head -1
echo "== oneAPI"
ls /opt/intel/oneapi 2>&1 | head -30
set +u
. /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
icpx --version 2>&1 | head -2
echo "MKLROOT=${MKLROOT:-unset}"
command -v ocloc patchelf cmake ninja python3 git gh 2>&1
python3 --version
echo "== sycl-ls"
sycl-ls 2>&1 | head -20
echo "== disk / mem"
df -h "$HOME" "${RUNNER_TEMP:-/tmp}" / 2>&1
free -h
nproc
echo "== gpu"
ls /dev/dri 2>&1 | head
echo "== network (HF reachable?)"
curl -sS -o /dev/null -w "hf head %{http_code}\n" --connect-timeout 15 -I https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata 2>&1 | tail -1
echo "== apt packages we may need"
dpkg -l patchelf zstd libze1 libze-dev intel-ocloc 2>&1 | tail -6
echo "== existing cache dir"
ls -la "$HOME/strata-ci-cache" 2>&1 | head
