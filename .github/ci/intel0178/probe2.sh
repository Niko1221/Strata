#!/bin/bash
# Second probe: can the runner pull a base image and reach the oneAPI apt repo and Hugging Face from a container?  Read only apart from one image pull.
set +e
echo "== proxy variables (names and hosts only)"
env | grep -i -E '^(http|https|no|all)_proxy=' | sed 's/=.*@/=***@/'
echo "== docker daemon proxy / images"
docker info 2>/dev/null | grep -i -E 'proxy|Docker Root|Storage Driver|Runtimes|Cgroup' | head
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' 2>&1 | head -20
docker ps --format '{{.Names}} {{.Image}}' 2>&1 | head
echo "== pull ubuntu:22.04"
time timeout 300 docker pull ubuntu:22.04 2>&1 | tail -3
echo "== from a container: apt reachability with the proxy passed through"
docker run --rm --network host -e http_proxy -e https_proxy -e HTTP_PROXY -e HTTPS_PROXY -e no_proxy ubuntu:22.04 bash -c 'apt-get update -qq 2>&1 | tail -3; apt-get install -y -qq --no-install-recommends curl ca-certificates 2>&1 | tail -2; curl -sS -o /dev/null -w "intel apt key %{http_code}\n" --connect-timeout 20 https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB; curl -sS -o /dev/null -w "hf %{http_code}\n" --connect-timeout 20 -I https://huggingface.co; curl -sS -o /dev/null -w "pypi %{http_code}\n" --connect-timeout 20 -I https://pypi.org/simple/pip/'
echo "== host oneAPI versions"
ls /opt/intel/oneapi/compiler /opt/intel/oneapi/mkl 2>&1 | head
echo "== host pip / venv"
python3 -m venv --help >/dev/null 2>&1 && echo "venv ok"
python3 -m pip --version 2>&1 | head -1
echo "== disk of docker root"
df -h /opt/data 2>&1 | tail -2
