#!/bin/bash
# Build the Linux Intel SYCL package of this tree EXACTLY as the release does (tools/packaging/build_sycl_port_linux.sh, portable SPIR-V JIT) inside ubuntu:22.04 + oneAPI 2026.1.
# usage: build_pkg.sh <repo> <results dir> <package dir>
#   builds (or reuses) the image strata-ci/sycl-u2204:oneapi2026.1-v2, runs the packager, then verifies the package, writes the tar.gz and its sha256 into <package dir>.
set -uo pipefail
REPO=$(cd "${1:?repo}" && pwd); RES=${2:?results dir}; PKG=${3:?package dir}
mkdir -p "$RES" "$PKG"
IMG=${IMG_OVERRIDE:-strata-ci/sycl-u2204:oneapi2026.1-v2}
CA=/etc/ssl/certs/ca-certificates.crt
PROXY_ENV="-e http_proxy -e https_proxy -e HTTP_PROXY -e HTTPS_PROXY -e no_proxy -e NO_PROXY"
CA_ENV="-e SSL_CERT_FILE=/ci-ca.crt -e CURL_CA_BUNDLE=/ci-ca.crt -e REQUESTS_CA_BUNDLE=/ci-ca.crt -e PIP_CERT=/ci-ca.crt"
EXTRA_MNT=""
if [ "${OCLOC_HOST:-0}" = 1 ]; then chmod +x "$REPO/.github/ci/intel0178/ocloc_wrap.sh"; OC=$(readlink -f "$(command -v ocloc)"); EXTRA_MNT="-v /usr/lib/x86_64-linux-gnu:/host-lib:ro -v /usr/local/lib:/host-local-lib:ro -v $OC:/host-bin/ocloc:ro -v $REPO/.github/ci/intel0178/ocloc_wrap.sh:/usr/bin/ocloc:ro"; fi

if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  echo "== building image $IMG (one time; kept on the runner)"
  docker rm -f strata-ci-img-build >/dev/null 2>&1 || true
  docker run --name strata-ci-img-build --network host $PROXY_ENV -v "$CA":/ci-ca.crt:ro -v "$REPO/.github/ci/intel0178/image_install.sh":/image_install.sh:ro ubuntu:22.04 bash /image_install.sh \
    2>&1 | tee "$RES/image-build.log" | tail -n 40
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "IMAGE BUILD FAILED rc=$rc"; docker rm -f strata-ci-img-build >/dev/null 2>&1; exit 3; fi
  docker commit strata-ci-img-build "$IMG" >/dev/null
  docker rm strata-ci-img-build >/dev/null
fi
docker image inspect "$IMG" --format 'image {{.Id}} {{.Size}} bytes'

COMMIT=$(git -C "$REPO" rev-parse --short=12 HEAD)
echo "== building the package from $COMMIT"
OUTD=/src/out-port-sycl-linux
t0=$(date +%s)
docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp/ci-home -e TMPDIR=/tmp $PROXY_ENV $CA_ENV -e COMMIT="$COMMIT" -e OUT="$OUTD" -e AOT="${AOT:-}" \
  -v "$REPO":/src -v "$CA":/ci-ca.crt:ro $EXTRA_MNT -w /src "$IMG" \
  bash -c 'mkdir -p /tmp/ci-home && git config --global --add safe.directory /src && sh tools/packaging/build_sycl_port_linux.sh' 2>&1 | tee "$RES/build.log" | tail -n 60
rc=${PIPESTATUS[0]}
t1=$(date +%s)
echo "build rc=$rc in $((t1 - t0)) s"
[ "$rc" -eq 0 ] || exit 4

FOLDER=$(ls -d "$REPO"/out-port-sycl-linux/*-linux-x86_64-sycl-port | head -1)
NAME=$(basename "$FOLDER")
echo "package folder: $NAME"
rm -rf "$PKG/$NAME"; cp -a "$FOLDER" "$PKG/$NAME"
TGZ="strata-q4-lite-$NAME.tar.gz"
tar -C "$PKG" -czf "$PKG/$TGZ" "$NAME"
( cd "$PKG" && sha256sum "$TGZ" > "$TGZ.sha256" && cat "$TGZ.sha256" && ls -l "$TGZ" )
echo "$NAME" > "$RES/package-name.txt"
echo "$TGZ" > "$RES/package-tgz.txt"
echo "build_pkg: done"
