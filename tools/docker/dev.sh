#!/usr/bin/env bash
# Build and run the Strata source-development container.
#
#   tools/docker/dev.sh build          build the image (a local CUDA 12.x devel base + cmake/ninja/g++ + test Python)
#   tools/docker/dev.sh run            start it in the background, with the checkout and /data mounted
#   tools/docker/dev.sh shell          bash inside it (workdir /work/Strata)
#   tools/docker/dev.sh exec <cmd...>  run one command inside it
#   tools/docker/dev.sh status         image and container state
#   tools/docker/dev.sh stop|rm        stop / remove the container (the image is kept)
#
# Overridable: STRATA_DEV_IMAGE, STRATA_DEV_NAME, STRATA_DATA, CUDA_IMAGE, CUDAARCHS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME="${STRATA_DEV_NAME:-strata-dev}"
IMAGE="${STRATA_DEV_IMAGE:-strata-dev:local}"
# Prefer a CUDA devel base that is already present, so an offline or mirrored host needs no pull.
pick_cuda_image() {
  if [ -n "${CUDA_IMAGE:-}" ]; then printf %s "$CUDA_IMAGE"; return; fi
  local c
  for c in \
    nvidia/cuda:12.9.2-devel-ubuntu24.04 \
    swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 \
    nvidia/cuda:12.8.1-devel-ubuntu22.04; do
    if docker image inspect "$c" >/dev/null 2>&1; then printf %s "$c"; return; fi
  done
  printf %s nvidia/cuda:12.9.2-devel-ubuntu24.04
}
CUDA_IMAGE="$(pick_cuda_image)"
DATA="${STRATA_DATA:-/data3/liyf/strata-docker/data}"
CUDA_ARCH="${CUDAARCHS:-75}"

exists() { docker container inspect "$NAME" >/dev/null 2>&1; }

case "${1:-}" in
  build)
    echo "building $IMAGE from $CUDA_IMAGE"
    docker build --build-arg CUDA_IMAGE="$CUDA_IMAGE" -t "$IMAGE" -f "$ROOT/tools/docker/Dockerfile.dev" "$ROOT/tools/docker"
    ;;
  run)
    if exists; then
      docker start "$NAME" >/dev/null
      echo "$NAME already exists; started it. Use '$0 shell'."
      exit 0
    fi
    docker run -d --init --name "$NAME" \
      --gpus all --ipc=host --shm-size=8g \
      --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$(id -un)" -e CUDAARCHS="$CUDA_ARCH" \
      -v "$ROOT:/work/Strata" -v "$DATA:/data" \
      -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
      -w /work/Strata "$IMAGE" sleep infinity >/dev/null
    echo "started $NAME (image $IMAGE, repo $ROOT -> /work/Strata, data $DATA -> /data, CUDAARCHS=$CUDA_ARCH)"
    ;;
  shell)
    docker exec -it "$NAME" bash
    ;;
  exec)
    shift
    docker exec -i "$NAME" "$@"
    ;;
  status)
    docker image inspect "$IMAGE" --format 'image {{.RepoTags}} {{.Id}}' 2>/dev/null || echo "image $IMAGE: missing (run '$0 build')"
    if exists; then docker container inspect "$NAME" --format 'container {{.Name}} {{.State.Status}}'; else echo "container $NAME: missing (run '$0 run')"; fi
    ;;
  stop)
    docker stop "$NAME" >/dev/null && echo "stopped $NAME"
    ;;
  rm)
    docker rm -f "$NAME" >/dev/null && echo "removed $NAME"
    ;;
  *)
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
