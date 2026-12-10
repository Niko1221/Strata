#!/usr/bin/env bash
# strata-sycl-c1.sh — task C1 task card (C1) launcher: a copy of terminal/serve/strata-sycl-models.sh
# (itself a task-local copy of engine/sycl/serve/strata-sycl.sh, task serve task card) with ONE further
# addition: the repo is ALSO mounted at its own host path, so a run config may name model/asset
# files with host-visible paths (e.g. <repo>/Strata-data/models/coder-IQ1_M/*.gguf). The bench
# runner hashes model files on the HOST (strata_cli/bench_facts.model_files_from -> Path.is_file),
# so a host-readable path in --native makes the standard-v1 run complete instead of
# "no model file could be hashed". Engine sources and the original wrappers are untouched;
# this file is task-local tooling. All strata-sycl-models.sh behaviour below is verbatim except
# the second ADDITION line (marked ADDITION C1).
set -euo pipefail
# (path note): this copy lives outside the repo (reports/C1-bench/tools/); the paths below are the
# same values the original strata-sycl.sh computes from its own location.
root=<repo>           # the repo, mounted at /work
repo_in=/work/engine
name=${STRATA_SYCL_NAME:-strata-sycl-serve}
docker rm -f "$name" >/dev/null 2>&1 || true
args=""
for a in "$@"; do args+=" $(printf '%q' "$a")"; done
declare -A setting=([STRATA_VERIFY_DEVICE_PLAN]=1 [STRATA_VERIFY_NO_HOST]=1 [STRATA_STAGER_THREADS]=12
                    [STRATA_CACHE_DIR]=/work/.strata-cache)
while IFS= read -r k; do
    case "$k" in
        STRATA_SYCL_*) ;;
        STRATA_*|ONEAPI_*|UR_*|IGC_*|SYCL_*|ZES_*|NEOReadDebugKeys|OverrideDefaultFP64Settings) setting[$k]=${!k} ;;
    esac
done < <(compgen -e)
envs=()
for k in "${!setting[@]}"; do
    case "${setting[$k]}" in "") ;; *) envs+=(-e "$k=${setting[$k]}") ;; esac
done
shm=()
if [ "${STRATA_SYCL_SHM:-1}" != 0 ] && [ -d /dev/shm ]; then shm=(-v /dev/shm:/dev/shm); fi
exec docker run --rm -i --name "$name" --device /dev/dri --oom-score-adj 1000 --stop-timeout 30 --no-healthcheck \
    --ulimit memlock=-1 \
    -v "$root:/work" \
    -v <model-store>:<model-store>:ro \
    -v "$root:$root" \
    "${shm[@]}" \
    "${envs[@]}" \
    "${STRATA_SYCL_IMAGE:-strata-sycl-dev}" \
    "cd $repo_in && exec ${STRATA_SYCL_BIN:-build-sycl-aot/strata}$args"
