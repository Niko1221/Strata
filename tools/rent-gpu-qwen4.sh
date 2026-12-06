#!/usr/bin/env bash
# tools/rent-gpu-qwen4.sh - one run on a rented CUDA box: build Strata for Qwen4-35B-A3B, fetch one quant, check
# the file, pack it, and run the first gate.  Every step is skipped when its output already exists, so a failed or
# interrupted run resumes where it stopped.
#
#   bash tools/rent-gpu-qwen4.sh                       # UD-IQ2_XS into ~/qwen4
#   QUANT=UD-IQ3_XXS bash tools/rent-gpu-qwen4.sh
#   REPO_URL=git@github.com:you/Strata.git bash tools/rent-gpu-qwen4.sh
#
# Environment:
#   QUANT        Unsloth quant to fetch (default UD-IQ2_XS).  8 GB cards: UD-IQ1_S or UD-IQ2_XS.
#   WORK         where the checkout, model and pack live (default $HOME/qwen4)
#   REPO_URL     the Strata checkout to build (default upstream).  Use your fork if the port is only there.
#   PATCH        a patch to apply after cloning (default <repo root>/qwen4-35b-a3b.patch when it exists)
#   ARCH         CMAKE_CUDA_ARCHITECTURES (default: read from nvidia-smi; 86/89/80/120 for 3090/4090/A100/5090)
#   SKIP_BUILD=1 / SKIP_DOWNLOAD=1 / SKIP_GATE=1
#
# What it does NOT do: it does not prove anything about RDNA1 (gfx1010).  A rented CUDA card proves the geometry,
# the MTP arithmetic, the merged-weight split, the PLE path and the output parity - not your own card.
set -euo pipefail

# AutoDL images put conda and the CUDA toolkit on PATH, but not always first (the system python3 3.10 wins), and
# /etc/pip.conf points at mirrors.aliyun.com, which answers 403 on this instance while pypi.org is reachable.
for _d in /root/miniconda3/bin /usr/local/cuda/bin; do
    if [ -d "$_d" ]; then PATH="$_d:$PATH"; fi
done
export PATH
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}

# AutoDL's academic proxy: GitHub answers at 45 KB/s here without it and about 6 MB/s with it.
if [ -f /etc/network_turbo ]; then . /etc/network_turbo >/dev/null 2>&1 || true; fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

QUANT="${QUANT:-UD-IQ3_XXS}"   # IQ2_XS ships IQ2_S down projections, which the GPU kernels do not have
if [ -z "${WORK:-}" ]; then
    # AutoDL keeps the system disk small and gives the data disk at /root/autodl-tmp; 36 GB of model does not fit
    # on the former.
    if [ -d /root/autodl-tmp ]; then WORK=/root/autodl-tmp/qwen4; else WORK="$HOME/qwen4"; fi
fi
REPO_URL="${REPO_URL:-https://github.com/Niko1221/Strata.git}"
# Keep every cache on the data disk: AutoDL's system disk is 30 GB and a modelscope download staged in ~/.cache
# would fill it before the model is even unpacked.
mkdir -p "$WORK/.cache/modelscope" "$WORK/.cache/hf" "$WORK/.cache/pip"
export MODELSCOPE_CACHE="$WORK/.cache/modelscope"
export HF_HOME="$WORK/.cache/hf"
export PIP_CACHE_DIR="$WORK/.cache/pip"
if [ -z "${PATCH:-}" ]; then
    PATCH=""
    for c in "$ROOT/qwen4-35b-a3b.patch" "$HERE/qwen4-35b-a3b.patch" "$PWD/qwen4-35b-a3b.patch"; do
        if [ -f "$c" ]; then PATCH="$c"; break; fi
    done
fi
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
SKIP_GATE="${SKIP_GATE:-0}"

say()  { printf '\n=== %s ===\n' "$*"; }
info() { printf '  %s\n' "$*"; }
die()  { printf '\nerror: %s\n' "$*" >&2; exit 1; }

# The conda interpreter, not whatever /usr/bin/python3 is: that one has no modelscope and no mirror.
PY=""
if [ -x /root/miniconda3/bin/python3 ]; then PY=/root/miniconda3/bin/python3
elif command -v python3 >/dev/null; then PY=$(command -v python3); fi
[ -n "$PY" ] || die "no python3 (AutoDL images have /root/miniconda3/bin/python3)"

# ---- 0. the box -------------------------------------------------------------------------------------------
say "0. this box"
HAVE_GPU=1
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/  /'
else
    # AutoDL's "no GPU" mode: everything except the last step runs on the CPU, so the download, the build and the
    # pack cost almost nothing.  Switch the instance to a GPU afterwards and rerun with SKIP_BUILD=1 SKIP_DOWNLOAD=1.
    HAVE_GPU=0
    SKIP_GATE=1
    info "no nvidia-smi: CPU phase (AutoDL 无卡模式); the gate is skipped and the build needs ARCH=<card>"
fi
VRAM_MIB=0
if [ "$HAVE_GPU" = 1 ]; then
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
    VRAM_MIB="${VRAM_MIB:-0}"
fi
RAM_GB=$(awk '/MemTotal/{printf "%d", $2/1024/1024}' /proc/meminfo)
DISK_GB=$(df -Pk "$(dirname "$WORK")" 2>/dev/null | awk 'NR==2{printf "%d", $4/1024/1024}')
DISK_GB="${DISK_GB:-0}"
SYS_GB=$(df -Pk / 2>/dev/null | awk 'NR==2{printf "%d", $4/1024/1024}')
SYS_GB="${SYS_GB:-0}"
info "VRAM ${VRAM_MIB} MiB, RAM ${RAM_GB} GB, data disk ${DISK_GB} GB, system disk ${SYS_GB} GB"
[ "$SYS_GB" -ge 8 ] || info "warning: under 8 GB free on /: the caches are on $WORK, but pip and /tmp still write there"
[ "$VRAM_MIB" -ge 20000 ] || [ "$HAVE_GPU" = 0 ] || info "warning: under 20 GB of VRAM; the port still runs, the expert cache is just smaller"
[ "$RAM_GB" -ge 30 ] || info "warning: under 30 GB of RAM; the experts stream from the SSD and IQ2_XS is the limit"
[ "$DISK_GB" -ge 55 ] || die "less than 55 GB free: ${QUANT} plus the pack plus the build need about that"

# ---- 1. tools ----------------------------------------------------------------------------------------------
say "1. tools"
need=()
for t in git cmake ninja patch curl tar; do command -v "$t" >/dev/null || need+=("$t"); done
if [ ${#need[@]} -gt 0 ]; then
    info "installing: ${need[*]}"
    if [ "$(id -u)" = 0 ]; then
        apt-get update -qq && apt-get install -y -qq git cmake ninja-build patch curl tar
    elif command -v sudo >/dev/null; then
        sudo apt-get update -qq && sudo apt-get install -y -qq git cmake ninja-build patch curl tar patch curl tar
    else
        die "missing ${need[*]} and no root/sudo to install them"
    fi
fi
"$PY" -c 'import numpy' 2>/dev/null || "$PY" -m pip install -q numpy
command -v nvcc >/dev/null || die "no nvcc: this image has no CUDA toolkit. On AutoDL pick a PyTorch 2.x + CUDA 12.x image."
# engine/CMakeLists.txt:12 wants 3.24; Ubuntu 22.04 ships 3.22, and this build needs C++20.  pip's wheel is the
# least invasive upgrade on an image whose system cmake is too old.
CMAKE_VER=$(cmake --version 2>/dev/null | head -1 | awk '{print $3}')
if [ -z "$CMAKE_VER" ] || [ "$(printf '%s\n3.24\n' "$CMAKE_VER" | sort -V | tail -1)" != "$CMAKE_VER" ]; then
    info "cmake ${CMAKE_VER:-none} is older than 3.24: installing a newer one with pip"
    "$PY" -m pip install -q "cmake>=3.28"
    hash -r
    info "cmake now $(cmake --version | head -1 | awk '{print $3}')"
fi
info "python $("$PY" --version 2>&1) at $PY"

# ---- 2. checkout + the port ---------------------------------------------------------------------------------
say "2. checkout"
mkdir -p "$WORK"
SRC="$WORK/Strata"
if [ ! -f "$SRC/engine/CMakeLists.txt" ]; then
    rm -rf "$SRC"
    if [ "${USE_GIT:-0}" = 1 ]; then
        git clone --depth 1 "$REPO_URL" "$SRC"
    else
        # git's pack transfer drops on this link ("invalid index-pack output"); the tarball does not.  The patch
        # still applies with `patch -p1`, which does not need a repository.
        # pinned: the patch is generated against this commit; upstream's main moves and the hunks stop applying
        STRATA_REF=${STRATA_REF:-781d7d55abe30e99eb9394a8601f68536cf99f6c}
        info "fetching upstream at $STRATA_REF"
        curl -L --fail --retry 5 -o "$WORK/strata.tar.gz" \
            https://codeload.github.com/Niko1221/Strata/tar.gz/${STRATA_REF}
        mkdir -p "$SRC"
        tar -xzf "$WORK/strata.tar.gz" -C "$SRC" --strip-components=1
    fi
else
    info "reusing $SRC"
fi
cd "$SRC"
if [ ! -f engine/include/strata/core/geometries/qwen4_35b_a3b.hpp ]; then
    [ -f "$PATCH" ] || die "the checkout has no qwen4_35b_a3b geometry and no patch at $PATCH.
  Either push the port to a fork and set REPO_URL=<fork> USE_GIT=1, or copy qwen4-35b-a3b.patch next to this script."
    info "applying $PATCH"
    if [ -d .git ] && git apply --3way "$PATCH" 2>/dev/null; then :
    elif ! patch -p1 --forward --batch < "$PATCH"; then
        die "the patch does not apply to this checkout - rebase it"
    fi
fi
[ -f engine/include/strata/core/geometries/qwen4_35b_a3b.hpp ] || die "the geometry header is still missing"
info "port present"

# ---- 3. build ----------------------------------------------------------------------------------------------
if [ "$SKIP_BUILD" != 1 ]; then
    say "3. build"
    if [ -z "${ARCH:-}" ]; then
        ARCH=""
        if command -v nvidia-smi >/dev/null; then
            ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.') || true
        fi
        if [ -z "$ARCH" ]; then
            die "pass ARCH=86|89|80|120 (3090, 4090, A100, 5090).  On a no-GPU instance this is the card you will switch to."
        fi
    fi
    info "CUDA arch sm_$ARCH"
    cmake -S engine -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
        -DSTRATA_GEOMETRY=qwen4_35b_a3b \
        -DSTRATA_BUILD_TESTS=OFF >/dev/null
    cmake --build build -j "$(nproc)"
fi
BIN="$SRC/build/strata"
[ -x "$BIN" ] || die "no $BIN after the build"
GOT=$("$BIN" --geometry)
[ "$GOT" = "qwen4_35b_a3b" ] || die "--geometry says '$GOT', not qwen4_35b_a3b: this binary was built for another shape"
"$BIN" --families | grep -q qwen4exp || die "--families does not list qwen4exp"
info "engine: $GOT"

# ---- 4. model ----------------------------------------------------------------------------------------------
MODEL="$WORK/model"
if [ "$SKIP_DOWNLOAD" != 1 ]; then
    say "4. model ($QUANT)"
    # The modelscope CLI pulls ~15 packages; its HTTP API needs none.  modelscope.cn is reachable and fast here, so
    # list the quant's files with the API and let curl stream them (resumable: -C -).
    "$PY" - "$QUANT" "$MODEL" <<'PY'
import json, os, subprocess, sys, urllib.parse, urllib.request

quant, out = sys.argv[1], sys.argv[2]
repo = "unsloth/Qwen4-35B-A3B-GGUF"
api = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
with urllib.request.urlopen(api, timeout=30) as r:
    files = json.load(r)["Data"]["Files"]
want = [f for f in files if f.get("Type") == "blob" and f["Path"].startswith(quant + "/")]
if not want:
    sys.exit(f"no files under {quant}/ in {repo}")
for f in want:
    dst = os.path.join(out, f["Path"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == f["Size"]:
        print("have", f["Path"], flush=True)
        continue
    url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{urllib.parse.quote(f['Path'])}"
    print("get ", f["Path"], f"{f['Size']/2**30:.1f} GiB", flush=True)
    subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", dst, url], check=True)
PY
fi
G1=$(find "$MODEL" -name "*-00001-of-00002.gguf" | head -1)
G2=$(find "$MODEL" -name "*-00002-of-00002.gguf" | head -1)
[ -n "$G1" ] || die "no shard 1 under $MODEL (the download failed, or the quant name is wrong)"
info "shard 1: $G1"
PRE=()
if [ -n "${G2:-}" ]; then PRE=(--engram "$G2"); info "engram:  $G2"; fi

# ---- 5. check the file before trusting it ------------------------------------------------------------------
say "5. pre-flight"
"$PY" tools/gguf_qwen4_preflight.py "$G1" "${PRE[@]}" || die "the pre-flight failed: fix the file/quant before packing"

# ---- 6. pack -----------------------------------------------------------------------------------------------
say "6. pack"
PACK="$WORK/pack"
if [ ! -f "$PACK/index.txt" ]; then
    "$PY" terminal/tools/iq_pack.py --gguf "$G1" --out "$PACK" --compat-bf16
else
    info "reusing $PACK"
fi

# ---- 7. first gate -----------------------------------------------------------------------------------------
if [ "$SKIP_GATE" != 1 ]; then
    say "7. gate: load and decode 8 tokens"
    # 248045 is the token the engine's own self-check uses for a one-token prompt; --tokens is required because a
    # source build has no tokenizer.  No --mtp: the in-file MTP block is the one item this port has not verified.
    PLE=()
    if [ -n "${G2:-}" ]; then PLE=(--ple-gguf "$G2"); fi
    "$BIN" --pack "$PACK" --native "$G1" "${PLE[@]}" \
        --tokens 248045 --max-new 8 --greedy \
        --max-context 4096 --kv int8 --expert-cache auto --spec 2 --prefill 512 \
        --pool-workers "$(nproc)" --stats 2>&1 | tee "$WORK/gate.log" | tail -20
    grep -q "tok/s" "$WORK/gate.log" || die "the gate produced no tok/s line: see $WORK/gate.log"
fi

say "done"
info "engine   $BIN"
info "pack     $PACK"
info "model    $G1"
info "next     $BIN --serve --pack $PACK --native $G1 ${G2:+--ple-gguf $G2} --max-context 32768 --kv int8"
info "the server: terminal/serve/server.py --engine $BIN --config strata-qwen4.json"






