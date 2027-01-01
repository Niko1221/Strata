#!/bin/sh
# Build the Strata CUDA engine for arm64 Linux — NVIDIA DGX Spark (GB10, sm_121) and Jetson AGX Thor (sm_110) — into a ready-made engine folder.
#
# Runs on arm64 Linux with a CUDA 13 toolkit (13.0 is the release toolkit), on the Spark or Thor itself.
#
#   engine/spark/build_engine.sh                    # engine + picture reader -> ./out-spark/engine (sm_110 + sm_121)
#   BUILD_VISION=0 engine/spark/build_engine.sh     # text only (faster)
#   ARCHS="110;121" OUT=/tmp/eng JOBS=8 engine/spark/build_engine.sh
#   SHAPE=q4_lite engine/spark/build_engine.sh      # the engine of a model shape (tools/packaging/shape_build.sh)
#   SHAPE=nemochonk engine/spark/build_engine.sh    # standalone NemoChonk-Nano-95B-A7B CUDA engine (strata-nemochonk)
#   STRATA_CMAKE_EXTRA="-DSTRATA_GEOMETRY_FILE=/abs/path/geometry.hpp"   more configure arguments for the engine build
#
# The result is the folder setup.py keeps a ready-made engine in: copy it to Strata/engine on the Spark and run
# ./setup.sh there (docs/DGX_SPARK_LINUX.md).  tools/packaging/build_cuda_linux_aarch64.sh runs this and then makes the engine
# package for the signed feed.  The flags are tools/packaging/build_cuda_linux.sh's (the release build), for arm64:
# STRATA_PORTABLE makes ggml-cpu a baseline Armv8.2 build (dotprod + fp16 + i8mm, what a Grace CPU has) instead of the build
# host's, and both programs find the CUDA libraries beside themselves ($ORIGIN), never the toolkit they were built with.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
archs=${ARCHS:-110;121}
out=${OUT:-$repo/out-spark/engine}
build=${BUILD:-$repo/build-spark}
vision_dir=${BUILD_VISION_DIR:-$repo/build-vision-spark}
jobs=${JOBS:-$(nproc)}
py=${PYTHON:-python3}
cmake=${CMAKE:-cmake}

case "$(uname -s)-$(uname -m)" in
  Linux-aarch64|Linux-arm64) ;;
  *) echo "build_engine.sh: this builds on arm64 Linux (a DGX Spark or a Jetson AGX Thor)" >&2; exit 2 ;;
esac
# DGX OS keeps the toolkit outside PATH for a plain user; the release build's toolkit is 13.0
if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  PATH=/usr/local/cuda/bin:$PATH
  export PATH
fi
cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
case "$cudafull" in
  13.0|13.1) ;;
  13.2) echo "build_engine.sh: warning: CUDA 13.2.0 / 13.2.1 miscompiled the engine for sm_120 (13.2.2 is fixed;" \
             "docs/TROUBLESHOOTING.md); 13.0 is the release toolkit" >&2 ;;
  13.*) echo "build_engine.sh: note: CUDA $cudafull has not been tried for this build; 13.0 is the release toolkit" >&2 ;;
  *) echo "build_engine.sh: needs the CUDA 13 toolkit (nvcc here: ${cudafull:-missing})" >&2; exit 2 ;;
esac
. "$repo/tools/packaging/symbols_build.sh"   # sym_cmake: -DSTRATA_KEEP_SYMBOLS=ON (the symbol files are split off by the package script, tools/packaging/build_cuda_linux_aarch64.sh)

ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' "$repo/engine/CMakeLists.txt" | head -1)

if [ "${SHAPE:-}" = "nemochonk" ]; then
  # SHAPE=nemochonk: standalone NemoChonk-Nano-95B-A7B CUDA engine (`strata-nemochonk`) for DGX Spark (sm_121, Linux-aarch64)
  # The tree's CMake (engine/src/nemochonk) takes CMAKE_CUDA_ARCHITECTURES; the GB10 needs 121a (the family-specific "a" target:
  # block-scaled MMA, mxf8f6f4).  ARCHS=121 would build the plain sm_121 target.
  cd "$repo"
  nc_archs=${ARCHS:-121a}
  "$cmake" -G Ninja -S engine/src/nemochonk -B "$build" -DCMAKE_BUILD_TYPE=Release \
      "-DCMAKE_CUDA_ARCHITECTURES=$nc_archs" \
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
      ${STRATA_CMAKE_EXTRA:-} $sym_cmake
  # strata-nemochonk: the --serve / HTTP engine; ncx: the .strata v3.1 pack runtime (loader, tiers, codec-aware experts)
  "$cmake" --build "$build" --target strata-nemochonk ncx -j "$jobs"

  rm -rf "$out"
  mkdir -p "$out"
  cp "$build/strata-nemochonk" "$build/ncx" "$out/"
  "$py" tools/packaging/collect_libs.py --binary "$build/strata-nemochonk" --search /usr/local/cuda/lib64 --out "$out" --also 'libcublasLt.so*'
  "$py" tools/packaging/collect_libs.py --binary "$build/ncx" --search /usr/local/cuda/lib64 --out "$out" --also 'libcublasLt.so*'
  echo "{\"version\": \"$ver\", \"shape\": \"nemochonk\", \"binary\": \"strata-nemochonk\", \"binaries\": [\"strata-nemochonk\", \"ncx\"], \"source\": \"engine/spark/build_engine.sh\", \"platform\": \"linux-aarch64\", \"archs\": \"$nc_archs\", \"cuda\": \"$cudafull\"}" > "$out/BUILD.json"
  "$out/strata-nemochonk" --version
  echo "built: $out"
  exit 0
fi

. "$repo/tools/packaging/shape_build.sh"; shape_setup "$repo"
# A5 (#11491): q4_lite CUDA packages must be wide-window (W=128) so KQP/parallel defaults stay enabled.
q4lite_window_cmake=""
if [ "${SHAPE:-}" = q4_lite ]; then
  case " ${STRATA_CMAKE_EXTRA:-} " in
    *-DSTRATA_WINDOW_MAX_T*) ;;
    *) q4lite_window_cmake="-DSTRATA_WINDOW_MAX_T=128" ;;
  esac
fi

real=""; for a in $(echo "$archs" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}
last=$(echo "$archs" | tr ';,' '  ' | awk '{print $NF}')
cd "$repo"
# shellcheck disable=SC2086
"$cmake" -G Ninja -S engine -B "$build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_BUILD_HY4_FLASH=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
    "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" ${STRATA_CMAKE_EXTRA:-} $q4lite_window_cmake $shape_cmake $sym_cmake
# without llama.cpp's MMQ, as the x86 release builds since 0.2.14 (the MMQ build path left the tree in 0.2.16).
# Such a build turns Strata's fused prompt kernels on for every layer they cover (engine/src/prefill/prefill.cpp, own_only_switches.hpp), on the
# GB10 too: IQ3_S, UD-IQ4_XS and UD-Q4_K_XL ran 48 of 48 layers on them on a GB10 (par/RESULTS-SPARK-R1.md, 11-14 / 11-15), the rest
# takes the FP16 path.  On a GB10 (11-16, users' launch lines) this build gave the same tokens as the same source built with MMQ (IQ3_S and
# UD-Q4_K_XL, 125 of 125 requests each) and the same forced-token KL against the FP16 prompt path at 8,192 tokens (IQ3_S, bit-identical);
# against the released 0.1.59 engine its prompt time was 0.66 / 1.01 / 0.99 / 0.98 (IQ3_S) and 0.58 / 0.80 / 0.86 / 0.89 (UD-Q4_K_XL)
# at 256 / 2,048 / 8,192 / 32,000 tokens (medians of 5 interleaved pairs).  MMQ comparison builds come from the v0.2.15 tag.
. "$repo/tools/packaging/engine_targets.sh"
targets=$(engine_targets "$cmake" "$build")
# shellcheck disable=SC2086
"$cmake" --build "$build" --target $targets -j "$jobs"

# SHAPE=q4_lite: the package carries `strata` alone (one engine: owner decision 2026-12-14, AMD 2026-12-16); no script builds strata-q4-lite any more and package_engine.py
# refuses it in every package.

if [ "${BUILD_VISION:-1}" = 1 ]; then
  # strata-vision is Strata's own reader (terminal/tools/vision/own): no llama.cpp source
  # The reader moved from tools/vision to terminal/tools/vision in the 0.2.16 layout move. A
  # $vision_dir left behind by an older checkout carries a cache naming the old source, and cmake
  # stops with "does not match the source used to generate cache" - which names no path the operator
  # can guess at. Start that directory over instead of failing the whole engine package.  -F because $repo is
  # a path and not a pattern: with a checkout under a name carrying regex metacharacters (~/Strata[thor] for
  # instance) the pattern below never matches the cache the directory really has, and this would delete a good
  # vision build on every single run.
  if [ -f "$vision_dir/CMakeCache.txt" ] &&
     ! grep -qxF "CMAKE_HOME_DIRECTORY:INTERNAL=$repo/terminal/tools/vision" "$vision_dir/CMakeCache.txt"; then
    echo "build_engine.sh: $vision_dir holds a cache for a different source (the reader lives in terminal/tools/vision now); starting it over" >&2
    rm -rf "$vision_dir"
  fi
  "$cmake" -G Ninja -S terminal/tools/vision -B "$vision_dir" -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=ON \
      "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" $sym_cmake
  "$cmake" --build "$vision_dir" --target strata-vision -j "$jobs"
fi

ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
rm -rf "$out"
mkdir -p "$out"
cp "$build/strata" "$out/"
[ -f "$build/libstrata_kq.so" ] && cp "$build/libstrata_kq.so" "$out/"
vision_json=""
if [ "${BUILD_VISION:-1}" = 1 ] && [ -f "$vision_dir/bin/strata-vision" ]; then
  cp "$vision_dir/bin/strata-vision" "$out/"
  vision_json=", \"vision_archs\": \"$archs\""
fi
# the CUDA libraries the engine loads (cuBLAS, cuBLASLt, cudart) go beside it: the Spark needs only its driver
"$py" tools/packaging/collect_libs.py --binary "$build/strata" --search /usr/local/cuda/lib64 --out "$out" --also 'libcublasLt.so*'
# A5 (#11491): populate BUILD.json verify_max_t, kv_stream_chunk_guard, and kqp_fix from `strata --build-info`
binfo=$(env LD_LIBRARY_PATH="$out" "$out/strata" --build-info 2>/dev/null || true)
wmax=$("$py" -c 'import json, sys
try:
    d = json.loads(sys.argv[1])
    v = d.get("verify_max_t")
    print(v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else "")
except Exception:
    print("")' "$binfo")
kv_guard=$("$py" -c 'import json, sys
try:
    d = json.loads(sys.argv[1])
    g = d.get("kv_stream_chunk_guard")
    ok = (g is True) or (isinstance(g, int) and not isinstance(g, bool) and g >= 1) or (isinstance(g, str) and g.strip().lower() in ("1", "true", "yes", "on"))
    print("1" if ok else "0")
except Exception:
    print("0")' "$binfo")
[ -n "$wmax" ] || wmax=$(printf '%s\n' ${STRATA_CMAKE_EXTRA:-} $q4lite_window_cmake | sed -n 's/^-DSTRATA_WINDOW_MAX_T\(:STRING\)\{0,1\}=\([0-9][0-9]*\)$/\2/p' | tail -1)
if [ "${SHAPE:-}" = q4_lite ] && [ "${wmax:-0}" -lt 128 ]; then
  echo "build_engine.sh: q4_lite CUDA package requires verify_max_t >= 128 (got ${wmax:-unset})" >&2
  exit 1
fi
if [ "${SHAPE:-}" = q4_lite ] && [ "${wmax:-0}" -gt 8 ] && [ "${kv_guard:-0}" != "1" ]; then
  echo "build_engine.sh: q4_lite wide-window package (verify_max_t=${wmax}) requires kv_stream_chunk_guard=1 from --build-info" >&2
  exit 1
fi
window_json=""
[ -z "$wmax" ] || window_json=", \"verify_max_t\": $wmax"
[ "${kv_guard:-0}" != "1" ] || window_json="$window_json, \"kv_stream_chunk_guard\": true"
fix=$("$py" tools/packaging/kqp_fix.py cuda --repo "$repo") || { echo "build_engine.sh: kqp_fix.py failed" >&2; exit 1; }
[ -z "$fix" ] || window_json="$window_json, \"kqp_fix\": $fix"
echo "{\"version\": \"$ver\", \"source\": \"engine/spark/build_engine.sh\", \"platform\": \"linux-aarch64\", \"archs\": \"$archs\", \"ptx\": true, \"cuda\": \"$cudafull\", \"portable\": true$vision_json$window_json}" > "$out/BUILD.json"
"$out/strata" --version 2>/dev/null || true
echo "built: $out"
