#!/bin/sh
# Build the Strata CUDA engine for an arm64 NVIDIA Linux computer - an NVIDIA DGX Spark (GB10, sm_121) or a Jetson AGX
# Thor (sm_110) - into a ready-made engine folder.
#
# Runs on arm64 Linux with a CUDA 13 toolkit (13.0 is the release toolkit), on the machine itself.
#
#   engine/spark/build_engine.sh                    # engine + picture reader -> ./out-spark/engine
#   BUILD_VISION=0 engine/spark/build_engine.sh     # text only (faster)
#   ARCHS="121" OUT=/tmp/eng JOBS=8 engine/spark/build_engine.sh
#   ARCHS="121;110" engine/spark/build_engine.sh    # machine code for the Spark and the Thor in one binary (the release shape)
#   SHAPE=q4_lite engine/spark/build_engine.sh      # the engine of a model shape (tools/packaging/shape_build.sh)
#   STRATA_CMAKE_EXTRA="-DSTRATA_GEOMETRY_FILE=/abs/path/geometry.hpp"   more configure arguments for the engine build
#
# Without ARCHS the card in this computer is asked for (nvidia-smi's compute capability): a Spark answers 12.1 and gets
# 121, a Jetson AGX Thor answers 11.0 and gets 110; with no answer 121 stays the default.  The last name in ARCHS also
# carries the PTX (compute_XXX), as before.
#
# The result is the folder setup.py keeps a ready-made engine in: copy it to Strata/engine on the Spark or the Thor and run
# ./setup.sh there (docs/DGX_SPARK_LINUX.md).  tools/packaging/build_cuda_linux_aarch64.sh runs this and then makes the engine
# package for the signed feed.  The flags are tools/packaging/build_cuda_linux.sh's (the release build), for arm64:
# STRATA_PORTABLE makes ggml-cpu a baseline Armv8.2 build (dotprod + fp16 + i8mm, what a Grace CPU has) instead of the build
# host's, and both programs find the CUDA libraries beside themselves ($ORIGIN), never the toolkit they were built with.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
archs=${ARCHS:-}
if [ -z "$archs" ]; then
  # the card in this computer: a DGX Spark answers 12.1 (sm_121), a Jetson AGX Thor 11.0 (sm_110); no answer keeps 121, the old default
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null | head -1)
  case "$cc" in
    11.0) archs=110 ;;
    12.1) archs=121 ;;
    *)    archs=121 ;;
  esac
fi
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
. "$repo/tools/packaging/shape_build.sh"; shape_setup "$repo"
. "$repo/tools/packaging/symbols_build.sh"   # sym_cmake: -DSTRATA_KEEP_SYMBOLS=ON (the symbol files are split off by the package script, tools/packaging/build_cuda_linux_aarch64.sh)

real=""; for a in $(echo "$archs" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}
last=$(echo "$archs" | tr ';,' '  ' | awk '{print $NF}')
cd "$repo"
"$cmake" -G Ninja -S engine -B "$build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
    "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" ${STRATA_CMAKE_EXTRA:-} $shape_cmake $sym_cmake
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

# SHAPE=q4_lite: the package carries TWO programs, `strata` (the GGUF engine above) and `strata-q4-lite` (the standalone host of the owner's .strata
# files, engine/src/q4lite: its own CMake project, the main engine CMake does not build it); as tools/packaging/build_cuda_linux.sh does on x86.
# Without SHAPE nothing here changes.
q4lite_bin=""
if [ "${SHAPE:-}" = q4_lite ] && [ -f engine/src/q4lite/CMakeLists.txt ]; then
  q4a=$(echo "$archs" | tr ',' ';')      # 121 on a GB10 (Q4-CORE's q4lite CMake takes the list as CMAKE_CUDA_ARCHITECTURES)
  q4build=${Q4LITE_BUILD:-$repo/build-q4lite-spark}
  "$cmake" -G Ninja -S engine/src/q4lite -B "$q4build" -DCMAKE_BUILD_TYPE=Release "-DQ4LITE_CUDA_ARCH=$q4a" -DQ4LITE_VENDORED_ZSTD=ON \
      -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN'
  "$cmake" --build "$q4build" --target strata-q4-lite -j "$jobs"
  q4lite_bin="$q4build/strata-q4-lite"
fi

if [ "${BUILD_VISION:-1}" = 1 ]; then
  # strata-vision is Strata's own reader (terminal/tools/vision/own): no llama.cpp source
  # The reader moved from tools/vision to terminal/tools/vision in the 0.2.16 layout move. A
  # $vision_dir left behind by an older checkout carries a cache naming the old source, and cmake
  # stops with "does not match the source used to generate cache" - which names no path the operator
  # can guess at. Start that directory over instead of failing the whole engine package.
  if [ -f "$vision_dir/CMakeCache.txt" ] &&
     ! grep -qx "CMAKE_HOME_DIRECTORY:INTERNAL=$repo/terminal/tools/vision" "$vision_dir/CMakeCache.txt"; then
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
[ -n "$q4lite_bin" ] && cp "$q4lite_bin" "$out/strata-q4-lite"
[ -f "$build/libstrata_kq.so" ] && cp "$build/libstrata_kq.so" "$out/"
vision_json=""
if [ "${BUILD_VISION:-1}" = 1 ] && [ -f "$vision_dir/bin/strata-vision" ]; then
  cp "$vision_dir/bin/strata-vision" "$out/"
  vision_json=", \"vision_archs\": \"$archs\""
fi
# the CUDA libraries the engine loads (cuBLAS, cuBLASLt, cudart) go beside it: the Spark needs only its driver
"$py" tools/packaging/collect_libs.py --binary "$build/strata" --search /usr/local/cuda/lib64 --out "$out" --also 'libcublasLt.so*'
if [ -n "$q4lite_bin" ]; then      # the second program: its libraries beside it too, and its own version check
  "$py" tools/packaging/collect_libs.py --binary "$q4lite_bin" --search /usr/local/cuda/lib64 --out "$out"
  said=$(env LD_LIBRARY_PATH="$out" "$out/strata-q4-lite" --version | head -n 1)
  [ "$said" = "strata-q4-lite $ver" ] || { echo "build_engine.sh: strata-q4-lite --version says '$said', not 'strata-q4-lite $ver'" >&2; exit 1; }
  echo "build_engine.sh: $said"
fi
echo "{\"version\": \"$ver\", \"source\": \"engine/spark/build_engine.sh\", \"platform\": \"linux-aarch64\", \"archs\": \"$archs\", \"ptx\": true, \"cuda\": \"$cudafull\", \"portable\": true$vision_json}" > "$out/BUILD.json"
"$out/strata" --version 2>/dev/null || true
echo "built: $out"
