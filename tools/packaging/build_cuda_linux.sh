#!/bin/sh
# Build the Linux CUDA engine package for the release feed.
#
#   VARIANT=cuda12 tools/packaging/build_cuda_linux.sh     # CUDA 12.9: GTX 10 (Pascal), Tesla P100, V100, the newer cards up to sm_89, and sm_120
#   VARIANT=cuda13 tools/packaging/build_cuda_linux.sh     # CUDA 13: RTX 20 and newer (sm_75 .. sm_120)
#   SHAPE=q4_lite tools/packaging/build_cuda_linux.sh      # the engine of a model shape, its own component (tools/packaging/shape_build.sh)
#
# STRATA_ISA_FLOOR (experimental, the engine's own switch in CMakeLists.txt): an older CPU than the AVX2 release baseline.
#   STRATA_ISA_FLOOR=avx VARIANT=cuda12 ARCHS=61 tools/packaging/build_cuda_linux.sh    # Sandy / Ivy Bridge: AVX, no AVX2 / FMA / F16C
#   STRATA_ISA_FLOOR=none VARIANT=cuda12 ARCHS=61 tools/packaging/build_cuda_linux.sh   # SSE4.2 + POPCNT: Nehalem / Westmere
# It cannot be combined with STRATA_PORTABLE (CMakeLists.txt refuses both), so the flag replaces the portable AVX2 baseline and
# the picture reader is built for the same floor. A floor build starts only on a CPU that has that floor, never on an older one.
#
# Run it on a Linux x86_64 box with the CUDA toolkit of that variant on PATH (nvcc; CUDA_HOME=<toolkit> names its lib64 for the library bundle when it is not /usr/local/cuda) and a Python 3 venv with requirements.txt and
# requirements-build.txt. A release build links no ggml and downloads nothing.
# The package lands in $OUT (default ./out-engine-<variant>, with -<floor> appended in an older-CPU build). Nothing is uploaded.
#
# The cuda12 package is the one the feed and docs/DOCKER.md offer to Pascal and Volta cards, so it needs machine code for sm_60,
# sm_61 and sm_70 and the -DSTRATA_EXPERIMENTAL_SM60=ON build (#3503: the 0.2.1 package had sm_75 / 86 / 89 only, and a P100
# container restarted in a loop with "this PC's GPU is sm_60"). tools/packaging/package_engine.py refuses a cuda12 package without them.
set -eu
variant=${VARIANT:-cuda13}
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
case "$variant" in
  # cuda12: 120 before 89, so the PTX (the last arch's) stays compute_89 for the cards between, and a Blackwell card that runs this
  # package (beside a Pascal / Volta card, or on a driver under 580.65) gets machine code instead of compiling the PTX at every start (#5784)
  cuda12) archs=${ARCHS:-60;61;70;75;80;86;120;89}; mindriver=575.51; sm60=ON ;;
  cuda13) archs=${ARCHS:-75;86;89;120}; mindriver=580.65; sm60=OFF ;;
  *) echo "build_cuda_linux.sh: VARIANT must be cuda12 or cuda13" >&2; exit 2 ;;
esac
# Experimental older-CPU build (the engine's STRATA_ISA_FLOOR): "avx" is Sandy / Ivy Bridge (AVX, no AVX2 / FMA / F16C),
# "none" is SSE4.2 + POPCNT (Nehalem / Westmere).  Empty is the normal AVX2 release engine.
floor=${STRATA_ISA_FLOOR:-}
case "$floor" in
  ""|avx|none) ;;
  *) echo "build_cuda_linux.sh: STRATA_ISA_FLOOR must be avx or none (got '$floor')" >&2; exit 2 ;;
esac
floor_suffix=""; [ -z "$floor" ] || floor_suffix="-$floor"
out=${OUT:-$repo/out-engine-$variant$floor_suffix}
build=${BUILD:-$repo/build-$variant$floor_suffix}
py=${PYTHON:-python3}
cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
case "$variant:$cudafull" in
  cuda12:12.*|cuda13:13.*) ;;
  *) echo "build_cuda_linux.sh: $variant needs the matching CUDA toolkit; nvcc here is ${cudafull:-missing}" >&2; exit 2 ;;
esac
if [ -n "$floor" ]; then
  # an older-CPU build replaces STRATA_PORTABLE (CMakeLists.txt: the two exclude each other); the picture reader takes the same floor
  engine_cpu_flags="-DSTRATA_ISA_FLOOR=$floor"
  vision_cpu_flags="-DSTRATA_PORTABLE=OFF -DSTRATA_ISA_FLOOR=$floor"
else
  engine_cpu_flags="-DSTRATA_PORTABLE=ON"
  vision_cpu_flags="-DSTRATA_PORTABLE=ON"
fi

real=""; for a in $(echo "$archs" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}
last=$(echo "$archs" | tr ';,' '  ' | awk '{print $NF}')
cd "$repo"
. "$repo/tools/packaging/shape_build.sh"; shape_setup "$repo"
# a shape package carries no RUNPATH of this machine (packaging/elf_check.py refuses it): the libraries are found beside the program
shape_rpath=""
[ -n "${SHAPE:-}" ] && shape_rpath='-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF -DCMAKE_INSTALL_RPATH=$ORIGIN'
. "$repo/tools/packaging/symbols_build.sh"
# STRATA_CMAKE_EXTRA: more configure arguments for the engine build, e.g. the model shape of a new family:
#   STRATA_CMAKE_EXTRA="-DSTRATA_GEOMETRY_FILE=/abs/path/geometry.hpp"   (or -DSTRATA_GEOMETRY=<name>)
# shellcheck disable=SC2086
cmake -G Ninja -S engine -B "$build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_EXPERIMENTAL_SM60=$sm60 -DSTRATA_NATIVE_EXPERTS=ON $engine_cpu_flags -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_BUILD_HY4_FLASH=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" ${STRATA_CMAKE_EXTRA:-} $shape_cmake $shape_rpath $sym_cmake
# (llama.cpp's MMQ and strata_kq left the tree in 0.2.16; MMQ comparison builds come from the v0.2.15 tag)
. "$repo/tools/packaging/engine_targets.sh"
targets=$(engine_targets cmake "$build")
# shellcheck disable=SC2086
cmake --build "$build" --target $targets -j "$(nproc)"

# One engine (owner decision 2026-12-14, release 0.2.32): a CUDA package carries `strata` ALONE, every Qwen4 .strata tier runs on it; strata-q4-lite is built for AMD only (build_hip_linux.sh)
# and package_engine.py refuses it in a cuda package (Q4LITE_PACKAGE_BACKENDS).  q4lite_in_cuda_package is the switch of this script: 0 skips the program below (1 only for a lab build; the package step then refuses it).
q4lite_in_cuda_package=${Q4LITE_IN_CUDA_PACKAGE:-0}
# (what it was: SHAPE=q4_lite made TWO programs, `strata` (the GGUF engine built above) and `strata-q4-lite` (the standalone host of the
# owner's .strata files, engine/src/q4lite: its own CMake project, the main engine CMake does not build it).  Its arch lists are Q4-CORE's.
q4lite_bin=""
if [ "${SHAPE:-}" = q4_lite ] && [ "$q4lite_in_cuda_package" = 1 ] && [ -f engine/src/q4lite/CMakeLists.txt ]; then
  # cuda13: -DQ4LITE_BW_Q4=ON compiles in the NVIDIA paths an RTX 50 owner can opt in to (STRATA_NV_Q4=1 / STRATA_BW_Q4=1) and adds an
  # sm_120a image to the sm_120 one.  With neither switch set the program is the stock one (same kernels, same start): REVIEW-NV, 0.1.76.
  case "$variant" in cuda12) q4a="60;61;70;75;80;86;89;120"; q4bw="" ;; *) q4a="75;86;89;120"; q4bw="-DQ4LITE_BW_Q4=ON" ;; esac
  q4build=${Q4LITE_BUILD:-$repo/build-q4lite-$variant$floor_suffix}
  # shellcheck disable=SC2086
  cmake -G Ninja -S engine/src/q4lite -B "$q4build" -DCMAKE_BUILD_TYPE=Release "-DQ4LITE_CUDA_ARCH=$q4a" -DQ4LITE_VENDORED_ZSTD=ON -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 $q4bw $shape_rpath
  cmake --build "$q4build" --target strata-q4-lite -j "$(nproc)"
  q4lite_bin="$q4build/strata-q4-lite"
fi

# The picture reader is built for the SAME architectures as the engine (#3669: a reader reused from an older build had no sm_60, and on
# a Pascal card the engine ran while the reader died with "device kernel image is invalid"). BUILD_VISION=0 ships a text-only package.
vision_dir=${BUILD_VISION_DIR:-$repo/build-vision-$variant$floor_suffix}
if [ "${BUILD_VISION:-1}" = 1 ]; then
  # strata-vision is Strata's own reader (terminal/tools/vision/own): no llama.cpp source
  cmake -G Ninja -S terminal/tools/vision -B "$vision_dir" -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON $vision_cpu_flags "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" $sym_cmake
  cmake --build "$vision_dir" --target strata-vision -j "$(nproc)"
fi

ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
portable_json=true floor_json=""
if [ -n "$floor" ]; then
  portable_json=false floor_json=", \"isa_floor\": \"$floor\""
fi
stage=$(mktemp -d "${TMPDIR:-/tmp}/strata-engine-stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$build/strata" "$stage/"
[ -n "$q4lite_bin" ] && cp "$q4lite_bin" "$stage/strata-q4-lite"
[ -f "$build/libstrata_kq.so" ] && cp "$build/libstrata_kq.so" "$stage/"
vision_json=""
if [ -f "$vision_dir/bin/strata-vision" ]; then
  cp "$vision_dir/bin/strata-vision" "$stage/"
  vision_json=", \"vision_archs\": \"$archs\""        # package_engine.py refuses a reader whose archs do not cover the engine's
fi
echo "{\"version\": \"$ver\", \"source\": \"tools/packaging/build_cuda_linux.sh\", \"archs\": \"$archs\", \"cuda\": \"$cudafull\", \"portable\": $portable_json$floor_json$vision_json}" > "$stage/BUILD.json"
# the symbol files (owner decision 2026-11-25): split off the stage copies, before package_engine.py hashes them; stored outside the package
symbols_keep elf "$repo" "$(if [ -n "${SHAPE:-}" ]; then echo "strata-$(echo "$SHAPE" | tr _ -)"; else echo strata-engine; fi)-$ver-linux-x86_64-cuda-$variant$floor_suffix" "$stage/strata" $( [ -f "$stage/strata-vision" ] && echo "$stage/strata-vision" )
"$py" tools/packaging/collect_libs.py --binary "$build/strata" --search "${CUDA_HOME:-/usr/local/cuda}/lib64" --out "$stage" --also 'libcublasLt.so*'
shape_check env LD_LIBRARY_PATH="$stage" "$stage/strata"
if [ -n "$q4lite_bin" ]; then      # the second program: its libraries beside it too, and its own version check
  "$py" tools/packaging/collect_libs.py --binary "$q4lite_bin" --search "${CUDA_HOME:-/usr/local/cuda}/lib64" --out "$stage"
  said=$(env LD_LIBRARY_PATH="$stage" "$stage/strata-q4-lite" --version | head -n 1)
  [ "$said" = "strata-q4-lite $ver" ] || { echo "build_cuda_linux.sh: strata-q4-lite --version says '$said', not 'strata-q4-lite $ver'" >&2; exit 1; }
  echo "build_cuda_linux.sh: $said"
fi
arch_args=""; for a in $(echo "$archs" | tr ';,' '  '); do arch_args="$arch_args --arch sm_$a"; done
mkdir -p "$out"
# shellcheck disable=SC2086
"$py" tools/packaging/package_engine.py --src "$stage" --backend cuda --version "$ver" --out "$out" $arch_args --arch "compute_$last" \
    --min-driver nvidia=$mindriver --variant "$variant" --platform linux-x86_64 --build-id "release-${ver}-${variant}${floor_suffix}-${cudafull}" \
    --include SYSTEM-LIBS.txt --include 'libstrata_kq*' --include 'licenses/*' $shape_pkg $( [ -n "$q4lite_bin" ] && echo "--include strata-q4-lite" )
for d in "$out"/*/; do "$py" tools/packaging/package_engine.py --verify "$d"; "$py" tools/packaging/binary_deps.py "$d"; done
echo "built: $out"
