#!/bin/sh
# Build the Linux CUDA engine package for the release feed.
#
#   VARIANT=cuda12 tools/packaging/build_cuda_linux.sh     # CUDA 12.9: GTX 10 (Pascal), Tesla P100, V100, the newer cards up to sm_89, and sm_120
#   VARIANT=cuda13 tools/packaging/build_cuda_linux.sh     # CUDA 13: RTX 20 and newer (sm_75 .. sm_120)
#   SHAPE=q4_lite tools/packaging/build_cuda_linux.sh      # the engine of a model shape, its own component (tools/packaging/shape_build.sh)
#
# Run it on a Linux x86_64 box with the CUDA toolkit of that variant on PATH (nvcc; CUDA_HOME=<toolkit> names its lib64 for the library bundle when it is not /usr/local/cuda) and a Python 3 venv with requirements.txt and
# requirements-build.txt. A release build links no ggml and downloads nothing.
# The package lands in $OUT (default ./out-engine-<variant>). Nothing is uploaded.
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
out=${OUT:-$repo/out-engine-$variant}
build=${BUILD:-$repo/build-$variant}
py=${PYTHON:-python3}
cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
# N2: match Windows toolkit policy — accept only pinned CUDA 12.9 (cuda12) and CUDA 13.0 (cuda13).
case "$variant:$cudafull" in
  cuda12:12.9|cuda13:13.0) ;;
  *) echo "build_cuda_linux.sh: $variant requires CUDA 12.9 (cuda12) or CUDA 13.0 (cuda13); nvcc here is ${cudafull:-missing}" >&2; exit 2 ;;
esac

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
# A5 (#11491): q4_lite Linux CUDA packages must be wide-window (W=128) so KQP/parallel defaults stay enabled.
q4lite_window_cmake=""
if [ "${SHAPE:-}" = q4_lite ]; then
  case " ${STRATA_CMAKE_EXTRA:-} " in
    *-DSTRATA_WINDOW_MAX_T*) ;;
    *) q4lite_window_cmake="-DSTRATA_WINDOW_MAX_T=128" ;;
  esac
fi
# shellcheck disable=SC2086
cmake -G Ninja -S engine -B "$build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_EXPERIMENTAL_SM60=$sm60 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_BUILD_HY4_FLASH=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" ${STRATA_CMAKE_EXTRA:-} $q4lite_window_cmake $shape_cmake $shape_rpath $sym_cmake
# (llama.cpp's MMQ and strata_kq left the tree in 0.2.16; MMQ comparison builds come from the v0.2.15 tag)
. "$repo/tools/packaging/engine_targets.sh"
targets=$(engine_targets cmake "$build")
# shellcheck disable=SC2086
cmake --build "$build" --target $targets -j "$(nproc)"

# One engine (owner decision 2026-12-14, release 0.2.32; AMD 2026-12-16, release 0.2.34): a CUDA package carries `strata` ALONE, every Qwen4 .strata tier runs on it; no script builds
# strata-q4-lite any more and package_engine.py refuses it in every package (Q4LITE_PACKAGE_BACKENDS is empty).

# The picture reader is built for the SAME architectures as the engine (#3669: a reader reused from an older build had no sm_60, and on
# a Pascal card the engine ran while the reader died with "device kernel image is invalid"). BUILD_VISION=0 ships a text-only package.
vision_dir=${BUILD_VISION_DIR:-$repo/build-vision-$variant}
if [ "${BUILD_VISION:-1}" = 1 ]; then
  # strata-vision is Strata's own reader (terminal/tools/vision/own): no llama.cpp source
  cmake -G Ninja -S terminal/tools/vision -B "$vision_dir" -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual" $sym_cmake
  cmake --build "$vision_dir" --target strata-vision -j "$(nproc)"
fi

ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
stage=$(mktemp -d "${TMPDIR:-/tmp}/strata-engine-stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$build/strata" "$stage/"
[ -f "$build/libstrata_kq.so" ] && cp "$build/libstrata_kq.so" "$stage/"
vision_json=""
if [ -f "$vision_dir/bin/strata-vision" ]; then
  cp "$vision_dir/bin/strata-vision" "$stage/"
  vision_json=", \"vision_archs\": \"$archs\""        # package_engine.py refuses a reader whose archs do not cover the engine's
fi
# the symbol files (owner decision 2026-11-25): split off the stage copies, before package_engine.py hashes them; stored outside the package
symbols_keep elf "$repo" "$(if [ -n "${SHAPE:-}" ]; then echo "strata-$(echo "$SHAPE" | tr _ -)"; else echo strata-engine; fi)-$ver-linux-x86_64-cuda-$variant" "$stage/strata" $( [ -f "$stage/strata-vision" ] && echo "$stage/strata-vision" )
"$py" tools/packaging/collect_libs.py --binary "$build/strata" --search "${CUDA_HOME:-/usr/local/cuda}/lib64" --out "$stage" --also 'libcublasLt.so*'
shape_check env LD_LIBRARY_PATH="$stage" "$stage/strata"
# A5 (#11491): populate BUILD.json verify_max_t and kv_stream_chunk_guard from `strata --build-info`
# (falling back to the CMake flag for verify_max_t on older binaries).
binfo=$(env LD_LIBRARY_PATH="$stage" "$stage/strata" --build-info 2>/dev/null || true)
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
  echo "build_cuda_linux.sh: q4_lite CUDA package requires verify_max_t >= 128 (got ${wmax:-unset})" >&2
  exit 1
fi
if [ "${SHAPE:-}" = q4_lite ] && [ "${wmax:-0}" -gt 8 ] && [ "${kv_guard:-0}" != "1" ]; then
  echo "build_cuda_linux.sh: q4_lite wide-window package (verify_max_t=${wmax}) requires kv_stream_chunk_guard=1 from --build-info" >&2
  exit 1
fi
window_json=""
[ -z "$wmax" ] || window_json=", \"verify_max_t\": $wmax"
[ "${kv_guard:-0}" != "1" ] || window_json="$window_json, \"kv_stream_chunk_guard\": true"
# the KQP fixes the source carries (tools/packaging/kqp_fix.py, found in the code): the Control's KQP default needs "kqp_fix" too
fix=$("$py" tools/packaging/kqp_fix.py cuda --repo "$repo") || { echo "build_cuda_linux.sh: kqp_fix.py failed" >&2; exit 1; }
[ -z "$fix" ] || window_json="$window_json, \"kqp_fix\": $fix"
echo "{\"version\": \"$ver\", \"source\": \"tools/packaging/build_cuda_linux.sh\", \"archs\": \"$archs\", \"cuda\": \"$cudafull\", \"portable\": true$vision_json$window_json}" > "$stage/BUILD.json"
arch_args=""; for a in $(echo "$archs" | tr ';,' '  '); do arch_args="$arch_args --arch sm_$a"; done
mkdir -p "$out"
# shellcheck disable=SC2086
"$py" tools/packaging/package_engine.py --src "$stage" --backend cuda --version "$ver" --out "$out" $arch_args --arch "compute_$last" \
    --min-driver nvidia=$mindriver --variant "$variant" --platform linux-x86_64 --build-id "release-${ver}-${variant}-${cudafull}" \
    --include SYSTEM-LIBS.txt --include 'libstrata_kq*' --include 'licenses/*' $shape_pkg
for d in "$out"/*/; do "$py" tools/packaging/package_engine.py --verify "$d"; "$py" tools/packaging/binary_deps.py "$d"; done
echo "built: $out"
