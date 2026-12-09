#!/bin/sh
# Build the Linux package of the Ling-3.2-Air engine (strata-ling32), the way tools/packaging/build_cuda_linux.sh builds the Qwen one.  Local only: nothing is uploaded.
#
#   tools/packaging/ling32/build_linux.sh                       # NVIDIA, CUDA 13 (VARIANT=cuda13, the default)
#   VARIANT=cuda12 tools/packaging/ling32/build_linux.sh        # NVIDIA, CUDA 12.9
#   BACKEND=hip HIP_ARCHS="gfx1151;gfx1201" tools/packaging/ling32/build_linux.sh   (default: the full release list, below)
#
# Run it on a Linux box with the toolkit on PATH (nvcc, or hipcc and ROCm) and Python 3.  x86_64 and aarch64 (DGX Spark) are told apart by `uname -m`.
# VERSION is required: it is the package version (the feed's engine version), not read from the program (`strata-ling32 --version` prints its own).
# The package lands in $OUT (default ./out-ling32-<variant>) as <version>-<platform>-<backend>[-<variant>]; the engine is the shape `ling32` (its own component strata-ling32).
#
# The program's RUNPATH is $ORIGIN (the libraries beside it), never the build machine's toolkit folder: a PC with only the driver must find the bundled runtime (verify_pkg.py checks it).
# JOBS limits the parallel compile jobs (default: all cores).  ARCHS (CUDA) defaults to "75;80;86;89;120" for cuda13 (Turing sm_75, SIMT kernels, real run on a 2080 Ti: L32-SMALL, and Ampere and newer) and to "61;70;75;80;86;89;120" for cuda12 (CUDA 13 cannot compile for Pascal sm_61 or Volta sm_70).  Only sm_61 (GTX 1070 Ti), sm_70 (V100), sm_75, sm_86 and sm_120 have run the real model; the others are compiled
# only: say so in the release notes or take them out (ARCHS=...).  HIP_ARCHS defaults to the release list gfx1030 gfx1031 gfx1032 (RDNA2: the float kernels at run time), gfx1100 gfx1101 gfx1102 gfx1103 (RDNA3: one WMMA path), gfx1150 gfx1151 (Strix Point, Strix Halo) and gfx1200 gfx1201 (RDNA4); the model ran on gfx1151 and gfx1201 only, the rest are built for and not run (owner 2026-12-02: RDNA2 and RDNA3 are targets, full support).
set -eu
backend=${BACKEND:-cuda}
variant=${VARIANT:-cuda13}
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd -P)
py=${PYTHON:-python3}
# the ONE version: the shared engine version (engine/CMakeLists.txt); the program prints it, the package folder, manifest and archive carry it (a VERSION in the environment must equal it)
ver=$("$py" "$repo/tools/packaging/ling32/engine_version.py") || exit 1
[ -z "${VERSION:-}" ] || [ "$VERSION" = "$ver" ] || { echo "build_linux.sh: VERSION=$VERSION is not the engine version $ver (engine/CMakeLists.txt): the version is not taken by hand" >&2; exit 2; }
machine=$(uname -m)
case "$machine" in
  x86_64) platform=linux-x86_64 ;;
  aarch64|arm64) platform=linux-aarch64 ;;
  *) echo "build_linux.sh: unsupported machine $machine" >&2; exit 2 ;;
esac
build=${BUILD:-$repo/build-ling32-$backend${variant:+-$variant}}
case "$backend" in
  cuda)
    case "$variant" in
      cuda13) mindriver=580.65; want=13 ;;
      cuda12) mindriver=575.51; want=12 ;;
      *) echo "build_linux.sh: VARIANT must be cuda12 or cuda13" >&2; exit 2 ;;
    esac
    cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
    case "$cudafull" in
      "$want".*) ;;
      *) echo "build_linux.sh: $variant needs the matching CUDA toolkit; nvcc here is ${cudafull:-missing}" >&2; exit 2 ;;
    esac
    case "$variant" in cuda12) archs=${ARCHS:-61;70;75;80;86;89;120} ;; *) archs=${ARCHS:-75;80;86;89;120} ;; esac
    real=""; for a in $(echo "$archs" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}
    last=$(echo "$archs" | tr ';,' '  ' | awk '{print $NF}')
    cmake -G Ninja -S "$repo/engine/src/ling32" -B "$build" -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_VENDORED_ZSTD=ON "-DLING32_CUDA_ARCH=${real};${last}-virtual" "-DCMAKE_BUILD_RPATH=\$ORIGIN" "-DCMAKE_INSTALL_RPATH=\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF ${STRATA_CMAKE_EXTRA:-}
    label="$variant"; tag_id="cuda"; libsearch=${LIBSEARCH:-${CUDA_HOME:-/usr/local/cuda}/lib64}
    arch_args=""; for a in $(echo "$archs" | tr ';,' '  '); do arch_args="$arch_args --arch sm_$a"; done
    arch_args="$arch_args --arch compute_$last"
    driver_args="--min-driver nvidia=$mindriver"
    build_id="release-${ver}-ling32-${variant}-${cudafull}"
    ;;
  hip)
    variant=""
    hip_archs=${HIP_ARCHS:-gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201}
    cmake -G Ninja -S "$repo/engine/src/ling32" -B "$build" -DCMAKE_BUILD_TYPE=Release -DLING32_HIP=ON -DLING32_VENDORED_ZSTD=ON "-DLING32_HIP_ARCH=$hip_archs" "-DCMAKE_BUILD_RPATH=\$ORIGIN" "-DCMAKE_INSTALL_RPATH=\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF ${STRATA_CMAKE_EXTRA:-}
    libsearch=${LIBSEARCH:-${ROCM_PATH:-/opt/rocm}/lib}
    arch_args=""; for a in $(echo "$hip_archs" | tr ';,' '  '); do arch_args="$arch_args --arch $a"; done
    driver_args=""
    build_id="release-${ver}-ling32-hip"
    ;;
  sycl)
    # Intel Arc (Level Zero): oneAPI DPC++ icx / icpx.  The release targets are the JIT image (spir64: any Intel GPU), Battlemage (bmg_g31: Arc Pro B70) and Alchemist (acm_g10: A750 / A770)
    # ahead of time; the flags the engine needs (-ffp-model=precise, fp32 div / sqrt as IEEE) are inside engine/src/ling32/CMakeLists.txt.  LING32_SYCL_EXTRA_FLAGS stays empty in a release.
    variant=""
    command -v patchelf >/dev/null || { echo "build_linux.sh: patchelf is not on PATH" >&2; exit 2; }
    oneapi=${ONEAPI:-/opt/intel/oneapi}
    set +u                                                       # setvars.sh is not written for `set -u`
    # shellcheck disable=SC1091
    . "$oneapi/setvars.sh" >/dev/null 2>&1 || { echo "build_linux.sh: $oneapi/setvars.sh not found or failed" >&2; exit 2; }
    set -u
    command -v icpx >/dev/null || { echo "build_linux.sh: icpx is not on PATH after setvars.sh" >&2; exit 2; }
    iccver=$(icpx --version | sed -n 's/.*Compiler \([0-9][0-9.]*\).*/\1/p' | head -1)
    sycl_targets=${SYCL_TARGETS:-spir64,intel_gpu_bmg_g31,intel_gpu_acm_g10}
    cmake -G Ninja -S "$repo/engine/src/ling32" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DLING32_SYCL=ON -DLING32_VENDORED_ZSTD=ON \
      "-DLING32_SYCL_TARGETS=$sycl_targets" "-DCMAKE_BUILD_RPATH=\$ORIGIN" "-DCMAKE_INSTALL_RPATH=\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON ${STRATA_CMAKE_EXTRA:-}
    libsearch=${LIBSEARCH:-$oneapi/compiler/latest/lib}
    # libsycl and the compiler runtime come through ldd; the Unified Runtime adapters are dlopen'd, so they are named (the Level Zero loader and the compute runtime stay the PC's)
    collect_extra="--also libur_adapter_level_zero*.so* --bundle-system libz.so.1"
    arch_args="--arch intel-arc"; for t in $(echo "$sycl_targets" | tr ',' ' '); do [ "$t" = spir64 ] || arch_args="$arch_args --arch ${t#intel_gpu_}"; done
    driver_args=""
    build_id="release-${ver}-ling32-sycl-oneapi${iccver}"
    ;;
  *) echo "build_linux.sh: BACKEND must be cuda, hip or sycl" >&2; exit 2 ;;
esac
out=${OUT:-$repo/out-ling32-${variant:-$backend}}

cmake --build "$build" --target strata-ling32 -j "${JOBS:-$(nproc)}"
exe=$(find "$build" -maxdepth 2 -name strata-ling32 -type f | head -1)
[ -n "$exe" ] || { echo "build_linux.sh: strata-ling32 was not built in $build" >&2; exit 1; }

stage=$(mktemp -d "${TMPDIR:-/tmp}/strata-ling32-stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$exe" "$stage/"
echo "{\"version\": \"$ver\", \"source\": \"tools/packaging/ling32/build_linux.sh\", \"backend\": \"$backend\", \"variant\": \"$variant\", \"shape\": \"ling32\"}" > "$stage/BUILD.json"
mkdir -p "$stage/licenses"
cp "$repo/LICENSE" "$stage/licenses/LICENSE-strata.txt" 2>/dev/null || true
cp "$repo/tools/packaging/ling32/NOTICE-ling32.txt" "$stage/licenses/NOTICE-ling32.txt"
search_args=""; for d in $libsearch; do search_args="$search_args --search $d"; done          # LIBSEARCH (space separated) names more folders than the toolkit default
# shellcheck disable=SC2086
set -f                                                              # the --also patterns are for collect_libs.py, not for this shell
"$py" "$repo/tools/packaging/collect_libs.py" --binary "$exe" $search_args ${collect_extra:-} --out "$stage"
set +f
if [ "$backend" = sycl ]; then
  # Intel's libraries ship without a RUNPATH: every ELF file of the package gets $ORIGIN (the package finds its own libraries with no environment)
  for f in "$stage/strata-ling32" "$stage"/*.so "$stage"/*.so.*; do
    [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f"
  done
fi
# (the licence texts of the bundled libraries are added by package_engine.py: tools/packaging/lib_notices.py; verify_pkg.py checks them)
# the program must name itself before anything is packaged (the engine installer probes this): "strata-ling32 <version>"
first=$(env LD_LIBRARY_PATH="$stage" "$stage/strata-ling32" --version 2>/dev/null | head -n 1)
case "$first" in
  "strata-ling32 $ver") echo "build_linux.sh: $first" ;;
  *) echo "build_linux.sh: '$stage/strata-ling32 --version' said '$first', not 'strata-ling32 $ver'" >&2; exit 1 ;;
esac
mkdir -p "$out"
# shellcheck disable=SC2086
"$py" "$repo/tools/packaging/package_engine.py" --src "$stage" --backend "$backend" --version "$ver" --out "$out" $arch_args $driver_args ${variant:+--variant "$variant"} \
    --platform "$platform" --build-id "$build_id" --shape ling32 --entrypoint strata-ling32 --include 'licenses/*' $( [ "$backend" = hip ] && echo "--tree" )
for d in "$out"/*/; do "$py" "$repo/tools/packaging/ling32/verify_pkg.py" "$d"; done
echo "built: $out"
