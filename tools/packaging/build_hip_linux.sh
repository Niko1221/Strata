#!/bin/bash
# Linux AMD (HIP) engine package: strata + the CPU picture reader (strata-vision) + the GPU picture reader (strata-vision-hip),
# the ROCm libraries both load, and the rocBLAS / hipBLASLt kernel data for the listed archs, packaged as an engine component.
# Run on a Linux box that has ROCm (TheRock Python wheels are enough); the tester packages were built in an Ubuntu 22.04 chroot
# (glibc 2.35) so they run on every distribution since.  All settings are environment variables:
#
#   VARIANT=rx9070     rx9070 (gfx1200 gfx1201) | rx7900 (gfx1100 gfx1101 gfx1102) | rx6000 (gfx1030 gfx1031 gfx1032) | halo (gfx1151) | strixpoint (gfx1150 gfx1152) | igpu (gfx1103 gfx1150 gfx1152) | a name + ARCHS=
#   ARCHS="gfx1200;gfx1201"          the code objects (default: the variant's)
#   SRC=<this checkout>              the Strata source (default: the checkout this script is in)
#   HP=<ROCm devel root>  CORE=<ROCm core root>  LIBW=<ROCm libraries root>   (TheRock: _rocm_sdk_devel, _rocm_sdk_core, _rocm_sdk_libraries_*)
#   OUT=<work folder>  PKGVER=0.1.69  COMMIT=<source commit for the build id>  JOBS=16
#   VISION_ONLY=1                    build only the two readers (no engine, no package)
#   SPLIT_DIR=<folder>               ship the strata-split-N-amd binaries of that folder (made by tools/packaging/build_split_hip.sh) beside strata
#   NO_PACKAGE=1                     stop after the stage folder
#   SHAPE=q4_lite                    the engine of a model shape, its own component (tools/packaging/shape_build.sh)
#   VISION_HIP_DEFS="-D..."          extra cmake definitions for the GPU reader only
#
# Both readers get RUNPATH $ORIGIN (terminal/tools/vision/CMakeLists.txt), and every bundled library is patched to $ORIGIN, so the
# component folder runs from anywhere with nothing from the environment (tools/packaging/binary_deps.py checks it).
set -u
V=${VARIANT:?VARIANT=rx9070|rx7900|rx6000|halo|strixpoint|igpu|<name> with ARCHS=}
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}
HP=${HP:?HP=<ROCm devel root>}
CORE=${CORE:-$HP}
LIBW=${LIBW:-$HP}
OUT=${OUT:-$PWD/work-$V}
PKGVER=${PKGVER:-0.1.95}
COMMIT=${COMMIT:-unknown}
JOBS=${JOBS:-16}
case "$V" in
  rx9070) ARCHS=${ARCHS:-gfx1200;gfx1201} ;;
  rx7900) ARCHS=${ARCHS:-gfx1100;gfx1101;gfx1102} ;;
  rx6000) ARCHS=${ARCHS:-gfx1030;gfx1031;gfx1032} ;;   # RDNA2: no WMMA (plain kernels), no hipBLASLt kernels; built, not tested on a real RX 6000 card
  halo)   ARCHS=${ARCHS:-gfx1151} ;;
  strixpoint) ARCHS=${ARCHS:-gfx1150;gfx1152} ;;   # 0.2.34: Radeon 890M / 880M (Strix Point); + gfx1152 = Radeon 860M / 840M (Krackan Point, same Ryzen AI 300 line, built, not run on one). Compile-only on Linux (tested on Windows)
  igpu|radeon-igpu) V=igpu; ARCHS=${ARCHS:-gfx1103;gfx1150;gfx1152} ;;   # U6: Linux Radeon 780M (gfx1103), 890M/880M (gfx1150), 860M/840M (gfx1152) iGPU package
  *)      ARCHS=${ARCHS:?ARCHS=gfx...} ;;
esac
NOTE_EXTRA=""
[ "$V" = rx6000 ] && NOTE_EXTRA=" (built, not tested on a real RX 6000 card)"
[ "$V" = igpu ] && NOTE_EXTRA=" (Radeon 780M / 890M / 860M iGPU)"
ARCHLIST=${ARCHS//;/ }
DATAARCH=${ARCHS//;/,}
mkdir -p "$OUT"; S=$OUT/build.status
st() { echo "$* $(date +%T)" >> "$S"; }
# a step that failed stops the build with its non-zero exit (a lost exit code let stale binaries through before): chk $? "what"
chk() { local rc=$1; shift; st "$* rc=$rc"; [ "$rc" = 0 ] || { st "ABORT $* failed (rc=$rc)"; exit 1; }; }
# a tree without .git (a tarball) has no commit for the build id: the packer writes it to BUILD_ID (CMakeLists.txt reads it), first 9 characters
ID9=${COMMIT:0:9}
if [ "$COMMIT" != unknown ] && [ ! -e "$SRC/.git" ] && [ ! -f "$SRC/BUILD_ID" ]; then printf '%s\n' "$ID9" > "$SRC/BUILD_ID"; fi
: > "$S"
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH=$HP HIP_PATH=$HP
# TheRock 7.14.x dists (the Strix Halo / gfx1151 package) keep libnuma, libz, libdrm ... in lib/rocm_sysdeps; older wheels have no such folder
SYSDEPS=""; [ -d "$HP/lib/rocm_sysdeps" ] && SYSDEPS=";$HP/lib/rocm_sysdeps"
HIPDEFS=(-DCMAKE_HIP_COMPILER=$HP/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$HP "-DCMAKE_PREFIX_PATH=$HP;$LIBW$SYSDEPS"
         "-DCMAKE_HIP_FLAGS=-isystem $HP/include --rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode")
# a distro HIP dev package (Ubuntu libamdhip64-dev: /usr/include/hip) must not shadow the headers of the ROCm in HP.
# -isystem, not -I: clang drops a -I folder that is also one of its system folders, and HIP clang puts HP/include after /usr/include
export CFLAGS="-isystem $HP/include ${CFLAGS:-}" CXXFLAGS="-isystem $HP/include ${CXXFLAGS:-}"
st "start $V ($ARCHS) commit $COMMIT"
cd "$SRC" || exit 1
. "$SRC/tools/packaging/shape_build.sh"; shape_setup "$SRC"
. "$SRC/tools/packaging/symbols_build.sh"
if [ -z "${VISION_ONLY:-}" ]; then
  # X3: enable Strix Halo Qwen4 paths (STRATA_HALO_Q4_BUILD=ON) on Linux q4_lite halo/gfx1151 packages so Linux matches Windows.
  HALO_Q4_CMAKE=""
  if [ "${SHAPE:-}" = q4_lite ] && { [ "$V" = halo ] || [[ ";$ARCHS;" == *";gfx1151;"* ]]; }; then
    HALO_Q4_CMAKE="-DSTRATA_HALO_Q4_BUILD=ON"
    st "halo_q4: enabling -DSTRATA_HALO_Q4_BUILD=ON for $V ($ARCHS)"
  fi
  # STRATA_CMAKE_EXTRA: more configure arguments for the engine build, e.g. -DSTRATA_GEOMETRY_FILE=/abs/path/geometry.hpp (a new model shape)
  # shellcheck disable=SC2086
  cmake -G Ninja -S engine -B "$OUT/b" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
    "-DCMAKE_HIP_ARCHITECTURES=$ARCHS" "${HIPDEFS[@]}" -DSTRATA_PORTABLE=ON \
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,'\$ORIGIN' -Wl,--enable-new-dtags -Wl,--build-id=sha1" $HALO_Q4_CMAKE ${STRATA_CMAKE_EXTRA:-} $shape_cmake $sym_cmake > "$OUT/cfg.log" 2>&1
  chk $? "engine configured"
  nice -n 10 cmake --build "$OUT/b" --target strata -j "$JOBS" > "$OUT/build.log" 2>&1
  chk $? "engine built"
  [ -x "$OUT/b/strata" ] || { st "ABORT no strata"; exit 1; }
  # X6 (#10250): automated HIP VGPR-spill gate (fails packaging on new/grown VGPR spills; STRATA_HIP_SPILL_GATE=0 disables).
  if [ "${STRATA_HIP_SPILL_GATE:-1}" != 0 ]; then
    python3 "$SRC/tools/check_hip_spills.py" "$OUT/b/strata" --rocm "$HP" >> "$OUT/spills.log" 2>&1
    src_sp=$?
    st "hip spill gate rc=$src_sp: $(tail -n 1 "$OUT/spills.log")"
    [ "$src_sp" = 0 ] || [ "$src_sp" = 77 ] || { st "ABORT hip VGPR spill violation"; tail -n 25 "$OUT/spills.log" >> "$S"; exit 1; }
  fi
fi
# SHAPE=q4_lite: the package carries `strata` ALONE (built above at -DSTRATA_GEOMETRY=q4_lite): one engine on AMD too (owner 2026-12-16, release 0.2.34), every Qwen4 .strata tier runs on it and
# package_engine.py refuses strata-q4-lite in any package (Q4LITE_PACKAGE_BACKENDS is empty).  Until 0.2.33 this script also built the standalone host (its own CMake project, Q4LITE_HIP=ON) as `strata-q4-lite`.
# MIN_RUNTIME is required for it: a Control older than the one that routes every AMD tier to `strata` (0.1.84) still starts some tiers on strata-q4-lite and must keep its older package
# until it has updated itself (as the cuda / sycl q4_lite packages of 0.1.81 did, tools/packaging/shape_build.sh).
if [ "${SHAPE:-}" = q4_lite ] && [ -z "${MIN_RUNTIME:-}" ] && [ -z "${NO_PACKAGE:-}" ]; then
  st "ABORT SHAPE=q4_lite needs MIN_RUNTIME (0.1.84 or newer: the hip q4_lite package holds no strata-q4-lite)"; exit 1
fi
# strata-vision is Strata's own reader (terminal/tools/vision/own): no llama.cpp source
# the CPU reader: portable (AVX2), the fallback that runs on any PC
cmake -G Ninja -S terminal/tools/vision -B "$OUT/bv" -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF \
  -DSTRATA_PORTABLE=ON $sym_cmake > "$OUT/cfg-vision.log" 2>&1
nice -n 10 cmake --build "$OUT/bv" --target strata-vision -j "$JOBS" > "$OUT/build-vision.log" 2>&1
chk $? "cpu reader built"
[ -x "$OUT/bv/bin/strata-vision" ] || { st "ABORT no strata-vision"; exit 1; }
# the GPU reader: our HIP tower for the same archs; the CPU kernels in it are portable too
cmake -G Ninja -S terminal/tools/vision -B "$OUT/bh" -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_HIP=ON \
  "-DSTRATA_VISION_HIP_ARCHS=$ARCHS" -DSTRATA_PORTABLE=ON "${HIPDEFS[@]}" ${VISION_HIP_DEFS:-} $sym_cmake > "$OUT/cfg-vision-hip.log" 2>&1
chk $? "gpu reader configured"
nice -n 10 cmake --build "$OUT/bh" --target strata-vision -j "$JOBS" > "$OUT/build-vision-hip.log" 2>&1
chk $? "gpu reader built"
[ -x "$OUT/bh/bin/strata-vision-hip" ] || { st "ABORT no strata-vision-hip"; tail -20 "$OUT/build-vision-hip.log" >> "$S"; exit 1; }
[ -n "${VISION_ONLY:-}" ] && { st "VISION-DONE"; exit 0; }
STAGE=$OUT/stage; rm -rf "$STAGE"; mkdir -p "$STAGE"
ARCHJSON=$(for a in $ARCHLIST; do printf '"%s", ' "$a"; done | sed 's/, $//')
# the KQP fixes the source carries (tools/packaging/kqp_fix.py, found in the code): the Control's KQP default needs "kqp_fix" too
KQPFIX=$(python3 tools/packaging/kqp_fix.py hip --repo "$SRC"); chk $? "kqp_fix read"
FIXJSON=""; [ -z "$KQPFIX" ] || FIXJSON=", \"kqp_fix\": $KQPFIX"
cat > "$STAGE/BUILD.json" <<EOJ
{"version": "$PKGVER", "source": "f-amd-vision $COMMIT", "variant": "$V", "archs": [$ARCHJSON], "portable": true, "vision": "gpu", "vision_cpu": "strata-vision", "vision_gpu": "strata-vision-hip", "vision_archs": [$ARCHJSON]$FIXJSON}
EOJ
# the libraries the engine and the GPU reader load (the CPU reader needs only the system's), collected from the build outputs
DATA=(--data "$LIBW/lib/rocblas/library=rocblas/library" --data "$LIBW/lib/hipblaslt/library=hipblaslt/library" --data-arch "$DATAARCH")
BINS=("$OUT/b/strata" "$OUT/bh/bin/strata-vision-hip")
LLVMTARGET="$CORE/lib/llvm/lib/$(uname -m)-unknown-linux-gnu"
LLVMSEARCH=(--search "$CORE/lib/llvm/lib")
[ -d "$LLVMTARGET" ] && LLVMSEARCH+=(--search "$LLVMTARGET")   # ROCm 10.2+ LLVM 24 per-target runtime directory
for b in "${BINS[@]}"; do
  python3 tools/packaging/collect_libs.py --binary "$b" --search "$LIBW/lib" --search "$HP/lib" --search "$CORE/lib" "${LLVMSEARCH[@]}" ${SYSDEPS:+--search "$HP/lib/rocm_sysdeps/lib"} \
    --also 'libamd_comgr.so*' --also 'libhiprtc*.so*' --out "$STAGE" \
    "${DATA[@]}" >> "$OUT/collect.log" 2>&1
  chk $? "collected for $(basename "$b")"
  DATA=()                                              # the kernel data once
done
# #5060: a ROCm whose rocBLAS / hipBLASLt keep their device code in kpack archives (ROCm 10.x: <rocm>/.kpack, found by the libraries at ../.kpack
# from their own folder, which is outside the package): the blas_lib archives of these archs go to kpack/ in the package, and the engine and the GPU
# reader name them in ROCM_KPACK_PATH (engine/include/strata/core/kpack_path.hpp).  rocSOLVER's solver_lib is left out (Strata launches none of its kernels;
# terminal/tools/hip/package_windows.py does the same).  TheRock's wheels (the release builds) embed the device code: no .kpack, nothing copied.
KPDIRS=()
for r in "$(dirname "$(readlink -f "$LIBW/lib/librocblas.so.5" 2>/dev/null || echo "$LIBW/lib/x")")/.." "$HP" "$CORE" "$LIBW"; do
  [ -d "$r/.kpack" ] && KPDIRS+=("$(readlink -f "$r/.kpack")")
done
if [ ${#KPDIRS[@]} -gt 0 ]; then
  mkdir -p "$STAGE/kpack"; nkp=0
  for a in $ARCHLIST; do
    f=""; for d in "${KPDIRS[@]}"; do [ -f "$d/blas_lib_$a.kpack" ] && { f="$d/blas_lib_$a.kpack"; break; }; done
    if [ -n "$f" ]; then cp "$f" "$STAGE/kpack/"; nkp=$((nkp+1)); else st "kpack: no blas_lib_$a.kpack in ${KPDIRS[0]}"; fi
  done
  st "kpack: $nkp blas_lib archives copied to kpack/ from ${KPDIRS[0]}"
fi
# #11482 / #11502: record ROCm Core SDK version and HIP runtime SONAME axes separately in BUILD.json.
HIP_SONAME=""
for _hf in "$STAGE"/libamdhip64.so*; do
  if [ -f "$_hf" ] && [ ! -L "$_hf" ]; then
    HIP_SONAME=$(readelf -d "$_hf" 2>/dev/null | sed -n 's/.*SONAME.*\[\([^]]*\)\].*/\1/p' | head -n 1)
    [ -n "$HIP_SONAME" ] && break
  fi
done
ROCM_CORE_VER=""
for _vf in "$CORE/.info/version" "$HP/.info/version"; do
  if [ -f "$_vf" ]; then ROCM_CORE_VER=$(tr -d '\r\n' < "$_vf"); break; fi
done
python3 - "$STAGE/BUILD.json" "$ROCM_CORE_VER" "$HIP_SONAME" <<'PY'
import json, sys
p, core_v, hip_sn = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.load(open(p, encoding="utf-8"))
if core_v:
    meta["rocm_core_version"] = core_v
if hip_sn:
    meta["hip_soname"] = hip_sn
open(p, "w", encoding="utf-8").write(json.dumps(meta) + "\n")
PY
st "rocm_core_version=${ROCM_CORE_VER:-unknown} hip_soname=${HIP_SONAME:-unknown}"
cp "$OUT/b/strata" "$OUT/bv/bin/strata-vision" "$OUT/bh/bin/strata-vision-hip" "$STAGE/"
# the all-cards split engines (tools/packaging/build_split_hip.sh: strata-split-2/3/4-amd, RUNPATH $ORIGIN) ride in the package when SPLIT_DIR names the folder holding them (--tree takes them)
[ -n "${SPLIT_DIR:-}" ] && cp "$SPLIT_DIR"/strata-split-*-amd "$STAGE/"
for f in "$STAGE"/*.so "$STAGE"/*.so.*; do [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f"; done
for f in "$STAGE/strata" "$STAGE/strata-vision" "$STAGE/strata-vision-hip"; do
  st "RUNPATH $(basename "$f"): $(readelf -d "$f" | grep -E 'RPATH|RUNPATH' | cut -d'[' -f2 | tr -d ']' | paste -sd' ')"
done
# #12253/#12266/#12273/#12278: reject known-broken libhsa-runtime64.so* (e.g. ROCm 7.14.0 nightly ROCR 1b2a555677)
# and run an isolated env -i hsa_init() + hipGetDeviceCount() probe whenever /dev/kfd is accessible.
HIP_PROBE_ARGS=()
if [ "${STRATA_HIP_PROBE:-1}" != 0 ] && [ -e /dev/kfd ]; then HIP_PROBE_ARGS=(--hip-probe); fi
python3 tools/packaging/hip_runtime_check.py "$STAGE" "${HIP_PROBE_ARGS[@]}" >> "$S" 2>&1
chk $? "hip runtime check"
symbols_keep elf "$SRC" "$(if [ -n "${SHAPE:-}" ]; then echo "strata-$(echo "$SHAPE" | tr _ -)"; else echo strata-engine; fi)-$PKGVER-linux-x86_64-hip-$V" "$STAGE/strata" "$STAGE/strata-vision" "$STAGE/strata-vision-hip" >> "$S" 2>&1; chk $? "symbols kept"   # (owner decision 2026-11-25: outside the package)
if [ -n "${SHAPE:-}" ]; then shape_check "$STAGE/strata" >> "$S" 2>&1; chk $? "shape $SHAPE"; fi
# A5 (#11491): populate BUILD.json verify_max_t and kv_stream_chunk_guard from `strata --build-info`.
BINFO=$(env LD_LIBRARY_PATH="$STAGE" "$STAGE/strata" --build-info 2>/dev/null || true)
python3 - "$STAGE/BUILD.json" "${SHAPE:-}" "$BINFO" <<'PY'
import json, sys
p, shape, raw = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.load(open(p, encoding="utf-8"))
probed = None
for line in raw.splitlines():
    line = line.strip()
    if line.startswith("{") and line.endswith("}"):
        try:
            d = json.loads(line)
            if isinstance(d, dict):
                probed = d
                break
        except ValueError:
            pass
wmax = None
kv_guard = False
if isinstance(probed, dict):
    v = probed.get("verify_max_t")
    if isinstance(v, int) and not isinstance(v, bool) and v > 0:
        wmax = v
        meta["verify_max_t"] = v
    g = probed.get("kv_stream_chunk_guard")
    kv_guard = (g is True) or (isinstance(g, int) and not isinstance(g, bool) and g >= 1) or (
        isinstance(g, str) and g.strip().lower() in ("1", "true", "yes", "on")
    )
    if kv_guard:
        meta["kv_stream_chunk_guard"] = True
if shape == "q4_lite" and wmax is not None and wmax > 8 and not kv_guard:
    sys.stderr.write(f"build_hip_linux.sh: q4_lite wide-window package (verify_max_t={wmax}) requires kv_stream_chunk_guard=1 from --build-info\n")
    sys.exit(1)
open(p, "w", encoding="utf-8").write(json.dumps(meta) + "\n")
PY
chk $? "build-info propagated"
# the hipBLASLt version of this ROCm into BUILD.json, and the tuning tables of terminal/tools/hip that match it (architecture and version) into tuning/
python3 tools/packaging/stage_tuning.py --stage "$STAGE" --archs "$ARCHLIST" --rocm "$HP" >> "$OUT/stage_tuning.log" 2>&1
trc=$?; st "tuning tables rc=$trc: $(tail -n 1 "$OUT/stage_tuning.log")"; [ "$trc" = 0 ] || { st "ABORT tuning tables"; exit 1; }
[ -n "${NO_PACKAGE:-}" ] && { st "STAGE-DONE"; exit 0; }
rm -rf "$OUT/components"; mkdir -p "$OUT/components/engine"
ARCHARGS=""; for a in $ARCHLIST; do ARCHARGS="$ARCHARGS --arch $a"; done
python3 tools/packaging/package_engine.py --src "$STAGE" --backend hip --version "$PKGVER" --out "$OUT/components/engine" $ARCHARGS \
  --variant "$V" --build-id "$COMMIT+rocm" --tree $shape_pkg --notes "AMD $V build: engine, CPU picture reader, GPU picture reader${NOTE_EXTRA:-}" > "$OUT/package.log" 2>&1
chk $? "packaged"
cat "$OUT/package.log" >> "$S"
# every library a bundled file needs is in the package or on binary_deps.py's short base-system list (glibc, libgcc_s, libstdc++);
# collect_libs.py bundles libatomic.so.1 (librocm_sysdeps_numa.so.1 needs it) with its notice in licenses/
for d in "$OUT/components/engine"/*/; do python3 tools/packaging/binary_deps.py "$d" >> "$S" 2>&1; chk $? "imports covered in $(basename "$d")"; done
st "BUILD-DONE"
