#!/bin/sh
# Build the Linux Intel Arc (SYCL) package of the q4_lite engine WITH the .strata port: component strata-q4-lite, two programs (`strata` and `strata-q4-lite`).
#
#   tools/packaging/build_sycl_port_linux.sh                              # portable SPIR-V JIT build (runs on Arc A-series Alchemist AND B-series Battlemage)
#   AOT=bmg-g31,spir64 tools/packaging/build_sycl_port_linux.sh           # Battlemage AOT + SPIR-V fallback
#   AOT=bmg-g21,bmg-g31 tools/packaging/build_sycl_port_linux.sh          # Battlemage-only AOT (needs MIN_RUNTIME, below)
#   AOT=bmg-g31 MIN_RUNTIME=0.1.78 tools/packaging/build_sycl_port_linux.sh   # pure AOT for the Arc Pro B70 / B65: no SPIR-V fallback, so only a Control that knows the card rule (0.1.78) may install it
#   (a build with no spir64 in AOT refuses to run without MIN_RUNTIME; the value lands in the signed manifest `min_runtime` and in the feed row)
#
# Run inside an ubuntu:22.04 container (GLIBC <= 2.35) with Intel oneAPI DPC++ 2026.x mounted at $ONEAPI (default /opt/intel/oneapi) and `patchelf` on PATH.
# Nothing is uploaded or signed.
set -eu
# RETIRED (owner decision 2026-12-14, one engine, release 0.2.32): a SYCL package holds `strata` alone, every Qwen4 .strata tier runs on it (SHAPE=q4_lite tools/packaging/build_sycl_linux.sh).  This script builds the
# strata-q4-lite port, which package_engine.py now refuses in a sycl package (Q4LITE_PACKAGE_BACKENDS), so it stops here unless Q4LITE_SYCL_PORT_LAB=1 (a lab build that is never packaged).
[ "${Q4LITE_SYCL_PORT_LAB:-0}" = 1 ] || { echo "build_sycl_port_linux.sh: retired: SYCL packages carry no strata-q4-lite; use SHAPE=q4_lite tools/packaging/build_sycl_linux.sh" >&2; exit 2; }
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
aot=${AOT:-}
variant=${VARIANT:-port}
serves=${SERVES:-1}
oneapi=${ONEAPI:-/opt/intel/oneapi}
out=${OUT:-$repo/out-port-sycl-linux}
build=${BUILD:-$repo/engine/build-sycl-port-linux}
py=${PYTHON:-python3}
jobs=${JOBS:-$(nproc)}
SHAPE=q4_lite
export SHAPE

command -v patchelf >/dev/null || { echo "build_sycl_port_linux.sh: patchelf is not on PATH" >&2; exit 2; }
set +u
# shellcheck disable=SC1091
. "$oneapi/setvars.sh" >/dev/null 2>&1 || { echo "build_sycl_port_linux.sh: $oneapi/setvars.sh not found or failed" >&2; exit 2; }
set -u
command -v icpx >/dev/null || { echo "build_sycl_port_linux.sh: icpx is not on PATH after setvars.sh" >&2; exit 2; }
if [ -n "$aot" ] && [ "$aot" != "spir64" ]; then
  command -v ocloc >/dev/null || { echo "build_sycl_port_linux.sh: AOT needs ocloc (apt install intel-ocloc)" >&2; exit 2; }
fi
iccver=$(icpx --version | sed -n 's/.*Compiler \([0-9][0-9.]*\).*/\1/p' | head -1)

port_targets="spir64"
if [ -n "$aot" ]; then
  port_targets=$(printf "%s" "$aot" | tr ';' ',' | awk -F',' '{
    for (i = 1; i <= NF; i++) {
      t = $i; gsub(/^[ \t]+|[ \t]+$/, "", t);
      if (t == "") continue;
      if (t != "spir64") { gsub(/-/, "_", t); t = "intel_gpu_" t; }
      out = (out ? out "," : "") t;
    }
    print (out ? out : "spir64");
  }')
fi

cd "$repo"
. "$repo/tools/packaging/shape_build.sh"; shape_setup "$repo"
. "$repo/tools/packaging/symbols_build.sh"

b_strata="$build/b-strata"
b_port="$build/b-port"

# shellcheck disable=SC2086
cmake -S engine/sycl -B "$b_strata" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DSTRATA_SYCL_PARITY=OFF -DSTRATA_SYCL_IQ_DECODE_FAST=${IQ_DECODE_FAST:-ON} ${aot:+"-DSTRATA_SYCL_AOT=$aot"} \
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--build-id=sha1" ${STRATA_CMAKE_EXTRA:-} $shape_cmake $sym_cmake
cmake --build "$b_strata" --target strata -j "$jobs"

# shellcheck disable=SC2086
cmake -S engine/src/q4lite/sycl/port -B "$b_port" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DQ4LITE_SYCL=ON -DQ4LITE_VENDORED_ZSTD=ON "-DQ4LITE_SYCL_TARGETS=$port_targets" \
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--build-id=sha1" $sym_cmake
cmake --build "$b_port" --target strata-q4-lite -j "$jobs"

# the CPU picture reader (tools/packaging/vision_cpu.py: Strata's own reader, portable, no GPU runtime): with it the main `strata` route of a Qwen4 tier reads pictures on Intel Arc, and
# package_engine.py declares the capability word `strata_vision`.  READER=0 builds the package of 0.1.79 / 0.1.80 (no reader, no word).
reader=""
if [ "${READER:-1}" != 0 ]; then
  "$py" tools/packaging/vision_cpu.py --build-dir "$build/b-vision" --jobs "$jobs" ${sym_cmake:+--symbols}
  reader="$build/b-vision/bin/strata-vision"
  [ -x "$reader" ] || { echo "build_sycl_port_linux.sh: the picture reader was not built ($reader)" >&2; exit 1; }
fi

ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
commit=${COMMIT:-$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}

said=$("$b_port/strata-q4-lite" --version | head -n 1)
[ "$said" = "strata-q4-lite $ver" ] || { echo "build_sycl_port_linux.sh: strata-q4-lite --version said '$said', expected 'strata-q4-lite $ver'" >&2; exit 1; }
feat_line=$("$b_port/strata-q4-lite" --features 2>/dev/null || true)
case " $feat_line " in
  *" strata_tiers "*) has_tiers=1 ;;
  *) has_tiers=0 ;;
esac
if [ "$serves" = "1" ] && [ "$has_tiers" != "1" ]; then
  echo "build_sycl_port_linux.sh: SERVES=1, but strata-q4-lite --features did not report strata_tiers ($feat_line)" >&2; exit 1
fi

stage=$(mktemp -d "${TMPDIR:-/tmp}/strata-sycl-port-stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$b_strata/strata" "$stage/"
cp "$b_port/strata-q4-lite" "$stage/"
vision_json=""
if [ -n "$reader" ]; then cp "$reader" "$stage/"; vision_json=", \"vision\": \"cpu\", \"vision_cpu\": \"strata-vision\""; fi
code=${aot:+AOT $aot}; code=${code:-JIT from SPIR-V}
serves_json=false
[ "$serves" = "1" ] && serves_json=true
echo "{\"version\": \"$ver\", \"source\": \"tools/packaging/build_sycl_port_linux.sh\", \"backend\": \"sycl\", \"sycl\": \"oneAPI DPC++ $iccver ($code)\", \"portable\": false, \"port\": true, \"serves\": $serves_json$vision_json}" > "$stage/BUILD.json"

"$py" tools/packaging/collect_libs.py --binary "$b_strata/strata" \
    --search "$oneapi/compiler/latest/lib" --search "$oneapi/mkl/latest/lib" --search "$oneapi/tbb/latest/lib" \
    --also 'libur_adapter_level_zero*.so*' --also 'libur_adapter_opencl*.so*' --bundle-system 'libz.so.1' --out "$stage"
"$py" tools/packaging/collect_libs.py --binary "$b_port/strata-q4-lite" \
    --search "$oneapi/compiler/latest/lib" --search "$oneapi/mkl/latest/lib" --search "$oneapi/tbb/latest/lib" \
    --bundle-system 'libz.so.1' --out "$stage"

pkg_sym="strata-q4-lite-$ver-linux-x86_64-sycl${variant:+-$variant}"
symbols_keep elf "$repo" "$pkg_sym" "$stage/strata" "$stage/strata-q4-lite" ${reader:+"$stage/strata-vision"}

for f in "$stage/strata" "$stage/strata-q4-lite" "$stage/strata-vision" "$stage"/*.so "$stage"/*.so.*; do
  [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f"
done
for f in "$stage/strata" "$stage/strata-q4-lite" "$stage/strata-vision" "$stage"/*.so "$stage"/*.so.*; do
  [ -f "$f" ] && [ ! -L "$f" ] && { readelf -d "$f" | grep -q 'RUNPATH.*\[\$ORIGIN\]' || { echo "build_sycl_port_linux.sh: $(basename "$f") has no RUNPATH \$ORIGIN" >&2; exit 1; }; }
done
if [ -n "${SYMBOLS_DIR:-}" ] && [ -f "$SYMBOLS_DIR/$pkg_sym/symbols.json" ]; then
  "$py" -c 'import hashlib, json, pathlib, sys; sj = pathlib.Path(sys.argv[1]); st = pathlib.Path(sys.argv[2]); d = json.loads(sj.read_text(encoding="utf-8")); [r.__setitem__("sha256", hashlib.sha256((st / r["file"]).read_bytes()).hexdigest()) for r in (d if isinstance(d, list) else d.get("files", [])) if (st / r.get("file", "")).is_file()]; sj.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")' "$SYMBOLS_DIR/$pkg_sym/symbols.json" "$stage"
fi

shape_check "$stage/strata"

if [ -n "$aot" ] && [ "$aot" != "spir64" ]; then
  arch_args=$(echo "$aot" | tr ',' '\n' | sed 's/^/--arch /' | tr '\n' ' ')
else
  arch_args="--arch intel-arc"
fi
variant_args=""
[ -n "$variant" ] && variant_args="--variant $variant"
# A package built ahead of time with NO SPIR-V fallback (AOT=bmg-g31) runs on those cards only, and Control 0.1.77 knows no card rule: the package must say which Control may install it
# (MIN_RUNTIME=0.1.78 goes into the signed manifest and from there into the feed row; the updater refuses a row and a manifest that disagree).  With a fallback (spir64 in AOT) it is optional.
case ",$aot," in *,spir64,*) pure_aot=0 ;; *) pure_aot=$([ -n "$aot" ] && echo 1 || echo 0) ;; esac
if [ "$pure_aot" = 1 ] && [ -z "${MIN_RUNTIME:-}" ]; then
  echo "build_sycl_port_linux.sh: AOT=$aot has no SPIR-V fallback: set MIN_RUNTIME (the Control version that knows the card rule, 0.1.78) so Control 0.1.77 never installs it" >&2
  exit 2
fi
min_runtime_args=""
[ -n "${MIN_RUNTIME:-}" ] && min_runtime_args="--min-runtime $MIN_RUNTIME"
mkdir -p "$out"
# shellcheck disable=SC2086
"$py" tools/packaging/package_engine.py --src "$stage" --backend sycl --version "$ver" --out "$out" $arch_args \
    --platform linux-x86_64 --build-id "${commit}-oneapi${iccver}-port" --include SYSTEM-LIBS.txt --include 'licenses/*' \
    --include strata-q4-lite $shape_pkg $variant_args $min_runtime_args

folder="$out/${ver}-linux-x86_64-sycl${variant:+-$variant}"
[ -d "$folder" ] || { echo "build_sycl_port_linux.sh: $folder was not made" >&2; exit 1; }
if [ "$serves" = "1" ]; then
  "$py" -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]); d = json.loads(p.read_text(encoding="utf-8")); d["features"] = sorted(set(d.get("features") or []) | {"strata_tiers"}); p.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")' "$folder/engine-component.json"
fi
"$py" tools/packaging/package_engine.py --verify "$folder"
"$py" tools/packaging/binary_deps.py "$folder"
env -i "$folder/strata" --version > /dev/null || { echo "build_sycl_port_linux.sh: env -i $folder/strata --version does not run" >&2; exit 1; }
env -i "$folder/strata-q4-lite" --version > /dev/null || { echo "build_sycl_port_linux.sh: env -i $folder/strata-q4-lite --version does not run" >&2; exit 1; }
[ -z "$reader" ] || env -i "$folder/strata-vision" --version > /dev/null || { echo "build_sycl_port_linux.sh: env -i $folder/strata-vision --version does not run" >&2; exit 1; }
echo "built: $folder"
