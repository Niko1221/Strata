#!/usr/bin/env bash
# build_inkling_sycl.sh - Build strata-inkling-sycl for Intel Arc Alchemist (dg2) & Battlemage (bmg_g21, bmg_g31 B70)
# CRITICAL: Zero reqd_sub_group_size(8) anywhere -> clean IGC AOT/JIT compilation on Battlemage B70!
# 100% MIT License.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENG_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
TARGET_MODE="${2:-fat}"   # fat | bmg | acm | jit

mkdir -p "${OUT_DIR}"

ICPX="${ICPX:-icpx}"
CC="${CC:-icx}"

echo "[build_inkling_sycl] ICPX=${ICPX} TARGET_MODE=${TARGET_MODE} OUT_DIR=${OUT_DIR}"

# 1. Compile vendored zstd-dec + strata_reader.cpp
ZSTD_DIR="${ENG_ROOT}/third_party/zstd-dec"
ZSTD_SRCS=(
  "${ZSTD_DIR}/common/debug.c"
  "${ZSTD_DIR}/common/entropy_common.c"
  "${ZSTD_DIR}/common/error_private.c"
  "${ZSTD_DIR}/common/fse_decompress.c"
  "${ZSTD_DIR}/common/xxhash.c"
  "${ZSTD_DIR}/common/zstd_common.c"
  "${ZSTD_DIR}/decompress/huf_decompress.c"
  "${ZSTD_DIR}/decompress/zstd_ddict.c"
  "${ZSTD_DIR}/decompress/zstd_decompress.c"
  "${ZSTD_DIR}/decompress/zstd_decompress_block.c"
)

OBJS=()
for f in "${ZSTD_SRCS[@]}"; do
  base="$(basename "${f%.c}")"
  obj="${OUT_DIR}/zstd_${base}.o"
  "${CC}" -O2 -DZSTD_DISABLE_ASM=1 -I"${ZSTD_DIR}" -I"${ZSTD_DIR}/common" -I"${ZSTD_DIR}/decompress" -c "${f}" -o "${obj}"
  OBJS+=("${obj}")
done

"${ICPX}" -std=c++20 -O2 -I"${ENG_ROOT}/include" -I"${ZSTD_DIR}" \
  -c "${ENG_ROOT}/src/artifact/strata_reader.cpp" -o "${OUT_DIR}/strata_reader.o"
OBJS+=("${OUT_DIR}/strata_reader.o")

# Compile ISA-dispatched strata_quant + native AVX-512/AVX2 S_K/SF4/MX8 CPU expert kernels
QUANT_INC=(-I"${ENG_ROOT}/include" -I"${ENG_ROOT}/src/quant")
QUANT_DEFS=()
CPU_ISA_FLAGS=()
if [ "$(uname -m)" = "x86_64" ]; then
  CPU_ISA_FLAGS=(-mavx2 -mfma -mf16c)
  QUANT_DEFS=(-DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1)
fi
for qsrc in types isa dispatch selfcheck dequant; do
  "${ICPX}" -std=c++20 -O3 "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/${qsrc}.cpp" -o "${OUT_DIR}/q_${qsrc}.o"
  OBJS+=("${OUT_DIR}/q_${qsrc}.o")
done
for qref in act_ref dot_generic; do
  "${ICPX}" -std=c++20 -O3 -ffp-contract=off "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/${qref}.cpp" -o "${OUT_DIR}/q_${qref}.o"
  OBJS+=("${OUT_DIR}/q_${qref}.o")
done
if [ "$(uname -m)" = "x86_64" ]; then
  "${ICPX}" -std=c++20 -O3 "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/sk_dispatch.cpp" -o "${OUT_DIR}/q_sk_dispatch.o"
  "${ICPX}" -std=c++20 -O3 -ffp-contract=off -mno-avx -mno-avx2 -mno-fma -mno-f16c "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/sk_codecs_base.cpp" -o "${OUT_DIR}/q_sk_base.o"
  "${ICPX}" -std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=off "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/x86/sk_codecs_avx2.cpp" -o "${OUT_DIR}/q_sk_avx2.o"
  "${ICPX}" -std=c++20 -O3 -mavx2 -mfma -mf16c -mavxvnni -ffp-contract=off "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/x86/sk_codecs_avxvnni.cpp" -o "${OUT_DIR}/q_sk_avxvnni.o"
  "${ICPX}" -std=c++20 -O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=off "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/x86/sk_codecs_avx512.cpp" -o "${OUT_DIR}/q_sk_avx512.o"
  OBJS+=("${OUT_DIR}/q_sk_dispatch.o" "${OUT_DIR}/q_sk_base.o" "${OUT_DIR}/q_sk_avx2.o" "${OUT_DIR}/q_sk_avxvnni.o" "${OUT_DIR}/q_sk_avx512.o")
  for xkind in dot act; do
    "${ICPX}" -std=c++20 -O3 -mavx -mno-avx2 -mno-fma -mno-f16c -ffp-contract=fast "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
      -c "${ENG_ROOT}/src/quant/x86/${xkind}_avx.cpp" -o "${OUT_DIR}/q_${xkind}_avx.o"
    "${ICPX}" -std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=fast "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
      -c "${ENG_ROOT}/src/quant/x86/${xkind}_avx2.cpp" -o "${OUT_DIR}/q_${xkind}_avx2.o"
    "${ICPX}" -std=c++20 -O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=fast "${QUANT_DEFS[@]}" "${QUANT_INC[@]}" \
      -c "${ENG_ROOT}/src/quant/x86/${xkind}_avx512.cpp" -o "${OUT_DIR}/q_${xkind}_avx512.o"
    OBJS+=("${OUT_DIR}/q_${xkind}_avx.o" "${OUT_DIR}/q_${xkind}_avx2.o" "${OUT_DIR}/q_${xkind}_avx512.o")
  done
else
  "${ICPX}" -std=c++20 -O3 "${QUANT_INC[@]}" \
    -c "${ENG_ROOT}/src/quant/sk_codecs.cpp" -o "${OUT_DIR}/q_sk_codecs.o"
  OBJS+=("${OUT_DIR}/q_sk_codecs.o")
fi
"${ICPX}" -std=c++20 -O3 "${CPU_ISA_FLAGS[@]}" -I"${ENG_ROOT}/include" \
  -c "${ENG_ROOT}/src/inkling2/inkling2_loop.cpp" -o "${OUT_DIR}/inkling2_loop.o"
OBJS+=("${OUT_DIR}/inkling2_loop.o")

# 2. Target flags (Alchemist dg2 + Battlemage bmg_g21 + Arc Pro B70 bmg_g31 + portable spir64 JIT!)
SYCL_FLAGS=(-fsycl -std=c++20 -O3 -fno-fast-math)
case "${TARGET_MODE}" in
  fat)
    if [ -n "${SYCL_TARGETS_OVERRIDE:-}" ]; then
      SYCL_FLAGS+=("-fsycl-targets=${SYCL_TARGETS_OVERRIDE}")
    elif command -v ocloc >/dev/null 2>&1 && ocloc ids bmg_g31 >/dev/null 2>&1; then
      SYCL_FLAGS+=(-fsycl-targets=spir64,intel_gpu_acm_g10,intel_gpu_bmg_g21,intel_gpu_bmg_g31)
    else
      SYCL_FLAGS+=(-fsycl-targets=spir64,intel_gpu_acm_g10,intel_gpu_bmg_g21)
    fi
    ;;
  bmg)
    SYCL_FLAGS+=(-fsycl-targets=intel_gpu_bmg_g31,spir64)
    ;;
  acm)
    SYCL_FLAGS+=(-fsycl-targets=intel_gpu_acm_g10,spir64)
    ;;
  jit)
    SYCL_FLAGS+=(-fsycl-targets=spir64)
    ;;
  *)
    echo "Unknown TARGET_MODE=${TARGET_MODE}" >&2
    exit 1
    ;;
esac

MKL_FLAGS=()
MKL_LIBS=()
if [ "${STRATA_SYCL_USE_ONEMKL:-0}" = "1" ] && [ -n "${MKLROOT:-}" ] && [ -f "${MKLROOT}/include/oneapi/mkl/blas.hpp" ]; then
  echo "[build_inkling_sycl] Enabling optional legacy Intel oneMKL XMX GEMM (${MKLROOT})"
  MKL_FLAGS=(-DINK_SYCL_USE_ONEMKL=1 "-I${MKLROOT}/include")
  MKL_LIBS=("-L${MKLROOT}/lib" "-Wl,-rpath,${MKLROOT}/lib" -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_sequential -lmkl_core)
else
  echo "[build_inkling_sycl] Zero-oneMKL build (native SG16 joint_matrix XMX)"
fi

"${ICPX}" "${SYCL_FLAGS[@]}" "${MKL_FLAGS[@]}" \
  -I"${SCRIPT_DIR}" \
  -I"${ENG_ROOT}/include" \
  -I"${ENG_ROOT}/src/hy4flash/run" \
  -I"${ENG_ROOT}/src/hy4flash/sycl" \
  -I"${ENG_ROOT}/third_party/stb" \
  -I"${ZSTD_DIR}" \
  "${SCRIPT_DIR}/ink_sy_main.cpp" \
  "${OBJS[@]}" \
  "${MKL_LIBS[@]}" \
  -lpthread \
  -o "${OUT_DIR}/strata-inkling-sycl"

ls -lh "${OUT_DIR}/strata-inkling-sycl"
"${OUT_DIR}/strata-inkling-sycl" --version
