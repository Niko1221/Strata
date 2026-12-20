#!/usr/bin/env bash
# engine/src/inkling2/cuda/build_cuda.sh - Build strata-inkling-cuda & ink_kernel_test for sm_70..sm_121a
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/build}"
mkdir -p "$OUT_DIR"

# Auto-detect CUDA 13 env if present
if [ -f /workspace/cuda13/env.sh ]; then
    # shellcheck disable=SC1091
    source /workspace/cuda13/env.sh
elif [ -d "$HOME/cuda/bin" ]; then
    export PATH="$HOME/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="$HOME/cuda/lib64:${LD_LIBRARY_PATH:-}"
elif [ -d "/usr/local/cuda/bin" ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

NVCC="${NVCC:-nvcc}"
ARCH_MODE="${ARCH_MODE:-native}"   # native | sm120 | sm86 | all

if [ "$ARCH_MODE" = "native" ]; then
    SM_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
    PORTABLE_FLAGS="-gencode arch=compute_${SM_RAW},code=sm_${SM_RAW}"
    if [ "$SM_RAW" = "120" ] || [ "$SM_RAW" = "121" ]; then
        SM120A_FLAGS="-gencode arch=compute_${SM_RAW}a,code=sm_${SM_RAW}a"
    else
        SM120A_FLAGS="$PORTABLE_FLAGS"
    fi
elif [ "$ARCH_MODE" = "sm120" ]; then
    PORTABLE_FLAGS="-gencode arch=compute_120,code=sm_120"
    SM120A_FLAGS="-gencode arch=compute_120a,code=sm_120a"
elif [ "$ARCH_MODE" = "sm86" ]; then
    PORTABLE_FLAGS="-gencode arch=compute_86,code=sm_86"
    SM120A_FLAGS="-gencode arch=compute_86,code=sm_86"
else
    # Full NVIDIA portable matrix: sm_75, sm_80, sm_86, sm_89, sm_120 (plus sm_70 on CUDA 12, sm_121 on aarch64)
    PORTABLE_FLAGS="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120"
    SM120A_FLAGS="-gencode arch=compute_120a,code=sm_120a"
fi

INC="-I$SCRIPT_DIR -I$REPO_ROOT/engine/include -I$REPO_ROOT/engine/src/hy4flash/run -I$REPO_ROOT/engine/third_party/zstd-dec -I$REPO_ROOT/engine/third_party/zstd-dec/common -I$REPO_ROOT/engine/third_party/zstd-dec/decompress"
# #6618: host code must NOT be compiled with AVX2/FMA as the baseline — hot host loops
# dispatch at runtime into ink_host_avx2.cpp / ink_host_avx512.cpp behind
# strata::quant::caps() (mirroring the CMakeLists in this directory, which uses
# -mno-avx2/-mno-fma/-mno-f16c for the backend TU). A blanket -mavx2 here would
# SIGILL on pre-AVX2 hosts and can silently change numerics.
HOST_SIMD=""
if [ "$(uname -m)" = "x86_64" ]; then
    HOST_SIMD="-Xcompiler -mno-avx2,-mno-fma,-mno-f16c"
fi
COMMON_FLAGS="-O3 -std=c++20 --expt-relaxed-constexpr -Xcompiler -fPIC $HOST_SIMD"

echo "== Compiling vendored zstd-dec =="
ZSTD_OBJS=""
for f in "$REPO_ROOT/engine/third_party/zstd-dec/common/"*.c "$REPO_ROOT/engine/third_party/zstd-dec/decompress/"*.c; do
    base="$(basename "$f" .c)"
    obj="$OUT_DIR/zstd_${base}.o"
    if [ ! -f "$obj" ]; then
        gcc -O3 -fPIC -DZSTD_DISABLE_ASM=1 -I"$REPO_ROOT/engine/third_party/zstd-dec" -I"$REPO_ROOT/engine/third_party/zstd-dec/common" -I"$REPO_ROOT/engine/third_party/zstd-dec/decompress" -c "$f" -o "$obj"
    fi
    ZSTD_OBJS="$ZSTD_OBJS $obj"
done

echo "== Compiling ink_moe_fp4_sm120.cu ($SM120A_FLAGS) =="
$NVCC $COMMON_FLAGS $SM120A_FLAGS $INC -c "$SCRIPT_DIR/ink_moe_fp4_sm120.cu" -o "$OUT_DIR/ink_moe_fp4_sm120.o"

echo "== Compiling strata_reader.cpp =="
g++ -O3 -std=c++20 -fPIC $INC -c "$REPO_ROOT/engine/src/artifact/strata_reader.cpp" -o "$OUT_DIR/strata_reader.o"

echo "== Compiling host SIMD + quant TUs (x86 runtime tiers) =="
# strata-inkling-cuda needs the inkling host-dot TUs and the strata_quant layer's
# dispatch/dequant/types/isa tables on the link line; the CUDA plugin CMakeLists
# gets them through the strata_quant target, this script has to compile them itself.
HOST_OBJS=""
if [ "$(uname -m)" = "x86_64" ]; then
    g++ -O3 -std=c++20 -fPIC -mavx2 -mfma -mf16c -DINK_BUILD_HOST_AVX2=1 $INC \
        -c "$REPO_ROOT/engine/src/inkling2/ink_host_avx2.cpp" -o "$OUT_DIR/ink_host_avx2.o"
    g++ -O3 -std=c++20 -fPIC -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx2 -mfma -mf16c -DINK_BUILD_HOST_AVX512=1 \
        $INC -c "$REPO_ROOT/engine/src/inkling2/ink_host_avx512.cpp" -o "$OUT_DIR/ink_host_avx512.o"
    g++ -O3 -std=c++20 -fPIC -DINK_HOST_AVX512_BUILT=1 $INC \
        -c "$REPO_ROOT/engine/src/inkling2/ink_host_avx512_gate.cpp" -o "$OUT_DIR/ink_host_avx512_gate.o"
    HOST_OBJS="$OUT_DIR/ink_host_avx2.o $OUT_DIR/ink_host_avx512.o $OUT_DIR/ink_host_avx512_gate.o"
fi

QDIR="$REPO_ROOT/engine/src/quant"
QUANT_OBJS=""
# Base quant TUs (the Generic contract is -ffp-contract=off, matching cmake/backends/quant.cmake)
for f in types isa dispatch selfcheck act_ref dot_generic dequant; do
    extra=""
    if [ "$f" = "act_ref" ] || [ "$f" = "dot_generic" ]; then extra="-ffp-contract=off"; fi
    g++ -O3 -std=c++20 -fPIC $extra -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1 $INC -I"$QDIR" \
        -c "$QDIR/$f.cpp" -o "$OUT_DIR/quant_$f.o"
    QUANT_OBJS="$QUANT_OBJS $OUT_DIR/quant_$f.o"
done
if [ "$(uname -m)" = "x86_64" ]; then
    # x86 tiers of ggml's ported dots/acts (cmake pins -ffp-contract=fast for these)
    for pair in "dot_avx2.cpp:-mavx2,-mfma,-mf16c,-ffp-contract=fast" \
                "act_avx2.cpp:-mavx2,-mfma,-mf16c,-ffp-contract=fast" \
                "dot_avx.cpp:-mavx,-mno-avx2,-mno-fma,-mno-f16c,-ffp-contract=fast" \
                "act_avx.cpp:-mavx,-mno-avx2,-mno-fma,-mno-f16c,-ffp-contract=fast" \
                "dot_avx512.cpp:-mavx512f,-mavx512bw,-mavx512vl,-mavx512dq,-mavx512vnni,-mavx2,-mfma,-mf16c,-ffp-contract=fast" \
                "act_avx512.cpp:-mavx512f,-mavx512bw,-mavx512vl,-mavx512dq,-mavx512vnni,-mavx2,-mfma,-mf16c,-ffp-contract=fast"; do
        src="${pair%%:*}"; flags="$(echo "${pair##*:}" | tr ',' ' ')"
        base="$(basename "$src" .cpp)"
        g++ -O3 -std=c++20 -fPIC $flags -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1 $INC -I"$QDIR" \
            -c "$QDIR/x86/$src" -o "$OUT_DIR/quant_$base.o"
        QUANT_OBJS="$QUANT_OBJS $OUT_DIR/quant_$base.o"
    done
    # S_K / SF4 / MX8 codec tiers (base tier explicitly free of AVX, like cmake)
    g++ -O3 -std=c++20 -fPIC -ffp-contract=off -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1 $INC -I"$QDIR" \
        -c "$QDIR/sk_dispatch.cpp" -o "$OUT_DIR/quant_sk_dispatch.o"
    g++ -O3 -std=c++20 -fPIC -ffp-contract=off -mno-avx -mno-avx2 -mno-fma -mno-f16c -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1 $INC -I"$QDIR" \
        -c "$QDIR/sk_codecs_base.cpp" -o "$OUT_DIR/quant_sk_codecs_base.o"
    g++ -O3 -std=c++20 -fPIC -mavx2 -mfma -mf16c -ffp-contract=off -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1 $INC -I"$QDIR" \
        -c "$QDIR/x86/sk_codecs_avx2.cpp" -o "$OUT_DIR/quant_sk_codecs_avx2.o"
    g++ -O3 -std=c++20 -fPIC -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=off -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1 $INC -I"$QDIR" \
        -c "$QDIR/x86/sk_codecs_avx512.cpp" -o "$OUT_DIR/quant_sk_codecs_avx512.o"
    QUANT_OBJS="$QUANT_OBJS $OUT_DIR/quant_sk_dispatch.o $OUT_DIR/quant_sk_codecs_base.o $OUT_DIR/quant_sk_codecs_avx2.o $OUT_DIR/quant_sk_codecs_avx512.o"
fi

CUDA_LIB_DIR=""
for d in /usr/local/cuda/lib64 /usr/local/cuda/lib64/stubs; do
    if [ -f "$d/libcublas.so" ]; then CUDA_LIB_DIR="-L$d"; break; fi
done

echo "== Building ink_kernel_test ($PORTABLE_FLAGS) =="
$NVCC $COMMON_FLAGS $PORTABLE_FLAGS $INC "$SCRIPT_DIR/ink_kernel_test.cu" "$OUT_DIR/ink_moe_fp4_sm120.o" $HOST_OBJS $QUANT_OBJS $CUDA_LIB_DIR -lcublas -o "$OUT_DIR/ink_kernel_test"

echo "== Building strata-inkling-cuda ($PORTABLE_FLAGS) =="
$NVCC $COMMON_FLAGS $PORTABLE_FLAGS $INC "$SCRIPT_DIR/ink_cuda_main.cu" "$OUT_DIR/ink_moe_fp4_sm120.o" "$OUT_DIR/strata_reader.o" $HOST_OBJS $QUANT_OBJS $ZSTD_OBJS $CUDA_LIB_DIR -lcublas -o "$OUT_DIR/strata-inkling-cuda"

ls -lh "$OUT_DIR/ink_kernel_test" "$OUT_DIR/strata-inkling-cuda"
