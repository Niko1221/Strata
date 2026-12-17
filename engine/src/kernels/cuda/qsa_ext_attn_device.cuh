#pragma once

#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>

namespace strata::kernels::qsa_ext_detail {

inline constexpr int HD = kKvExtHeadDim, Heads = 8, KvHeads = kKvExtKvHeads;
static_assert(KV_Q8_GROUP == 64 && QK4_0 == 32);
// The packed type has byte alignment. CUDA pools supply the aligned base
// and each block, scale and eight-code lane starts on a halfword boundary.
static_assert(sizeof(block_q4_0) == 18 && sizeof(block_q4_0) % alignof(uint16_t) == 0);
static_assert(offsetof(block_q4_0, d) == 0 && offsetof(block_q4_0, qs) == sizeof(uint16_t));
static_assert(alignof(__half) == alignof(uint16_t) && alignof(__half2) == alignof(uint32_t));

enum class Kind : int { Mask, Sealed, Ring, Current, Body };
struct Cell {
    long long row;
    Kind kind;
    int token;
};

__device__ __forceinline__ float half_float(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ bool state_ok(KvExtState* state) {
#if __CUDA_ARCH__ >= 700
    uint32_t status;
    // Other CTAs can set the sticky status while the grid is running.
    const auto address = __cvta_generic_to_global(&state->status);
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(status) : "l"(address) : "memory");
    return status == 0;
#else
    return atomicAdd(&state->status, 0u) == 0;
#endif
}

__device__ __forceinline__ void fail(KvExtState* state, KvExtStatus status) {
    atomicCAS(&state->status, 0u, static_cast<uint32_t>(status));
}

template<int KMode, int VMode>
__device__ __forceinline__ bool query_ok(const KvExtQuerySrc& src, int pos) {
    const KvExtDesc& d = *src.desc;
    if (!state_ok(d.state)) return false;
    constexpr auto kvarn4 = static_cast<uint32_t>(KvExtFormat::Kvarn4);
    const bool standard = d.format >= static_cast<uint32_t>(KvExtFormat::Int8) &&
                          d.format <= static_cast<uint32_t>(KvExtFormat::K8V4);
    const bool format_ok = KMode > 0 ? d.format == static_cast<uint32_t>(kv_ext_kvarn_format_for_pair(KMode, VMode)) :
        (KMode < 0 ? d.format == static_cast<uint32_t>(-KMode) : standard || d.format == kvarn4);
    const uint32_t stride = KMode > 0 ? kv_ext_kvarn_record_bytes(KMode) :
        (KMode == 0 && d.format == kvarn4 ? kv_ext_record_bytes : 0);
    if ((src.expected_epoch && src.expected_epoch != d.state->epoch) ||
        d.abi_version != kv_ext_abi_version || !format_ok ||
        (stride && d.record_bytes != stride) ||
        pos < 0 || static_cast<uint32_t>(pos) >= d.max_context) {
        fail(d.state, KvExtStatus::InvalidAppend);
        return false;
    }
    return true;
}

template<int Mode>
__device__ __forceinline__ Cell classify(const KvExtQuerySrc& src, int p, int pos, int head, int page_size) {
    constexpr Cell masked{0, Kind::Mask, 0};
    if (p < 0 || p > pos) return masked;
    const KvExtDesc& d = *src.desc;
    const auto c = kv_ext_classify<(Mode > 0 ? kKvExtGroupTokens : (Mode < 0 ? 0 : -1))>(d, pos, p, src.pos0, src.current_rows, d.state->tail_valid_from,
                                   d.state->pending_sealed_until, src.pos_to_cur_row);
    switch (c.kind) {
        case KvExtSourceKind::Ring:
            if (d.k_ring && d.v_ring) return {c.index, Kind::Ring, 0};
            break;
        case KvExtSourceKind::Current:
            if (src.k_cur && src.v_cur) return {c.index, Kind::Current, 0};
            break;
        case KvExtSourceKind::Sealed:
            if (d.k_records && d.v_records)
                return {c.index, Kind::Sealed, p % kKvExtGroupTokens};
            break;
        case KvExtSourceKind::LegacyBody: {
            if constexpr (Mode > 0) break;
            const auto* pools = static_cast<const QsaAttnPools*>(d.legacy_pools);
            if (pools && pools->page_table) {
                const int page = pools->page_table[p / page_size];
                const bool k4 = Mode == -3 || (Mode == 0 && d.format == static_cast<uint32_t>(KvExtFormat::Q4_0));
                const bool v4 = k4 || Mode == -4 || (Mode == 0 && d.format == static_cast<uint32_t>(KvExtFormat::K8V4));
                if (page >= 0 && (k4 ? pools->k_q4 != nullptr : pools->k_q && pools->k_scale) &&
                    (v4 ? pools->v_q4 != nullptr : pools->v_q && pools->v_scale))
                    return {(static_cast<long long>(page) * KvHeads + head) * page_size + p % page_size,
                            Kind::Body, 0};
            }
            break;
        }
        case KvExtSourceKind::ErrorMissing: break;
    }
    fail(d.state, KvExtStatus::MissingExact);
    return masked;
}

// A positive mode is a KVarN width, a negative mode is a standard format,
// and zero retains device-bound KVarN4 / standard dispatch for existing callers.
template<class Launch>
cudaError_t dispatch(KvExtFormat format, Launch launch) {
    const auto same_mode = [&](auto mode) { return launch(mode, mode); };
    switch (format) {
        case KvExtFormat::Fp16: return same_mode(std::integral_constant<int, 0>{});
        case KvExtFormat::Int8: return same_mode(std::integral_constant<int, -1>{});
        case KvExtFormat::Fp8: return same_mode(std::integral_constant<int, -2>{});
        case KvExtFormat::Q4_0: return same_mode(std::integral_constant<int, -3>{});
        case KvExtFormat::K8V4: return same_mode(std::integral_constant<int, -4>{});
        default: return kvarn_dispatch_pair(format, launch);
    }
}

template<int Bits>
__device__ __forceinline__ const KvarnRecord<Bits>& record(const KvExtDesc& d, bool value, long long group,
                                                     int head, int slice) {
    return static_cast<const KvarnRecord<Bits>*>(value ? d.v_records : d.k_records)[group * kKvExtRecordsPerGroup + head * kKvExtSlicesPerHead + slice];
}

struct RecordRow {
    const uint8_t* codes;
    const uint16_t *scale, *zp, *other;
};

// A provisional group or a selection larger than the cache reads exactly
// the requested rows from the mapped backing. No attention IDs are dropped.
template<int Bits, bool Streamed>
__device__ __forceinline__ RecordRow load_row(const KvExtDesc& d, const KvarnCache& cache,
                                             bool value, Cell cell, int head, int slice) {
    constexpr int row_bytes = Bits * kKvExtKvarnWidth / 8;
    if constexpr (Streamed) {
        const auto& stage = cache.stage;
        if (stage.k && cell.row >= stage.first && cell.row - stage.first < stage.groups) {
            const auto* records = static_cast<const KvarnRecord<Bits>*>(value ? stage.v : stage.k);
            const auto& r = records[(cell.row - stage.first) * kKvExtRecordsPerGroup +
                                    head * kKvExtSlicesPerHead + slice];
            return {r.codes + cell.token * row_bytes, r.scale, r.zp, r.other};
        }
        const int page = cache.pages[cell.row * (kKvExtGroupTokens / kKvExtPageCells) + cell.token / kKvExtPageCells];
        if (page >= 0 || (stage.codes && page <= -3)) {
            const int r = value * kKvExtRecordsPerGroup + head * kKvExtSlicesPerHead + slice;
            const auto& a = cache.affine[cell.row * 2 * kKvExtRecordsPerGroup + r];
            const auto slot = static_cast<long long>(page >= 0 ? page : -3 - page);
            const auto offset = kvarn_code_offset(d, slot, r);
            const auto* codes = page >= 0 ? cache.codes : stage.codes;
            return {codes + offset + (cell.token % kKvExtPageCells) * row_bytes, a.scale, a.zp, a.other};
        }
    }
    const auto& r = record<Bits>(d, value, cell.row, head, slice);
    return {r.codes + cell.token * row_bytes, r.scale, r.zp, r.other};
}

__device__ __forceinline__ const uint16_t* exact_row(const KvExtQuerySrc& src, const Cell& c, bool value, int head) {
    const KvExtDesc& d = *src.desc;
    const auto* base = c.kind == Kind::Ring ? (value ? d.v_ring : d.k_ring) : (value ? src.v_cur : src.k_cur);
    return base + (c.row * KvHeads + head) * HD;
}

template<int Bits, bool Cooperative = true>
__device__ __forceinline__ uint2 v_codes8(const uint8_t* codes, int token, int f) {
    const auto* row = codes + token * (kKvExtKvarnWidth / 8 * Bits);
    if constexpr (Bits == 4) {
        return make_uint2(__ldg(reinterpret_cast<const uint32_t*>(row) + f / 8), 0);
    } else if constexpr (Bits == 8) {
        return __ldg(reinterpret_cast<const uint2*>(row) + f / 8);
    } else if constexpr (Bits == 2) {
        return make_uint2(__ldg(reinterpret_cast<const uint16_t*>(row) + f / 8), 0);
    } else {
        const int bit = f * Bits;
        const auto* word = reinterpret_cast<const uint32_t*>(row) + bit / 32;
        const int shift = bit % 32;
        const uint32_t a = __ldg(word);
        if constexpr (!Cooperative) {
            const uint32_t b = shift + 8 * Bits > 32 ? __ldg(word + 1) : 0;
            const uint32_t c = shift + 8 * Bits > 64 ? __ldg(word + 2) : 0;
            return make_uint2(__funnelshift_r(a, b, shift), __funnelshift_r(b, c, shift));
        }
        // All lanes gather the same token. At 3 bits a straddling
        // segment ends in the next lane's first word. At 7 bits only
        // shifts 16 and 24 need a third word, also owned by that lane.
        // The final segment of each slice never needs the shuffle result.
        if constexpr (Bits == 3) {
            const uint32_t b = __shfl_down_sync(0xffffffffu, a, 1);
            return make_uint2(__funnelshift_r(a, b, shift), 0);
        }
        const uint32_t b = __ldg(word + 1);
        const uint32_t c = Bits == 7 ? __shfl_down_sync(0xffffffffu, a, 1) : 0;
        return make_uint2(__funnelshift_r(a, b, shift), __funnelshift_r(b, c, shift));
    }
}

template<int Bits>
__device__ __forceinline__ int v_code(uint2 packed, int i) {
    const int bit = i * Bits;
    const uint32_t word = bit >= 32 ? packed.y >> (bit - 32) :
        (bit + Bits > 32 ? __funnelshift_r(packed.x, packed.y, bit) : packed.x >> bit);
    return word & ((1u << Bits) - 1);
}

template<int Mode, bool Value>
__device__ __forceinline__ void body_values8(const KvExtDesc& d, long long row, int f, float* out) {
    const auto& p = *static_cast<const QsaAttnPools*>(d.legacy_pools);
    constexpr bool q4 = Mode == -3 || (Value && Mode == -4);
    const auto fmt = Mode == 0 ? static_cast<KvExtFormat>(d.format) : static_cast<KvExtFormat>(-Mode);
    if (q4 || (Mode == 0 && (fmt == KvExtFormat::Q4_0 || (Value && fmt == KvExtFormat::K8V4)))) {
        const auto* base = reinterpret_cast<const block_q4_0*>(Value ? p.v_q4 : p.k_q4);
        const auto& block = base[row * (HD / QK4_0) + f / QK4_0];
        // The 18-byte blocks are only halfword-aligned. Each lane shares
        // one scale over its eight features and reads eight consecutive bytes.
        const auto* codes = reinterpret_cast<const uint16_t*>(block.qs + f % 16);
        const float scale = half_float(__ldg(&block.d));
        const int shift = f & 16 ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pair = __ldg(codes + i) >> shift;
            out[2 * i] = ((pair & 15) - 8) * scale;
            out[2 * i + 1] = (((pair >> 8) & 15) - 8) * scale;
        }
        return;
    }
    const auto bits = __ldg(reinterpret_cast<const uint2*>((Value ? p.v_q : p.k_q) + row * HD + f));
    const auto* codes = reinterpret_cast<const int8_t*>(&bits);
    const float scale = half_float(__ldg((Value ? p.v_scale : p.k_scale) + row * (HD / KV_Q8_GROUP) + f / KV_Q8_GROUP));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int8_t code = codes[i];
        out[i] = scale * (fmt == KvExtFormat::Fp8 ? kv_fp8_to_f32(static_cast<uint8_t>(code)) : float(code));
    }
}

__device__ __forceinline__ float unpack(int code, float scale, float zp, float other) {
    return fmaf(static_cast<float>(code), scale, zp) * other;
}


__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define STRATA_EXT_MERGE_RESTRICT __restrict__
#else
#define STRATA_EXT_MERGE_RESTRICT
#endif

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* STRATA_EXT_MERGE_RESTRICT pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * Heads] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}
#undef STRATA_EXT_MERGE_RESTRICT

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_QSA_EXT_SM80 1
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp_async16_ca(uint32_t smem_addr, const void* gmem, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_async_commit_v3() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait0_v3() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans_v3(uint32_t* a, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2_v3(uint32_t* b, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_addr) : "memory");
}

__device__ __forceinline__ uint32_t shared_address(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
#else
#define STRATA_QSA_EXT_SM80 0
#endif

}  // namespace strata::kernels::qsa_ext_detail
