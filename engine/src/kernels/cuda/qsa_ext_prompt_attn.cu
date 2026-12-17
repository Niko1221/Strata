#include "strata/kernels/qsa_ext_attn.hpp"
#include "qsa_ext_attn_device.cuh"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {
using namespace qsa_ext_detail;

constexpr int THREADS = 128;
constexpr int QS = HD + 8;
__device__ unsigned long long ext_tc_launches;

constexpr int ExtTile = 32;
constexpr int CellsPerWarp = ExtTile / (THREADS / 32);
constexpr int ProbStride = ExtTile + 8;

struct alignas(16) ExtPromptQuery {
    alignas(16) __half q[Heads][QS];
    alignas(16) __half prob[Heads][ProbStride];
    float score[Heads][ExtTile + 1];
    float maximum[Heads], sum[Heads], alpha[Heads], qmax[4];
    bool readable;
};

struct alignas(16) ExtPromptTile {
    union {
        alignas(16) __half k[ExtTile][QS];
        alignas(16) __half v[ExtTile][QS];
    };
    Cell cells[ExtTile];
};

struct alignas(16) ExtPromptSmem {
    ExtPromptTile tile;
    ExtPromptQuery query;
};

static_assert(sizeof(ExtPromptSmem) <= 24 * 1024);

#if STRATA_QSA_EXT_SM80
__device__ __forceinline__ uint4 ext_stage_i8(uint2 raw, uint16_t scale) {
    const __half2 scale2 = __half2half2(__ushort_as_half(scale));
    // OR each biased byte into binary16 1024, then subtract 1152.
    // The signed codes are exact in binary16 and only the product rounds.
    const __half2 offset = __float2half2_rn(1152.0f);
    uint4 staged;
    auto* dest = reinterpret_cast<__half2*>(&staged);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t word = (j < 2 ? raw.x : raw.y) ^ 0x80808080;
        const uint32_t halves = __byte_perm(word, 0x64006400, j & 1 ? 0x5352 : 0x5150);
        dest[j] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&halves), offset), scale2);
    }
    return staged;
}

// Stage the packed bytes in the upper half of each V row. Each warp
// consumes those bytes before writing the expanded halves into that row.
__device__ __forceinline__ uint8_t* ext_v_bytes(ExtPromptTile& tile, int c) {
    return reinterpret_cast<uint8_t*>(tile.v[c]) + HD;
}

template<bool Streamed>
__device__ __forceinline__ void ext_issue_value(ExtPromptTile& tile, const KvExtDesc& desc, int head,
                                                 const KvarnCache& cache) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (lane < 16) {
        for (int c = warp * CellsPerWarp; c < (warp + 1) * CellsPerWarp; ++c) {
            const Cell cell = tile.cells[c];
            if (cell.kind != Kind::Sealed) continue;
            constexpr int copies_per_slice = kKvExtKvarnWidth / 16;
            const auto r = load_row<8, Streamed>(desc, cache, true, cell, head, lane / copies_per_slice);
            const void* source = r.codes + (lane % copies_per_slice) * 16;
            cp_async16_ca(shared_address(ext_v_bytes(tile, c) + lane * 16), source, true);
        }
    }
    cp_async_commit_v3();
}

// Adding one exponent step to each sign-cleared half sets bit 15
// exactly for exponent 31 (Inf or NaN). Neither sum carries into its neighbour.
__device__ __forceinline__ uint32_t ext_half_flags(uint32_t pair) {
    return (pair & 0x7fff7fffu) + 0x04000400u;
}

template<int Mode, bool Value, bool Streamed>
__device__ __forceinline__ void ext_gather(ExtPromptTile& sm, const KvExtQuerySrc& src, int head, const KvarnCache& cache) {
    const int t = threadIdx.x;
    const auto& desc = *src.desc;
    const int lane = t & 31, warp = t / 32;
    constexpr int Bits = Mode > 0 ? Mode : 4;
    // K and V have disjoint lifetimes. Aliasing their staging tiles leaves
    // room for more CTAs per SM while the gather waits on sparse record reads.
    const int first_cell = Mode > 0 ? warp * CellsPerWarp : warp;
    const int end_cell = Mode > 0 ? first_cell + CellsPerWarp : ExtTile;
    const int cell_stride = Mode > 0 ? 1 : 4;
    uint32_t flags = 0;
    // K uses per-feature scale and zero point, V uses per-feature factors.
    // Keep that vector and its record base until the group changes.
    long long last_group = -1;
    uint4 scale{}, zero{}, factors{};
    for (int c = first_cell; c < end_cell; c += cell_stride) {
        const Cell cell = sm.cells[c];
        const int d0 = lane * 8;
        uint4 staged = {};
        if (Mode >= 0 && cell.kind == Kind::Sealed) {
            constexpr int lanes_per_slice = kKvExtKvarnWidth / 8;
            const int slice = lane / lanes_per_slice, word = lane % lanes_per_slice;
            const auto r = load_row<Bits, Streamed>(desc, cache, Value, cell, head, slice);
            if (last_group != cell.row) {
                if constexpr (Value) {
                    factors = __ldg(reinterpret_cast<const uint4*>(r.other) + word);
                } else {
                    scale = __ldg(reinterpret_cast<const uint4*>(r.scale) + word);
                    zero = __ldg(reinterpret_cast<const uint4*>(r.zp) + word);
                }
                last_group = cell.row;
            }
            const uint2 codes = Mode == 8 && Value ? reinterpret_cast<const uint2*>(ext_v_bytes(sm, c))[lane]
                                                   : v_codes8<Bits, false>(r.codes, 0, word * 8);
            auto* dest = reinterpret_cast<__half2*>(&staged);
            if constexpr (Value) {
                const float sc = half_float(__ldg(&r.scale[cell.token])), zp = half_float(__ldg(&r.zp[cell.token]));
                const auto* vh = reinterpret_cast<const __half2*>(&factors);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 other = __half22float2(vh[j]);
                    dest[j] = __floats2half2_rn(unpack(v_code<Bits>(codes, j * 2), sc, zp, other.x),
                                               unpack(v_code<Bits>(codes, j * 2 + 1), sc, zp, other.y));
                }
            } else {
                const auto* sc = reinterpret_cast<const __half2*>(&scale);
                const auto* zp = reinterpret_cast<const __half2*>(&zero);
                const float other = half_float(__ldg(&r.other[cell.token]));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 a = __half22float2(sc[j]), b = __half22float2(zp[j]);
                    dest[j] = __floats2half2_rn(unpack(v_code<Bits>(codes, j * 2), a.x, b.x, other),
                                               unpack(v_code<Bits>(codes, j * 2 + 1), a.y, b.y, other));
                }
            }
        } else if (Mode == -1 && cell.kind == Kind::Body) {
            const auto& pools = *static_cast<const QsaAttnPools*>(desc.legacy_pools);
            const auto scale_offset = cell.row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP;
            const uint16_t scale = __ldg((Value ? pools.v_scale : pools.k_scale) + scale_offset);
            const auto* data = Value ? pools.v_q : pools.k_q;
            const uint2 codes = __ldg(reinterpret_cast<const uint2*>(data + cell.row * HD) + lane);
            staged = ext_stage_i8(codes, scale);
        } else if (Mode <= 0 && cell.kind == Kind::Body) {
            float values[8];
            body_values8<Mode, Value>(desc, cell.row, d0, values);
            auto* dest = reinterpret_cast<__half2*>(&staged);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                dest[j] = __floats2half2_rn(values[j * 2], values[j * 2 + 1]);
        } else if (cell.kind != Kind::Mask) {
            staged = __ldg(reinterpret_cast<const uint4*>(exact_row(src, cell, Value, head)) + lane);
        }
        // Finite affine metadata can still overflow when narrowed for MMA.
        flags |= ext_half_flags(staged.x) | ext_half_flags(staged.y) |
                 ext_half_flags(staged.z) | ext_half_flags(staged.w);
        if constexpr (Mode == 8 && Value) __syncwarp();
        reinterpret_cast<uint4*>(Value ? sm.v[c] : sm.k[c])[lane] = staged;
    }
    if (flags & 0x80008000u) fail(desc.state, KvExtStatus::NonFinite);
}
#endif

#if STRATA_QSA_EXT_SM80
__device__ __forceinline__ float ext_init_query(ExtPromptQuery& sm, const float* q, int t) {
    const int lane = t & 31, warp = t >> 5;
    // Power-of-two Q scaling preserves tiny inputs in the binary16 fragment.
    // P uses a fixed power-of-two scale for the same reason.
    float maximum = 0.0f;
    for (int i = t; i < Heads * HD; i += THREADS) maximum = fmaxf(maximum, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, o));
    if (lane == 0) sm.qmax[warp] = maximum;
    if (t < Heads) {
        sm.maximum[t] = -INFINITY;
        sm.sum[t] = 0.0f;
    }
    __syncthreads();
    maximum = fmaxf(fmaxf(sm.qmax[0], sm.qmax[1]), fmaxf(sm.qmax[2], sm.qmax[3]));
    int e = 0;
    if (maximum > 0.0f) frexpf(maximum, &e);
    const float up = ldexpf(1.0f, min(126, 14 - e));
    const float down = (1.4426950408889634f / 16.0f) / up;
    for (int i = t; i < Heads * HD; i += THREADS) sm.q[i / HD][i % HD] = __float2half_rn(q[i] * up);
    return down;
}

__device__ __forceinline__ void ext_score_tile(const ExtPromptTile& tile, ExtPromptQuery& sm, float down, int t) {
    const int lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int mat = lane >> 3, row = lane & 7;
    // K's cell-major storage is the column-major B operand.
    float logits[4]{};
#pragma unroll
    for (int d = 0; d < HD; d += 16) {
        uint32_t a[4], b[2];
        ldmatrix_x2_v3(a, shared_address(&sm.q[row][d + (mat & 1) * 8]));
        a[2] = a[1];
        a[1] = a[3] = 0;
        ldmatrix_x2_v3(b, shared_address(&tile.k[warp * 8 + row][d + (mat & 1) * 8]));
        mma16816(logits, a, b);
    }
    const int c = warp * 8 + 2 * tig;
    sm.score[gid][c] = tile.cells[c].kind != Kind::Mask ? logits[0] * down : -INFINITY;
    sm.score[gid][c + 1] = tile.cells[c + 1].kind != Kind::Mask ? logits[1] * down : -INFINITY;
}

__device__ __forceinline__ void ext_softmax_tile(ExtPromptQuery& sm, int t) {
    if (t < Heads * 8) {
        const int h = t / 8, sub = t % 8, cell0 = sub * 4;
        float x[4], m = sm.maximum[h];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = sm.score[h][cell0 + j];
            m = fmaxf(m, x[j]);
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float l = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m);
            sm.prob[h][cell0 + j] = __float2half_rn(p * 16384.0f);
            l += p;
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        __syncwarp();
        if (sub == 0) {
            const float old = sm.maximum[h];
            const float a = old == -INFINITY ? 0.0f : exp2f(old - m);
            sm.alpha[h] = a;
            sm.sum[h] = fmaf(a, sm.sum[h], l);
            sm.maximum[h] = m;
        }
    }
}

__device__ __forceinline__ void ext_value_tile(const ExtPromptTile& tile, const ExtPromptQuery& sm,
                                               float (&acc)[4][4], int t) {
    const int lane = t & 31, warp = t >> 5, tig = lane & 3;
    const int mat = lane >> 3, row = lane & 7;
    const int h0 = 2 * tig, h1 = h0 + 1;
    const float a0 = sm.alpha[h0], a1 = sm.alpha[h1];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j][0] *= a0;
        acc[j][1] *= a1;
        acc[j][2] *= a0;
        acc[j][3] *= a1;
    }
    // Evaluate (P V)^T = V^T P^T. All sixteen MMA rows contribute,
    // so each warp covers its 64 output features in four instructions.
#pragma unroll
    for (int c1 = 0; c1 < ExtTile; c1 += 16) {
        uint32_t pb[2];
        ldmatrix_x2_v3(pb, shared_address(&sm.prob[row][c1 + (mat & 1) * 8]));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t va[4];
            ldmatrix_x4_trans_v3(va, shared_address(
                &tile.v[c1 + row + (mat >> 1) * 8][warp * 64 + j * 16 + (mat & 1) * 8]));
            mma16816(acc[j], va, pb);
        }
    }
}

__device__ __forceinline__ void ext_write_query(const ExtPromptQuery& sm, const float (&acc)[4][4], float* out, int t) {
    const int lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int h0 = 2 * tig, h1 = h0 + 1;
    const float l0 = sm.sum[h0], l1 = sm.sum[h1];
    const float norm0 = l0 > 0.0f ? (1.0f / 16384.0f) / l0 : 0.0f;
    const float norm1 = l1 > 0.0f ? (1.0f / 16384.0f) / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = warp * 64 + j * 16 + gid;
        out[h0 * HD + d] = acc[j][0] * norm0;
        out[h1 * HD + d] = acc[j][1] * norm1;
        out[h0 * HD + d + 8] = acc[j][2] * norm0;
        out[h1 * HD + d + 8] = acc[j][3] * norm1;
    }
}
#endif

template<int Mode, int VMode, bool Streamed>
__global__ void __launch_bounds__(THREADS, 4) prompt_attn_ext_kernel(
    const float* q, const KvExtQuerySrc* src, const int32_t* ids, int cap, int page_size, float* out, KvarnCache cache) {
#if STRATA_QSA_EXT_SM80
    extern __shared__ __align__(16) unsigned char ext_raw[];
    auto& sm = *reinterpret_cast<ExtPromptSmem*>(ext_raw);
    auto& tile = sm.tile;
    const int qi = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const size_t qbase = (static_cast<size_t>(qi) * KvHeads + head) * Heads * HD;
    q += qbase;
    out += qbase;
    const int* step = src->step + static_cast<size_t>(qi) * kStepCount;
    ids += static_cast<size_t>(qi) * cap;
    const int pos = step[kStepPos];
    if (t == 0) {
        if (qi == 0 && head == 0) atomicAdd(&ext_tc_launches, 1ull);
        sm.query.readable = query_ok<Mode, VMode>(*src, pos);
    }
    __syncthreads();
    const int width = sm.query.readable ? min(cap, max(0, step[kStepWidth])) : 0;
    const float down = ext_init_query(sm.query, q, t);
    if constexpr (Mode > 0) __syncthreads();
    float acc[4][4]{};
    const auto& desc = *src->desc;
    const int cell_slot = Mode > 0 ? (t >> 5) * CellsPerWarp + (t & 7) : t;
    const bool classifier = Mode > 0 ? (t & 31) < CellsPerWarp : t < ExtTile;
    // A whole aligned pool below both frontiers is one sealed record.
    // Bound the fast path once per query. Missing records still go
    // through classify so that the first error remains sticky.
    uint32_t visible = 0;
    if constexpr (Mode > 0) {
        if (desc.k_records && desc.v_records)
            visible = min(kv_ext_sealed_until(pos, desc.tail_tokens, kKvExtGroupTokens),
                          desc.state->pending_sealed_until);
    }
    for (int64_t c0 = 0; c0 < width; c0 += ExtTile) {
        if (classifier) {
            const int p = c0 + cell_slot < width ? ids[c0 + cell_slot] : -1;
            bool full_pool = false;
            if constexpr (Mode > 0) {
                static_assert(CellsPerWarp == 8 && kKvExtPageCells == 4);
                const unsigned base = __shfl_sync(0xffu, unsigned(p), 0, 4);
                const unsigned matches = __ballot_sync(0xffu, unsigned(p) == base + (cell_slot & 3));
                const unsigned pool = 15u << (cell_slot & 4);
                full_pool = (matches & pool) == pool && !(base & 3) && (base | 3u) < visible;
            }
            tile.cells[cell_slot] = full_pool
                ? Cell{p / kKvExtGroupTokens, Kind::Sealed, p % kKvExtGroupTokens}
                : classify<Mode>(*src, p, pos, head, page_size);
        }
        if constexpr (Mode > 0) __syncwarp();
        else __syncthreads();
        ext_gather<Mode, false, Streamed>(tile, *src, head, cache);
        if constexpr (Mode > 0) __syncwarp();
        else __syncthreads();
        ext_score_tile(tile, sm.query, down, t);
        __syncthreads();

        if constexpr (VMode == 8) {
            ext_issue_value<Streamed>(tile, desc, head, cache);
            ext_softmax_tile(sm.query, t);
            cp_async_wait0_v3();
            __syncwarp();
            ext_gather<VMode, true, Streamed>(tile, *src, head, cache);
        } else {
            ext_gather<VMode, true, Streamed>(tile, *src, head, cache);
            ext_softmax_tile(sm.query, t);
        }
        __syncthreads();
        ext_value_tile(tile, sm.query, acc, t);
        __syncthreads();
    }
    ext_write_query(sm.query, acc, out, t);
#else
    (void) q; (void) src; (void) ids; (void) cap; (void) page_size; (void) out;
#endif
}

// Fail the entire transaction if any query discovered missing data, including CTAs
// that completed before the first error. The same status gates the SIMT merge.
__global__ void clear_ext_prompt_error(const KvExtQuerySrc* src, float* out, size_t elements) {
    __shared__ bool readable;
    if (threadIdx.x == 0) readable = state_ok(src->desc->state);
    __syncthreads();
    if (readable) return;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) out[i] = 0.0f;
}

// Zero bytes on success means this device or image needs the SIMT path.
template<int Mode, int VMode, bool Streamed>
cudaError_t ext_prompt_smem(size_t& bytes) {
    bytes = 0;
    int dev = -1;
    if (auto e = cudaGetDevice(&dev); e != cudaSuccess) return e;
    static thread_local int cached_dev = -1;
    constexpr size_t need = sizeof(ExtPromptSmem);
    if (cached_dev == dev) {
        bytes = need;
        return cudaSuccess;
    }
    int major = 0, limit = 0;
    cudaFuncAttributes attributes{};
    if (auto e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev); e != cudaSuccess) return e;
    if (major < 8) return cudaSuccess;
    if (auto e = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev); e != cudaSuccess) return e;
    if (auto e = cudaFuncGetAttributes(&attributes, prompt_attn_ext_kernel<Mode, VMode, Streamed>); e != cudaSuccess) return e;
    if (attributes.binaryVersion < 80 || attributes.ptxVersion < 80 ||
        need + attributes.sharedSizeBytes > static_cast<size_t>(limit)) return cudaSuccess;
    if (need + attributes.sharedSizeBytes > 48 * 1024) {
        const auto e = cudaFuncSetAttribute(prompt_attn_ext_kernel<Mode, VMode, Streamed>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(need));
        if (e != cudaSuccess) return e;
    }
    bytes = need;
    cached_dev = dev;
    return cudaSuccess;
}
}  // namespace

cudaError_t qsa_ext_prompt_counter(unsigned long long* value) {
    const unsigned long long zero = 0;
    return value ? cudaMemcpyFromSymbol(value, ext_tc_launches, sizeof(*value))
                 : cudaMemcpyToSymbol(ext_tc_launches, &zero, sizeof(zero));
}

KvExtPromptResult qsa_ext_prompt_batch(const float* q, const KvExtQuerySrc* src, const int32_t* ids, int64_t cap,
                                       const QsaShapes& s, float* out, int64_t n_q, void* stream, KvExtFormat format, const KvarnCache* cache) {
    if (s.n_head != Heads * KvHeads || s.n_head_kv != KvHeads || s.head_dim != HD || s.page_size != kKvExtPageCells ||
        cap <= 0 || cap > INT32_MAX || n_q <= 0 || n_q > INT32_MAX || !q || !src || !ids || !out)
        return KvExtPromptResult::Error;
    const char* env = std::getenv("STRATA_PROMPT_ATTN_Q4");
    if (env && env[0] == '0' && env[1] == '\0') return KvExtPromptResult::Disabled;
    const auto st = static_cast<cudaStream_t>(stream);
    size_t bytes = 0;
    const auto status = dispatch(format, [&](auto mode, auto v_mode) {
        if constexpr (mode.value > 0) {
            if (cache) {
                const auto e = ext_prompt_smem<mode.value, v_mode.value, true>(bytes);
                if (e != cudaSuccess || !bytes) return e;
                prompt_attn_ext_kernel<mode.value, v_mode.value, true><<<dim3(static_cast<unsigned>(n_q), KvHeads), THREADS, bytes, st>>>(
                    q, src, ids, static_cast<int>(cap), static_cast<int>(s.page_size), out, *cache);
                return cudaGetLastError();
            }
        }
        const auto e = ext_prompt_smem<mode.value, v_mode.value, false>(bytes);
        if (e != cudaSuccess || !bytes) return e;
        prompt_attn_ext_kernel<mode.value, v_mode.value, false><<<dim3(static_cast<unsigned>(n_q), KvHeads), THREADS, bytes, st>>>(
            q, src, ids, static_cast<int>(cap), static_cast<int>(s.page_size), out, KvarnCache{});
        return cudaGetLastError();
    });
    if (status != cudaSuccess) {
        std::fprintf(stderr, "qsa_ext_prompt_batch: %s\n", cudaGetErrorString(status));
        return KvExtPromptResult::Error;
    }
    if (!bytes) return KvExtPromptResult::Unsupported;
    const size_t elements = static_cast<size_t>(n_q) * Heads * KvHeads * HD;
    clear_ext_prompt_error<<<128, 256, 0, st>>>(src, out, elements);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "clear_ext_prompt_error: %s\n", cudaGetErrorString(error));
        return KvExtPromptResult::Error;
    }
    return KvExtPromptResult::Launched;
}

}  // namespace strata::kernels
