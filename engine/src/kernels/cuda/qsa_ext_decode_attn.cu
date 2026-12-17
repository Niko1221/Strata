#include "strata/kernels/qsa_ext_attn.hpp"
#include "qsa_ext_attn_device.cuh"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {
using namespace qsa_ext_detail;

constexpr int CHUNK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int kMergeU = 16;
__device__ unsigned long long ext_simt_launches;

__device__ __forceinline__ float ext_reduce_scores(const float (&part)[Heads], int lane) {
    // Reduce-scatter. The upper lane bits select the retained head, leaving
    // four lanes to finish each reduction with two final shuffle steps.
    const bool hi4 = (lane & 16) != 0, hi2 = (lane & 8) != 0, hi1 = (lane & 4) != 0;
    float r4[4], r2[2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r4[i] = (hi4 ? part[i + 4] : part[i]) + __shfl_xor_sync(0xffffffffu, hi4 ? part[i] : part[i + 4], 16);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        r2[i] = (hi2 ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi2 ? r4[i] : r4[i + 2], 8);
    float score = (hi1 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi1 ? r2[0] : r2[1], 4);
    score += __shfl_xor_sync(0xffffffffu, score, 2);
    score += __shfl_xor_sync(0xffffffffu, score, 1);
    return score * (1.0f / 16.0f);
}

template<int N>
__device__ __forceinline__ void ext_dot(const float (&sq)[Heads][HD], float (&sp)[Heads][CHUNK],
                                        const float (&k)[N][8], int lane, int c) {
    float part[N][Heads];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const float4 a = reinterpret_cast<const float4*>(sq[h])[lane];
        const float4 b = reinterpret_cast<const float4*>(sq[h])[lane + 32];
#pragma unroll
        for (int j = 0; j < N; ++j)
            part[j][h] = k[j][0]*a.x + k[j][1]*a.y + k[j][2]*a.z + k[j][3]*a.w +
                         k[j][4]*b.x + k[j][5]*b.y + k[j][6]*b.z + k[j][7]*b.w;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float score = ext_reduce_scores(part[j], lane);
        if ((lane & 3) == 0) sp[lane / 4][c + j] = score;
    }
}

template<int Mode, int VMode, bool Streamed = false>
__global__ void __launch_bounds__(THREADS) attn_ext_chunk_kernel(
    const float* q, const KvExtQuerySrc* src, const int32_t* ids, int cap, int page_size,
    int first, size_t stride, float* scratch, bool compact, KvarnCache cache) {
    constexpr int KBits = Mode > 0 ? Mode : 4, VBits = VMode > 0 ? VMode : 4;
    constexpr int VTile = 16;
    __shared__ union {
        __align__(16) float sq[Heads][HD];
        __align__(16) float values[VTile][HD];
    } tile;
    auto& sq = tile.sq;
    __shared__ __align__(16) float weights[CHUNK][Heads];
    __shared__ float sp[Heads][CHUNK];
    __shared__ Cell cells[CHUNK];
    __shared__ bool readable;
    const int qi = first + blockIdx.z, kvh = blockIdx.y, chunk = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int* step = src->step + static_cast<size_t>(qi) * kStepCount;
    const int pos = step[kStepPos], c0 = chunk * CHUNK;
    const int count = min(CHUNK, min(cap, max(0, step[kStepWidth])) - c0);
    // Merge reads only the live chunks. Keep chunk zero for validation
    // and launch accounting even for a completely empty selection.
    if (count <= 0 && chunk != 0) return;
    const auto& desc = *src->desc;
    if (t == 0) {
        if (qi == 0 && kvh == 0 && chunk == 0) atomicAdd(&ext_simt_launches, 1ull);
        readable = query_ok<Mode, VMode>(*src, pos);
    }
    __syncthreads();

    const size_t slot = (static_cast<size_t>(kvh) * gridDim.x + chunk) * Heads;
    float* part_acc = scratch + static_cast<size_t>(qi) * stride;
    const size_t part_stride = static_cast<size_t>(gridDim.x) * KvHeads * Heads;
    float* part_m = part_acc + part_stride * HD;
    float* part_l = part_m + part_stride;
    if (!readable || count <= 0) {
        if (t < Heads) {
            part_m[slot + t] = -INFINITY;
            part_l[slot + t] = 0.0f;
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) part_acc[(slot + h) * HD + t] = 0.0f;
        return;
    }
    q += (static_cast<size_t>(qi) * KvHeads + kvh) * Heads * HD;
    ids += static_cast<size_t>(qi) * cap;
    if (t < CHUNK) {
        Cell cell{0, Kind::Mask, 0};
        if (t < count) {
            int index = c0 + t;
            int id;
            if (compact) {
                const int gap = ids[0];
                if (index >= (gap >> 2)) index += gap & 3;
                id = ids[1 + (index >> 2)] + (index & 3);
            } else id = ids[index];
            cell = classify<Mode>(*src, id, pos, kvh, page_size);
        }
        cells[t] = cell;
    }
    // Store the two float4 halves of each lane's Q slice in separate
    // contiguous banks of 32 vectors. Each load now has unit vector stride.
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const int col = (t / 8) * 4 + (t & 3) + (t & 4) * 32;
        sq[h][col] = q[h * HD + t];
    }
    __syncthreads();

    // Each warp scores eight adjacent cells for all heads. Reuse
    // the feature affine metadata while its cells share a sealed record.
    long long last_group = -1;
    uint4 sc{}, zp{};
    const int kd = lane * 8, f = kd % kKvExtKvarnWidth;
    for (int c = warp * 8; c < (warp + 1) * 8;) {
        const Cell cell = cells[c];
        if (cell.kind == Kind::Mask) {
            if (lane < Heads) sp[lane][c] = -INFINITY;
            ++c;
            continue;
        }
        if (Mode >= 0 && cell.kind == Kind::Sealed) {
            const auto r = load_row<KBits, Streamed>(desc, cache, false, cell, kvh, kd / kKvExtKvarnWidth);
            if (last_group != cell.row) {
                sc = __ldg(reinterpret_cast<const uint4*>(r.scale) + f / 8);
                zp = __ldg(reinterpret_cast<const uint4*>(r.zp) + f / 8);
                last_group = cell.row;
            }
            const auto* scales = reinterpret_cast<const uint16_t*>(&sc);
            const auto* zeros = reinterpret_cast<const uint16_t*>(&zp);
            const uint2 packed = v_codes8<KBits>(r.codes, 0, f);
            const float other = half_float(__ldg(&r.other[cell.token]));
            const Cell next = c + 1 < (warp + 1) * 8 ? cells[c + 1] : Cell{0, Kind::Mask, 0};
            if (Mode > 0 && next.kind == Kind::Sealed && next.row == cell.row) {
                const auto r2 = load_row<KBits, Streamed>(desc, cache, false, next, kvh, kd / kKvExtKvarnWidth);
                const uint2 second = v_codes8<KBits>(r2.codes, 0, f);
                const float other2 = half_float(__ldg(&r2.other[next.token]));
                float pair[2][8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float scale = half_float(scales[j]), zero = half_float(zeros[j]);
                    pair[0][j] = unpack(v_code<KBits>(packed, j), scale, zero, other);
                    pair[1][j] = unpack(v_code<KBits>(second, j), scale, zero, other2);
                }
                ext_dot(sq, sp, pair, lane, c);
                c += 2;
                continue;
            }
            float k[1][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                k[0][j] = unpack(v_code<KBits>(packed, j), half_float(scales[j]), half_float(zeros[j]), other);
            }
            ext_dot(sq, sp, k, lane, c);
        } else {
            float k[1][8];
            if (Mode <= 0 && cell.kind == Kind::Body) {
                body_values8<Mode, false>(desc, cell.row, kd, k[0]);
            } else {
                const uint16_t* row = exact_row(*src, cell, false, kvh);
                const uint4 bits = reinterpret_cast<const uint4*>(row)[lane];
                const auto* halves = reinterpret_cast<const uint16_t*>(&bits);
#pragma unroll
                for (int j = 0; j < 8; ++j) k[0][j] = half_float(halves[j]);
            }
            ext_dot(sq, sp, k, lane, c);
        }
        ++c;
    }
    __syncthreads();
    const float a = sp[warp][lane], b = sp[warp][lane + 32];
    const float m = warp_max(fmaxf(a, b));
    const float ea = a == -INFINITY ? 0.0f : __expf(a - m);
    const float eb = b == -INFINITY ? 0.0f : __expf(b - m);
    const float l = warp_sum(ea + eb);
    weights[lane][warp] = ea;
    weights[lane + 32][warp] = eb;
    if (lane == 0) {
        part_m[slot + warp] = m;
        part_l[slot + warp] = l;
    }
    __syncthreads();

    float acc[Heads]{};
    last_group = -1;
    uint4 other{};
    for (int b = 0; b < count; b += VTile) {
        // Each warp gathers adjacent cells before the CTA folds them in order.
        const int first_cell = b + warp * (VTile / WARPS);
        const int last_cell = min(count, first_cell + VTile / WARPS);
        for (int c = first_cell; c < last_cell; ++c) {
            const Cell cell = cells[c];
            float v[8];
            if (cell.kind == Kind::Mask) {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.f;
            } else if (Mode >= 0 && cell.kind == Kind::Sealed) {
                const auto r = load_row<VBits, Streamed>(desc, cache, true, cell, kvh, kd / kKvExtKvarnWidth);
                const uint2 packed = v_codes8<VBits>(r.codes, 0, f);
                const float vs = half_float(__ldg(&r.scale[cell.token])), vz = half_float(__ldg(&r.zp[cell.token]));
                if (last_group != cell.row) {
                    other = __ldg(reinterpret_cast<const uint4*>(r.other) + f / 8);
                    last_group = cell.row;
                }
                const auto* factors = reinterpret_cast<const uint16_t*>(&other);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    v[j] = unpack(v_code<VBits>(packed, j), vs, vz, half_float(factors[j]));
            } else if (Mode <= 0 && cell.kind == Kind::Body) {
                body_values8<Mode, true>(desc, cell.row, kd, v);
            } else {
                const auto bits = __ldg(reinterpret_cast<const uint4*>(exact_row(*src, cell, true, kvh)) + lane);
                const auto* halves = reinterpret_cast<const uint16_t*>(&bits);
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = half_float(halves[j]);
            }
            auto* values = reinterpret_cast<float4*>(&tile.values[c - b][kd]);
            values[0] = make_float4(v[0], v[1], v[2], v[3]);
            values[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
        __syncthreads();
        if (b + VTile <= count) {
#pragma unroll
            for (int c = 0; c < VTile; ++c) fold_cell<Heads>(acc, weights[b + c], tile.values[c][t]);
        } else {
            for (int c = 0; c < count - b; ++c) fold_cell<Heads>(acc, weights[b + c], tile.values[c][t]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) part_acc[(slot + h) * HD + t] = acc[h];
}

// One warp covers up to 64 partials (33 for a full QSA selection).
// The denominator and each numerator still fold in chunk order.
__global__ void __launch_bounds__(HD) attn_ext_merge_kernel(const KvExtQuerySrc* src, const float* scratch,
                                                           int chunks, int first, size_t stride, float* out) {
    const int qi = first + blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    out += (static_cast<size_t>(qi) * KvHeads * Heads + h) * HD;
    __shared__ bool readable;
    if (d == 0) readable = state_ok(src->desc->state);
    __syncthreads();
    if (!readable) {
        out[d] = 0.0f;
        return;
    }
    const int width = src->step[static_cast<size_t>(qi) * kStepCount + kStepWidth];
    const int count = width > 0 ? min(chunks, (width - 1) / CHUNK + 1) : 0;
    const size_t slot = static_cast<size_t>(h / Heads) * chunks * Heads + h % Heads;
    scratch += static_cast<size_t>(qi) * stride;
    const float* pa = scratch + slot * HD + d;
    const float* pm = scratch + static_cast<size_t>(chunks) * KvHeads * Heads * HD + slot;
    const float* pl = pm + static_cast<size_t>(chunks) * KvHeads * Heads;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    if (count <= 64) {
        __shared__ float weight[64], partial_l[64], denominator;
        if (d < 32) {
            const float a = d < count ? pm[d * Heads] : -INFINITY;
            const float b = d + 32 < count ? pm[(d + 32) * Heads] : -INFINITY;
            const float la = d < count ? pl[d * Heads] : 0.f;
            const float lb = d + 32 < count ? pl[(d + 32) * Heads] : 0.f;
            partial_l[d] = la;
            partial_l[d + 32] = lb;
            m = warp_max(fmaxf(a, b));
            // A live weight can underflow to zero. Distinguish it from
            // an empty partial, which must skip exp and both FMAs.
            weight[d] = la == 0.f ? -1.f : __expf(a - m);
            weight[d + 32] = lb == 0.f ? -1.f : __expf(b - m);
        }
        __syncthreads();
        if (d == 0) {
            for (int c = 0; c < count; ++c)
                if (weight[c] != -1.f) l = fmaf(weight[c], partial_l[c], l);
            denominator = l;
        }
        for (int c0 = 0; c0 < count; c0 += kMergeU) {
            float u[kMergeU];
#pragma unroll
            for (int j = 0; j < kMergeU; ++j)
                u[j] = c0 + j < count ? pa[(c0 + j) * Heads * HD] : 0.f;
#pragma unroll
            for (int j = 0; j < kMergeU; ++j) {
                const float w = weight[c0 + j];
                if (w != -1.f) acc = fmaf(w, u[j], acc);
            }
        }
        __syncthreads();
        out[d] = denominator > 0.f ? acc / denominator : 0.f;
        return;
    }
    // Large non-QSA callers can exceed the bounded shared array.
    const int full = count - count % kMergeU;
    for (int c = 0; c < full; c += kMergeU) merge_max_block<kMergeU, false>(pm, c, count, m);
    if (full < count) merge_max_block<kMergeU, true>(pm, full, count, m);
    // Prefetch in the same blocks as the daily merger. Extended empty parts
    // carry -inf and a zero denominator, so they never enter exp.
    for (int64_t c0 = 0; c0 < count; c0 += kMergeU) {
        float mm[kMergeU], ll[kMergeU], uu[kMergeU];
#pragma unroll
        for (int j = 0; j < kMergeU; ++j) {
            const size_t i = (c0 + j) * Heads;
            const bool live = c0 + j < count;
            mm[j] = live ? pm[i] : -INFINITY;
            ll[j] = live ? pl[i] : 0.0f;
            uu[j] = live ? pa[i * HD] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < kMergeU; ++j) {
            if (ll[j] == 0.0f) continue;
            const float w = __expf(mm[j] - m);
            l = fmaf(w, ll[j], l);
            acc = fmaf(w, uu[j], acc);
        }
    }
    out[d] = l > 0.0f ? acc / l : 0.0f;
}

void ext_cuda_check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "extended QSA attention: %s\n", cudaGetErrorString(error));
    std::exit(1);
}
}  // namespace

// Private host bridge keeps the GPU counters local to their kernel translation units.
cudaError_t qsa_ext_prompt_counter(unsigned long long* value);

void kv_ext_attn_counters_reset() {
    const unsigned long long zero = 0;
    ext_cuda_check(cudaDeviceSynchronize());
    ext_cuda_check(cudaMemcpyToSymbol(ext_simt_launches, &zero, sizeof(zero)));
    ext_cuda_check(qsa_ext_prompt_counter(nullptr));
}

KvExtAttnCounters kv_ext_attn_counters_read() {
    unsigned long long simt = 0, tc = 0;
    ext_cuda_check(cudaDeviceSynchronize());
    ext_cuda_check(cudaMemcpyFromSymbol(&simt, ext_simt_launches, sizeof(simt)));
    ext_cuda_check(qsa_ext_prompt_counter(&tc));
    return {simt, tc};
}

uint64_t qsa_ext_decode_attn_scratch_floats(int cap, int n_head) {
    const int64_t chunks = (static_cast<int64_t>(cap) + CHUNK - 1) / CHUNK;
    return static_cast<uint64_t>(chunks) * n_head * (HD + 2) + 64;
}

void qsa_ext_decode_batch(const float* q, const KvExtQuerySrc* src, const int32_t* ids, int64_t cap,
                          const QsaShapes& s, float* out, float* scratch, int64_t n_q, void* stream, KvExtFormat format,
                          bool compact, const KvarnCache* cache) {
    if (n_q <= 0) return;
    if (s.n_head != Heads * KvHeads || s.n_head_kv != KvHeads || s.head_dim != HD ||
        s.page_size != kKvExtPageCells || cap <= 0 || cap > INT32_MAX || n_q > INT32_MAX ||
        !q || !src || !ids || !out || !scratch) {
        std::fprintf(stderr, "qsa_ext_decode_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const int chunks = static_cast<int>((cap + CHUNK - 1) / CHUNK);
    const size_t stride = qsa_ext_decode_attn_scratch_floats(static_cast<int>(cap), static_cast<int>(s.n_head));
    ext_cuda_check(dispatch(format, [&](auto mode, auto v_mode) {
        for (int64_t first = 0; first < n_q; first += 65535) {
            const auto count = static_cast<unsigned>(n_q - first > 65535 ? 65535 : n_q - first);
            if constexpr (mode.value > 0) {
                if (cache) {
                    attn_ext_chunk_kernel<mode.value, v_mode.value, true><<<dim3(chunks, KvHeads, count), THREADS, 0, st>>>(
                        q, src, ids, static_cast<int>(cap), static_cast<int>(s.page_size), static_cast<int>(first),
                        stride, scratch, compact, *cache);
                    continue;
                }
            }
            attn_ext_chunk_kernel<mode.value, v_mode.value><<<dim3(chunks, KvHeads, count), THREADS, 0, st>>>(
                q, src, ids, static_cast<int>(cap), static_cast<int>(s.page_size), static_cast<int>(first), stride, scratch, compact, {});
        }
        return cudaGetLastError();
    }));
    for (int64_t first = 0; first < n_q; first += 65535) {
        const auto count = static_cast<unsigned>(n_q - first > 65535 ? 65535 : n_q - first);
        attn_ext_merge_kernel<<<dim3(Heads * KvHeads, count), HD, 0, st>>>(
            src, scratch, chunks, static_cast<int>(first), stride, out);
    }
    ext_cuda_check(cudaGetLastError());
}

void qsa_ext_decode_step(const float* q, const KvExtQuerySrc* src, const int32_t* ids, int64_t cap,
                         const QsaShapes& s, float* out, float* scratch, void* stream, KvExtFormat format) {
    qsa_ext_decode_batch(q, src, ids, cap, s, out, scratch, 1, stream, format);
}

}  // namespace strata::kernels
