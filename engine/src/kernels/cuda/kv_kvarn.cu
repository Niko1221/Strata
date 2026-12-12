#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int width = kKvExtKvarnWidth;
constexpr int threads = 512;
constexpr int tile_edge = 8;
constexpr unsigned full_warp = 0xffffffffu;

template<class Real>
__host__ __device__ Real clamp_value(Real value, Real low, Real high) {
    return value < low ? low : (value > high ? high : value);
}

// The codec's log axes bound every exponent argument to [-10.3, 20].
// Use the same range reduction and polynomial on the host and device so a
// platform expf implementation cannot change best-state selection or FP16 ties.
__host__ __device__ float codec_exp(float x) {
    const float bin = x * 0x1.715476p+0f;
    const int exponent = static_cast<int>(bin + (bin < 0 ? -0.5f : 0.5f));
    const float n = static_cast<float>(exponent);
    const float hi = fmaf(-n, 0x1.62e400p-1f, x);
    const float r = fmaf(-n, 0x1.7f7d1cp-20f, hi);
    float p = 1.0f / 5040.0f;
    p = fmaf(p, r, 1.0f / 720.0f);
    p = fmaf(p, r, 1.0f / 120.0f);
    p = fmaf(p, r, 1.0f / 24.0f);
    p = fmaf(p, r, 1.0f / 6.0f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    const uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}
double codec_exp(double x) { return std::exp(x); }
// Round the double result once to float, avoiding host/device float log ulp
// differences in the scale updates. This is only used once per axis and pass.
__host__ __device__ float codec_log(float x) { return static_cast<float>(log(static_cast<double>(x))); }
double codec_log(double x) { return std::log(x); }
__host__ __device__ float codec_sqrt(float x) { return sqrtf(x); }
double codec_sqrt(double x) { return std::sqrt(x); }

template<class Real>
__host__ __device__ Real sample_std(Real sum, Real squares) {
    const Real variance = (squares - sum * sum / Real(width)) / Real(width - 1);
    return codec_sqrt(variance > Real(0) ? variance : Real(0));
}

template<class Real>
__host__ __device__ Real update_axis(Real axis, Real deviation) {
    return clamp_value(axis + codec_log(clamp_value(deviation, Real(1e-3), Real(1e3))), Real(-0.3), Real(10));
}

template<class Real>
__host__ __device__ Real normalized(Real value, Real row_axis, Real col_axis) {
    // Canonicalize zero for deterministic min/max across scan orders.
    return value == Real(0) ? Real(0) : value / codec_exp(row_axis + col_axis);
}

template<class Real>
__host__ __device__ Real axis_score(Real low, Real high) {
    return high / (low > Real(1e-8) ? low : Real(1e-8));
}

__host__ __device__ uint32_t quantize(float value, float lo, float delta, float qmax) {
    return static_cast<uint32_t>(clamp_value(roundf((value - lo) / delta), 0.0f, qmax));
}

template<class Real>
Real cpu_deviation(const uint16_t* tile, const Real* a, const Real* b, int axis, bool column) {
    Real sums[8]{}, squares[8]{};
    const int lanes = column ? 8 : 4;
    for (int band = 0; band < width; band += tile_edge) {
        for (int lane = 0; lane < lanes; ++lane) {
            const int first = column ? lane : 2 * lane;
            const int last = first + (column ? 1 : 2);
            for (int j = first; j < last; ++j) {
                const int r = column ? band + j : axis;
                const int c = column ? axis : band + j;
                const Real value = normalized(Real(f32_from_f16(tile[r * width + c])), a[r], b[c]);
                sums[lane] += value;
                squares[lane] += value * value;
            }
        }
    }
    for (int step = 1; step < lanes; step *= 2) {
        for (int lane = 0; lane < lanes; lane += 2 * step) {
            sums[lane] += sums[lane + step];
            squares[lane] += squares[lane + step];
        }
    }
    return sample_std(sums[0], squares[0]);
}

template<class Real>
Real cpu_score(const Real* values) {
    const auto bounds = std::minmax_element(values, values + width);
    return axis_score(*bounds.first, *bounds.second);
}

bool finite_half(uint16_t bits) { return (bits & 0x7c00) != 0x7c00; }

template<class Real>
bool cpu_encode(const uint16_t* tile, uint32_t iterations, uint32_t bits, void* output, bool key) {
    if (!tile || !output || bits < 2 || bits > 8) return false;
    const uint32_t qmax = (1u << bits) - 1;
    for (int i = 0; i < width * width; ++i) {
        if (!finite_half(tile[i])) return false;
    }
    Real a[width]{}, b[width]{}, best_a[width]{}, best_b[width]{};
    Real row_std[width], col_std[width];
    const auto scan_columns = [&] {
        for (int c = 0; c < width; ++c) col_std[c] = cpu_deviation(tile, a, b, c, true);
    };
    scan_columns();
    for (int r = 0; r < width; ++r) row_std[r] = cpu_deviation(tile, a, b, r, false);
    Real best_score = cpu_score(col_std) + cpu_score(row_std);
    for (uint32_t pass = 0; pass < iterations; ++pass) {
        for (int c = 0; c < width; ++c) b[c] = update_axis(b[c], col_std[c]);
        // Each row's normalization and variance are independent of every other a[r].
        for (int r = 0; r < width; ++r) {
            const Real deviation = cpu_deviation(tile, a, b, r, false);
            const Real next = update_axis(a[r], deviation);
            row_std[r] = deviation * codec_exp(a[r] - next);
            a[r] = next;
        }
        scan_columns();
        const Real score = cpu_score(col_std) + cpu_score(row_std);
        if (score <= best_score) {
            best_score = score;
            std::copy(a, a + width, best_a);
            std::copy(b, b + width, best_b);
        }
    }
    uint8_t payload[2048 * 8]{};
    uint16_t scale[width], zp[width], other[width];
    for (int r = 0; r < width; ++r) {
        float values[width];
        for (int c = 0; c < width; ++c) {
            values[c] = static_cast<float>(normalized(Real(f32_from_f16(tile[r * width + c])), best_a[r], best_b[c]));
        }
        const auto bounds = std::minmax_element(values, values + width);
        const float lo = *bounds.first;
        const float delta = std::max((*bounds.second - lo) / float(qmax), 1e-10f);
        scale[r] = f16_from_f32(static_cast<float>(codec_exp(best_a[r]) * delta));
        zp[r] = f16_from_f32(static_cast<float>(codec_exp(best_a[r]) * lo));
        other[r] = f16_from_f32(static_cast<float>(codec_exp(best_b[r])));
        if (!finite_half(scale[r]) || !finite_half(zp[r]) || !finite_half(other[r])) return false;
        for (int c = 0; c < width; ++c) {
            auto* row = payload + (key ? c : r) * 16 * bits;
            const uint32_t bit = (key ? r : c) * bits;
            const uint32_t code = quantize(values[c], lo, delta, float(qmax)) << (bit % 8);
            row[bit / 8] |= static_cast<uint8_t>(code);
            if (bit % 8 + bits > 8) row[bit / 8 + 1] |= static_cast<uint8_t>(code >> 8);
        }
    }
    auto* bytes = static_cast<uint8_t*>(output);
    const auto layout = kvarn_record_layout(width, width, bits);
    std::memcpy(bytes, payload, layout.scale_offset);
    std::memcpy(bytes + layout.scale_offset, scale, sizeof(scale));
    std::memcpy(bytes + layout.zp_offset, zp, sizeof(zp));
    std::memcpy(bytes + layout.other_offset, other, sizeof(other));
    return true;
}

struct SealScratch {
    alignas(4) half x[width][136];
    float a[width], b[width], best_a[width], best_b[width];
    float row_std[width], col_std[width], lo[width], delta[width];
    float4 score_bounds[4];
    bool better;
};
static_assert(sizeof(SealScratch) <= 48 * 1024);

__device__ half2 tile_pair(const SealScratch& scratch, int r, int c) {
    return *reinterpret_cast<const half2*>(&scratch.x[r][c]);
}

__device__ bool load_tile(SealScratch& scratch, const uint16_t* ring, const uint16_t* current,
                          uint32_t pos, uint32_t pos0, uint32_t mask, uint64_t stride,
                          uint64_t channel, bool transpose) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row_lane = lane / 4;
    const int word_lane = lane % 4;
    const uint32_t p = pos + warp * tile_edge + row_lane;
    const uint16_t* input = p < pos0 ? ring + uint64_t{p & mask} * stride
                                    : current + uint64_t{p - pos0} * stride;
    bool invalid = false;
    for (int feature = 0; feature < width; feature += tile_edge) {
        const auto bits = *reinterpret_cast<const uint32_t*>(input + channel + feature + word_lane * 2);
        invalid |= (bits & 0x7c00) == 0x7c00 || (bits & 0x7c000000) == 0x7c000000;
        if (transpose) {
            // Exchange the coalesced token-major words within the warp before
            // writing padded shared memory in feature-major order.
            const int source = word_lane * 8 + row_lane / 2;
            const uint32_t low = __shfl_sync(full_warp, bits, source);
            const uint32_t high = __shfl_sync(full_warp, bits, source + 4);
            const int shift = (row_lane % 2) * 16;
            *reinterpret_cast<uint32_t*>(&scratch.x[feature + row_lane][warp * tile_edge + 2 * word_lane]) =
                ((low >> shift) & 0xffffu) | (((high >> shift) & 0xffffu) << 16);
        } else {
            *reinterpret_cast<uint32_t*>(&scratch.x[warp * tile_edge + row_lane][feature + 2 * word_lane]) = bits;
        }
    }
    return __syncthreads_or(invalid);
}

// The initial axes are both zero. Division by exp(0) only canonicalizes
// signed zero. Keep the scan and reduction order identical on every pass.
template<bool Initial>
__device__ float scan_value(float value, float a, float b) {
    if constexpr (Initial) return value == 0.0f ? 0.0f : value;
    return normalized(value, a, b);
}

template<bool Initial>
__device__ void scan_columns(SealScratch& scratch) {
    const int lane = threadIdx.x % 32;
    const int c = (threadIdx.x / 32) * tile_edge + 2 * (lane % 4);
    const int row_lane = lane / 4;
    const float b0 = scratch.b[c], b1 = scratch.b[c + 1];
    float s0 = 0, s1 = 0, ss0 = 0, ss1 = 0;
    for (int r = row_lane; r < width; r += tile_edge) {
        const float2 pair = __half22float2(tile_pair(scratch, r, c));
        const float a = scratch.a[r];
        const float y0 = scan_value<Initial>(pair.x, a, b0);
        const float y1 = scan_value<Initial>(pair.y, a, b1);
        s0 += y0;
        s1 += y1;
        ss0 += y0 * y0;
        ss1 += y1 * y1;
    }
    for (int step = 4; step < 32; step *= 2) {
        s0 += __shfl_xor_sync(full_warp, s0, step);
        s1 += __shfl_xor_sync(full_warp, s1, step);
        ss0 += __shfl_xor_sync(full_warp, ss0, step);
        ss1 += __shfl_xor_sync(full_warp, ss1, step);
    }
    if (row_lane == 0) {
        scratch.col_std[c] = sample_std(s0, ss0);
        scratch.col_std[c + 1] = sample_std(s1, ss1);
    }
    __syncthreads();
}

template<bool Initial>
__device__ void scan_rows(SealScratch& scratch) {
    const int r = threadIdx.x / 4;
    const int word = threadIdx.x % 4;
    const float a = scratch.a[r];
    float sum = 0, squares = 0;
    for (int c = word * 2; c < width; c += tile_edge) {
        const float2 pair = __half22float2(tile_pair(scratch, r, c));
        const float y0 = scan_value<Initial>(pair.x, a, scratch.b[c]);
        const float y1 = scan_value<Initial>(pair.y, a, scratch.b[c + 1]);
        sum += y0;
        sum += y1;
        squares += y0 * y0;
        squares += y1 * y1;
    }
    for (int step = 1; step < 4; step *= 2) {
        sum += __shfl_xor_sync(full_warp, sum, step);
        squares += __shfl_xor_sync(full_warp, squares, step);
    }
    // Each row's four lanes read a[r], then its lead lane replaces it.
    // Shuffle synchronization alone does not order these shared accesses.
    if constexpr (!Initial) __syncwarp();
    if (word == 0) {
        const float deviation = sample_std(sum, squares);
        if constexpr (!Initial) {
            const float next = update_axis(a, deviation);
            scratch.row_std[r] = deviation * codec_exp(a - next);
            scratch.a[r] = next;
        } else {
            scratch.row_std[r] = deviation;
        }
    }
    __syncthreads();
}

__device__ void select_best(SealScratch& scratch, float& best_score) {
    const int t = threadIdx.x;
    if (t < width) {
        float lo_r = scratch.row_std[t], hi_r = lo_r;
        float lo_c = scratch.col_std[t], hi_c = lo_c;
        for (int step = 16; step > 0; step /= 2) {
            lo_r = fminf(lo_r, __shfl_xor_sync(full_warp, lo_r, step));
            hi_r = fmaxf(hi_r, __shfl_xor_sync(full_warp, hi_r, step));
            lo_c = fminf(lo_c, __shfl_xor_sync(full_warp, lo_c, step));
            hi_c = fmaxf(hi_c, __shfl_xor_sync(full_warp, hi_c, step));
        }
        if (t % 32 == 0) scratch.score_bounds[t / 32] = make_float4(lo_r, hi_r, lo_c, hi_c);
    }
    __syncthreads();
    if (t == 0) {
        float4 bounds = scratch.score_bounds[0];
        for (int i = 1; i < 4; ++i) {
            const float4 next = scratch.score_bounds[i];
            bounds.x = fminf(bounds.x, next.x);
            bounds.y = fmaxf(bounds.y, next.y);
            bounds.z = fminf(bounds.z, next.z);
            bounds.w = fmaxf(bounds.w, next.w);
        }
        const float score = axis_score(bounds.x, bounds.y) + axis_score(bounds.z, bounds.w);
        scratch.better = score <= best_score;
        if (scratch.better) best_score = score;
    }
    __syncthreads();
    if (t < width && scratch.better) {
        scratch.best_a[t] = scratch.a[t];
        scratch.best_b[t] = scratch.b[t];
    }
    __syncthreads();
}

template<int Bits>
__device__ void pack_tile(SealScratch& scratch, KvarnRecord<Bits>& record, KvExtState& state, bool key) {
    constexpr float qmax = float((1u << Bits) - 1);
    const int r = threadIdx.x / 4;
    const int word_lane = threadIdx.x % 4;
    const float a = scratch.best_a[r];
    float lo = CUDART_INF_F, hi = -CUDART_INF_F;
    for (int c = word_lane * 2; c < width; c += tile_edge) {
        const float2 pair = __half22float2(tile_pair(scratch, r, c));
        const float y0 = normalized(pair.x, a, scratch.best_b[c]);
        const float y1 = normalized(pair.y, a, scratch.best_b[c + 1]);
        lo = fminf(lo, fminf(y0, y1));
        hi = fmaxf(hi, fmaxf(y0, y1));
    }
    for (int step = 1; step < 4; step *= 2) {
        lo = fminf(lo, __shfl_xor_sync(full_warp, lo, step));
        hi = fmaxf(hi, __shfl_xor_sync(full_warp, hi, step));
    }
    if (word_lane == 0) {
        const float delta = fmaxf(Bits == 4 ? (hi - lo) / 15.0f : __fdiv_rn(hi - lo, qmax), 1e-10f);
        scratch.lo[r] = lo;
        scratch.delta[r] = delta;
        const float exp_a = codec_exp(a);
        const uint16_t scale = __half_as_ushort(__float2half_rn(exp_a * delta));
        const uint16_t zp = __half_as_ushort(__float2half_rn(exp_a * lo));
        const uint16_t other = __half_as_ushort(__float2half_rn(codec_exp(scratch.best_b[r])));
        if ((scale & 0x7c00) == 0x7c00 || (zp & 0x7c00) == 0x7c00 || (other & 0x7c00) == 0x7c00)
            atomicCAS(&state.status, 0u, static_cast<uint32_t>(KvExtStatus::NonFinite));
        record.scale[r] = scale;
        record.zp[r] = zp;
        record.other[r] = other;
    }
    __syncthreads();
    auto* words = reinterpret_cast<uint32_t*>(record.codes);
    const float row_lo = scratch.lo[r], delta = scratch.delta[r];
    if (key) {
        // Each lane replaces only the two FP16 entries it just read. Once
        // every code is staged, each thread owns complete token-major words.
        for (int c = word_lane * 2; c < width; c += tile_edge) {
            const float2 pair = __half22float2(tile_pair(scratch, r, c));
            const float y0 = normalized(pair.x, a, scratch.best_b[c]);
            const float y1 = normalized(pair.y, a, scratch.best_b[c + 1]);
            scratch.x[r][c] = __ushort_as_half(quantize(y0, row_lo, delta, qmax));
            scratch.x[r][c + 1] = __ushort_as_half(quantize(y1, row_lo, delta, qmax));
        }
        __syncthreads();
        constexpr int words_per_row = width * Bits / 32;
        for (int w = threadIdx.x; w < width * words_per_row; w += threads) {
            const int token = w / words_per_row, word = w % words_per_row;
            const int end = (32 * (word + 1) + Bits - 1) / Bits;
            uint32_t packed = 0;
            for (int f = 32 * word / Bits; f < end; ++f) {
                const uint32_t code = __half_as_ushort(scratch.x[f][token]);
                const int shift = f * Bits - 32 * word;
                packed |= shift < 0 ? code >> -shift : code << shift;
            }
            words[w] = packed;
        }
        return;
    }
    if constexpr (Bits == 4) {
        for (int band = 0; band < width; band += 4 * tile_edge) {
            uint32_t selected = 0;
            // Each word is assembled from the warp's four bank-disjoint half2 loads.
            // Then the four lanes owning a row store four consecutive words.
            for (int word = 0; word < 4; ++word) {
                const int c = band + word * tile_edge + 2 * word_lane;
                const float2 pair = __half22float2(tile_pair(scratch, r, c));
                const float y0 = normalized(pair.x, a, scratch.best_b[c]);
                const float y1 = normalized(pair.y, a, scratch.best_b[c + 1]);
                uint32_t codes = (quantize(y0, row_lo, delta, qmax) | (quantize(y1, row_lo, delta, qmax) << 4)) << (8 * word_lane);
                codes |= __shfl_xor_sync(full_warp, codes, 1);
                codes |= __shfl_xor_sync(full_warp, codes, 2);
                if (word == word_lane) selected = codes;
            }
            words[r * (width / tile_edge) + band / tile_edge + word_lane] = selected;
        }
    } else {
        // Each four-lane row team owns one 32-element chunk at a time.
        // One lane assembles and stores each word, including split codes.
        for (int chunk = 0; chunk < width / 32; ++chunk) {
            for (int word = word_lane; word < Bits; word += 4) {
                const int first = 32 * word / Bits;
                const int end = (32 * (word + 1) + Bits - 1) / Bits;
                uint32_t packed = 0;
                for (int i = first; i < end; ++i) {
                    const int c = chunk * 32 + i;
                    const float y = normalized(__half2float(scratch.x[r][c]), a, scratch.best_b[c]);
                    const uint32_t code = quantize(y, row_lo, delta, qmax);
                    const int shift = i * Bits - 32 * word;
                    packed |= shift < 0 ? code >> -shift : code << shift;
                }
                words[(r * 4 + chunk) * Bits + word] = packed;
            }
        }
    }
}

template<int KBits, int VBits>
__global__ void kvarn_seal_group_kernel(const KvExtDesc* desc, KvExtAppend host, const KvExtAppend* device,
                                        KvExtCurrent current, uint32_t heads, uint32_t dim, uint32_t prepared_rows) {
    auto& state = *desc->state;
    // Read status once per CTA. A failing CTA can stop other provisional work,
    // but the decision must be uniform before any CTA-wide barrier.
    // The eligibility calculation below is uniform and needs no CTA scratch.
    const KvExtAppend append = device ? *device : host;
    const uint32_t slices = dim / width;
    const uint64_t plane_tiles = uint64_t{heads} * slices;
    const uint64_t tile = blockIdx.x / 2;
    const uint64_t group = tile / plane_tiles;
    // Only the split verifier explicitly supplies a sealed prefix. Never
    // reuse pending bounds from an earlier graph replay or rejected draft.
    const uint32_t begin = prepared_rows
        ? kv_ext_sealed_until(append.pos0 + prepared_rows, desc->tail_tokens, width)
        : state.sealed_until;
    const uint64_t start = uint64_t{begin} + group * width;
    if (start >= state.pending_sealed_until || state.pending_end != append.end ||
        state.committed_end != append.pos0 || state.epoch != append.expected_epoch) return;
    __shared__ bool active;
    if (threadIdx.x == 0) active = atomicCAS(&state.status, 0u, 0u) == 0;
    __syncthreads();
    if (!active) return;
    if (start + width > append.end || (start < append.pos0 &&
        (start < state.tail_valid_from || uint64_t{append.pos0} - start > uint64_t{desc->ring_mask} + 1))) {
        if (threadIdx.x == 0) atomicCAS(&state.status, 0u, static_cast<uint32_t>(KvExtStatus::MissingExact));
        return;
    }
    constexpr auto format = static_cast<uint32_t>(kv_ext_kvarn_format_for_pair(KBits, VBits));
    if (desc->abi_version != kv_ext_abi_version || desc->format != format ||
        desc->record_bytes != sizeof(KvarnRecord<KBits>) ||
        !desc->k_records || !desc->v_records ||
        (start < append.pos0 && (!desc->k_ring || !desc->v_ring))) {
        if (threadIdx.x == 0) atomicCAS(&state.status, 0u, static_cast<uint32_t>(KvExtStatus::InvalidAppend));
        return;
    }
    const bool key = (blockIdx.x & 1) == 0;
    const uint64_t head_slice = tile % plane_tiles;
    const uint64_t channel = head_slice * width;
    const uint64_t record_index = (start / width) * plane_tiles + head_slice;
    __shared__ SealScratch scratch;
    if (load_tile(scratch, key ? desc->k_ring : desc->v_ring, key ? current.k : current.v,
                  static_cast<uint32_t>(start), append.pos0, desc->ring_mask, uint64_t{heads} * dim, channel, key)) {
        if (threadIdx.x == 0) atomicCAS(&state.status, 0u, static_cast<uint32_t>(KvExtStatus::NonFinite));
        return;
    }
    if (threadIdx.x < width) {
        scratch.a[threadIdx.x] = 0;
        scratch.b[threadIdx.x] = 0;
    }
    __syncthreads();
    float best = CUDART_INF_F;
    scan_columns<true>(scratch);
    scan_rows<true>(scratch);
    select_best(scratch, best);
    for (uint32_t pass = 0; pass < desc->iterations; ++pass) {
        if (threadIdx.x < width) {
            const int i = threadIdx.x;
            scratch.b[i] = update_axis(scratch.b[i], scratch.col_std[i]);
        }
        __syncthreads();
        scan_rows<false>(scratch);
        scan_columns<false>(scratch);
        select_best(scratch, best);
    }
    if constexpr (KBits == VBits) {
        auto* records = static_cast<KvarnRecord<KBits>*>(key ? desc->k_records : desc->v_records);
        pack_tile(scratch, records[record_index], state, key);
    } else if (key) {
        pack_tile(scratch, static_cast<KvarnRecord<KBits>*>(desc->k_records)[record_index], state, true);
    } else {
        pack_tile(scratch, static_cast<KvarnRecord<VBits>*>(desc->v_records)[record_index], state, false);
    }
}

template<int Bits>
__global__ void unpack_records(const KvarnRecord<Bits>* records, float* tiles, bool key) {
    const auto& record = records[blockIdx.x];
    float* tile = tiles + uint64_t{blockIdx.x} * width * width;
    for (int i = threadIdx.x; i < width * width; i += blockDim.x) {
        const int r = i / width, c = i % width;
        const int bit = (key ? c * width + r : i) * Bits;
        uint32_t window = record.codes[bit / 8];
        if (bit % 8 + Bits > 8) window |= uint32_t{record.codes[bit / 8 + 1]} << 8;
        const int q = (window >> (bit % 8)) & ((1u << Bits) - 1);
        tile[i] = (float(q) * f32_from_f16(record.scale[r]) + f32_from_f16(record.zp[r])) *
                  f32_from_f16(record.other[c]);
    }
}

cudaError_t launch_seal(const KvExtDesc* desc, KvExtAppend host, const KvExtAppend* device,
                        KvExtCurrent current, uint32_t heads, uint32_t dim, uint32_t groups, cudaStream_t stream,
                        KvExtFormat format, uint32_t prepared_rows = 0) {
    const auto id = static_cast<uint32_t>(format);
    const auto k_bits = kv_ext_kvarn_k_bits(id), v_bits = kv_ext_kvarn_v_bits(id);
    if (!desc || !heads || !dim || dim % width || !kv_ext_kvarn_pair_compiled(k_bits, v_bits))
        return cudaErrorInvalidValue;
    if (!groups) return cudaSuccess;
    const uint64_t per_group = 2 * uint64_t{heads} * (dim / width);
    uint64_t grid;
    if (!current.k || !current.v || !kv_ext_multiply(per_group, groups, grid) || grid > INT32_MAX ||
        per_group > SIZE_MAX / (kv_ext_kvarn_record_bytes(kv_ext_max(k_bits, v_bits)) * uint64_t{INT32_MAX / width}))
        return cudaErrorInvalidValue;
    return kvarn_dispatch_pair(format, [&](auto k, auto v) {
        kvarn_seal_group_kernel<k.value, v.value><<<static_cast<unsigned>(grid), threads, 0, stream>>>(
            desc, host, device, current, heads, dim, prepared_rows);
        return cudaGetLastError();
    });
}

}  // namespace

bool kvarn_encode_tile_cpu_fp64(const uint16_t* tile, uint32_t iterations, uint32_t bits, void* record, bool key) {
    return cpu_encode<double>(tile, iterations, bits, record, key);
}

bool kvarn_encode_tile_cpu_fp32(const uint16_t* tile, uint32_t iterations, uint32_t bits, void* record, bool key) {
    return cpu_encode<float>(tile, iterations, bits, record, key);
}

bool kvarn_decode_tile_cpu(const void* record, uint32_t bits, float* tile, bool key) {
    if (!record || !tile || bits < 2 || bits > 8) return false;
    const auto layout = kvarn_record_layout(width, width, bits);
    const auto* bytes = static_cast<const uint8_t*>(record);
    uint16_t scale[width], zp[width], other[width];
    std::memcpy(scale, bytes + layout.scale_offset, sizeof(scale));
    std::memcpy(zp, bytes + layout.zp_offset, sizeof(zp));
    std::memcpy(other, bytes + layout.other_offset, sizeof(other));
    for (int r = 0; r < width; ++r) {
        for (int c = 0; c < width; ++c) {
            const auto* row = bytes + (key ? c : r) * 16 * bits;
            const uint32_t bit = (key ? r : c) * bits;
            uint32_t window = row[bit / 8];
            if (bit % 8 + bits > 8) window |= uint32_t{row[bit / 8 + 1]} << 8;
            const uint32_t code = (window >> (bit % 8)) & ((1u << bits) - 1);
            tile[r * width + c] = (float(code) * f32_from_f16(scale[r]) + f32_from_f16(zp[r])) *
                                  f32_from_f16(other[c]);
        }
    }
    return true;
}

bool kvarn4_encode_tile_cpu_fp64(const uint16_t* tile, uint32_t iterations, Kvarn4Record& record) {
    return kvarn_encode_tile_cpu_fp64(tile, iterations, 4, &record);
}

bool kvarn4_encode_tile_cpu_fp32(const uint16_t* tile, uint32_t iterations, Kvarn4Record& record) {
    return kvarn_encode_tile_cpu_fp32(tile, iterations, 4, &record);
}

void kvarn4_decode_tile_cpu(const Kvarn4Record& record, float* tile) {
    kvarn_decode_tile_cpu(&record, 4, tile);
}

void fwht256_cpu_ref(const float* source, float* target) {
    for (int i = 0; i < 256; ++i) target[i] = source[i] * (1.0f / 16.0f);
    for (int step = 1; step < 256; step *= 2) {
        for (int i = 0; i < 256; i += 2 * step) {
            for (int j = i; j < i + step; ++j) {
                const float x = target[j], y = target[j + step];
                target[j] = x + y;
                target[j + step] = x - y;
            }
        }
    }
}

cudaError_t kvarn_seal_eligible_host(const KvExtDesc* desc, KvExtAppend append, KvExtCurrent current,
                                    uint32_t heads, uint32_t head_dim, uint32_t tail,
                                    cudaStream_t stream, KvExtFormat format) {
    if (append.end < append.pos0) return cudaErrorInvalidValue;
    const uint32_t begin = kv_ext_sealed_until(append.pos0, tail, kKvExtGroupTokens);
    const uint32_t end = kv_ext_sealed_until(append.end, tail, kKvExtGroupTokens);
    return launch_seal(desc, append, nullptr, current, heads, head_dim, (end - begin) / width, stream,
                       format);
}

cudaError_t kvarn_seal_eligible_dev(const KvExtDesc* desc, const KvExtAppend* append, KvExtCurrent current,
                                   uint32_t heads, uint32_t head_dim, uint32_t max_rows, cudaStream_t stream,
                                   KvExtFormat format, uint32_t prepared_rows) {
    if (!append || prepared_rows > max_rows) return cudaErrorInvalidValue;
    const auto groups = static_cast<uint32_t>((uint64_t{max_rows - prepared_rows} + width - 1) / width);
    return launch_seal(desc, {}, append, current, heads, head_dim, groups, stream,
                       format, prepared_rows);
}

cudaError_t kvarn_unpack_records_cuda(const void* records, uint32_t count, float* tiles,
                                     cudaStream_t stream, KvExtFormat format, bool key) {
    if (!count) return cudaSuccess;
    if (!records || !tiles || count > INT32_MAX) return cudaErrorInvalidValue;
    const auto id = static_cast<uint32_t>(format);
    return kvarn_dispatch_bits(key ? kv_ext_kvarn_k_bits(id) : kv_ext_kvarn_v_bits(id), [&](auto bit) {
        unpack_records<bit.value><<<count, 256, 0, stream>>>(
            static_cast<const KvarnRecord<bit.value>*>(records), tiles, key);
        return cudaGetLastError();
    });
}

cudaError_t kvarn_seal_attributes(cudaFuncAttributes* attributes, uint32_t bits) {
    return kvarn_dispatch_bits(bits, [&](auto bit) {
        return cudaFuncGetAttributes(attributes, kvarn_seal_group_kernel<bit.value, bit.value>);
    });
}

}  // namespace strata::kernels
