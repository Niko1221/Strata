// engine/sycl/src/kernels/cuda/vhead_bitplane_sycl.dp.cpp
// Clean-room MIT host + SYCL kernels for SyclBitplaneHead (repack, prep_x, seed, stage2 exact refiner).
#include "strata/kernels/vhead_bitplane_sycl.hpp"
#include "strata/sycl_queue.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace strata::kernels {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.01f;
constexpr int kRhoGroups = SyclBitplaneHead::kRhoGroups;

struct Q81BlockRaw {
    uint16_t ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36);

struct Q6PlanarOffsets {
    size_t o_qh, o_sc, o_d;
};
inline Q6PlanarOffsets q6_planar_offsets(size_t nb) {
    Q6PlanarOffsets l;
    l.o_qh = (nb * 128 + 255) & ~size_t(255);
    l.o_sc = (l.o_qh + nb * 64 + 255) & ~size_t(255);
    l.o_d  = (l.o_sc + nb * 16 + 255) & ~size_t(255);
    return l;
}

inline int32_t float_to_ordered_i32(float f) {
    const int32_t i = sycl::bit_cast<int32_t>(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

inline float ordered_to_float_i32(int32_t o) {
    return sycl::bit_cast<float>(o >= 0 ? o : (o ^ 0x7fffffff));
}

inline uint32_t float_to_ordered_u32(float f) {
    return static_cast<uint32_t>(float_to_ordered_i32(f)) ^ 0x80000000u;
}

inline uint64_t pack_val_row_u64(float val, uint32_t row) {
    return (static_cast<uint64_t>(float_to_ordered_u32(val)) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - row);
}

inline uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
    if (static_cast<float>(sycl::bit_cast<sycl::half>(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

inline float half_bits_to_f32(uint16_t bits) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

inline int decode_q6k_elem(const uint8_t* ql, const uint8_t* qh, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = ql + 64 * n;
    const uint8_t* qh_n = qh + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return static_cast<int>(low4 | (hi2 << 4)) - 32;
}

inline int8_t q6k_planar_sc(const uint8_t* sc_planar, int sub) {
    const int g = (sub & 8) ? (4 + (sub & 3)) : (sub & 3);
    const int slot = (sub & 4) ? (2 * g + 1) : (2 * g);
    return static_cast<int8_t>(sc_planar[slot]);
}

// Exact row dot product against x_q8_1 (1 SG32 sub-group per row)
inline float exact_dot_q8_0(sycl::sub_group sg, const uint8_t* row_ptr, const Q81BlockRaw* xrow, int nb32, int lane) {
    float acc = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const uint16_t db = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float dw = half_bits_to_f32(db);
        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2);
        const Q81BlockRaw& xb = xrow[b];
        const float dx = half_bits_to_f32(xb.ds[0]);
        int32_t dot = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) dot += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xb.qs[j]);
        acc += (dw * dx) * static_cast<float>(dot);
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

inline float exact_dot_q6_k(sycl::sub_group sg, const uint8_t* base_w, bool planar,
                            size_t row, int nsb, int n_out, const Q81BlockRaw* xrow, int lane) {
    float acc = 0.0f;
    const size_t total_blks = static_cast<size_t>(nsb) * static_cast<size_t>(n_out);
    const Q6PlanarOffsets po = q6_planar_offsets(total_blks);
    const int nb32 = nsb * 8;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int g32 = b & 7;
        const int sub0 = 2 * g32;
        const int sub1 = sub0 + 1;
        const uint8_t* ql = nullptr;
        const uint8_t* qh = nullptr;
        float d_all = 0.0f;
        int8_t sc0 = 0, sc1 = 0;
        if (planar) {
            const size_t bi = row * static_cast<size_t>(nsb) + static_cast<size_t>(sb);
            ql = base_w + bi * 128u;
            qh = base_w + po.o_qh + bi * 64u;
            const uint8_t* scp = base_w + po.o_sc + bi * 16u;
            sc0 = q6k_planar_sc(scp, sub0);
            sc1 = q6k_planar_sc(scp, sub1);
            const uint16_t db = reinterpret_cast<const uint16_t*>(base_w + po.o_d)[bi];
            d_all = half_bits_to_f32(db);
        } else {
            const uint8_t* blk = base_w + (row * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * 210u;
            ql = blk;
            qh = blk + 128u;
            sc0 = reinterpret_cast<const int8_t*>(blk + 192u)[sub0];
            sc1 = reinterpret_cast<const int8_t*>(blk + 192u)[sub1];
            const uint16_t db = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
            d_all = half_bits_to_f32(db);
        }
        const Q81BlockRaw& xb = xrow[b];
        const float dx = half_bits_to_f32(xb.ds[0]);
        int32_t dot0 = 0, dot1 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dot0 += decode_q6k_elem(ql, qh, sub0, j) * static_cast<int32_t>(xb.qs[j]);
            dot1 += decode_q6k_elem(ql, qh, sub1, j) * static_cast<int32_t>(xb.qs[16 + j]);
        }
        acc += (d_all * dx) * (static_cast<float>(sc0) * static_cast<float>(dot0) +
                               static_cast<float>(sc1) * static_cast<float>(dot1));
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

// ---- Load-time repack kernels ----
class VheadRepackQ8Kernel;
class VheadRepackQ6Kernel;
class VheadPrepXKernel;
class VheadSeedKernel;
class VheadStage2Kernel;
class VheadFinishKernel;

void launch_repack_q8(sycl::queue& q, const uint8_t* src, uint32_t* hi_tiled, uint16_t* d_tiled,
                      uint16_t* rho_sb, int n_in, int n_out) {
    const int n_tiles = (n_out + 15) / 16;
    const int nb = n_in / 32;
    const int bpg = nb / kRhoGroups;
    // 1 thread per output row (16 threads per tile, WG = 256 -> 16 tiles per WG)
    const size_t total_threads = static_cast<size_t>(n_tiles) * 16u;
    const size_t grid = (total_threads + 255u) / 256u * 256u;
    q.parallel_for<VheadRepackQ8Kernel>(
        sycl::nd_range<1>(grid, 256),
        [=](sycl::nd_item<1> it) {
            const size_t gid = it.get_global_id(0);
            const int tile = static_cast<int>(gid >> 4);
            const int r = static_cast<int>(gid & 15u);
            if (tile >= n_tiles) return;
            const int row = tile * 16 + r;
            const bool valid = row < n_out;
            const uint8_t* rsrc = valid ? (src + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34u) : nullptr;
            for (int grp = 0; grp < kRhoGroups; ++grp) {
                double err_sq = 0.0;
                const int b0 = grp * bpg;
                const int b1 = b0 + bpg;
                for (int b = b0; b < b1; ++b) {
                    const size_t tb = static_cast<size_t>(tile) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                    if (!valid) {
                        d_tiled[tb * 16u + r] = 0u;
#pragma unroll
                        for (int c = 0; c < 4; ++c) hi_tiled[(tb * 4u + c) * 16u + r] = 0u;
                        continue;
                    }
                    const uint8_t* blk = rsrc + static_cast<size_t>(b) * 34u;
                    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                    d_tiled[tb * 16u + r] = d_bits;
                    const float d = half_bits_to_f32(d_bits);
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    int lsq = 0;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t packed = 0u;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int8_t v_lo = qs[c * 8 + j];
                            const int8_t v_hi = qs[c * 8 + 4 + j];
                            const uint32_t q_lo = static_cast<uint32_t>(v_lo >> 4) & 0xFu;
                            const uint32_t q_hi = static_cast<uint32_t>(v_hi >> 4) & 0xFu;
                            packed |= (q_lo | (q_hi << 4)) << (8 * j);
                            const int c_lo = (static_cast<int>(v_lo) & 15) - 8;
                            const int c_hi = (static_cast<int>(v_hi) & 15) - 8;
                            lsq += c_lo * c_lo + c_hi * c_hi;
                        }
                        hi_tiled[(tb * 4u + c) * 16u + r] = packed;
                    }
                    err_sq += static_cast<double>(d) * static_cast<double>(d) * static_cast<double>(lsq);
                }
                rho_sb[(static_cast<size_t>(tile) * kRhoGroups + grp) * 16u + r] =
                    valid ? f32_to_f16_round_up(static_cast<float>(sycl::sqrt(err_sq)) * kBoundSafety) : 0u;
            }
        });
}

void launch_repack_q6(sycl::queue& q, const uint8_t* src, bool planar, uint32_t* hi_tiled, uint16_t* d_tiled,
                      uint16_t* rho_sb, int n_in, int n_out) {
    const int n_tiles = (n_out + 15) / 16;
    const int nb = n_in / 32;
    const int nsb = n_in / 256;
    const int bpg = nb / kRhoGroups;
    const size_t total_blks = static_cast<size_t>(nsb) * static_cast<size_t>(n_out);
    const Q6PlanarOffsets po = q6_planar_offsets(total_blks);
    const size_t total_threads = static_cast<size_t>(n_tiles) * 16u;
    const size_t grid = (total_threads + 255u) / 256u * 256u;
    q.parallel_for<VheadRepackQ6Kernel>(
        sycl::nd_range<1>(grid, 256),
        [=](sycl::nd_item<1> it) {
            const size_t gid = it.get_global_id(0);
            const int tile = static_cast<int>(gid >> 4);
            const int r = static_cast<int>(gid & 15u);
            if (tile >= n_tiles) return;
            const int row = tile * 16 + r;
            const bool valid = row < n_out;
            for (int grp = 0; grp < kRhoGroups; ++grp) {
                double err_sq = 0.0;
                const int b0 = grp * bpg;
                const int b1 = b0 + bpg;
                for (int b = b0; b < b1; ++b) {
                    const size_t tb = static_cast<size_t>(tile) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                    if (!valid) {
                        d_tiled[tb * 16u + r] = 0u;
#pragma unroll
                        for (int c = 0; c < 4; ++c) hi_tiled[(tb * 4u + c) * 16u + r] = 0u;
                        continue;
                    }
                    const int sb = b >> 3;
                    const int g32 = b & 7;
                    const int sub0 = 2 * g32;
                    const int sub1 = sub0 + 1;
                    const uint8_t* ql = nullptr;
                    const uint8_t* qh = nullptr;
                    float d_all = 0.0f;
                    int8_t sc0 = 0, sc1 = 0;
                    if (planar) {
                        const size_t bi = static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sb);
                        ql = src + bi * 128u;
                        qh = src + po.o_qh + bi * 64u;
                        const uint8_t* scp = src + po.o_sc + bi * 16u;
                        sc0 = q6k_planar_sc(scp, sub0);
                        sc1 = q6k_planar_sc(scp, sub1);
                        d_all = half_bits_to_f32(reinterpret_cast<const uint16_t*>(src + po.o_d)[bi]);
                    } else {
                        const uint8_t* blk = src + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * 210u;
                        ql = blk;
                        qh = blk + 128u;
                        sc0 = reinterpret_cast<const int8_t*>(blk + 192u)[sub0];
                        sc1 = reinterpret_cast<const int8_t*>(blk + 192u)[sub1];
                        d_all = half_bits_to_f32(static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8));
                    }
                    const float ds0 = d_all * static_cast<float>(sc0);
                    const float ds1 = d_all * static_cast<float>(sc1);
                    float w[32];
                    float mn = 0.0f, mx = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float v0 = ds0 * static_cast<float>(decode_q6k_elem(ql, qh, sub0, j));
                        const float v1 = ds1 * static_cast<float>(decode_q6k_elem(ql, qh, sub1, j));
                        w[j] = v0;
                        w[16 + j] = v1;
                        mn = sycl::fmin(mn, sycl::fmin(v0, v1));
                        mx = sycl::fmax(mx, sycl::fmax(v0, v1));
                    }
                    const float d32 = sycl::fmax(-mn / 8.0f, mx / 7.0f);
                    const sycl::half d_h = static_cast<sycl::half>(d32);
                    const float d_q = static_cast<float>(d_h);
                    d_tiled[tb * 16u + r] = sycl::bit_cast<uint16_t>(d_h);
                    const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t packed = 0u;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int k0 = c * 8 + j;
                            const int k1 = k0 + 4;
                            const int q0 = (d_q > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint(w[k0] * inv_d)), -8, 7) : 0;
                            const int q1 = (d_q > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint(w[k1] * inv_d)), -8, 7) : 0;
                            packed |= ((static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4)) << (8 * j);
                            const double e0 = static_cast<double>(w[k0]) - static_cast<double>(d_q) * static_cast<double>(q0);
                            const double e1 = static_cast<double>(w[k1]) - static_cast<double>(d_q) * static_cast<double>(q1);
                            err_sq += e0 * e0 + e1 * e1;
                        }
                        hi_tiled[(tb * 4u + c) * 16u + r] = packed;
                    }
                }
                rho_sb[(static_cast<size_t>(tile) * kRhoGroups + grp) * 16u + r] =
                    valid ? f32_to_f16_round_up(static_cast<float>(sycl::sqrt(err_sq)) * kBoundSafety) : 0u;
            }
        });
}

}  // namespace

size_t SyclBitplaneHead::bytes_required(int n_in, int n_out) {
    if (n_in <= 0 || n_out <= 0 || (n_in % 256) != 0) return 0;
    const size_t n_tiles = static_cast<size_t>((n_out + 15) / 16);
    const size_t nb32 = static_cast<size_t>(n_in / 32);
    size_t total = 0;
    total += n_tiles * nb32 * 64u * sizeof(uint32_t);             // hi_tiled
    total += n_tiles * nb32 * 16u * sizeof(uint16_t);             // d_tiled
    total += n_tiles * kRhoGroups * 16u * sizeof(uint16_t);       // rho_sb
    total += static_cast<size_t>(kMaxT) * n_tiles * 4u * sizeof(float); // d_tile_hi/lo/val/row
    total += (1ull << 20);                                              // tiny scratch + alignment
    return total;
}

SyclBitplaneHead::~SyclBitplaneHead() {
    if (!q_owner_) return;
    auto* q = static_cast<sycl::queue*>(q_owner_);
    auto fr = [&](auto*& p) {
        if (p) {
            sycl::free(p, *q);
            p = nullptr;
        }
    };
    fr(hi_tiled_);
    fr(d_tiled_);
    fr(rho_sb_);
    fr(d_x_norm_sb_);
    fr(d_x_sum_);
    fr(d_x_finite_);
    fr(d_max_lo_);
    fr(d_best_);
    fr(d_tile_hi_);
    fr(d_tile_lo_);
    fr(d_tile_val_);
    fr(d_tile_row_);
    ready_ = false;
}

bool SyclBitplaneHead::create(int weight_type, const void* weights, bool q6_planar, int n_in, int n_out, void* stream) {
    if (ready_) return true;
    if (!weights || (weight_type != kTypeQ8_0 && weight_type != kTypeQ6_K) || n_in <= 0 || n_out <= 0 || (n_in % 256) != 0)
        return false;
    auto* q = strata::q_of(stream);
    if (!q) return false;

    const int n_tiles = (n_out + 15) / 16;
    const int nb32 = n_in / 32;
    if ((nb32 % kRhoGroups) != 0) return false;

    try {
        q_owner_ = q;
        hi_tiled_ = sycl::aligned_alloc_device<uint32_t>(256, static_cast<size_t>(n_tiles) * nb32 * 64u, *q);
        d_tiled_ = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(n_tiles) * nb32 * 16u, *q);
        rho_sb_ = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(n_tiles) * kRhoGroups * 16u, *q);
        d_x_norm_sb_ = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * kRhoGroups, *q);
        d_x_sum_ = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * nb32, *q);
        d_x_finite_ = sycl::malloc_device<int32_t>(kMaxT, *q);
        d_max_lo_ = sycl::malloc_device<int32_t>(kMaxT, *q);
        d_best_ = sycl::malloc_device<uint64_t>(kMaxT, *q);
        d_tile_hi_ = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * n_tiles, *q);
        d_tile_lo_ = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * n_tiles, *q);
        d_tile_val_ = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * n_tiles, *q);
        d_tile_row_ = sycl::malloc_device<uint32_t>(static_cast<size_t>(kMaxT) * n_tiles, *q);
        if (!hi_tiled_ || !d_tiled_ || !rho_sb_ || !d_x_norm_sb_ || !d_x_sum_ || !d_x_finite_ ||
            !d_max_lo_ || !d_best_ || !d_tile_hi_ || !d_tile_lo_ || !d_tile_val_ || !d_tile_row_) {
            this->~SyclBitplaneHead();
            q_owner_ = nullptr;
            return false;
        }
        if (weight_type == kTypeQ8_0) {
            launch_repack_q8(*q, static_cast<const uint8_t*>(weights), hi_tiled_, d_tiled_, rho_sb_, n_in, n_out);
        } else {
            launch_repack_q6(*q, static_cast<const uint8_t*>(weights), q6_planar, hi_tiled_, d_tiled_, rho_sb_, n_in, n_out);
        }
        q->wait();
        type_ = weight_type;
        q6_planar_ = q6_planar;
        raw_w_ = weights;
        n_in_ = n_in;
        n_out_ = n_out;
        n_tiles_ = n_tiles;
        nb32_ = nb32;
        total_bytes_ = bytes_required(n_in, n_out);
        ready_ = true;
        std::fprintf(stderr, "strata: Xe2 ESIMD bitplane LM head active (type=%d%s, %d x %d, %.1f MiB)\n",
                     weight_type, q6_planar ? " planar" : "", n_out, n_in,
                     static_cast<double>(total_bytes_) / 1048576.0);
        return true;
    } catch (...) {
        this->~SyclBitplaneHead();
        q_owner_ = nullptr;
        return false;
    }
}

void SyclBitplaneHead::argmax(const void* x_q8_1, int T, int32_t* out_tokens, void* stream) const {
    if (!ready_ || T <= 0 || !x_q8_1 || !out_tokens) return;
    if (T > kMaxT) {
        const size_t x_col_bytes = static_cast<size_t>(nb32_) * sizeof(Q81BlockRaw);
        for (int t0 = 0; t0 < T; t0 += kMaxT) {
            const int cn = std::min(kMaxT, T - t0);
            argmax(static_cast<const uint8_t*>(x_q8_1) + static_cast<size_t>(t0) * x_col_bytes,
                   cn, out_tokens + t0, stream);
        }
        return;
    }
    auto* q = strata::q_of(stream);
    const auto* acts = static_cast<const Q81BlockRaw*>(x_q8_1);
    const int nb = nb32_;
    const int bpg = nb / kRhoGroups;
    const int n_tiles = n_tiles_;
    const int n_out = n_out_;
    const int nsb = n_in_ / 256;
    const bool is_q8 = (type_ == kTypeQ8_0);
    const bool planar = q6_planar_;
    const uint8_t* raw_w = static_cast<const uint8_t*>(raw_w_);

    float* x_norm_sb = d_x_norm_sb_;
    float* x_sum = d_x_sum_;
    int32_t* x_finite = d_x_finite_;
    int32_t* max_lo = d_max_lo_;
    uint64_t* best = d_best_;
    float* tile_hi = d_tile_hi_;
    float* tile_lo = d_tile_lo_;
    float* tile_val = d_tile_val_;
    uint32_t* tile_row = d_tile_row_;

    // Step 0: Prepare per-group L2 norms of x_q8_1, per-block sums, finiteness, and initialize atomic bounds
    q->parallel_for<VheadPrepXKernel>(
        sycl::nd_range<1>(static_cast<size_t>(T) * 64u, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const Q81BlockRaw* xrow = acts + static_cast<size_t>(t) * nb;
            if (tid == 0) {
                max_lo[t] = std::numeric_limits<int32_t>::min();
                best[t] = 0ull;
                x_finite[t] = 1;
            }
            it.barrier(sycl::access::fence_space::local_space);
            // Each of the 64 threads handles one block b (nb = 64 for n_in = 2048; loop for larger n_in)
            int local_fin = 1;
            for (int b = tid; b < nb; b += 64) {
                const float dx = half_bits_to_f32(xrow[b].ds[0]);
                if (!sycl::isfinite(dx)) local_fin = 0;
                int32_t s = 0;
#pragma unroll
                for (int j = 0; j < 32; ++j) s += static_cast<int32_t>(xrow[b].qs[j]);
                x_sum[static_cast<size_t>(t) * nb + b] = dx * static_cast<float>(s);
            }
            if (!local_fin) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(x_finite[t]).store(0);
            }
            // First 8 threads compute exact per-group L2 norm of x_q8_1 (only 8 blocks/group -> ~1 us)
            if (tid < kRhoGroups) {
                const int grp = tid;
                double sum_sq = 0.0;
                for (int b = grp * bpg; b < (grp + 1) * bpg; ++b) {
                    const float dx = half_bits_to_f32(xrow[b].ds[0]);
                    int32_t qsq = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int32_t v = static_cast<int32_t>(xrow[b].qs[j]);
                        qsq += v * v;
                    }
                    sum_sq += static_cast<double>(dx) * static_cast<double>(dx) * static_cast<double>(qsq);
                }
                x_norm_sb[static_cast<size_t>(t) * kRhoGroups + grp] = static_cast<float>(sycl::sqrt(sum_sq));
            }
        });

    // Step 1: Pure-ESIMD INT8 DPAS Stage 1 (zero global atomics; writes per-tile bounds & argmax)
    vhead_bitplane_stage1_esimd(is_q8, hi_tiled_, d_tiled_, rho_sb_, x_q8_1,
                                x_norm_sb, x_sum, n_tiles, nb, n_out, T,
                                tile_hi, tile_lo, tile_val, tile_row, stream);

    // Step 2: Reduce per-tile lo/val across 256 threads per token & evaluate exact dot of top seed row
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_lo(8, h);
        sycl::local_accessor<uint64_t, 1> s_key(8, h);
        sycl::local_accessor<uint32_t, 1> s_row(1, h);
        sycl::local_accessor<float, 1> s_best_lo(1, h);
        h.parallel_for<VheadSeedKernel>(
            sycl::nd_range<1>(static_cast<size_t>(T) * 256u, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                auto sg = it.get_sub_group();
                const size_t base = static_cast<size_t>(t) * n_tiles;
                float best_lo = -1e30f;
                uint64_t best_key = 0ull;
                for (int tile = tid; tile < n_tiles; tile += 256) {
                    const float lo = tile_lo[base + tile];
                    if (lo > best_lo) best_lo = lo;
                    const float v = tile_val[base + tile];
                    const uint64_t k = pack_val_row_u64(v, tile_row[base + tile]);
                    if (k > best_key) best_key = k;
                }
                best_lo = sycl::reduce_over_group(sg, best_lo, sycl::maximum<float>());
                best_key = sycl::reduce_over_group(sg, best_key, sycl::maximum<uint64_t>());
                if (lane == 0) {
                    s_lo[warp] = best_lo;
                    s_key[warp] = best_key;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) {
                    float glo = s_lo[0];
                    uint64_t gkey = s_key[0];
                    for (int w = 1; w < 8; ++w) {
                        if (s_lo[w] > glo) glo = s_lo[w];
                        if (s_key[w] > gkey) gkey = s_key[w];
                    }
                    const uint32_t r = 0xFFFFFFFFu - static_cast<uint32_t>(gkey & 0xFFFFFFFFull);
                    s_row[0] = (r < static_cast<uint32_t>(n_out)) ? r : 0u;
                    s_best_lo[0] = glo;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    const uint32_t safe_row = s_row[0];
                    const Q81BlockRaw* xrow = acts + static_cast<size_t>(t) * nb;
                    const float val = is_q8
                        ? exact_dot_q8_0(sg, raw_w + static_cast<size_t>(safe_row) * nb * 34u, xrow, nb, lane)
                        : exact_dot_q6_k(sg, raw_w, planar, static_cast<size_t>(safe_row), nsb, n_out, xrow, lane);
                    if (lane == 0) {
                        float thr = s_best_lo[0];
                        if (sycl::isfinite(val)) {
                            if (val > thr) thr = val;
                            best[t] = pack_val_row_u64(val, safe_row);
                        }
                        max_lo[t] = float_to_ordered_i32(thr);
                    }
                }
            });
    });

    // Step 3: Stage 2 — scan tile_hi[t][tile] >= max_lo[t] across persistent WGs, refine surviving 16-row tiles
    // 256 WGs x 128 threads (4 SG32 warps/WG): each warp scans tiles with stride and evaluates exact rows on hits.
    constexpr int kStage2Wgs = 256;
    constexpr int kStage2Threads = 128;
    q->parallel_for<VheadStage2Kernel>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(kStage2Wgs) * kStage2Threads),
                          sycl::range<2>(1, kStage2Threads)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const int wg = static_cast<int>(it.get_group(1));
            const int warp = static_cast<int>(it.get_local_id(1)) >> 5;
            const int lane = static_cast<int>(it.get_local_id(1)) & 31;
            auto sg = it.get_sub_group();
            const int total_warps = kStage2Wgs * 4;
            const int wid = wg * 4 + warp;

            const bool fin = (x_finite[t] != 0);
            const float thresh = fin ? ordered_to_float_i32(max_lo[t]) : -std::numeric_limits<float>::infinity();
            const float* th_row = tile_hi + static_cast<size_t>(t) * n_tiles;
            const Q81BlockRaw* xrow = acts + static_cast<size_t>(t) * nb;

            uint64_t local_best = 0ull;
            for (int tile = wid; tile < n_tiles; tile += total_warps) {
                if (fin && !(th_row[tile] >= thresh)) continue;
                const int r0 = tile * 16;
                const int r1 = sycl::min(n_out, r0 + 16);
                for (int r = r0; r < r1; ++r) {
                    const float val = is_q8
                        ? exact_dot_q8_0(sg, raw_w + static_cast<size_t>(r) * nb * 34u, xrow, nb, lane)
                        : exact_dot_q6_k(sg, raw_w, planar, static_cast<size_t>(r), nsb, n_out, xrow, lane);
                    if (lane == 0 && sycl::isfinite(val)) {
                        const uint64_t key = pack_val_row_u64(val, static_cast<uint32_t>(r));
                        if (key > local_best) local_best = key;
                    }
                }
            }
            if (lane == 0 && local_best > 0ull) {
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(best[t]).fetch_max(local_best);
            }
        });

    // Step 4: Write final exact argmax token IDs to out_tokens[0..T-1]
    q->parallel_for<VheadFinishKernel>(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_local_id(0));
            if (t < T) {
                const uint64_t b = best[t];
                out_tokens[t] = (b == 0ull) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(b & 0xFFFFFFFFull));
            }
        });
}

}  // namespace strata::kernels
