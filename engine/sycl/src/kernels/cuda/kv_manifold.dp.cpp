// sycl/src/kernels/cuda/kv_manifold.dp.cpp - SYCL port of src/kernels/cuda/kv_manifold.cu.
// ManifoldKV (2/3/4/5-bit) Lloyd-Max KV storage with asymmetric Key/Value scaling and optional exact 4-token FP16 sinks.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/kv_manifold.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

__dpct_inline__ float mf_warp_sum(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += dpct::experimental::permute_sub_group_by_xor(0xffffffffu, sg, v, o);
    }
    return v;
}

template <int BITS>
__dpct_inline__ uint8_t mf_quant_scalar(float z) {
    if constexpr (BITS == 2) return manifold_quant_2b(z);
    else if constexpr (BITS == 3) return manifold_quant_3b(z);
    else if constexpr (BITS == 4) return manifold_quant_4b(z);
    else return manifold_quant_5b(z);
}

template <int BITS>
__dpct_inline__ float mf_cb_scalar(uint8_t q) {
    if constexpr (BITS == 2) return manifold_cb2(q);
    else if constexpr (BITS == 3) return manifold_cb3(q);
    else if constexpr (BITS == 4) return manifold_cb4(q);
    else return manifold_cb5(q);
}

__dpct_inline__ void manifold_store_s4d2b_pp_warp(uint8_t* pool, long long row, int lane, const float* row_src,
                                                  bool is_value) {
    const float* base = row_src + lane * 8;
    float x[8];
    float local_yy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[k] = base[k];
        local_yy += x[k] * x[k];
    }
    block_manifold_2b* blk = reinterpret_cast<block_manifold_2b*>(pool + row * (long long) sizeof(block_manifold_2b));
    const float yy = mf_warp_sum(local_yy);
    if (!(yy > 1e-12f) || !sycl::isfinite(yy)) {
        if (lane == 0) {
            blk->d = manifold_pack_scale(0.0f, false);
            blk->pad = 0;
        }
        blk->qs[lane * 2 + 0] = 0;
        blk->qs[lane * 2 + 1] = 0;
        return;
    }
    const float sigma = sycl::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = 1.0f / sigma;
    float z[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = x[k] * inv_sigma;

    constexpr float kInvGains[5] = {1.0f / 0.85f, 1.0f / 0.93f, 1.0f, 1.0f / 1.08f, 1.0f / 1.18f};
    uint8_t best_b0 = 0, best_b1 = 0;
    float best_score = -1.0f;
    float best_cz = 0.0f, best_cc = 0.0f;
    for (int it = 0; it < 7; ++it) {
        float inv_lam = 1.0f;
        if (it < 5) {
            inv_lam = kInvGains[it];
        } else {
            const float lam_opt = best_cc > 1e-12f ? sycl::fmin(4.0f, sycl::fmax(0.25f, best_cz / best_cc)) : 1.0f;
            inv_lam = 1.0f / lam_opt;
        }
        float c0[4], c1[4];
        const uint8_t b0 = manifold_s4d_encode4(z[0] * inv_lam, z[1] * inv_lam, z[2] * inv_lam, z[3] * inv_lam, c0);
        const uint8_t b1 = manifold_s4d_encode4(z[4] * inv_lam, z[5] * inv_lam, z[6] * inv_lam, z[7] * inv_lam, c1);
        float local_cz = 0.0f, local_cc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            local_cz += c0[j] * z[j] + c1[j] * z[4 + j];
            local_cc += c0[j] * c0[j] + c1[j] * c1[j];
        }
        const float cz = mf_warp_sum(local_cz);
        const float cc = mf_warp_sum(local_cc);
        const float score = (cz > 0.0f && cc > 1e-12f) ? ((cz * cz) / cc) : 0.0f;
        if (score > best_score) {
            best_score = score;
            best_cz = cz;
            best_cc = cc;
            best_b0 = b0;
            best_b1 = b1;
        }
    }
    const float cy = best_cz * sigma;
    const float s = manifold_optimal_scale(yy, cy, best_cc, sigma, is_value);
    if (lane == 0) {
        blk->d = manifold_pack_scale(s, false);
        blk->pad = 0;
    }
    blk->qs[lane * 2 + 0] = best_b0;
    blk->qs[lane * 2 + 1] = best_b1;
}

template <int BITS>
__dpct_inline__ void manifold_store_warp(uint8_t* pool, long long row, int lane, const float* row_src, bool is_value) {
    if constexpr (BITS == kManifoldMode4bS4d2b) {
        if (is_value) {
            manifold_store_s4d2b_pp_warp(pool, row, lane, row_src, true);
        } else {
            manifold_store_warp<4>(pool, row, lane, row_src, false);
        }
        return;
    }
    const float* base = row_src + lane * 8;
    float x[8];
    float local_yy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[k] = base[k];
        local_yy += x[k] * x[k];
    }
    const float yy = mf_warp_sum(local_yy);
    const float sigma = sycl::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;

    float local_cy = 0.0f;
    float local_cc = 0.0f;
    uint8_t qs[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t q = mf_quant_scalar<BITS>(x[k] * inv_sigma);
        const float c = mf_cb_scalar<BITS>(q);
        qs[k] = q;
        local_cy += c * x[k];
        local_cc += c * c;
    }
    const float cy = mf_warp_sum(local_cy);
    const float cc = mf_warp_sum(local_cc);
    const uint16_t d_bits = f16_from_f32(manifold_optimal_scale(yy, cy, cc, sigma, is_value));

    if constexpr (BITS == 2) {
        block_manifold_2b* blk = reinterpret_cast<block_manifold_2b*>(pool + row * (long long) sizeof(block_manifold_2b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        blk->qs[lane * 2 + 0] = (uint8_t) (qs[0] | (qs[1] << 2) | (qs[2] << 4) | (qs[3] << 6));
        blk->qs[lane * 2 + 1] = (uint8_t) (qs[4] | (qs[5] << 2) | (qs[6] << 4) | (qs[7] << 6));
    } else if constexpr (BITS == 3) {
        block_manifold_3b* blk = reinterpret_cast<block_manifold_3b*>(pool + row * (long long) sizeof(block_manifold_3b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        const uint32_t u = (uint32_t) qs[0] | ((uint32_t) qs[1] << 3) | ((uint32_t) qs[2] << 6) |
                           ((uint32_t) qs[3] << 9) | ((uint32_t) qs[4] << 12) | ((uint32_t) qs[5] << 15) |
                           ((uint32_t) qs[6] << 18) | ((uint32_t) qs[7] << 21);
        blk->qs[lane * 3 + 0] = (uint8_t) (u & 0xFFu);
        blk->qs[lane * 3 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk->qs[lane * 3 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
    } else if constexpr (BITS == 4) {
        block_manifold_4b* blk = reinterpret_cast<block_manifold_4b*>(pool + row * (long long) sizeof(block_manifold_4b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        blk->qs[lane * 4 + 0] = (uint8_t) (qs[0] | (qs[1] << 4));
        blk->qs[lane * 4 + 1] = (uint8_t) (qs[2] | (qs[3] << 4));
        blk->qs[lane * 4 + 2] = (uint8_t) (qs[4] | (qs[5] << 4));
        blk->qs[lane * 4 + 3] = (uint8_t) (qs[6] | (qs[7] << 4));
    } else {
        block_manifold_5b* blk = reinterpret_cast<block_manifold_5b*>(pool + row * (long long) sizeof(block_manifold_5b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        const uint64_t u = (uint64_t) qs[0] | ((uint64_t) qs[1] << 5) | ((uint64_t) qs[2] << 10) |
                           ((uint64_t) qs[3] << 15) | ((uint64_t) qs[4] << 20) | ((uint64_t) qs[5] << 25) |
                           ((uint64_t) qs[6] << 30) | ((uint64_t) qs[7] << 35);
        blk->qs[lane * 5 + 0] = (uint8_t) (u & 0xFFu);
        blk->qs[lane * 5 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk->qs[lane * 5 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
        blk->qs[lane * 5 + 3] = (uint8_t) ((u >> 24) & 0xFFu);
        blk->qs[lane * 5 + 4] = (uint8_t) ((u >> 32) & 0xFFu);
    }
}

__dpct_inline__ void manifold_store_sink_warp(uint16_t* sink_buf, uint32_t* sink_mask, long long pos, int h,
                                              int kv_heads, int head_dim, int lane, const float* row_src, bool is_v) {
    if (pos < 0 || pos >= kManifoldNumSinks || sink_buf == nullptr) return;
    uint16_t* dst = sink_buf + ((pos * kv_heads + h) * head_dim) + lane * 8;
    const float* src = row_src + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = f16_from_f32(src[k]);
    if (!is_v && h == 0 && lane == 0 && sink_mask != nullptr) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> ref(*sink_mask);
        ref.fetch_or(1u << (unsigned) pos);
    }
}

template <int BITS>
__dpct_inline__ void kv_append_manifold_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                                               const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                               int step_stride, const float* __restrict__ kcur,
                                               const float* __restrict__ vcur, int kv_heads, int head_dim,
                                               int page_size, KvHostPools host, uint16_t* __restrict__ mf_sink_k,
                                               uint16_t* __restrict__ mf_sink_v,
                                               uint32_t* __restrict__ mf_sink_mask) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int step_idx = (int) (item_ct1.get_group(0) >> 1);
    const bool is_v = (item_ct1.get_group(0) & 1u) != 0u;
    const long long pos = (long long) *(step + (long long) step_idx * step_stride + kStepPos);
    const int h = (int) item_ct1.get_group(2);
    const int lane = (int) item_ct1.get_local_id(2);
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float* row_src = (is_v ? vcur : kcur) + step_off + (long long) h * head_dim;

    manifold_store_sink_warp(is_v ? mf_sink_v : mf_sink_k, mf_sink_mask, pos, h, kv_heads, head_dim, lane, row_src, is_v);

    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, lane, row_src, is_v);
    }
    if (host.k_q4 != nullptr) {
        const long long hrow = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, hrow, lane, row_src, is_v);
    }
}

template <int BITS>
__dpct_inline__ void kv_append_manifold_batch_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                                                     const int32_t* __restrict__ table, int64_t pos0,
                                                     const float* __restrict__ K, const float* __restrict__ V,
                                                     int kv_heads, int head_dim, int page_size, KvHostPools host,
                                                     KvHostPools stage, uint16_t* __restrict__ mf_sink_k,
                                                     uint16_t* __restrict__ mf_sink_v,
                                                     uint32_t* __restrict__ mf_sink_mask) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long t = (long long) item_ct1.get_group(2);
    const long long pos = pos0 + t;
    const int h = (int) item_ct1.get_group(1);
    const bool is_v = item_ct1.get_group(0) != 0;
    const int lane = (int) item_ct1.get_local_id(2);
    const float* row_src = (is_v ? V : K) + t * ((long long) kv_heads * head_dim) + (long long) h * head_dim;

    manifold_store_sink_warp(is_v ? mf_sink_v : mf_sink_k, mf_sink_mask, pos, h, kv_heads, head_dim, lane, row_src, is_v);

    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, lane, row_src, is_v);
    }
    if (host.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, row_id, lane, row_src, is_v);
    if (stage.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? stage.v_q4 : stage.k_q4, row_id, lane, row_src, is_v);
}

// One 5-bit code from a 5-byte packed group, 32-bit only (mirrors the CUDA mf5_code).
__dpct_inline__ uint8_t mf5_code(const uint8_t* qs5, int m) {
    if (m == 7) return (uint8_t) ((qs5[4] >> 3) & 0x1Fu);   // byte 4 alone; byte 5 would leave the group
    const int bit = m * 5;
    const uint32_t w = (uint32_t) qs5[bit >> 3] | ((uint32_t) qs5[(bit >> 3) + 1] << 8);
    return (uint8_t) ((w >> (bit & 7)) & 0x1Fu);
}

template <int BITS>
__dpct_inline__ void kv_gather_manifold_kernel(const uint8_t* __restrict__ k_mf, const uint8_t* __restrict__ v_mf,
                                               const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                               const int32_t* __restrict__ step, int kv_heads, int head_dim,
                                               int page_size, uint16_t* __restrict__ k_scratch,
                                               uint16_t* __restrict__ v_scratch) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long n_ids = (long long) *(step + kStepWidth);
    const long long row_idx = (long long) item_ct1.get_group(2);
    const long long total = n_ids * kv_heads;
    if (row_idx >= total) return;

    const int t = (int) item_ct1.get_local_id(2);
    const long long id = row_idx / kv_heads;
    const int h = (int) (row_idx % kv_heads);

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    float kv = 0.0f, vv = 0.0f;
    if constexpr (BITS == 2) {
        const block_manifold_2b* kb = reinterpret_cast<const block_manifold_2b*>(k_mf + row * (long long) sizeof(block_manifold_2b));
        const block_manifold_2b* vb = reinterpret_cast<const block_manifold_2b*>(v_mf + row * (long long) sizeof(block_manifold_2b));
        const int shift = (t & 3) * 2;
        kv = manifold_cb2((uint8_t) ((kb->qs[t >> 2] >> shift) & 0x03u)) * f32_from_f16(kb->d);
        vv = manifold_cb2((uint8_t) ((vb->qs[t >> 2] >> shift) & 0x03u)) * f32_from_f16(vb->d);
    } else if constexpr (BITS == 3) {
        const block_manifold_3b* kb = reinterpret_cast<const block_manifold_3b*>(k_mf + row * (long long) sizeof(block_manifold_3b));
        const block_manifold_3b* vb = reinterpret_cast<const block_manifold_3b*>(v_mf + row * (long long) sizeof(block_manifold_3b));
        const int g = t >> 3;
        const int m = t & 7;
        const uint32_t ku = (uint32_t) kb->qs[g * 3 + 0] | ((uint32_t) kb->qs[g * 3 + 1] << 8) | ((uint32_t) kb->qs[g * 3 + 2] << 16);
        const uint32_t vu = (uint32_t) vb->qs[g * 3 + 0] | ((uint32_t) vb->qs[g * 3 + 1] << 8) | ((uint32_t) vb->qs[g * 3 + 2] << 16);
        kv = manifold_cb3((uint8_t) ((ku >> (m * 3)) & 0x07u)) * f32_from_f16(kb->d);
        vv = manifold_cb3((uint8_t) ((vu >> (m * 3)) & 0x07u)) * f32_from_f16(vb->d);
    } else if constexpr (BITS == 4) {
        const block_manifold_4b* kb = reinterpret_cast<const block_manifold_4b*>(k_mf + row * (long long) sizeof(block_manifold_4b));
        const block_manifold_4b* vb = reinterpret_cast<const block_manifold_4b*>(v_mf + row * (long long) sizeof(block_manifold_4b));
        const uint8_t kbyte = kb->qs[t >> 1];
        const uint8_t vbyte = vb->qs[t >> 1];
        const uint8_t kq = (t & 1) ? (uint8_t) (kbyte >> 4) : (uint8_t) (kbyte & 0x0Fu);
        const uint8_t vq = (t & 1) ? (uint8_t) (vbyte >> 4) : (uint8_t) (vbyte & 0x0Fu);
        kv = manifold_cb4(kq) * f32_from_f16(kb->d);
        vv = manifold_cb4(vq) * f32_from_f16(vb->d);
    } else if constexpr (BITS == kManifoldMode4bS4d2b) {
        const block_manifold_4b* kb = reinterpret_cast<const block_manifold_4b*>(k_mf + row * (long long) sizeof(block_manifold_4b));
        const block_manifold_2b* vb = reinterpret_cast<const block_manifold_2b*>(v_mf + row * (long long) sizeof(block_manifold_2b));
        const uint8_t kbyte = kb->qs[t >> 1];
        const uint8_t kq = (t & 1) ? (uint8_t) (kbyte >> 4) : (uint8_t) (kbyte & 0x0Fu);
        kv = manifold_cb4(kq) * f32_from_f16(kb->d);
        vv = manifold_s4d_decode1(vb->qs[t >> 2], t & 3) * f32_from_f16(vb->d);
    } else {
        const block_manifold_5b* kb = reinterpret_cast<const block_manifold_5b*>(k_mf + row * (long long) sizeof(block_manifold_5b));
        const block_manifold_5b* vb = reinterpret_cast<const block_manifold_5b*>(v_mf + row * (long long) sizeof(block_manifold_5b));
        const int g = t >> 3;
        const int m = t & 7;
        kv = manifold_cb5(mf5_code(kb->qs + g * 5, m)) * f32_from_f16(kb->d);
        vv = manifold_cb5(mf5_code(vb->qs + g * 5, m)) * f32_from_f16(vb->d);
    }
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + t;
    k_scratch[dst_offset] = f16_from_f32(kv);
    v_scratch[dst_offset] = f16_from_f32(vv);
}

void need_manifold_256(const QsaShapes& s, int bits, const char* what) {
    if (s.head_dim != kManifoldDim) {
        std::fprintf(stderr, "%s: head_dim must be %d (got %lld)\n", what, kManifoldDim, (long long) s.head_dim);
        std::exit(1);
    }
    if (!kv_manifold_mode_valid(bits)) {
        std::fprintf(stderr, "%s: bits must be 2, 3, 4, 5, or %d (4b_s4d2b) (got %d)\n", what, kManifoldMode4bS4d2b, bits);
        std::exit(1);
    }
}

}  // namespace

void kv_append_manifold_steps(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                              int step_stride, int n, const float* kcur, const float* vcur, int bits,
                              const QsaShapes& s, void* stream, const KvHostPools* host, uint16_t* mf_sink_k,
                              uint16_t* mf_sink_v, uint32_t* mf_sink_mask, uint16_t* mf_mean_k, uint16_t* mf_mean_v,
                              uint16_t* mf_tail_k, uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid,
                              int64_t* mf_flushed, int64_t commit_len) {
    (void) mf_tail_k; (void) mf_tail_v; (void) mf_tail_tag; (void) mf_valid; (void) mf_flushed; (void) commit_len;
    if (n <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    if (mf_mean_k != nullptr || mf_mean_v != nullptr) {
        std::fprintf(stderr, "kv_append_manifold: block-DC means are not implemented on SYCL\n");
        std::exit(1);
    }
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const dpct::dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (n * 2));
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const int nkv = (int) s.n_head_kv, hd = (int) s.head_dim, ps = (int) s.page_size;
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_append_manifold_sycl_kernel, std::integral_constant<int, B>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 32), sycl::range(1, 1, 32)), exp_props,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    kv_append_manifold_kernel<B>(k_mf, v_mf, page_table, step, step_stride, kcur, vcur, nkv, hd, ps, h,
                                                 mf_sink_k, mf_sink_v, mf_sink_mask);
                });
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) launch(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else launch(std::integral_constant<int, 5>{});
}

void kv_append_manifold_step(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                             const float* kcur, const float* vcur, int bits, const QsaShapes& s, void* stream,
                             const KvHostPools* host, uint16_t* mf_sink_k, uint16_t* mf_sink_v,
                             uint32_t* mf_sink_mask, uint16_t* mf_mean_k, uint16_t* mf_mean_v, uint16_t* mf_tail_k,
                             uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid, int64_t* mf_flushed,
                             int64_t commit_len) {
    kv_append_manifold_steps(k_mf, v_mf, page_table, step, 0, 1, kcur, vcur, bits, s, stream, host, mf_sink_k,
                             mf_sink_v, mf_sink_mask, mf_mean_k, mf_mean_v, mf_tail_k, mf_tail_v, mf_tail_tag,
                             mf_valid, mf_flushed, commit_len);
}

void kv_append_manifold(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t pos0, int64_t T,
                        const float* K, const float* V, int bits, const QsaShapes& s, void* stream,
                        const KvHostPools* host, const KvHostPools* stage, uint16_t* mf_sink_k, uint16_t* mf_sink_v,
                        uint32_t* mf_sink_mask, uint16_t* mf_mean_k, uint16_t* mf_mean_v, uint16_t* mf_tail_k,
                        uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid, int64_t* mf_flushed,
                        int64_t commit_len) {
    (void) mf_tail_k; (void) mf_tail_v; (void) mf_tail_tag; (void) mf_valid; (void) mf_flushed; (void) commit_len;
    if (T <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    if (mf_mean_k != nullptr || mf_mean_v != nullptr) {
        std::fprintf(stderr, "kv_append_manifold: block-DC means are not implemented on SYCL\n");
        std::exit(1);
    }
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const KvHostPools st = stage != nullptr ? *stage : KvHostPools{};
    const dpct::dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const int nkv = (int) s.n_head_kv, hd = (int) s.head_dim, ps = (int) s.page_size;
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_append_manifold_batch_sycl_kernel, std::integral_constant<int, B>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 32), sycl::range(1, 1, 32)), exp_props,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    kv_append_manifold_batch_kernel<B>(k_mf, v_mf, page_table, pos0, K, V, nkv, hd, ps, h, st,
                                                       mf_sink_k, mf_sink_v, mf_sink_mask);
                });
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) launch(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else launch(std::integral_constant<int, 5>{});
}

void kv_gather_manifold_step(const uint8_t* k_mf, const uint8_t* v_mf, const int32_t* page_table, const int32_t* ids,
                             const int32_t* step, int64_t cap, int bits, const QsaShapes& s, uint16_t* k_scratch,
                             uint16_t* v_scratch, void* stream, uint16_t* mf_mean_k, uint16_t* mf_mean_v,
                             const uint8_t* mf_valid) {
    (void) mf_valid;
    if (cap <= 0) return;
    need_manifold_256(s, bits, "kv_gather_manifold");
    if (mf_mean_k != nullptr || mf_mean_v != nullptr) {
        std::fprintf(stderr, "kv_gather_manifold: block-DC means are not implemented on SYCL\n");
        std::exit(1);
    }
    const dpct::dim3 grid((unsigned) (cap * s.n_head_kv), 1u, 1u);
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const int nkv = (int) s.n_head_kv, hd = (int) s.head_dim, ps = (int) s.page_size;
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_gather_manifold_sycl_kernel, std::integral_constant<int, B>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, kManifoldDim), sycl::range(1, 1, kManifoldDim)), exp_props,
                [=](sycl::nd_item<3>) {
                    kv_gather_manifold_kernel<B>(k_mf, v_mf, page_table, ids, step, nkv, hd, ps, k_scratch, v_scratch);
                });
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) launch(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else launch(std::integral_constant<int, 5>{});
}

}  // namespace strata::kernels
