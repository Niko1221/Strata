// sycl/src/kernels/cuda/kv_manifold.dp.cpp - SYCL port of src/kernels/cuda/kv_manifold.cu.
// ManifoldKV (2-bit and 4-bit) Lloyd-Max KV storage with asymmetric Key/Value scaling over FWHT-256 rotated heads.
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
__dpct_inline__ void manifold_store_warp(uint8_t* pool, long long row, int lane, const float* row_src, bool is_value) {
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
        const uint8_t q = (BITS == 2) ? manifold_quant_2b(x[k] * inv_sigma) : manifold_quant_4b(x[k] * inv_sigma);
        const float c = (BITS == 2) ? manifold_cb2(q) : manifold_cb4(q);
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
    } else {
        block_manifold_4b* blk = reinterpret_cast<block_manifold_4b*>(pool + row * (long long) sizeof(block_manifold_4b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        blk->qs[lane * 4 + 0] = (uint8_t) (qs[0] | (qs[1] << 4));
        blk->qs[lane * 4 + 1] = (uint8_t) (qs[2] | (qs[3] << 4));
        blk->qs[lane * 4 + 2] = (uint8_t) (qs[4] | (qs[5] << 4));
        blk->qs[lane * 4 + 3] = (uint8_t) (qs[6] | (qs[7] << 4));
    }
}

template <int BITS>
__dpct_inline__ void kv_append_manifold_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                                               const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                               int step_stride, const float* __restrict__ kcur,
                                               const float* __restrict__ vcur, int kv_heads, int head_dim,
                                               int page_size, KvHostPools host) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int step_idx = (int) (item_ct1.get_group(0) >> 1);
    const bool is_v = (item_ct1.get_group(0) & 1u) != 0u;
    const long long pos = (long long) *(step + (long long) step_idx * step_stride + kStepPos);
    const int h = (int) item_ct1.get_group(2);
    const int lane = (int) item_ct1.get_local_id(2);
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float* row_src = (is_v ? vcur : kcur) + step_off + (long long) h * head_dim;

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
                                                     KvHostPools stage) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long t = (long long) item_ct1.get_group(2);
    const long long pos = pos0 + t;
    const int h = (int) item_ct1.get_group(1);
    const bool is_v = item_ct1.get_group(0) != 0;
    const int lane = (int) item_ct1.get_local_id(2);
    const float* row_src = (is_v ? V : K) + t * ((long long) kv_heads * head_dim) + (long long) h * head_dim;

    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, lane, row_src, is_v);
    }
    if (host.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, row_id, lane, row_src, is_v);
    if (stage.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? stage.v_q4 : stage.k_q4, row_id, lane, row_src, is_v);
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
    } else {
        const block_manifold_4b* kb = reinterpret_cast<const block_manifold_4b*>(k_mf + row * (long long) sizeof(block_manifold_4b));
        const block_manifold_4b* vb = reinterpret_cast<const block_manifold_4b*>(v_mf + row * (long long) sizeof(block_manifold_4b));
        const uint8_t kbyte = kb->qs[t >> 1];
        const uint8_t vbyte = vb->qs[t >> 1];
        const uint8_t kq = (t & 1) ? (uint8_t) (kbyte >> 4) : (uint8_t) (kbyte & 0x0Fu);
        const uint8_t vq = (t & 1) ? (uint8_t) (vbyte >> 4) : (uint8_t) (vbyte & 0x0Fu);
        kv = manifold_cb4(kq) * f32_from_f16(kb->d);
        vv = manifold_cb4(vq) * f32_from_f16(vb->d);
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
    if (bits != 2 && bits != 4) {
        std::fprintf(stderr, "%s: bits must be 2 or 4 (got %d)\n", what, bits);
        std::exit(1);
    }
}

}  // namespace

void kv_append_manifold_steps(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                              int step_stride, int n, const float* kcur, const float* vcur, int bits,
                              const QsaShapes& s, void* stream, const KvHostPools* host) {
    if (n <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const dpct::dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (n * 2));
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const int nkv = (int) s.n_head_kv, hd = (int) s.head_dim, ps = (int) s.page_size;
    if (bits == 2) {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_append_manifold_2b_kernel>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 32), sycl::range(1, 1, 32)), exp_props,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    kv_append_manifold_kernel<2>(k_mf, v_mf, page_table, step, step_stride, kcur, vcur, nkv, hd, ps, h);
                });
    } else {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_append_manifold_4b_kernel>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 32), sycl::range(1, 1, 32)), exp_props,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    kv_append_manifold_kernel<4>(k_mf, v_mf, page_table, step, step_stride, kcur, vcur, nkv, hd, ps, h);
                });
    }
}

void kv_append_manifold_step(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                             const float* kcur, const float* vcur, int bits, const QsaShapes& s, void* stream,
                             const KvHostPools* host) {
    kv_append_manifold_steps(k_mf, v_mf, page_table, step, 0, 1, kcur, vcur, bits, s, stream, host);
}

void kv_append_manifold(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t pos0, int64_t T,
                        const float* K, const float* V, int bits, const QsaShapes& s, void* stream,
                        const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const KvHostPools st = stage != nullptr ? *stage : KvHostPools{};
    const dpct::dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const int nkv = (int) s.n_head_kv, hd = (int) s.head_dim, ps = (int) s.page_size;
    if (bits == 2) {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_append_manifold_batch_2b_kernel>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 32), sycl::range(1, 1, 32)), exp_props,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    kv_append_manifold_batch_kernel<2>(k_mf, v_mf, page_table, pos0, K, V, nkv, hd, ps, h, st);
                });
    } else {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_append_manifold_batch_4b_kernel>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 32), sycl::range(1, 1, 32)), exp_props,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    kv_append_manifold_batch_kernel<4>(k_mf, v_mf, page_table, pos0, K, V, nkv, hd, ps, h, st);
                });
    }
}

void kv_gather_manifold_step(const uint8_t* k_mf, const uint8_t* v_mf, const int32_t* page_table, const int32_t* ids,
                             const int32_t* step, int64_t cap, int bits, const QsaShapes& s, uint16_t* k_scratch,
                             uint16_t* v_scratch, void* stream) {
    if (cap <= 0) return;
    need_manifold_256(s, bits, "kv_gather_manifold");
    const dpct::dim3 grid((unsigned) (cap * s.n_head_kv), 1u, 1u);
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const int nkv = (int) s.n_head_kv, hd = (int) s.head_dim, ps = (int) s.page_size;
    if (bits == 2) {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_gather_manifold_2b_kernel>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, kManifoldDim), sycl::range(1, 1, kManifoldDim)), exp_props,
                [=](sycl::nd_item<3>) {
                    kv_gather_manifold_kernel<2>(k_mf, v_mf, page_table, ids, step, nkv, hd, ps, k_scratch, v_scratch);
                });
    } else {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class kv_gather_manifold_4b_kernel>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, kManifoldDim), sycl::range(1, 1, kManifoldDim)), exp_props,
                [=](sycl::nd_item<3>) {
                    kv_gather_manifold_kernel<4>(k_mf, v_mf, page_table, ids, step, nkv, hd, ps, k_scratch, v_scratch);
                });
    }
}

}  // namespace strata::kernels
