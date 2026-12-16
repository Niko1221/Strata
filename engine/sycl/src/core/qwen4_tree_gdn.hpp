#pragma once
#include <array>
#include "../kernels/qwen4_output_prefetch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace strata::kernels::qwen_tree_gdn {

constexpr int state_size = 128, key_heads = 16, value_heads = 32, channels = 8192, max_nodes = 8;
struct Q81 {
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36);

// The previous three rows come from the parent chain or the linear prefix.
// For a paired Battlemage verification window, start reading the recurrent state
// while the convolution and Q/K normalization are in flight.
template <bool Tree, bool Prefetch>
inline void conv_impl(sycl::queue* queue, const float* state, const float* hist, const float* qkv, const float* w,
                      float* h, const int32_t* parents, int rows, float eps) {
    constexpr int S = state_size, C = channels;
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> part(4, cgh);
        cgh.parallel_for(sycl::nd_range<1>{size_t(rows) * C, S}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = it.get_group_linear_id() / (C / S), head = it.get_group_linear_id() % (C / S);
            const int lane = it.get_local_linear_id(), c = head * S + lane;
            if constexpr (Prefetch) {
                // The state update uses one group per value head. Fetch the
                // first six heads of each row in contiguous 64-byte lines.
                namespace xp = sycl::ext::oneapi::experimental;
                constexpr size_t line = 64 / sizeof(float);
                constexpr size_t row_lines = value_heads * S / line;
                constexpr size_t workers = 64, lines = 6 * S / line;
                static_assert(S % line == 0 && lines <= workers && lines <= row_lines);
                const size_t index = it.get_global_linear_id();
                const size_t col = index % workers;
                if (index < S * workers && col < lines) {
                    const size_t offset = (index / workers * row_lines + col) * line;
                    xp::prefetch(state + offset, size_t(1), xp::properties{xp::prefetch_hint_L2});
                }
            }
            float win[3];
            if constexpr (Tree) {
                int a = parents[t];
#pragma unroll
                for (int j = 2; j >= 0; --j) {
                    win[j] = a >= 0 ? qkv[size_t(a) * C + c] : hist[c * 3 + 3 + a];
                    a = a >= 0 ? parents[a] : a - 1;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int src = t + j;
                    win[j] = src < 3 ? hist[c * 3 + src] : qkv[size_t(src - 3) * C + c];
                }
            }
            const float x = qkv[size_t(t) * C + c];
            const float sum = win[0] * w[c * 4] + win[1] * w[c * 4 + 1] + win[2] * w[c * 4 + 2] + x * w[c * 4 + 3];
            float v = sum / (1.f + sycl::native::exp(-sum));
            if (head < 2 * key_heads) {
                float square = v * v;
                const auto sg = it.get_sub_group();
#pragma unroll
                for (int dist = 16; dist; dist /= 2)
                    square += sycl::permute_group_by_xor(sg, square, dist);
                if ((lane & 31) == 0) part[lane / 32] = square;
                it.barrier(sycl::access::fence_space::local_space);
                v *= sycl::rsqrt(part[0] + part[1] + part[2] + part[3] + eps);
            }
            h[size_t(t) * C + c] = v;
        });
    });
}

inline void conv(sycl::queue* queue, const float* hist, const float* qkv, const float* w, float* h,
                 const int32_t* parents, int rows, float eps) {
    conv_impl<true, false>(queue, nullptr, hist, qkv, w, h, parents, rows, eps);
}

inline float sum4(sycl::sub_group sg, float v) {
    const float p1 = sycl::permute_group_by_xor(sg, v, 4), p2 = sycl::permute_group_by_xor(sg, v, 8);
    const float p3 = sycl::permute_group_by_xor(sg, v, 12);
    return v + p1 + p2 + p3;
}

// Share the input state across all the nodes of one head, then apply
// the updates along each parent chain.
template <bool CacheInputs, bool Prefetch>
inline void step_shared_impl(sycl::queue* queue, const float* base, const float* h, const float* gate, const float* beta, const float* z,
                             const float* gamma, float eps, float* y, void* q8, const int32_t* parents, int rows,
                             const uint8_t* output_codes) {
    constexpr int S = state_size, H = value_heads, K = key_heads, C = channels, RPG = 32, WG = 512;
    auto* xq = static_cast<Q81*>(q8);
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> partial(size_t(rows) * S, cgh), squares(size_t(rows) * 4, cgh);
        sycl::local_accessor<sycl::float8, 1> keys_queries;
        sycl::local_accessor<float, 1> deltas_by_column, decay_by_node;
        sycl::local_accessor<unsigned, 1> ancestors;
        if constexpr (CacheInputs) {
            keys_queries = {size_t(rows * 2 * S / 8), cgh};
            deltas_by_column = {size_t(rows * S), cgh};
            decay_by_node = {size_t(rows), cgh};
            ancestors = {size_t(rows), cgh};
        }
        cgh.parallel_for(
            sycl::nd_range<1>{size_t(H) * WG, WG}, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int head = it.get_group_linear_id(), id = it.get_local_linear_id();
                const auto sg = it.get_sub_group();
                const int lane = sg.get_local_linear_id(), rg = lane / 4, c = lane % 4, col = sg.get_group_linear_id() * 4 + c;
                const float* cached = nullptr;
                if constexpr (CacheInputs) {
                    for (int i = id; i < rows * 2 * (S / 8); i += WG) {
                        const int token = i / (2 * (S / 8));
                        const int qk = (i / (S / 8)) % 2;
                        const auto* input = h + size_t(token) * C + (head % K + qk * K) * S;
                        keys_queries[i] = reinterpret_cast<const sycl::float8*>(input)[i % (S / 8)];
                    }
                    if (id < rows) {
                        decay_by_node[id] = sycl::native::exp(gate[id * H + head]);
                        unsigned mask = 0;
                        for (int ancestor = parents[id]; ancestor >= 0; ancestor = parents[ancestor])
                            mask |= 1u << ancestor;
                        ancestors[id] = mask;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    cached = reinterpret_cast<const float*>(keys_queries.template get_multi_ptr<sycl::access::decorated::no>().get());
                }
                const float* st0 = base + (size_t(rg * RPG) * H + head) * S + col;
                float initial[RPG], st[RPG], deltas[CacheInputs ? 1 : max_nodes], decays[CacheInputs ? 1 : max_nodes];
#pragma unroll
                for (int r = 0; r < RPG; ++r)
                    st[r] = initial[r] = st0[r * H * S];
                for (int t = 0; t < rows; ++t) {
                    const int parent = parents[t];
                    if (parent != t - 1) {
                        unsigned path = 0;
                        if constexpr (CacheInputs)
                            path = ancestors[t];
                        else
                            for (int p = parent; p >= 0; p = parents[p])
                                path |= 1u << p;
#pragma unroll
                        for (int r = 0; r < RPG; ++r)
                            st[r] = initial[r];
                        for (int p = 0; p <= parent; ++p) {
                            if (!(path & (1u << p))) continue;
                            const float* key =
                                CacheInputs ? cached + (2 * p + 1) * S + rg * RPG : h + size_t(p) * C + (K + head % K) * S + rg * RPG;
                            const float decay = CacheInputs ? decay_by_node[p] : decays[p];
                            const float delta = CacheInputs ? deltas_by_column[p * S + col] : deltas[p];
#pragma unroll
                            for (int r = 0; r < RPG; ++r)
                                st[r] = sycl::fma(decay, st[r], key[r] * delta);
                        }
                    }
                    const float* qrow = CacheInputs ? cached + 2 * t * S + rg * RPG : h + size_t(t) * C + (head % K) * S + rg * RPG;
                    const float* krow = qrow + (CacheInputs ? S : K * S);
                    const float decay = CacheInputs ? decay_by_node[t] : sycl::native::exp(gate[t * H + head]);
                    const float b = beta[t * H + head];
                    sycl::float8 keys[RPG / 8], queries[RPG / 8];
#pragma unroll
                    for (int i = 0; i < RPG / 8; ++i) {
                        keys[i] = reinterpret_cast<const sycl::float8*>(krow)[i];
                        queries[i] = reinterpret_cast<const sycl::float8*>(qrow)[i];
                    }
                    float kv = 0.f, out = 0.f;
#pragma unroll
                    for (int r = 0; r < RPG; ++r)
                        kv = sycl::fma(st[r], keys[r / 8][r % 8], kv);
                    const float v = h[size_t(t) * C + (2 * K + head) * S + col];
                    const float kvcol = sycl::select_from_group(sg, sum4(sg, kv), c);
                    const float delta = (v - decay * kvcol) * b;
                    if constexpr (CacheInputs) {
                        // Four lanes share each state column within the subgroup.
                        if (rg == 0) deltas_by_column[t * S + col] = delta;
                        sycl::group_barrier(sg, sycl::memory_scope::sub_group);
                    } else {
                        decays[t] = decay;
                        deltas[t] = delta;
                    }
#pragma unroll
                    for (int r = 0; r < RPG; ++r) {
                        st[r] = sycl::fma(decay, st[r], keys[r / 8][r % 8] * delta);
                        out = sycl::fma(st[r], queries[r / 8][r % 8], out);
                    }
                    const float oc = sum4(sg, out) * sycl::rsqrt(float(S));
                    if (rg == 0) partial[t * S + col] = oc;
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int t = id / (S / 2), warp = (id / 16) % 4, l = id % 16;
                if (t < rows) {
                    const float u = partial[t * S + warp * 32 + l], v = partial[t * S + warp * 32 + l + 16];
                    float sq = sycl::fma(u, u, 0.f) + sycl::fma(v, v, 0.f);
#pragma unroll
                    for (int off = 8; off; off /= 2)
                        sq += sycl::permute_group_by_xor(sg, sq, off);
                    if (l == 0) squares[t * 4 + warp] = sq;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if constexpr (Prefetch) qwen4_output::prefetch<4096>(output_codes, it.get_global_linear_id());
                if (t < rows) {
                    const int d = warp * 32 + l, j = t * 4;
                    const size_t idx = (size_t(t) * H + head) * S + d;
                    const float ss = squares[j] + squares[j + 1] + squares[j + 2] + squares[j + 3], scale = sycl::rsqrt(ss / float(S) + eps);
                    auto norm = [&](int off) {
                        return partial[t * S + d + off] * scale * gamma[d + off] * (1.f / (1.f + sycl::native::exp(-z[idx + off])));
                    };
                    const float lo = norm(0), hi = norm(16);
                    y[idx] = lo;
                    y[idx + 16] = hi;
                    {
#pragma clang fp contract(off)
                        float amax = sycl::fmax(sycl::fabs(lo), sycl::fabs(hi)), sum = lo + hi;
#pragma unroll
                        for (int off = 8; off; off /= 2) {
                            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, off));
                            sum += sycl::permute_group_by_xor(sg, sum, off);
                        }
                        const float div = q8_1_finite(amax / 127.f);
                        auto& block = xq[idx / 32];
                        block.qs[l] = q8_1_quant(lo, div, amax);
                        block.qs[l + 16] = q8_1_quant(hi, div, amax);
                        if (l == 0) block.ds = q8_1_ds(div, sum);
                    }
                }
            });
    });
}
inline void step_shared(sycl::queue* queue, const float* base, const float* h, const float* gate, const float* beta, const float* z,
                        const float* gamma, float eps, float* y, void* q8, const int32_t* parents, int rows,
                        const uint8_t* output_codes = nullptr) {
    auto launch = [&]<bool Prefetch>() {
        if (rows >= 4)
            step_shared_impl<true, Prefetch>(queue, base, h, gate, beta, z, gamma, eps, y, q8, parents, rows, output_codes);
        else
            step_shared_impl<false, Prefetch>(queue, base, h, gate, beta, z, gamma, eps, y, q8, parents, rows, output_codes);
    };
    if (output_codes) launch.template operator()<true>();
    else launch.template operator()<false>();
}

// For each column, read every winning row before overwriting any source.
// Layers and columns are independent, so no scratch allocation or synchronization is needed.
inline void compact(sycl::queue* q, float* qkv, float* h, float* gate, float* beta, int layers, int mt, std::array<int32_t, 8> winner,
                    int keep) {
    constexpr int C = channels, H = value_heads, width = 2 * C + 2 * H;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(sycl::range<1>(size_t(layers) * width), [=](sycl::id<1> id) {
        const int layer = id[0] / width;
        int c = id[0] % width;
        int pitch = C;
        float* p = qkv;
        if (c >= 2 * C) {
            c -= 2 * C;
            pitch = H;
            p = c < H ? gate : beta;
            if (c >= H) c -= H;
        } else if (c >= C) {
            c -= C;
            p = h;
        }
        p += (size_t(layer) * mt) * pitch + c;
        float v[max_nodes];
        for (int i = 0; i < keep; ++i)
            v[i] = p[size_t(winner[i]) * pitch];
        for (int i = 0; i < keep; ++i)
            p[size_t(i) * pitch] = v[i];
    });
}
} // namespace strata::kernels::qwen_tree_gdn
