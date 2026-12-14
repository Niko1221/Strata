// sycl/include/strata/prefill/gdn_xe.hpp - the prompt GDN recurrence for Intel GPUs (variant 6 of
// gdn_recurrence_variant, src/prefill/kernels.dp.cpp).  The column kernel's four row groups and their 32-long FMA
// chains, in the same order, but a 16-lane sub-group holds four columns x four row groups (lane % 4 = column,
// lane / 4 = row group), so the two cross-row-group sums are sub-group shuffles instead of SLM round trips, and a
// token needs one work-group barrier instead of five.  Bit-identical to variant 0 on an Arc A770.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>

#include "strata/core/geometry.hpp"
#include "strata/kprof.hpp"

namespace strata::prefill::detail {
// the GDN shape the engine is compiled for (core/geometry.hpp): 128 / 16 / 48 / 10240 for Flash-Next.  The kernel is written for the
// state width 128 and 16 key heads (geometry_checks.hpp holds both fixed); the value heads (any multiple of 16) and the conv channels follow.
constexpr int GDN_XE_S = strata::core::kCompiledGeometry.ssm_state_size, GDN_XE_HK = strata::core::kCompiledGeometry.ssm_k_heads,
              GDN_XE_HV = strata::core::kCompiledGeometry.ssm_v_heads, GDN_XE_C = strata::core::kCompiledGeometry.ssm_conv_channels;
static_assert(GDN_XE_S == 128 && GDN_XE_HK == 16 && GDN_XE_HV % GDN_XE_HK == 0 && GDN_XE_C == 2 * GDN_XE_S * GDN_XE_HK + GDN_XE_S * GDN_XE_HV,
              "gdn_xe: the Xe GDN recurrence is written for state width 128 and 16 key heads");
constexpr int GDN_XE_CB = 16, GDN_XE_NCB = GDN_XE_S / GDN_XE_CB;
constexpr int GDN_XE_NT = GDN_XE_CB * 4;

// Do not replace with reduce_over_group: keep ((p0+p1)+p2)+p3,
// exactly the old red[0][c]+red[1][c]+red[2][c]+red[3][c] expression.
inline float gdn_xe_sum4(sycl::sub_group sg, float x, unsigned c) {
    const float p0 = sycl::select_from_group(sg, x, c);
    const float p1 = sycl::select_from_group(sg, x, c + 4);
    const float p2 = sycl::select_from_group(sg, x, c + 8);
    const float p3 = sycl::select_from_group(sg, x, c + 12);
    return p0 + p1 + p2 + p3;
}

inline void gdn_xe_body(sycl::nd_item<1> it, float* __restrict__ state,
                        const float* __restrict__ h, const float* __restrict__ gate,
                        const float* __restrict__ beta, float* __restrict__ out,
                        int64_t T, sycl::local_accessor<float, 1> inputs) {
    const auto sg = it.get_sub_group();
    const unsigned lane = sg.get_local_linear_id();
    const unsigned rg = lane / 4, c = lane % 4;
    const unsigned tid = it.get_local_linear_id();
    const unsigned head = it.get_group_linear_id() / GDN_XE_NCB;
    const unsigned cb = it.get_group_linear_id() % GDN_XE_NCB;
    const unsigned col = cb * GDN_XE_CB + sg.get_group_linear_id() * 4 + c;
    const unsigned qh = head % GDN_XE_HK;
    constexpr unsigned RPG = GDN_XE_S / 4;
    constexpr size_t rs = GDN_XE_HV * GDN_XE_S;
    float* base = state + (rg * RPG * GDN_XE_HV + head) * GDN_XE_S + col;
    float s[RPG];
#pragma unroll
    for (unsigned r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[2], nk[2], nv = 0, ng = 0, nb = 0;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * GDN_XE_C;
#pragma unroll
        for (unsigned u = 0; u < 2; ++u) {
            nq[u] = ht[qh * GDN_XE_S + tid + u * GDN_XE_NT];
            nk[u] = ht[GDN_XE_HK * GDN_XE_S + qh * GDN_XE_S + tid + u * GDN_XE_NT];
        }
        nv = ht[2 * GDN_XE_HK * GDN_XE_S + head * GDN_XE_S + col];
        ng = gate[t * GDN_XE_HV + head];
        nb = beta[t * GDN_XE_HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        // Alternate q/k banks. The barrier at t-1 guarantees every read of
        // bank t-2 has finished before we overwrite it at t. No end barrier.
        const unsigned bank = (t & 1) * 2 * GDN_XE_S;
#pragma unroll
        for (unsigned u = 0; u < 2; ++u) {
            inputs[bank + tid + u * GDN_XE_NT] = nq[u];
            inputs[bank + GDN_XE_S + tid + u * GDN_XE_NT] = nk[u];
        }
        const float cv = nv, cg = ng, cbt = nb;
        it.barrier(sycl::access::fence_space::local_space);
        if (t + 1 < T) fetch(t + 1);
        const float g = sycl::native::exp(cg);
        float kv = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < RPG; ++r)
            kv = sycl::fma(s[r], inputs[bank + GDN_XE_S + rg * RPG + r], kv);
        const float kv_col = gdn_xe_sum4(sg, kv, c);
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < RPG; ++r) {
            s[r] = sycl::fma(g, s[r], inputs[bank + GDN_XE_S + rg * RPG + r] * delta);
            o = sycl::fma(s[r], inputs[bank + rg * RPG + r], o);
        }
        const float oc = gdn_xe_sum4(sg, o, c) * sycl::rsqrt(float(GDN_XE_S));
        if (rg == 0) out[t * GDN_XE_HV * GDN_XE_S + head * GDN_XE_S + col] = oc;
    }
#pragma unroll
    for (unsigned r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// On Qwen4/Battlemage each subgroup owns four state columns. Its lanes
// load the original Q/K rows directly and keep them through the two exact
// FMA chains, avoiding a workgroup barrier at every prompt token.
inline sycl::event qwen4_gdn_registers(sycl::queue& q, float* state, const float* h, const float* gate,
                                const float* beta, float* out, int64_t T) {
    constexpr int S = GDN_XE_S, H = GDN_XE_HV, HK = GDN_XE_HK, C = GDN_XE_C;
    const sycl::nd_range<1> range{H * S * 4, 16};
    return q.parallel_for(range,
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), rg = lane / 4, c = lane % 4;
        const int tile = it.get_group_linear_id();
        const int head = tile / (S / 4), col = (tile % (S / 4)) * 4 + c;
        constexpr int rows = S / 4;
        float* base = state + (rg * rows * H + head) * S + col;
        float st[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) st[r] = base[r * H * S];
        // Keep the recurrent state in registers across each group of eight steps.
        constexpr int Tile = 8;
        for (int64_t first = 0; first < T; first += Tile) {
#pragma unroll
            for (int u = 0; u < Tile; ++u) {
                const int64_t t = first + u;
                if (t >= T) break;
                const float* qrow = h + t * C + (head % HK) * S + rg * rows;
                const float* krow = qrow + HK * S;
                const float g = sycl::native::exp(gate[t * H + head]);
                const float b = beta[t * H + head];
                const float value = h[t * C + (2 * HK + head) * S + col];
                sycl::float8 keys[rows / 8], queries[rows / 8];
#pragma unroll
                for (int i = 0; i < rows / 8; ++i) {
                    keys[i] = reinterpret_cast<const sycl::float8*>(krow)[i];
                    queries[i] = reinterpret_cast<const sycl::float8*>(qrow)[i];
                }
                float kv = 0.f, y = 0.f;
#pragma unroll
                for (int r = 0; r < rows; ++r) kv = sycl::fma(st[r], keys[r / 8][r % 8], kv);
                const float delta = (value - g * gdn_xe_sum4(sg, kv, c)) * b;
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    st[r] = sycl::fma(g, st[r], keys[r / 8][r % 8] * delta);
                    y = sycl::fma(st[r], queries[r / 8][r % 8], y);
                }
                const float result = gdn_xe_sum4(sg, y, c) * sycl::rsqrt(float(S));
                if (rg == 0) out[(t * H + head) * S + col] = result;
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) base[r * H * S] = st[r];
    });
}

inline float gdn_xe_ordered_xor4(sycl::sub_group sg, float x, unsigned column) {
    const float p1 = sycl::permute_group_by_xor(sg, x, 4);
    const float p2 = sycl::permute_group_by_xor(sg, x, 8);
    const float p3 = sycl::permute_group_by_xor(sg, x, 12);
    // The first four lanes hold row group 0, so these lanes add row
    // groups 0, 1, 2 and 3 in the original order.
    return sycl::select_from_group(sg, x + p1 + p2 + p3, column);
}

template<int RowGroups = 4>
inline void qwen4_gdn_pipeline(sycl::queue& q, float* state, const float* h, const float* gate,
                               const float* beta, float* out, int T) {
    constexpr int S = GDN_XE_S, H = GDN_XE_HV, HK = GDN_XE_HK, C = GDN_XE_C;
    static_assert(RowGroups == 4 || RowGroups == 8);
    constexpr int Width = 16, Columns = Width / RowGroups, Rows = S / RowGroups, Vectors = Rows / 8, Tile = 4;
    using Vec = sycl::float8;
    const auto range = sycl::nd_range<1>{H * S * RowGroups, Width};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(range,
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<RowGroups == 4 ? 256 : 128>},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Width)]] {
            const auto sg = it.get_sub_group();
            const int lane = sg.get_local_linear_id(), rg = lane / Columns, c = lane % Columns;
            const int tile = it.get_global_linear_id() / Width;
            const int head = tile / (S / Columns), col = tile % (S / Columns) * Columns + c;
            const float* q_base = h + (head % HK) * S + rg * Rows;
            const float* k_base = q_base + HK * S;
            const float* v_base = h + (2 * HK + head) * S + col;
            float* dst = state + (rg * Rows * H + head) * S + col;

            float st[Rows];
            Vec keys[Vectors];
#pragma unroll
            for (int i = 0; i < Vectors; ++i) keys[i] = reinterpret_cast<const Vec*>(k_base)[i];
#pragma unroll
            for (int i = 0; i < Rows; ++i) st[i] = dst[i * H * S];
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < Rows; ++i) kv = sycl::fma(st[i], keys[i / 8][i % 8], kv);

            auto reduce_rows = [&](float value) {
                if constexpr (RowGroups == 4) return gdn_xe_ordered_xor4(sg, value, c);
                // Every pair is added in the same order for each column group.
#pragma unroll
                for (int stride = Columns; stride < Width; stride *= 2)
                    value += sycl::permute_group_by_xor(sg, value, stride);
                return sycl::select_from_group(sg, value, c);
            };

            // Only the next key dot product is on the state update's critical path.
            // Keep each output's partial sums until the tile is complete.
            auto step = [&]<bool Full>(int first) {
                float delayed[Tile]{};
#pragma unroll
                for (int u = 0; u < Tile; ++u) {
                    const int t = first + u;
                    if (!Full && t >= T) break;
                    const int next = Full ? t + 1 : sycl::min(t + 1, T - 1);
                    const float g = sycl::native::exp(gate[t * H + head]);
                    const float b = beta[t * H + head];
                    const float v = v_base[t * C];
                    Vec next_keys[Vectors], queries[Vectors];
#pragma unroll
                    for (int i = 0; i < Vectors; ++i) {
                        next_keys[i] = reinterpret_cast<const Vec*>(k_base + next * C)[i];
                        queries[i] = reinterpret_cast<const Vec*>(q_base + t * C)[i];
                    }
                    const float delta = (v - g * reduce_rows(kv)) * b;
                    kv = 0.f;
                    float y = 0.f;
                    // Each updated state element feeds both the current output
                    // and the next key dot product, in their original FMA order.
#pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        st[i] = sycl::fma(g, st[i], keys[i / 8][i % 8] * delta);
                        y = sycl::fma(st[i], queries[i / 8][i % 8], y);
                        kv = sycl::fma(st[i], next_keys[i / 8][i % 8], kv);
                    }
#pragma unroll
                    for (int i = 0; i < Vectors; ++i) keys[i] = next_keys[i];
                    delayed[u] = y;
                }
#pragma unroll
                for (int u = 0; u < Tile; u += 2) {
                    const float first_sum = reduce_rows(delayed[u]);
                    const float second_sum = reduce_rows(delayed[u + 1]);
                    const int t = first + u + rg;
                    const float result = (rg == 0 ? first_sum : second_sum) * sycl::rsqrt(float(S));
                    if (rg < 2 && (Full || t < T)) out[(t * H + head) * S + col] = result;
                }
            };
            int first = 0;
            for (; first + Tile < T; first += Tile) step.template operator()<true>(first);
            // The last token needs an in-bounds key even though its next dot is unused.
            step.template operator()<false>(first);
#pragma unroll
            for (int i = 0; i < Rows; ++i) dst[i * H * S] = st[i];
        });
}

// Intel GPUs only (the caller checks gdn_xe_device).  256 GRFs a thread: an offline DG2 (acm-g10) compile of this kernel
// spilled 4000 bytes a thread at the default 128.  Keeping the state in SLM instead of registers removed the spill
// but ran ~4x slower on an A770 (13.7 vs 3.1-3.3 ms at T=1000, same bits), so the state stays in registers.
inline sycl::event gdn_xe_launch(sycl::queue& q, float* state, const float* h,
                                const float* gate, const float* beta, float* out, int64_t T) {
    const auto range = sycl::nd_range<1>(GDN_XE_HV * GDN_XE_NCB * GDN_XE_NT, GDN_XE_NT);
    return q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> inputs(4 * GDN_XE_S, cgh);   // two q/k banks, 2048 bytes a work-group
        cgh.parallel_for<class GdnXeLargeGrf>(range,
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                gdn_xe_body(it, state, h, gate, beta, out, T, inputs);
            });
    });
}
} // namespace strata::prefill::detail
