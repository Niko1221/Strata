// Mixed-layout Q4S verification. Included by q4s_expert.dp.cpp after its native helpers.
#pragma once

namespace strata::kernels::q4s_bmg {

// A lane owns one output column. Four subgroups retain the native
// SG16 reduction order over pairs of eight-element dot products.
template<int C, int K, int T>
inline void verify_dot(sycl::nd_item<1> it, const uint8_t* wbase, const uint32_t* book, int tile, const float* const* x,
                       float* const* output, float* partial) {
    constexpr int S = 4;
    constexpr int H = 8 / S, L = (C == 3 || C == 7) ? 2 : 4, W = L * 2 + ((C == 3 || C == 5) ? 2 : 0);
    auto sg = it.get_sub_group();
    int lane = sg.get_local_linear_id(), slot = it.get_local_linear_id() / 16;
    using Order = Panel<C>;
    const auto* words = Order::base(wbase, tile, K);
    const auto* meta = words + 16 * (K / 64) * W;
    float sum[4][H][T]{};
#pragma unroll 1
    for (int b = 0; b < K / 256; b++) {
        const auto* data = words + b * (2 * L) * 64 + lane;
        float d = h2f(reinterpret_cast<const uint16_t*>(meta)[b * 16 + lane]);
        const uint32_t scales = meta[2 * (K / 64) + b * 16 + lane];
#pragma unroll
        for (int g = 0; g < 4; g++) {
            float eff = d * q4s_div255(uint8_t(scales >> (8 * g)));
#pragma unroll
            for (int j = 0; j < H; j++) {
                const int v = slot + j * S;
                const auto* p = data + g * (2 * L) * 16;
                uint32_t lo = 0;
                if constexpr (C == 7)
                    lo = uint32_t(uint16_t(p[(v % 4) * 16] >> (16 * (v / 4))));
                else if constexpr (L == 4)
                    lo = p[v * 16];
                else
                    lo = p[(v / 2) * 16] >> (8 * (v % 2));
                uint32_t hi = 0, word[2];
                if constexpr (C == 3 || C == 5)
                    hi = words[(K / 64) * (2 * L) * 16 + (b * 8 + g * 2 + v / 4) * 16 + lane] >> (4 * (v % 4));
                if constexpr (C == 7) {
                    uint32_t id = lo & 255;
                    word[0] = book[2 * id];
                    word[1] = book[2 * id + 1];
                }
                float q[8];
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    if constexpr (C == 7) {
                        const int m = int((word[k / 4] >> (8 * (k % 4))) & 255);
                        q[k] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(float(m)) ^ (((lo >> (8 + k)) & 1u) << 31));
                    } else {
                        unsigned u = (lo >> (L * (k / 2) + 16 * (k % 2))) & ((1 << L) - 1);
                        if constexpr (C != 4) u |= ((hi >> (k / 2 + 16 * (k % 2))) & 1) << L;
                        q[k] = float(u) - q4s_sk_half(C);
                    }
                }
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const auto* xp = x[t] + b * 256 + g * 64 + v * 8;
                    auto block = *reinterpret_cast<const sycl::float8*>(xp);
                    float acc = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; k++)
                        acc = sycl::fma(q[k], float(block[k]), acc);
                    sum[g][j][t] = sycl::fma(eff, acc, sum[g][j][t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float r[H];
#pragma unroll
        for (int j = 0; j < H; j++)
            r[j] = (sum[0][j][t] + sum[2][j][t]) + (sum[1][j][t] + sum[3][j][t]);
#pragma unroll
        for (int n = H / 2; n; n /= 2) {
#pragma unroll
            for (int j = 0; j < n; j++)
                r[j] += r[j + n];
        }
        partial[(slot * T + t) * 16 + lane] = r[0];
    }
    it.barrier(sycl::access::fence_space::local_space);
    if (slot < T) {
        float v[S];
#pragma unroll
        for (int i = 0; i < S; i++)
            v[i] = partial[(i * T + slot) * 16 + lane];
#pragma unroll
        for (int n = S / 2; n; n /= 2) {
#pragma unroll
            for (int j = 0; j < n; j++)
                v[j] += v[j + n];
        }
        output[slot][tile * 16 + lane] = v[0];
    }
}

template<bool Down>
inline void verify_projection(sycl::queue& q, const uint32_t* book, const unsigned long long* ptr, const int32_t* starts,
                              const int32_t* counts, const int32_t* dst, const int32_t* tok, int mg, const float* in,
                              float* out) {
    constexpr int D = Down ? 2048 : 1024, K = Down ? 512 : 2048;
    constexpr int S = 4;
    // The build defaults to SG32. This four-way reduction requires
    // explicit SG16 even when the compiler ignores the subgroup property.
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(S * 32, h);
        h.parallel_for(sycl::nd_range<1>{size_t(mg) * D * S, S * 16},
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           const int id = it.get_group_linear_id(), g = id / (D / 16), tile = id % (D / 16);
                           if (g >= counts[0]) return;
                           const auto* blob = reinterpret_cast<const uint8_t*>(ptr[g]);
                           if (!blob || starts[g + 1] <= starts[g]) return;
                           const auto* header = reinterpret_cast<const Q4sBlobHeader*>(blob);
                           const int code = Down ? header->dn_code : header->gu_code;
                           const auto* w = blob + kQ4sHeaderBytes + (Down ? header->dn_off : header->gu_off);
                           const int a = starts[g], n = starts[g + 1] - a;
                           auto* temp = partial.template get_multi_ptr<sycl::access::decorated::no>().get();
                           const float* x[2];
                           float* y[2];
#pragma unroll
                           for (int t = 0; t < 2; t++) {
                               const int r = t < n ? a + t : a;
                               x[t] = in + size_t(Down ? r : tok[r]) * K;
                               y[t] = out + size_t(Down ? dst[r] : r) * D;
                           }
                           dispatch_code<!Down>(code, [&](auto cc) {
                               constexpr int C = decltype(cc)::value;

                               // The host may have installed a fresh native expert
                               // since the last prefill. It can participate in the same launch.
                               if (!(header->flags & panel_flag)) {
                                   auto sg = it.get_sub_group();
                                   const int lane = sg.get_local_linear_id();
                                   constexpr int RB = 2;
                                   const int off = (it.get_local_linear_id() / 16) * RB;
#pragma unroll
                                   for (int j = 0; j < 16; j += S * RB) {
                                       if (j + off >= 16) break;
                                       const int row = tile * 16 + j + off;
                                       const uint8_t* rp[RB];
#pragma unroll
                                       for (int i = 0; i < RB; i++)
                                           rp[i] = w + (row + i) * (K / 256) * q4s_sb_bytes(C);
                                       float acc[RB][2];
                                       grouped_dot_sg16<true, C, RB, 2>(sg, rp, K / 256, x, n, lane, book, acc);
                                       if (!lane) {
#pragma unroll
                                           for (int i = 0; i < RB; i++) {
                                               y[0][row + i] = acc[i][0];
                                               if (n == 2) y[1][row + i] = acc[i][1];
                                           }
                                       }
                                   }
                                   return;
                               }
                               if (n == 1)
                                   verify_dot<C, K, 1>(it, w, book, tile, x, y, temp);
                               else if (n == 2)
                                   verify_dot<C, K, 2>(it, w, book, tile, x, y, temp);
                           });
                       });
    });
}

}  // namespace strata::kernels::q4s_bmg
