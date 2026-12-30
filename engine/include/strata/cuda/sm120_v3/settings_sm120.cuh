#pragma once
// settings_sm120.cuh — the fastest measured settings of dense_sm120.cuh and q4_sm120.cuh for matrices of the real model files that the tables in those headers do
// not have. Their default_config() falls back to a rule there, which was up to 1.67x slower. Written by a script from the lab's list of settings.
//
//   dense::Config c = dense::default_config<Act>(card, f, M, N, K);
//   settings::improve<Act>(card, f, M, N, K, &c);              // changes c and returns true if this case was measured on a card like this one
//
// The entry points of the model headers do this by themselves. Measured on an RTX 5090 (used for cards with 150 SMs or more) and an RTX 5070 (used for 40 to 56 SMs),
// linked launches with the safe trigger, one dense matrix. On other cards nothing changes: nobody has measured these shapes there.
#include "dense_sm120.cuh"
#include "q4_sm120.cuh"

namespace strata::cuda::sm120_v3::settings {

struct DenseRow { bool big; dense::Fmt f; bool q16; int M, N, K, fat_rows, split, warps, lane_rows, ahead; bool plain; };
inline constexpr DenseRow kDense[] = {
    {true, dense::Fmt::IQ4_XS, false, 1, 12288, 2048, 4, 2, 4, 2, 1, false},
    {true, dense::Fmt::IQ4_XS, false, 4, 2048, 4096, 4, 4, 4, 1, 1, false},
    {true, dense::Fmt::IQ4_XS, true, 4, 2048, 4096, 4, 8, 16, 2, 1, false},
    {true, dense::Fmt::IQ4_XS, false, 4, 8192, 2048, 4, 1, 4, 1, 1, false},
    {true, dense::Fmt::IQ4_XS, false, 4, 12288, 2048, 2, 1, 4, 2, 2, false},
    {true, dense::Fmt::IQ4_XS, false, 8, 2048, 4096, 2, 2, 4, 1, 2, false},
    {true, dense::Fmt::IQ4_XS, true, 8, 2048, 4096, 2, 4, 4, 2, 2, false},
    {true, dense::Fmt::Q6_K, false, 1, 2048, 4096, 2, 4, 4, 2, 2, false},
    {true, dense::Fmt::Q6_K, true, 1, 2048, 4096, 2, 2, 4, 1, 2, false},
    {true, dense::Fmt::Q6_K, false, 1, 248320, 2048, 4, 1, 4, 1, 1, false},
    {true, dense::Fmt::Q6_K, true, 1, 248320, 2048, 4, 1, 4, 1, 1, false},
    {true, dense::Fmt::Q6_K, false, 4, 2048, 4096, 2, 4, 4, 2, 1, false},
    {true, dense::Fmt::Q6_K, true, 4, 2048, 4096, 2, 4, 4, 2, 1, false},
    {true, dense::Fmt::Q6_K, false, 4, 248320, 2048, 2, 1, 2, 2, 1, false},
    {true, dense::Fmt::Q6_K, true, 4, 248320, 2048, 2, 1, 4, 2, 1, false},
    {true, dense::Fmt::Q6_K, false, 8, 2048, 4096, 2, 4, 4, 2, 1, false},
    {true, dense::Fmt::Q6_K, true, 8, 2048, 4096, 2, 8, 8, 4, 1, false},
    {true, dense::Fmt::Q6_K, false, 8, 248320, 2048, 2, 2, 2, 4, 1, false},
    {true, dense::Fmt::Q6_K, true, 8, 248320, 2048, 2, 1, 4, 2, 1, false},
    {true, dense::Fmt::Q8_0, false, 1, 260, 8192, 2, 8, 16, 1, 2, false},
    {true, dense::Fmt::Q8_0, true, 1, 260, 8192, 2, 16, 16, 2, 2, false},
    {true, dense::Fmt::Q8_0, true, 1, 768, 3072, 2, 8, 8, 2, 2, false},
    {true, dense::Fmt::Q8_0, true, 1, 3072, 768, 4, 1, 8, 1, 1, false},
    {true, dense::Fmt::Q8_0, true, 1, 3072, 4096, 1, 4, 4, 2, 1, false},
    {true, dense::Fmt::Q8_0, true, 1, 3072, 12288, 1, 4, 4, 1, 1, false},
    {true, dense::Fmt::Q8_0, true, 1, 4096, 3072, 2, 2, 16, 2, 2, false},
    {true, dense::Fmt::Q8_0, false, 1, 8192, 256, 4, 1, 4, 4, 1, false},
    {true, dense::Fmt::Q8_0, true, 1, 8192, 256, 4, 1, 4, 4, 1, false},
    {true, dense::Fmt::Q8_0, true, 1, 12288, 3072, 1, 2, 2, 1, 2, false},
    {true, dense::Fmt::Q8_0, false, 4, 260, 8192, 4, 16, 16, 1, 1, true},
    {true, dense::Fmt::Q8_0, true, 4, 260, 8192, 2, 16, 16, 2, 2, false},
    {true, dense::Fmt::Q8_0, false, 4, 8192, 256, 4, 1, 8, 4, 1, false},
    {true, dense::Fmt::Q8_0, true, 4, 8192, 256, 4, 1, 8, 4, 1, false},
    {true, dense::Fmt::Q8_0, false, 8, 260, 8192, 4, 8, 16, 1, 1, true},
    {true, dense::Fmt::Q8_0, true, 8, 260, 8192, 2, 16, 16, 2, 1, false},
    {true, dense::Fmt::Q8_0, false, 8, 8192, 256, 2, 1, 16, 4, 1, false},
    {false, dense::Fmt::IQ4_XS, false, 4, 2048, 4096, 2, 2, 8, 2, 1, false},
    {false, dense::Fmt::IQ4_XS, true, 4, 2048, 4096, 4, 4, 4, 4, 1, false},
    {false, dense::Fmt::IQ4_XS, false, 4, 8192, 2048, 4, 1, 2, 1, 1, false},
    {false, dense::Fmt::IQ4_XS, false, 4, 12288, 2048, 4, 1, 8, 2, 1, false},
    {false, dense::Fmt::IQ4_XS, true, 4, 12288, 2048, 4, 1, 16, 4, 1, false},
    {false, dense::Fmt::Q6_K, false, 1, 2048, 4096, 2, 1, 8, 1, 1, false},
    {false, dense::Fmt::Q6_K, true, 1, 2048, 4096, 4, 2, 4, 2, 1, false},
    {false, dense::Fmt::Q6_K, false, 1, 248320, 2048, 1, 1, 4, 1, 1, false},
    {false, dense::Fmt::Q6_K, true, 1, 248320, 2048, 1, 1, 2, 1, 1, false},
    {false, dense::Fmt::Q6_K, false, 4, 2048, 4096, 2, 1, 4, 2, 1, false},
    {false, dense::Fmt::Q6_K, true, 4, 2048, 4096, 2, 1, 4, 2, 2, false},
    {false, dense::Fmt::Q6_K, false, 4, 248320, 2048, 2, 1, 4, 1, 1, false},
    {false, dense::Fmt::Q6_K, true, 4, 248320, 2048, 2, 2, 2, 4, 1, false},
    {false, dense::Fmt::Q6_K, false, 8, 2048, 4096, 2, 1, 4, 2, 2, false},
    {false, dense::Fmt::Q6_K, true, 8, 2048, 4096, 2, 2, 4, 4, 2, false},
    {false, dense::Fmt::Q6_K, false, 8, 248320, 2048, 2, 1, 4, 2, 1, false},
    {false, dense::Fmt::Q6_K, true, 8, 248320, 2048, 2, 1, 2, 4, 1, false},
    {false, dense::Fmt::Q8_0, false, 1, 260, 8192, 4, 8, 16, 1, 1, true},
    {false, dense::Fmt::Q8_0, true, 1, 260, 8192, 1, 4, 4, 1, 2, false},
    {false, dense::Fmt::Q8_0, true, 1, 768, 3072, 2, 8, 8, 4, 1, false},
    {false, dense::Fmt::Q8_0, true, 1, 3072, 768, 2, 2, 8, 4, 1, false},
    {false, dense::Fmt::Q8_0, true, 1, 3072, 4096, 2, 1, 4, 2, 2, false},
    {false, dense::Fmt::Q8_0, true, 1, 3072, 12288, 2, 8, 8, 1, 1, false},
    {false, dense::Fmt::Q8_0, true, 1, 4096, 3072, 2, 2, 8, 4, 1, false},
    {false, dense::Fmt::Q8_0, false, 1, 8192, 256, 4, 1, 4, 4, 1, false},
    {false, dense::Fmt::Q8_0, true, 1, 8192, 256, 4, 1, 4, 4, 1, false},
    {false, dense::Fmt::Q8_0, true, 1, 12288, 3072, 1, 1, 16, 4, 2, false},
    {false, dense::Fmt::Q8_0, false, 4, 260, 8192, 2, 4, 4, 1, 2, false},
    {false, dense::Fmt::Q8_0, true, 4, 260, 8192, 2, 4, 8, 1, 2, false},
    {false, dense::Fmt::Q8_0, false, 4, 8192, 256, 4, 1, 2, 4, 1, false},
    {false, dense::Fmt::Q8_0, true, 4, 8192, 256, 4, 1, 2, 4, 1, false},
    {false, dense::Fmt::Q8_0, false, 8, 260, 8192, 4, 8, 8, 1, 1, true},
    {false, dense::Fmt::Q8_0, true, 8, 260, 8192, 2, 4, 4, 1, 2, false},
};
struct Q4Row { bool big, q16; int M, N, K, rows, split, warps, batch, groups, spread, blocks_per_sm; bool mma; };
inline constexpr Q4Row kQ4K[] = {
    {true, false, 1, 2048, 4096, 2, 2, 4, 1, 1, 4, 4, false},
    {true, false, 1, 12288, 2048, 4, 1, 4, 1, 1, 4, 4, false},
    {true, false, 4, 2048, 4096, 4, 2, 8, 1, 1, 4, 4, false},
    {true, false, 4, 12288, 2048, 2, 2, 4, 1, 1, 4, 4, true},
    {true, false, 8, 2048, 4096, 4, 2, 2, 1, 1, 4, 4, false},
    {true, false, 8, 12288, 2048, 2, 2, 6, 1, 1, 4, 4, true},
    {false, false, 1, 2048, 4096, 1, 1, 8, 0, 1, 2, 4, false},
    {false, false, 1, 12288, 2048, 4, 2, 8, 1, 4, 4, 4, false},
    {false, false, 4, 2048, 4096, 4, 1, 4, 1, 1, 4, 4, false},
    {false, false, 4, 12288, 2048, 2, 1, 2, 1, 1, 4, 4, false},
    {false, false, 8, 2048, 4096, 1, 4, 4, 0, 1, 4, 4, true},
};

inline int column(const Card& card) { return card.sm_count >= 150 ? 1 : card.sm_count >= 40 && card.sm_count <= 56 ? 0 : -1; }

template <class Act>
inline bool improve(const Card& card, dense::Fmt f, int M, int N, int K, dense::Config* c) {
    for (const DenseRow& r : kDense) {
        if (std::is_same<Act, ActF32>::value || static_cast<int>(r.big) != column(card) || r.f != f || r.q16 != std::is_same<Act, ActQ16>::value || r.M != M || r.N != N || r.K != K) continue;
        c->fat_rows = r.fat_rows;
        c->split = r.split;
        c->warps = r.warps;
        c->lane_rows = r.lane_rows;
        c->ahead = r.ahead;
        c->plain = r.plain;
        c->max_ctas = 0;
        return true;
    }
    return false;
}
// Q4_K with Q8_1 activations.
template <class Act>
inline bool improve(const Card& card, q4::Format f, int M, int N, int K, q4::Config* c) {
    for (const Q4Row& r : kQ4K) {
        if (!std::is_same<Act, ActQ81>::value || f != q4::Format::Q4_K || static_cast<int>(r.big) != column(card) || r.M != M || r.N != N || r.K != K) continue;
        c->rows = r.rows;
        c->split = r.split;
        c->warps = r.warps;
        c->batch = r.batch;
        c->groups = r.groups;
        c->spread = r.spread;
        c->blocks_per_sm = r.blocks_per_sm;
        c->mma = r.mma;
        return true;
    }
    return false;
}

}  // namespace strata::cuda::sm120_v3::settings
