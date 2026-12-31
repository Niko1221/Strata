// SPDX-License-Identifier: MIT
// xe2_gdn_api.hpp - what an engine calls for a Gated DeltaNet or Gated DeltaProduct layer.  Requires bmg-g21 or bmg-g31.  Structures and sizes: xe2_gdn.hpp.  One matrix format is never involved: compile it once.
//
//   GdnCursor at;  gdn_reset(q, shape, state, at);
//   gdn_prefill<Act::Q8_K>(q, Out3::Batch, a, at);       any number of tokens, three launches
//   gdn_step<Act::Q8_K>(q, Out3::Token, a, at);          1 to 16 tokens, one launch, the same bits as token by token
//   gdn_rewind(at, 5);                                   the last 5 tokens of the last gdn_step never happened
#pragma once
#include "xe2_gdn.hpp"

#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
/// state = zeros, cursor = 0
sycl::event gdn_reset(sycl::queue& q, const GdnShape& s, uint8_t* state, GdnCursor& at, const std::vector<sycl::event>& deps = {});
/// Decode and verify.  out: layout of a.act, T: the int8 type of the output projection (Fmt::A); without T and out: floats in a.out only.
/// keep: S goes back to memory when that many tokens wait, 1 to 16.  With a different keep per layer (6 + layer % 5) the write-backs spread over the tokens.
/// keep = 0: S goes back right behind these tokens.  For 8 to 16 tokens that will all stay, such as a short prompt; they cannot be rewound.
template <Act T> sycl::event gdn_step(sycl::queue& q, Out3 out, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps = {}, int keep = 8);
sycl::event gdn_step(sycl::queue& q, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps = {}, int keep = 8);
/// Prefill.  a.out is work space in both, a.work is needed.  Afterwards all tokens are in S: a prefill cannot be rewound
template <Act T> sycl::event gdn_prefill(sycl::queue& q, Out3 out, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps = {});
sycl::event gdn_prefill(sycl::queue& q, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps = {});
/// The convolution and silu alone, in place on all channels.  For engines with an attention of their own; the functions above contain it
sycl::event gdn_conv(sycl::queue& q, const GdnConvArgs& a, const std::vector<sycl::event>& deps = {});

/// drops the last n tokens
inline void gdn_rewind(GdnCursor& at, int n) { if (n < 0 || at.pos - n < at.base) throw std::invalid_argument("xe2 gdn: only tokens of the last gdn_step can be dropped"); at.pos -= n; }
/// [C][4] taps per channel, as checkpoints have them -> [4][C]
inline std::vector<float> gdn_taps(const float* w, int C) { std::vector<float> r((size_t) 4 * C); for (int c = 0; c < C; ++c) for (int i = 0; i < 4; ++i) r[(size_t) i * C + c] = w[4 * c + i]; return r; }
}  // namespace strata::xe2
