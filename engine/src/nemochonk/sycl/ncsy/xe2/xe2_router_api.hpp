// SPDX-License-Identifier: MIT
// xe2_router_api.hpp - what an engine calls to route the tokens of a mixture-of-experts layer.  Requires bmg-g21 or bmg-g31.  Structures and sizes: xe2_router.hpp.
//   router<RowsF16>(q, a);        the router matrix as fp16 rows, activations as floats       RowsF32: the same with fp32 rows
//   router<Fmt>(q, a);            the router matrix as tiles of a quantized format, activations in the batch layout
//   router<FmtRaw>(q, a);         the same with the rows of the GGUF file, for formats that have this type
//   router<Given>(q, a);          only the choice and the plan; a.logits is the input
//   moe3<Fmt>(q, router_tokens(M), M, layer, plan);        the experts, right behind it.  layer: made with router_layout(M, E, top), plan: a.plan
#pragma once
#include "xe2_router.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
template <class R> sycl::event router(sycl::queue& q, const RouterArgs& a, const std::vector<sycl::event>& deps = {});
}  // namespace strata::xe2
