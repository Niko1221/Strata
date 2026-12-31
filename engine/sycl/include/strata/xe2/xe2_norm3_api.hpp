// SPDX-License-Identifier: MIT
// xe2_norm3_api.hpp - what an engine calls between two layers.  Requires bmg-g21 or bmg-g31.  Structures and sizes: xe2_norm3.hpp.
//   norm3<Act::Q8_K>(q, Out3::Batch, a);        T: the int8 type of the next matrix (Fmt::A).  Out3::Q8_0 and Q8_1 go with Act::Q8_0, Out3::Q8_K with Act::Q8_K
#pragma once
#include "xe2_norm3.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {
template <Act T> sycl::event norm3(sycl::queue& q, Out3 out, const Norm3Args& a, const std::vector<sycl::event>& deps = {});
}  // namespace strata::xe2
