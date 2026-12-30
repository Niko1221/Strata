// SPDX-License-Identifier: MIT
// xe2_kvpack_api.hpp - what an engine calls between the q, k, v projection and the attention.  Requires bmg-g21 or bmg-g31.  Structures, tables and sizes: xe2_kvpack.hpp.
//   kvpack<KvQ8_0>(q, a);      cache of xe2_flash_mla and xe2_kv_q8_0 attention        kvpack<KvQ4_0>, kvpack<KvQ5_0>: of the kernels with these names        kvpack<KvF16>: fp16 rows
#pragma once
#include "xe2_kvpack.hpp"

#include <sycl/sycl.hpp>

namespace strata::xe2 {
template <class F> sycl::event kvpack(sycl::queue& q, const KvPackArgs& a, const std::vector<sycl::event>& deps = {});
}  // namespace strata::xe2
