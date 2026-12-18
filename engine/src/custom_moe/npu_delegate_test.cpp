// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// Unit tests for Hybrid NPU delegate interface + LoRA composition parity.

#include "lora_adapter.hpp"
#include "npu_delegate.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::custom_moe;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

}  // namespace

int main() {
    const auto pol = NpuOffloadPolicy::parse("dense,prefill,lora");
    check(pol.dense && pol.prefill && pol.lora, "parse full offload policy");
    const auto pol2 = NpuOffloadPolicy::parse("prefill");
    check(!pol2.dense && pol2.prefill && !pol2.lora, "parse partial offload policy");

    StubNpuDelegate npu("ryzen_ai_stub");
    const float w[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 2.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 3.0f, 0.0f,
    };
    const float x[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    float y[3] = {};
    check(npu.dense_matvec_f32("blk.0.attn_q.weight", w, x, 4, y, 3), "NPU dense matvec");
    check(npu.calls() == 1, "NPU call counter");

    // Compose a Tier-1 dense LoRA on top of the NPU output
    LoraAdapter lora;
    LoraMatrixPair p{};
    p.in_dim = 4;
    p.out_dim = 3;
    p.rank = 1;
    p.alpha = 1.0f;
    p.a = {0.0f, 0.0f, 0.0f, 1.0f};  // picks x[3] = 5.0
    p.b = {0.2f, 0.4f, 0.6f};
    lora.add_pair("blk.0.attn_q.weight", std::move(p));
    std::vector<float> scratch;
    lora.apply_dense("blk.0.attn_q.weight", x, 4, y, 3, scratch);

    check(std::fabs(y[0] - 3.0f) < 1e-5f, "y[0] = 2.0 + 1.0");
    check(std::fabs(y[1] - 8.0f) < 1e-5f, "y[1] = 6.0 + 2.0");
    check(std::fabs(y[2] - 15.0f) < 1e-5f, "y[2] = 12.0 + 3.0");

    std::printf("npu_delegate_test: PASS\n");
    return 0;
}
