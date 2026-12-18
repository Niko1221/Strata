// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// Unit tests for Strata's 3-tier VRAM / RAM / SSD CustomMoeRuntime + MoeColdStore + LoRA composition.

#include "custom_moe_model.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::custom_moe;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_three_tier_split_ssd_stream_and_lora() {
    const std::string tmp_model = "test_custom_moe_3tier_tmp.bin";
    constexpr int n_experts = 6;
    constexpr uint32_t in_dim = 4;
    constexpr uint32_t out_dim = 4;
    constexpr uint32_t mat_bytes = in_dim * out_dim * sizeof(float);  // 64 bytes
    constexpr size_t stride = 4096;  // sector aligned

    // Create a synthetic model file where expert e's weight matrix is (e + 1) * I_4
    std::vector<uint8_t> file_buf(n_experts * stride, 0);
    std::vector<CustomExpertDesc> descs;
    for (int e = 0; e < n_experts; ++e) {
        float mat[16] = {};
        for (int i = 0; i < 4; ++i) mat[i * 4 + i] = static_cast<float>(e + 1);
        std::memcpy(file_buf.data() + static_cast<size_t>(e) * stride, mat, mat_bytes);
        CustomExpertDesc d{};
        d.key = e;
        d.file_off = static_cast<uint64_t>(e) * stride;
        d.body_bytes = mat_bytes;
        descs.push_back(d);
    }
    {
        std::ofstream f(tmp_model, std::ios::binary);
        f.write(reinterpret_cast<const char*>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
    }

    // 3-tier split: 2 experts in VRAM, 2 in RAM, 2 on NVMe SSD
    TierConfig cfg{};
    cfg.vram_experts = 2;
    cfg.ram_experts  = 2;
    cfg.ssd_stream   = true;
    cfg.cold_budget_mib = 1;

    CustomMoeRuntime rt;
    std::string err;
    check(rt.init_tiers(tmp_model, descs, mat_bytes, cfg, {}, err), "init 3-tier runtime");
    const auto sum = rt.summary();
    check(sum.total_experts == 6 && sum.vram_experts == 2 && sum.ram_experts == 2 && sum.ssd_experts == 2,
          "exact 2/2/2 tier split");
    check(rt.tier_of(0) == ExpertTier::VRAM && rt.tier_of(1) == ExpertTier::VRAM, "experts 0,1 in VRAM");
    check(rt.tier_of(2) == ExpertTier::RAM  && rt.tier_of(3) == ExpertTier::RAM,  "experts 2,3 in RAM");
    check(rt.tier_of(4) == ExpertTier::SSD  && rt.tier_of(5) == ExpertTier::SSD,  "experts 4,5 on SSD");

    // Populate Tier 1 & Tier 2 resident weights
    for (int e = 0; e < 4; ++e) {
        std::vector<uint8_t> w(file_buf.begin() + e * stride, file_buf.begin() + e * stride + mat_bytes);
        rt.set_resident_bytes(e, std::move(w));
    }

    // Attach a routed-expert LoRA adapter (adds +0.5 * x[0] to y[0] for expert 5, which lives on Tier 3 SSD!)
    LoraAdapter lora;
    LoraMatrixPair pair{};
    pair.in_dim = 4;
    pair.out_dim = 4;
    pair.rank = 1;
    pair.alpha = 1.0f;
    pair.is_expert = true;
    pair.n_experts = n_experts;
    pair.a.assign(n_experts * 4, 0.0f);
    pair.b.assign(n_experts * 4, 0.0f);
    pair.a[5 * 4 + 0] = 1.0f;
    pair.b[5 * 4 + 0] = 0.5f;
    lora.add_pair("blk.0.ffn_gate_exps.weight", std::move(pair));
    rt.attach_lora_adapter(std::move(lora));

    const float x[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    float y[4] = {};

    // Tier 1 (VRAM) expert 0: 1*x
    check(rt.forward_expert_proj_f32(0, "blk.0.ffn_gate_exps.weight", 0, x, 4, y, 4, err), "VRAM forward");
    check(std::fabs(y[0] - 2.0f) < 1e-5f && std::fabs(y[3] - 5.0f) < 1e-5f, "VRAM output");

    // Tier 2 (RAM) expert 2: 3*x
    check(rt.forward_expert_proj_f32(2, "blk.0.ffn_gate_exps.weight", 2, x, 4, y, 4, err), "RAM forward");
    check(std::fabs(y[0] - 6.0f) < 1e-5f && std::fabs(y[3] - 15.0f) < 1e-5f, "RAM output");

    // Tier 3 (SSD) expert 5: 6*x + LoRA(+0.5 * x[0] on y[0]) -> y[0] = 12.0 + 1.0 = 13.0
    check(rt.forward_expert_proj_f32(5, "blk.0.ffn_gate_exps.weight", 5, x, 4, y, 4, err), "SSD+LoRA forward");
    check(std::fabs(y[0] - 13.0f) < 1e-5f && std::fabs(y[1] - 18.0f) < 1e-5f, "SSD+LoRA parity");

    // Second call to expert 5 hits ColdStore LRU (no second SSD read)
    check(rt.forward_expert_proj_f32(5, "blk.0.ffn_gate_exps.weight", 5, x, 4, y, 4, err), "SSD LRU hit");
    const auto st = rt.stats();
    check(st.vram_hits == 1 && st.ram_hits == 1 && st.ssd_reads == 1 && st.lru_hits == 1,
          "3-tier hit/read telemetry counts");

    // Verify integration with Strata's shared Order-A wave planner
    const std::vector<int32_t> active = {4, 5};
    const std::vector<float> w_pe = {0.0f, 0.0f, 0.0f, 0.0f, 0.2f, 0.9f};
    const auto wave = rt.cold_store().plan_prefill_waves(active, w_pe, 0, n_experts);
    check(wave.wave0_residents.size() == 1 && wave.wave0_residents[0] == 5, "expert 5 resident in wave 0");
    check(wave.total_misses == 1, "expert 4 scheduled as cold miss");

    std::remove(tmp_model.c_str());
}

}  // namespace

int main() {
    test_three_tier_split_ssd_stream_and_lora();
    std::printf("custom_moe_test: PASS\n");
    return 0;
}
