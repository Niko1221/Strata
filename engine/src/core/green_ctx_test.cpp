// src/core/green_ctx_test.cpp - unit tests for two-way disjoint Green Context planning and G3 chunk gate (#8962).
#include "strata/core/green_ctx.hpp"

#include <cstdio>
#include <string>

namespace {
int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}
}  // namespace

int main() {
    using namespace strata::core;

    // Older headers have no alignment fields. An older driver cannot populate them either.
    struct LegacySm { unsigned smCount; };
    struct ExtendedSm { unsigned smCount, minSmPartitionSize, smCoscheduledAlignment; };
    check(green_sm_alignment(LegacySm{160}, 13000) == 8 &&
          green_sm_alignment(ExtendedSm{160, 16, 32}, 12090) == 8 &&
          green_sm_alignment(ExtendedSm{160, 16, 32}, 13000) == 32 &&
          green_sm_alignment(ExtendedSm{160, 16, 8}, 13000) == 16,
          "use alignment metadata only with capable headers and driver");

    // Env parsing: unset/0 stays off
    check(green_prefill_sms_env(nullptr) == 0 && green_prefill_sms_env("") == 0 &&
          green_prefill_sms_env("0") == 0 && green_prefill_sms_env("-16") == 0,
          "STRATA_GREEN_PREFILL_SMS unset/0/negative stays off");
    check(green_prefill_sms_env("130") == 130 && green_prefill_sms_env("98") == 98,
          "STRATA_GREEN_PREFILL_SMS positive value parsed");

    // G3 chunk gate env
    check(green_min_tokens_env(nullptr) == kGreenDefaultMinTokens &&
          green_min_tokens_env("") == kGreenDefaultMinTokens,
          "STRATA_GREEN_PREFILL_MIN_TOKENS defaults to 512");
    check(green_min_tokens_env("0") == 0 && green_min_tokens_env("-5") == 0 &&
          green_min_tokens_env("1024") == 1024,
          "STRATA_GREEN_PREFILL_MIN_TOKENS parses explicit threshold");
    check(!green_chunk_eligible(false, 4096, 512) &&
          !green_chunk_eligible(true, 511, 512) &&
          green_chunk_eligible(true, 512, 512) &&
          green_chunk_eligible(true, 16384, 512) &&
          green_chunk_eligible(true, 1, 0),
          "G3 compute-bound chunk gate");

    // Disjoint 8-SM split planning on RTX 5090 (170 SMs, align=8)
    {
        const auto p = plan_disjoint_split(170, 130, 8);
        check(p.valid && p.prefill_sms == 136 && p.decode_sms == 34 && p.prefill_sms + p.decode_sms == 170,
              "170 SMs, req=130 -> 136+34 disjoint");
    }
    {
        const auto p = plan_disjoint_split(170, 98, 8);
        check(p.valid && p.prefill_sms == 104 && p.decode_sms == 66 && p.prefill_sms + p.decode_sms == 170,
              "170 SMs, req=98 -> 104+66 disjoint");
    }
    {
        const auto p = plan_disjoint_split(170, 128, 8);
        check(p.valid && p.prefill_sms == 128 && p.decode_sms == 42,
              "170 SMs, req=128 -> 128+42 disjoint");
    }
    {
        const auto p = plan_disjoint_split(170, 168, 8);
        check(p.valid && p.prefill_sms == 160 && p.decode_sms == 10,
              "170 SMs, req=168 clamps to leave >= 8 decode SMs (160+10)");
    }
    {
        const auto p = plan_disjoint_split(170, 1, 8);
        check(p.valid && p.prefill_sms == 8 && p.decode_sms == 162,
              "170 SMs, req=1 rounds up to min 8 SMs (8+162)");
    }
    {
        const auto p = plan_disjoint_split(12, 8, 8);
        check(!p.valid, "12 SMs cannot form two 8-SM partitions");
    }
    {
        const auto p = plan_disjoint_split(170, 0, 8);
        check(!p.valid, "req=0 returns invalid");
    }

    // Non-5090 consumer / workstation GPUs (RTX 5060 Ti 36 SMs, GB10 48 SMs, RTX 3090 82 SMs, RTX 5080 84 SMs, RTX 4090 128 SMs)
    {
        const auto p = plan_disjoint_split(36, 24, 8);
        check(p.valid && p.prefill_sms == 24 && p.decode_sms == 12,
              "36 SMs (RTX 5060 Ti), req=24 -> 24+12");
    }
    {
        const auto p = plan_disjoint_split(36, 30, 8);
        check(p.valid && p.prefill_sms == 24 && p.decode_sms == 12,
              "36 SMs (RTX 5060 Ti), req=30 clamps to 24+12");
    }
    {
        const auto p = plan_disjoint_split(48, 32, 8);
        check(p.valid && p.prefill_sms == 32 && p.decode_sms == 16,
              "48 SMs (GB10), req=32 -> 32+16");
    }
    {
        const auto p = plan_disjoint_split(82, 60, 8);
        check(p.valid && p.prefill_sms == 64 && p.decode_sms == 18,
              "82 SMs (RTX 3090), req=60, align=8 -> 64+18");
    }
    {
        const auto p = plan_disjoint_split(82, 60, 4);
        check(p.valid && p.prefill_sms == 60 && p.decode_sms == 22,
              "82 SMs (RTX 3090), req=60, align=4 -> 60+22");
    }
    {
        const auto p = plan_disjoint_split(84, 64, 8);
        check(p.valid && p.prefill_sms == 64 && p.decode_sms == 20,
              "84 SMs (RTX 5080), req=64 -> 64+20");
    }
    {
        const auto p = plan_disjoint_split(128, 96, 8);
        check(p.valid && p.prefill_sms == 96 && p.decode_sms == 32,
              "128 SMs (RTX 4090), req=96 -> 96+32");
    }
    {
        const auto p = plan_disjoint_split(16, 5, 0);
        check(p.valid && p.prefill_sms == 5 && p.decode_sms == 11,
              "degenerate align=0 clamps to 1");
    }

    // Default-constructed GreenPartition is inactive and safe to destroy repeatedly.
    {
        GreenPartition gp;
        check(!gp.active() && gp.total_sms() == 0 && gp.prefill_sms() == 0 && gp.decode_sms() == 0,
              "default GreenPartition is inactive");
        gp.destroy();
        gp.destroy();
#if !STRATA_HAVE_CUDA_GREEN_CTX
        std::string err;
        check(!gp.init(0, 64, err) && !err.empty() && !gp.active(),
              "stub GreenPartition::init returns false with diagnostic");
        void* dummy_stream = nullptr;
        check(!gp.create_prefill_stream(&dummy_stream) && !gp.create_decode_stream(&dummy_stream),
              "stub GreenPartition stream creation returns false");
#endif
    }

    std::printf("%s\n", g_fail == 0 ? "green_ctx_test: all passed" : "green_ctx_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
