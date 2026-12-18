// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/custom_moe/custom_moe_main.cpp - Entry point for `strata-custom-moe` (opt-in 3-tier
// VRAM/RAM/SSD custom MoE + LoRA engine shape).

#include "custom_moe_model.hpp"
#include "lora_adapter.hpp"
#include "npu_delegate.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifndef STRATA_VERSION
#define STRATA_VERSION "0.1.84"
#endif

int main(int argc, char** argv) {
    using namespace strata::custom_moe;

    std::string model_path;
    TierConfig cfg{};
    std::vector<std::string> lora_specs;
    std::string npu_provider;
    std::string npu_offload = "dense,prefill,lora";
    bool serve_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--version") {
            std::printf("strata-custom-moe %s (shape=custom_moe, 3tier-moe-lora)\n", STRATA_VERSION);
            return 0;
        }
        if (arg == "--info") {
            std::printf("{\"component\":\"strata-custom-moe\",\"shape\":\"custom_moe\",\"version\":\"%s\",\"features\":[\"3tier-vram-ram-ssd\",\"gguf-lora\",\"moe-lora\",\"hybrid-npu\"]}\n",
                        STRATA_VERSION);
            return 0;
        }
        if (arg == "--serve") {
            serve_mode = true;
            continue;
        }
        auto next_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string val;
        if (arg == "--model" && next_val(val)) {
            model_path = val;
        } else if (arg == "--vram-experts" && next_val(val)) {
            cfg.vram_experts = std::atoi(val.c_str());
        } else if (arg == "--ram-experts" && next_val(val)) {
            cfg.ram_experts = std::atoi(val.c_str());
        } else if (arg == "--ssd-stream" && next_val(val)) {
            cfg.ssd_stream = (val != "off" && val != "0" && val != "false");
        } else if (arg == "--cold-budget-mib" && next_val(val)) {
            cfg.cold_budget_mib = static_cast<size_t>(std::max(64, std::atoi(val.c_str())));
        } else if (arg == "--max-context" && next_val(val)) {
            cfg.max_context = std::max(512, std::atoi(val.c_str()));
        } else if (arg == "--kv" && next_val(val)) {
            cfg.kv_quant = val;
        } else if (arg == "--lora" && next_val(val)) {
            lora_specs.push_back(val);
        } else if (arg == "--npu-provider" && next_val(val)) {
            npu_provider = val;
        } else if (arg == "--npu-offload" && next_val(val)) {
            npu_offload = val;
        }
    }

    CustomMoeRuntime rt;
    for (const auto& spec : lora_specs) {
        std::string lpath, err;
        float scale = 1.0f;
        if (!parse_lora_spec(spec, lpath, scale, err) || !rt.attach_lora(lpath, scale, err)) {
            std::fprintf(stderr, "strata-custom-moe: failed to load LoRA '%s': %s\n", spec.c_str(), err.c_str());
            return 2;
        }
    }

    if (serve_mode) {
        const auto s = rt.summary();
        std::printf("READY max_context=%d vram_experts=%d ram_experts=%d ssd_experts=%d loras=%zu npu=%s\n",
                    cfg.max_context, s.vram_experts, s.ram_experts, s.ssd_experts, s.lora_count,
                    npu_provider.empty() ? "none" : npu_provider.c_str());
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "QUIT") break;
            if (line == "PING") {
                std::printf("PONG\n");
                std::fflush(stdout);
            }
        }
        return 0;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "usage: strata-custom-moe --model <path.gguf> [--vram-experts N] [--ram-experts M] [--ssd-stream on|off] [--lora path[:scale]] [--serve]\n");
        return 1;
    }
    return 0;
}
