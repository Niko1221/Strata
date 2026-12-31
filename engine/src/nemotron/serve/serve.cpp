// serve: the Strata engine stdin/stdout line protocol for Nemotron 3.5 Lightning.
// src/nemotron/nemotron_serve.cpp - the Strata engine stdin/stdout line protocol for Nemotron 3.5 Lightning.
#include "serve/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "gpu/env.hpp"
#include "strata/core/feature_ledger.hpp"
#include "gpu/gpu.hpp"
#include "tokenizer/tokenizer.hpp"

namespace strata::nemotron {

namespace {

std::vector<int32_t> parse_ids_csv(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back((int32_t)std::strtol(s.substr(i, j - i).c_str(), nullptr, 10));
        i = j + 1;
    }
    return out;
}

}  // namespace

int run_serve(const GgufFile& f, const Geometry& g, const Weights& w, int64_t max_ctx, double vram_frac) {
    try {
        Tokenizer tk;
        const std::string terr = tk.init(f);
        if (!terr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe serve: %s\n", terr.c_str());
            return 2;
        }
        constexpr int kServePromptBatch = 1024;   // W15 SERVE-BATCH: full-reread step_many batch (was a hard 8)
        GpuForward fw;
        std::string ferr;
        fw.set_batch_cap(kServePromptBatch);
        if (!fw.init(g, w, max_ctx, vram_frac, ferr)) {
            std::fprintf(stderr, "strata nemotron_h_moe serve: %s\n", ferr.c_str());
            return 2;
        }
        std::fprintf(stderr, "%s\n", fw.vram_report().c_str());
        int eos = 11;
        if (const MetaValue* v = f.get("tokenizer.ggml.eos_token_id")) eos = (int)v->u;
        const int im_end = tk.token_id("<|im_end|>");
        strata::core::print_feature_banner();   // stderr: stdout is the READY/ERR protocol the harness parses
        std::printf("READY %lld\n", (long long)max_ctx);
        std::fflush(stdout);

        // V2 reuse: the last full row (prompt + generated) for cross-request resume
        std::vector<int32_t> prev_row;
        const bool reuse_v2 = (std::getenv("STRATA_NEMOTRON_NO_REUSE") == nullptr) && reuse_v2_on();

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.empty()) continue;
            if (line.rfind("QUIT", 0) == 0) break;
            if (line.rfind("STOP", 0) == 0) continue;
            if (line.rfind("GEN ", 0) != 0) continue;

            // GEN <max_new> [key=value ...] <id,id,...>
            std::vector<std::string> tok;
            {
                size_t i = 4;
                while (i < line.size()) {
                    while (i < line.size() && line[i] == ' ') ++i;
                    size_t j = i;
                    while (j < line.size() && line[j] != ' ') ++j;
                    if (j > i) tok.push_back(line.substr(i, j - i));
                    i = j;
                }
            }
            if (tok.size() < 2) {
                std::printf("ERR GEN needs <max_new> and the ids\n");
                std::fflush(stdout);
                continue;
            }
            const int max_new = std::atoi(tok[0].c_str());
            const std::vector<int32_t> prompt = parse_ids_csv(tok.back());
            if (prompt.empty() || max_new < 0) {
                std::printf("ERR GEN: bad max_new or empty ids\n");
                std::fflush(stdout);
                continue;
            }
            if ((int64_t)prompt.size() + max_new > max_ctx) {
                std::printf("ERR prompt + max_new exceeds the context (%lld)\n", (long long)max_ctx);
                std::fflush(stdout);
                continue;
            }
            using clk = std::chrono::steady_clock;
            const auto t0 = clk::now();
            int64_t reused = 0;
            if (reuse_v2 && !prev_row.empty()) {
                reused = fw.try_resume_chat(prompt);
                if (reused < 0) {
                    fw.reset();
                    reused = 0;
                }
            } else {
                fw.reset();
            }
            for (size_t i = (size_t)reused; i < prompt.size();) {
                const size_t bn = std::min<size_t>((size_t) kServePromptBatch, prompt.size() - i);
                fw.step_many(prompt.data() + i, (int)bn);
                i += bn;
            }
            const double prompt_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            const auto td = clk::now();
            int gen = 0;
            const char* finish = "length";
            std::vector<int32_t> gen_ids;
            for (int k = 0; k < max_new; ++k) {
                const std::vector<float>& lg = fw.logits();
                const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                if (best == eos || best == im_end) {
                    finish = "stop";
                    break;
                }
                std::printf("T %d\n", (int)best);
                std::fflush(stdout);
                ++gen;
                gen_ids.push_back(best);
                if (k + 1 < max_new) fw.step(best);
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(clk::now() - td).count();
            if (reuse_v2) {
                // save_chat_slot snapshots the live device state: on a "length" finish the last
                // generated token was never fed back, so step it to keep state == saved row.
                if (std::strcmp(finish, "length") == 0 && !gen_ids.empty()) fw.step(gen_ids.back());
                // the request wrote KV rows [reused, fw.pos()): guard the other slots' boundary rows
                // before the new save - a stale slot resumed later would read corrupted KV.
                fw.invalidate_reuse(prompt, reused);
                std::vector<int32_t> full_row = prompt;
                full_row.insert(full_row.end(), gen_ids.begin(), gen_ids.end());
                fw.save_chat_slot(full_row.data(), (int64_t)full_row.size());
                prev_row = std::move(full_row);
            }
            std::printf("DONE %d %d %.1f %.1f %s\n", gen, (int)prompt.size(), prompt_ms, decode_ms, finish);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("ERR %s\n", e.what());
        std::fflush(stdout);
        std::fprintf(stderr, "strata nemotron_h_moe serve: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nemotron
