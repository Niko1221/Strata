// tests/program/telemetry_test.cpp - unit tests for N7 structured start summary, health warnings,
// and per-request DONE / BDONE key=value telemetry formatting (CPU-only, no GPU).
#include "strata/program/telemetry_format.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main() {
    using namespace strata::program::telemetry;

#ifdef STRATA_Q4_LITE
    // Unequal sizes, slot zero and a GPU expert mirrored in RAM for the prompt loan.
    {
        const std::vector<int32_t> slots = {0, -1, 1, -1, -1, 2};
        const auto bytes = [](int64_t layer, int64_t expert) { return uint64_t(10 * layer + expert + 1); };
        const auto partial = [](int64_t layer, int64_t expert) { return layer == 0 && expert >= 1; };
        CHECK(file_only_expert_bytes(slots, 3, partial, bytes) == 11 + 12);
        const auto covered = [](int64_t layer, int64_t expert) { return layer == 1 || expert == 1; };
        CHECK(file_only_expert_bytes(slots, 3, covered, bytes) == 0);
        const auto no_ram = [](int64_t, int64_t) { return false; };
        CHECK(file_only_expert_bytes(slots, 3, no_ram, bytes) == 2 + 11 + 12);
    }
#endif

    // 1. Clean healthy start summary -> zero warnings, all expected keys present.
    {
        StartSummary s;
        s.engine = "native-single-gpu@0.1.96";
        s.file = "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S.gguf";
        s.verify_max_t = 128;
        s.window_max_t = 128;
        s.prompt_fused_layers = 40;
        s.total_layers = 40;
        s.drafter = "mtp";
        s.switches = "STRATA_KQP_CUDA=1,STRATA_KQP_CUDA_FAST=1";
        s.vram_free_mib = 2048;
        s.slots_planned = 10240;
        s.slots_opened = 10240;
        s.slots_total = 10240;
        s.reserve_mib = 700;
        s.reserve_source = "auto";
        s.kv_format = "int8";
        s.kv_cells = 131072;
        s.kv_mode = "vram";
        s.experts_ram_gib = 18.5;
        s.experts_ssd_gib = 0.0;
        s.pcie_frac = 0.55;
        s.link_gbps = 23.4;
        s.expected_link_gbps = 20.0;
        s.pool_cores = 16;
        s.file_has_draft_layer = true;

        const std::string line = format_start_summary(s);
        CHECK(line.rfind("strata start: ", 0) == 0);
        CHECK(line.find("win=128/128") != std::string::npos);
        CHECK(line.find("prompt_fused=40/40") != std::string::npos);
        CHECK(line.find("drafter=mtp") != std::string::npos);
        CHECK(line.find("slots=10240/10240/10240") != std::string::npos);
        CHECK(line.find("reserve_mib=700(auto)") != std::string::npos);
        CHECK(line.find("kv=int8/131072/vram") != std::string::npos);
        CHECK(line.find("link_gbps=23.4") != std::string::npos);
        CHECK(line.find("cores=16") != std::string::npos);
        CHECK(start_warnings(s).empty());
    }

    // 2. All four start warnings triggered:
    //    - opened < 90% planned (#10701: 352 of 796)
    //    - opened < 1000 slots (#11075)
    //    - PCIe link < 50% of class expected (#9394: 8.7 vs 20.0 GB/s)
    //    - model carries draft layer (blk.40) but started with drafter=none
    {
        StartSummary s;
        s.engine = "native-single-gpu@0.1.96";
        s.file = "model.gguf";
        s.slots_planned = 796;
        s.slots_opened = 352;
        s.slots_total = 10240;
        s.link_gbps = 8.7;
        s.expected_link_gbps = 20.0;
        s.drafter = "none";
        s.file_has_draft_layer = true;

        const auto w = start_warnings(s);
        CHECK(w.size() == 4);
        CHECK(w[0].find("352 of 796") != std::string::npos);
        CHECK(w[1].find("< 1000") != std::string::npos);
        CHECK(w[2].find("8.7 GB/s") != std::string::npos);
        CHECK(w[3].find("blk.40") != std::string::npos);
    }

    // 3. DONE telemetry with cpu_experts + BDONE telemetry without cpu_experts.
    {
        RequestTelemetry done_t;
        done_t.drafter = "dflash2";
        done_t.list = "8,16";
        done_t.rounds = 42;
        done_t.draft_ms = 18.4;
        done_t.kv_in_vram = 1;
        done_t.copies_declined = 3;
        done_t.cache_hits = 950;
        done_t.cache_lookups = 1000;
        done_t.cpu_experts = 0;

        const std::string ds = format_done_telemetry(done_t);
        CHECK(ds == " drafter=dflash2 list=8,16 rounds=42 draft_ms=18.4 kv_in_vram=1 copies_declined=3 hit_rate=95.0 cpu_experts=0");

        RequestTelemetry bdone_t = done_t;
        bdone_t.drafter = "mtp";
        bdone_t.kv_in_vram = 0;
        bdone_t.cache_hits = 0;
        bdone_t.cache_lookups = 0;
        bdone_t.cpu_experts = -1;
        const std::string bs = format_done_telemetry(bdone_t);
        CHECK(bs == " drafter=mtp list=8,16 rounds=42 draft_ms=18.4 kv_in_vram=0 copies_declined=3 hit_rate=100.0");
    }

    // 4. Sanitization of whitespace in token fields (must never break space-delimited DONE/BDONE parsing).
    {
        CHECK(sanitize_token("a b\tc") == "a_b_c");
        CHECK(sanitize_token("") == "none");
        CHECK(hit_rate_pct(150, 100) == 100.0);
        CHECK(hit_rate_pct(-5, 100) == 0.0);
    }

    std::printf("telemetry_test: all checks passed\n");
    return 0;
}
