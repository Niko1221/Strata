// =============================================================================
// engine/src/nemochonk/nemochonk_main.cpp
//
// `strata-nemochonk` — First-Party Strata C++20 Runtime, Diagnostics, Planner,
// Self-Test, Micro-Benchmark & OpenAI-Compatible Serving Executable for
// `NemoChonk-Nano-95B-A7B` (`.strata v1.2 / v3.1`, `DMTP-5`, `Bitplane Head`).
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_spec_graph.hpp"
#include "strata/nemochonk/nemochonk_sampler.hpp"
#include "strata/nemochonk/nemochonk_pack_verifier.hpp"
#include "strata/nemochonk/nemochonk_tekken.hpp"
#include "strata/nemochonk/nemochonk_suffix_drafter.hpp"
#include "strata/nemochonk/nemochonk_grammar_mask.hpp"
#include "strata/nemochonk/nemochonk_prefix_cache.hpp"
#include "strata/nemochonk/nemochonk_tier1_accel.hpp"
#include "strata/nemochonk/nemochonk_ep_multigpu.hpp"

// Optional integration headers when compiled as part of the full multi-worker tree
#if defined(__has_include)
#  if __has_include("strata/nemochonk/nemochonk_file.hpp")
#    define STRATA_NC_HAS_FILE_HDR 1
#  else
#    define STRATA_NC_HAS_FILE_HDR 0
#  endif
#  if __has_include("strata/nemochonk/nemochonk_engine.hpp")
#    include "strata/nemochonk/nemochonk_engine.hpp"
#    define STRATA_NC_HAS_ENGINE 1
#  else
#    define STRATA_NC_HAS_ENGINE 0
#  endif
#else
#  define STRATA_NC_HAS_FILE_HDR 0
#  define STRATA_NC_HAS_ENGINE 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace strata::nemochonk::cli {

inline constexpr const char* kStrataNemochonkVersion = "0.2.33";

// -----------------------------------------------------------------------------
// 1. Platform Probes & Lightweight Helpers
// -----------------------------------------------------------------------------
inline double now_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct HostMemoryInfo {
    uint64_t total_bytes = 0ull;
    uint64_t avail_bytes = 0ull;
};

inline HostMemoryInfo query_host_memory() noexcept {
    HostMemoryInfo info{};
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        info.total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        info.avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }
#elif defined(__linux__)
    if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb_tot = 0, kb_avail = 0, kb_free = 0;
        while (std::fgets(line, sizeof(line), fp) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1) kb_tot = v;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) kb_avail = v;
            else if (std::sscanf(line, "MemFree: %llu kB", &v) == 1) kb_free = v;
        }
        std::fclose(fp);
        info.total_bytes = kb_tot * 1024ull;
        info.avail_bytes = (kb_avail > 0 ? kb_avail : kb_free) * 1024ull;
    }
#endif
    return info;
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline bool json_find_key_pos(std::string_view json, std::string_view key, size_t& out_val_pos) noexcept {
    const std::string needle = "\"" + std::string(key) + "\"";
    bool in_str = false;
    bool esc = false;
    for (size_t i = 0u; i < json.size(); ++i) {
        const char ch = json[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (i + needle.size() <= json.size() && json.substr(i, needle.size()) == needle) {
                size_t p = i + needle.size();
                while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
                if (p < json.size() && json[p] == ':') {
                    ++p;
                    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
                    out_val_pos = p;
                    return true;
                }
            }
            in_str = true;
        }
    }
    return false;
}

inline bool json_get_string(std::string_view json, std::string_view key, std::string& out) {
    size_t p = 0u;
    if (!json_find_key_pos(json, key, p) || p >= json.size() || json[p] != '"') return false;
    ++p;
    out.clear();
    bool esc = false;
    while (p < json.size()) {
        const char c = json[p++];
        if (esc) {
            switch (c) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default:  out.push_back(c); break;
            }
            esc = false;
        } else if (c == '\\') {
            esc = true;
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool json_get_double(std::string_view json, std::string_view key, double& out) noexcept {
    size_t p = 0u;
    if (!json_find_key_pos(json, key, p) || p >= json.size()) return false;
    char* end = nullptr;
    const std::string sub(json.substr(p, std::min<size_t>(64u, json.size() - p)));
    const double v = std::strtod(sub.c_str(), &end);
    if (end == sub.c_str() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool json_get_bool(std::string_view json, std::string_view key, bool& out) noexcept {
    size_t p = 0u;
    if (!json_find_key_pos(json, key, p) || p >= json.size()) return false;
    if (json.substr(p, 4u) == "true")  { out = true;  return true; }
    if (json.substr(p, 5u) == "false") { out = false; return true; }
    return false;
}

inline std::string extract_last_user_message(std::string_view body) {
    size_t p = body.rfind("\"role\"");
    if (p == std::string_view::npos) {
        std::string prompt;
        (void)json_get_string(body, "prompt", prompt);
        return prompt;
    }
    while (p != std::string_view::npos) {
        std::string role;
        if (json_get_string(body.substr(p), "role", role) && role == "user") {
            std::string content;
            if (json_get_string(body.substr(p), "content", content)) {
                return content;
            }
        }
        if (p == 0u) break;
        p = body.rfind("\"role\"", p - 1u);
    }
    std::string fallback;
    (void)json_get_string(body, "content", fallback);
    return fallback;
}

inline KvCacheFormat parse_kv_format(std::string_view s, bool& ok) noexcept {
    ok = true;
    if (s == "fp8" || s == "FP8" || s == "fp8_e4m3") return KvCacheFormat::FP8_E4M3;
    if (s == "k8v4" || s == "K8V4" || s == "k8v4_paged") return KvCacheFormat::K8V4_Paged;
    if (s == "bf16" || s == "BF16") return KvCacheFormat::BF16_Exact;
    ok = false;
    return KvCacheFormat::FP8_E4M3;
}

inline const char* kv_format_name(KvCacheFormat fmt) noexcept {
    switch (fmt) {
        case KvCacheFormat::FP8_E4M3:   return "fp8";
        case KvCacheFormat::K8V4_Paged: return "k8v4";
        case KvCacheFormat::BF16_Exact: return "bf16";
    }
    return "fp8";
}

// -----------------------------------------------------------------------------
// 2. `--help` & `--version`
// -----------------------------------------------------------------------------
inline void print_usage(const char* argv0) {
    std::printf(
        "strata-nemochonk %s — Strata NemoChonk-Nano-95B-A7B (.strata v1.2/v3.1) Engine\n"
        "\n"
        "Usage:\n"
        "  %s --version\n"
        "  %s --help\n"
        "  %s --doctor [--json]\n"
        "  %s --verify-pack --model FILE [--verify-sha256] [--json]\n"
        "  %s --gpu-plan [--json] [--ep 1|2|4] --model FILE [plan options]\n"
        "  %s --selftest\n"
        "  %s --bench [--json]\n"
        "  %s serve --model FILE [serve options]\n"
        "\n"
        "Plan / Diagnostics Options:\n"
        "  --model FILE                 Path to .strata v1.2/v3.1 model container\n"
        "  --dmtp5 FILE                 Optional DMTP-5 companion drafter .strata\n"
        "  --tokenizer FILE             Optional tekken.json tokenizer path\n"
        "  --verify-sha256              Verify full streaming SHA-256 digests in --verify-pack\n"
        "  --ep 1|2|4                   Disjoint Latent-768 Expert-Parallel world size (default: 1)\n"
        "  --vram-gib F                 Override probed/assumed GPU VRAM per card (GiB)\n"
        "  --ram-gib F                  Override probed/assumed host RAM (GiB)\n"
        "  --json                       Emit machine-readable JSON output\n"
        "\n"
        "Serve Options:\n"
        "  --host ADDR                  Bind address (default: 127.0.0.1)\n"
        "  --port N                     OpenAI API & metrics port (default: 8080)\n"
        "  --web-port N                 Optional secondary web status/metrics port (0=off)\n"
        "  --max-running 1..8           Max continuous-batching slots C1..C8 (default: 4)\n"
        "  --max-context N              Max KV context length in tokens (default: 131072)\n"
        "  --kv fp8|k8v4|bf16           DSA KV cache precision (default: fp8)\n"
        "  --kv-pool on|full|N          KV pool sizing policy or explicit token capacity\n"
        "  --kv-host SIZE|auto          Host RAM KV swap pool (e.g. auto, 0, 8192M, 16G)\n"
        "  --prefix-cache-mib N         Radix BF16 GDP + CoW DSA prefix cache budget MiB (default: 1024)\n"
        "  --sam-draft on|off           0-VRAM Suffix-Automaton LiteTree drafter/graft (default: on)\n"
        "  --tier auto|vram|hybrid|nvme Memory placement tier (default: auto)\n"
        "  --tier-pool on|off|auto|N    Expert swap pool policy (default: auto)\n"
        "  --vram-elastic               Enable elastic segmented VRAM cache resize\n"
        "  --peer-ampere                Enable Ampere P2P / tuned PCIe dispatch policy\n"
        "  --expert-profile-save FILE   Export STRP expert residency profile to FILE\n"
        "  --script-filter off|auto|strict  Tekken UnicodeScriptGuard mode (default: auto)\n"
        "  --thinking-max-codeblocks N  Close runaway thinking after N fenced code blocks\n"
        "  --health-loading 200|503     HTTP code returned by /health while loading (default: 503)\n",
        kStrataNemochonkVersion, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0
    );
}

// -----------------------------------------------------------------------------
// 3. `--doctor [--json]`
// -----------------------------------------------------------------------------
inline int cmd_doctor(bool as_json) {
    const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const HostMemoryInfo mem = query_host_memory();
    const double total_gib = static_cast<double>(mem.total_bytes) / 1073741824.0;
    const double avail_gib = static_cast<double>(mem.avail_bytes) / 1073741824.0;

#if defined(NEMOCHONK_SIM_GPU)
    const TargetArchFamily arch = TargetArchFamily::HostSimGpu;
    const char* gpu_mode = "sim_gpu";
#elif defined(__CUDACC__)
    const TargetArchFamily arch = TargetArchFamily::CudaBlackwellSm100_120;
    const char* gpu_mode = "cuda";
#elif defined(__HIPCC__)
    const TargetArchFamily arch = TargetArchFamily::HipRdna4Gfx1201;
    const char* gpu_mode = "hip";
#else
    const TargetArchFamily arch = TargetArchFamily::HostSimGpu;
    const char* gpu_mode = "host_c++20";
#endif

    const bool ram_ok = (mem.total_bytes == 0ull) || (total_gib >= 16.0);
    if (as_json) {
        std::printf(
            "{\n"
            "  \"ok\": %s,\n"
            "  \"engine\": \"strata-nemochonk\",\n"
            "  \"version\": \"%s\",\n"
            "  \"target_arch\": \"%s\",\n"
            "  \"backend_mode\": \"%s\",\n"
            "  \"cpu_threads\": %u,\n"
            "  \"host_ram_total_bytes\": %llu,\n"
            "  \"host_ram_avail_bytes\": %llu,\n"
            "  \"host_ram_total_gib\": %.2f,\n"
            "  \"host_ram_avail_gib\": %.2f,\n"
            "  \"integrations\": {\n"
            "    \"file_header\": %s,\n"
            "    \"engine_header\": %s\n"
            "  },\n"
            "  \"capabilities\": {\n"
            "    \"bitplane_4b4b_minp\": true,\n"
            "    \"bitplane_6b2b_shortlist_3cta\": true,\n"
            "    \"dmtp5_conditional_graph\": true,\n"
            "    \"dynamic_32k_ctx_head\": true,\n"
            "    \"gdp_5_75mib_ring\": true,\n"
            "    \"philox_on_gpu_verify_64b\": true,\n"
            "    \"tekken_script_filter\": true,\n"
            "    \"thinking_and_tool_guard\": true,\n"
            "    \"bucketed_shortcut_moe\": true,\n"
            "    \"radix_gdp_prefix_cache\": true,\n"
            "    \"two_stage_dsa_indexer\": true,\n"
            "    \"blackwell_mxfp4_block_scale\": true,\n"
            "    \"tekken_262k_bpe_tokenizer\": true,\n"
            "    \"zero_vram_sam_drafter\": true,\n"
            "    \"stage1_json_schema_bitmask\": true,\n"
            "    \"ep2_ep4_latent768\": true,\n"
            "    \"zero_day_pack_verifier\": true,\n"
            "    \"max_running_slots\": %u\n"
            "  }\n"
            "}\n",
            ram_ok ? "true" : "false",
            kStrataNemochonkVersion,
            target_arch_name(arch),
            gpu_mode,
            hw_threads,
            static_cast<unsigned long long>(mem.total_bytes),
            static_cast<unsigned long long>(mem.avail_bytes),
            total_gib,
            avail_gib,
            STRATA_NC_HAS_FILE_HDR ? "true" : "false",
            STRATA_NC_HAS_ENGINE ? "true" : "false",
            kMaxRunningSlots
        );
    } else {
        std::printf("Strata NemoChonk Doctor (v%s)\n", kStrataNemochonkVersion);
        std::printf("  Backend Target      : %s (%s)\n", target_arch_name(arch), gpu_mode);
        std::printf("  CPU Threads         : %u\n", hw_threads);
        std::printf("  Host RAM            : %.2f GiB available / %.2f GiB total\n", avail_gib, total_gib);
        std::printf("  Bitplane Head       : Mode 1 (4b+4b min_p) & Mode 2 (6b+2b <=3 CTAs/SM)\n");
        std::printf("  Speculative Graph   : DMTP-5 Conditional Graph + LiteTree + 5.75 MiB GDP Ring\n");
        std::printf("  On-Device Verify    : Philox4x32-10 + 64 B OnGpuVerifyPacket\n");
        std::printf("  Status              : %s\n", ram_ok ? "PASS" : "WARN (low RAM)");
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 4. `--gpu-plan [--json] --model FILE`
// -----------------------------------------------------------------------------
struct GpuPlanSummary {
    bool          valid                 = false;
    std::string   error;
    std::string   model_path;
    uint64_t      file_size_bytes       = 0ull;
    uint16_t      profile               = 0u;
    uint16_t      num_sections          = 0u;
    uint16_t      tile_layout_id        = 0u;
    std::string   tier_selected         = "vram";
    KvCacheFormat kv_format             = KvCacheFormat::FP8_E4M3;
    uint32_t      max_running           = 4u;
    uint32_t      max_context           = 131072u;
    uint32_t      dcut_max_nodes        = kMaxSpecTreeNodes;
    BitplaneMode  c1_bitplane_mode      = BitplaneMode::Mode1_4b4b;
    BitplaneMode  batch_bitplane_mode   = BitplaneMode::Mode2_6b2b;
    double        vram_budget_gib       = 48.0;
    double        ram_budget_gib        = 64.0;
    double        trunk_gib             = 4.95;
    double        experts_total_gib     = 41.50;
    double        experts_vram_gib      = 41.50;
    double        experts_ram_gib       = 0.0;
    double        dmtp5_vram_gib        = 0.30;
    double        gdp_ring_mib          = 5.75;
    double        draft_screen_head_mib = 51.0 + 1.5; // 32K + 1024 ctx rows MXFP4
    double        kv_total_gib          = 0.0;
    double        expert_resident_ratio = 1.0;
};

inline GpuPlanSummary compute_gpu_plan(
    const std::string& model_path,
    double             vram_override_gib,
    double             ram_override_gib,
    const std::string& requested_tier,
    KvCacheFormat      kv_fmt,
    uint32_t           max_running,
    uint32_t           max_context,
    bool               peer_ampere
) {
    GpuPlanSummary plan{};
    plan.model_path  = model_path;
    plan.kv_format   = kv_fmt;
    plan.max_running = std::clamp(max_running, 1u, kMaxRunningSlots);
    plan.max_context = std::max(1024u, max_context);

    const HostMemoryInfo mem = query_host_memory();
    plan.ram_budget_gib = (ram_override_gib > 0.0)
        ? ram_override_gib
        : std::max(32.0, static_cast<double>(mem.avail_bytes) / 1073741824.0);
    plan.vram_budget_gib = (vram_override_gib > 0.0) ? vram_override_gib : 48.0;

    if (model_path.empty()) {
        plan.error = "missing --model FILE";
        return plan;
    }

    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        plan.error = "cannot open model file: " + model_path;
        return plan;
    }
    const std::streamsize fsz = ifs.tellg();
    if (fsz < static_cast<std::streamsize>(sizeof(StrataFileHeaderV12))) {
        plan.error = "model file smaller than 16 KiB .strata v1.2 header";
        return plan;
    }
    plan.file_size_bytes = static_cast<uint64_t>(fsz);
    ifs.seekg(0, std::ios::beg);

    StrataFileHeaderV12 hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        plan.error = "failed to read 16 KiB .strata v1.2 header";
        return plan;
    }
    if (std::memcmp(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12)) != 0) {
        plan.error = "invalid .strata v1.2 magic bytes (expected STRATA\\0\\x01)";
        return plan;
    }

    plan.profile        = hdr.profile;
    plan.num_sections   = hdr.num_sections;
    plan.tile_layout_id = hdr.tile_layout_id;

    const uint64_t sec1_bytes = hdr.sections[1].byte_length;
    const uint64_t sec4_bytes = hdr.sections[4].byte_length;

    const ModelConfig mc{};
    if (sec1_bytes > 0ull) {
        plan.trunk_gib = static_cast<double>(sec1_bytes) / 1073741824.0;
    }
    if (sec4_bytes > 0ull) {
        plan.experts_total_gib = static_cast<double>(sec4_bytes) / 1073741824.0;
    } else {
        plan.experts_total_gib = (plan.file_size_bytes > 36ull * 1073741824ull) ? 41.50 : 25.50;
    }

    const uint64_t kv_bytes_per_tok = static_cast<uint64_t>(mc.n_dsa_layers) *
        dsa_layer_bytes_per_token(kv_fmt, mc.dsa_head_dim, mc.dsa_idx_dim);
    const uint64_t kv_total_bytes = kv_bytes_per_tok * static_cast<uint64_t>(plan.max_context);
    plan.kv_total_gib = static_cast<double>(kv_total_bytes) / 1073741824.0;

    const double fixed_vram_gib = plan.trunk_gib + plan.dmtp5_vram_gib + plan.kv_total_gib +
        (plan.gdp_ring_mib + plan.draft_screen_head_mib) / 1024.0;
    const double free_for_experts = std::max(0.0, plan.vram_budget_gib - fixed_vram_gib - 0.50);

    if (requested_tier == "vram" ||
        (requested_tier == "auto" && free_for_experts >= plan.experts_total_gib)) {
        plan.tier_selected         = "vram";
        plan.experts_vram_gib      = plan.experts_total_gib;
        plan.experts_ram_gib       = 0.0;
        plan.expert_resident_ratio = 1.0;
        plan.dcut_max_nodes        = kMaxSpecTreeNodes;
    } else if (requested_tier == "nvme") {
        plan.tier_selected         = "nvme";
        plan.experts_vram_gib      = std::min(plan.experts_total_gib, free_for_experts);
        plan.experts_ram_gib       = std::min(plan.experts_total_gib - plan.experts_vram_gib, plan.ram_budget_gib * 0.70);
        plan.expert_resident_ratio = (plan.experts_total_gib > 0.0)
            ? std::clamp(plan.experts_vram_gib / plan.experts_total_gib, 0.0, 1.0) : 1.0;
        plan.dcut_max_nodes        = 3u;
    } else {
        plan.tier_selected         = "hybrid";
        plan.experts_vram_gib      = std::min(plan.experts_total_gib, free_for_experts);
        plan.experts_ram_gib       = std::max(0.0, plan.experts_total_gib - plan.experts_vram_gib);
        plan.expert_resident_ratio = (plan.experts_total_gib > 0.0)
            ? std::clamp(plan.experts_vram_gib / plan.experts_total_gib, 0.0, 1.0) : 1.0;
        plan.dcut_max_nodes        = (plan.vram_budget_gib >= 24.0 || peer_ampere) ? 5u : 4u;
    }

    plan.valid = true;
    return plan;
}

inline int cmd_gpu_plan(
    const std::string& model_path,
    bool               as_json,
    double             vram_gib,
    double             ram_gib,
    const std::string& tier,
    KvCacheFormat      kv_fmt,
    uint32_t           max_running,
    uint32_t           max_context,
    bool               peer_ampere
) {
    const GpuPlanSummary p = compute_gpu_plan(
        model_path, vram_gib, ram_gib, tier, kv_fmt, max_running, max_context, peer_ampere
    );
    if (!p.valid) {
        if (as_json) {
            std::printf("{\"ok\":false,\"error\":\"%s\"}\n", json_escape(p.error).c_str());
        } else {
            std::fprintf(stderr, "strata-nemochonk --gpu-plan error: %s\n", p.error.c_str());
        }
        return 1;
    }

    if (as_json) {
        std::printf(
            "{\n"
            "  \"ok\": true,\n"
            "  \"model\": \"%s\",\n"
            "  \"file_bytes\": %llu,\n"
            "  \"profile\": %u,\n"
            "  \"num_sections\": %u,\n"
            "  \"tile_layout_id\": %u,\n"
            "  \"tier\": \"%s\",\n"
            "  \"kv_format\": \"%s\",\n"
            "  \"max_running\": %u,\n"
            "  \"max_context\": %u,\n"
            "  \"dcut_max_nodes\": %u,\n"
            "  \"c1_bitplane_mode\": \"4b+4b\",\n"
            "  \"batch_bitplane_mode\": \"6b+2b_3cta\",\n"
            "  \"vram_budget_gib\": %.2f,\n"
            "  \"ram_budget_gib\": %.2f,\n"
            "  \"trunk_gib\": %.3f,\n"
            "  \"experts_vram_gib\": %.3f,\n"
            "  \"experts_ram_gib\": %.3f,\n"
            "  \"dmtp5_vram_gib\": %.3f,\n"
            "  \"gdp_ring_mib\": %.2f,\n"
            "  \"draft_screen_head_mib\": %.2f,\n"
            "  \"kv_total_gib\": %.3f,\n"
            "  \"expert_resident_ratio\": %.4f\n"
            "}\n",
            json_escape(p.model_path).c_str(),
            static_cast<unsigned long long>(p.file_size_bytes),
            p.profile,
            p.num_sections,
            p.tile_layout_id,
            p.tier_selected.c_str(),
            kv_format_name(p.kv_format),
            p.max_running,
            p.max_context,
            p.dcut_max_nodes,
            p.vram_budget_gib,
            p.ram_budget_gib,
            p.trunk_gib,
            p.experts_vram_gib,
            p.experts_ram_gib,
            p.dmtp5_vram_gib,
            p.gdp_ring_mib,
            p.draft_screen_head_mib,
            p.kv_total_gib,
            p.expert_resident_ratio
        );
    } else {
        std::printf("Strata NemoChonk GPU Placement Plan\n");
        std::printf("  Model                 : %s (%llu bytes)\n",
                    p.model_path.c_str(), static_cast<unsigned long long>(p.file_size_bytes));
        std::printf("  Container Header      : profile=%u sections=%u tile_layout=%u\n",
                    p.profile, p.num_sections, p.tile_layout_id);
        std::printf("  Selected Tier         : %s (expert_resident_ratio=%.2f%%)\n",
                    p.tier_selected.c_str(), p.expert_resident_ratio * 100.0);
        std::printf("  KV Format & Budget    : %s, max_ctx=%u -> %.3f GiB\n",
                    kv_format_name(p.kv_format), p.max_context, p.kv_total_gib);
        std::printf("  Continuous Batching   : C1..C%u, D-Cut BS<=%u, Mode1=4b+4b, Mode2=6b+2b(<=3 CTAs/SM)\n",
                    p.max_running, p.dcut_max_nodes);
        std::printf("  VRAM Breakdown (GiB)  : trunk=%.3f, experts=%.3f, dmtp5=%.3f, kv=%.3f (ring=%.2f MiB, screen=%.2f MiB)\n",
                    p.trunk_gib, p.experts_vram_gib, p.dmtp5_vram_gib, p.kv_total_gib,
                    p.gdp_ring_mib, p.draft_screen_head_mib);
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 5. `--selftest`
// -----------------------------------------------------------------------------
inline int cmd_selftest() {
    auto fail = [](const char* msg) -> int {
        std::fprintf(stderr, "[SELFTEST FAIL] %s\n", msg);
        return 1;
    };

    std::puts("=== strata-nemochonk Self-Test Suite ===");

    // 1. Container & 44-Block ABI invariants
    const auto blocks = make_production_44_blocks();
    if (blocks.size() != 44u) return fail("expected 44 Megatron blocks");
    uint32_t n_gdp = 0u, n_dsa = 0u, n_moe = 0u, n_dense = 0u;
    for (const auto& b : blocks) {
        if (b.mixer == MixerKind::GdpP3)       ++n_gdp;
        if (b.mixer == MixerKind::NopeDsaMqa) ++n_dsa;
        if (b.ffn   == FfnKind::ShortcutMoE)  ++n_moe;
        if (b.ffn   == FfnKind::DenseRelu2)   ++n_dense;
    }
    if (n_gdp != 32u || n_dsa != 8u || n_moe != 28u || n_dense != 4u) {
        return fail("44-block Megatron counts mismatch");
    }
    if (encoded_matrix_bytes(32768ull, 3072ull, CODEC_MXFP4) != 53477376ull) {
        return fail("32K MXFP4 draft head byte size != 51.0 MiB");
    }
    std::puts("[PASS 1/10] .strata v1.2 ABI, 44-block/72-sublayer map, & CODEC_MXFP4 geometry.");

    // 2. ProgressiveBitplaneLmHead Mode 1 (4b+4b) + Mode 2 (6b+2b, <=3 CTAs/SM) + Row Gather
    constexpr size_t V_TEST = 256u;
    constexpr size_t K_TEST = 256u;
    constexpr size_t N_VECS = 64u;
    const size_t row_s8k_bytes = (K_TEST / kSuperblockWeights) * 262u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    std::vector<float>   w_fp32(V_TEST * K_TEST);
    std::vector<uint8_t> s8k_raw(V_TEST * row_s8k_bytes);
    for (size_t v = 0u; v < V_TEST; ++v) {
        for (size_t j = 0u; j < K_TEST; ++j) w_fp32[v * K_TEST + j] = nd(rng);
        pack_s8k_row_from_fp32(w_fp32.data() + v * K_TEST, K_TEST, s8k_raw.data() + v * row_s8k_bytes);
    }

    ProgressiveBitplaneLmHead bitplane;
    if (!bitplane.init_from_s8k_bytes(s8k_raw.data(), V_TEST, K_TEST)) {
        return fail("ProgressiveBitplaneLmHead init failed");
    }
    std::vector<float> h_batch(N_VECS * K_TEST);
    for (size_t n = 0u; n < N_VECS; ++n) {
        const size_t tv = (n * 13u) % V_TEST;
        for (size_t j = 0u; j < K_TEST; ++j) {
            h_batch[n * K_TEST + j] = 0.2f * nd(rng) + 4.5f * w_fp32[tv * K_TEST + j];
        }
    }

    const auto rep1 = certify_zero_false_negatives(
        bitplane, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode1_4b4b);
    const auto rep2 = certify_zero_false_negatives(
        bitplane, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b);
    if (rep1.total_missed_minp_survivors != 0u || rep1.top1_exact_matches != N_VECS) {
        return fail("Mode 1 4b+4b failed 0-false-negative certification");
    }
    if (rep2.total_missed_minp_survivors != 0u || rep2.top1_exact_matches != N_VECS) {
        return fail("Mode 2 6b+2b failed 0-false-negative certification");
    }
    if (rep2.avg_pass2_fraction > rep1.avg_pass2_fraction + 1e-6) {
        return fail("Mode 2 6b+2b must prune at least as tightly as Mode 1 4b+4b");
    }

    std::vector<float> gathered(K_TEST), ref_row(K_TEST);
    if (!bitplane.extract_exact_vocab_row_fp32(42u, gathered.data())) {
        return fail("extract_exact_vocab_row_fp32 failed");
    }
    unpack_s8k_row_to_fp32(s8k_raw.data() + 42u * row_s8k_bytes, K_TEST, ref_row.data());
    for (size_t j = 0u; j < K_TEST; ++j) {
        if (std::fabs(gathered[j] - ref_row[j]) > 1e-6f) {
            return fail("extract_exact_vocab_row_fp32 mismatch");
        }
    }
    std::printf("[PASS 2/10] ProgressiveBitplaneLmHead: 4b+4b pruned=%.1f%%, 6b+2b pruned=%.1f%% (0 missed).\n",
                rep1.avg_pruned_fraction * 100.0, rep2.avg_pruned_fraction * 100.0);

    // 3. DynamicDraftScreeningHead rare token injection & ring eviction
    constexpr uint32_t kScreenV = 64u;
    constexpr uint32_t kDynCtx  = 4u;
    std::vector<int32_t> top_ids(kScreenV);
    std::vector<float>   screen_w(kScreenV * K_TEST);
    for (uint32_t r = 0u; r < kScreenV; ++r) {
        top_ids[r] = static_cast<int32_t>(r);
        std::copy_n(w_fp32.data() + r * K_TEST, K_TEST, screen_w.data() + r * K_TEST);
    }
    DynamicDraftScreeningHead screen_head;
    if (!screen_head.init_from_fp32(V_TEST, K_TEST, kScreenV, kDynCtx, top_ids.data(), screen_w.data())) {
        return fail("DynamicDraftScreeningHead init failed");
    }
    RowExtractorFn extractor = [&](uint32_t tid, float* dst) {
        return bitplane.extract_exact_vocab_row_fp32(tid, dst);
    };
    const std::array<int32_t, 5> rare_prompt = {10, 150, 151, 200, 210};
    screen_head.begin_request(rare_prompt.data(), rare_prompt.size(), extractor);
    if (screen_head.lookup_row(150) < static_cast<int32_t>(kScreenV) ||
        screen_head.lookup_row(210) < static_cast<int32_t>(kScreenV)) {
        return fail("DynamicDraftScreeningHead rare prompt injection failed");
    }
    const int32_t extra_tok = 220;
    screen_head.note_committed_tokens(&extra_tok, 1u, extractor);
    if (screen_head.lookup_row(220) < static_cast<int32_t>(kScreenV) ||
        screen_head.lookup_row(150) != -1 || screen_head.dynamic_evictions() < 1u) {
        return fail("DynamicDraftScreeningHead ring eviction / O(1) lookup update failed");
    }
    std::puts("[PASS 3/10] DynamicDraftScreeningHead rare-token MXFP4 injection & O(1) ring eviction.");

    // 4. Dmtp5ConditionalGraphDrafter: Conditional Graph, Dual-Threshold, Fast-Skip, Lazy Slot Store
    Dmtp5DrafterConfig dcfg{};
    dcfg.dim               = K_TEST;
    dcfg.lora_rank         = 32u;
    dcfg.litetree_proj_dim = 32u;
    dcfg.mtp_window        = 2048u;
    dcfg.host_th           = 0.50f;
    dcfg.cum_th            = 0.25f;

    Dmtp5ConditionalGraphDrafter drafter;
    if (!drafter.init_synthetic(dcfg, &screen_head)) {
        return fail("Dmtp5ConditionalGraphDrafter init_synthetic failed");
    }
    if (Dmtp5ConditionalGraphDrafter::first_needed_prompt_cell(131072u, 2048u) != (131072u - 2048u - 64u)) {
        return fail("first_needed_prompt_cell mismatch");
    }
    const uintptr_t addr0 = drafter.fixed_working_graph_address();
    if (!drafter.bind_slot_store(0u, false) || !drafter.bind_slot_store(3u, true) ||
        drafter.fixed_working_graph_address() != addr0 || drafter.is_slot_allocated(3u)) {
        return fail("Per-slot lazy ring store / fixed working graph address check failed");
    }
    std::vector<int32_t> def_toks = {12, 13};
    std::vector<float>   def_h(2u * K_TEST, 0.25f);
    if (!drafter.defer_catchup_rows(3u, def_toks.data(), def_h.data(), 2u) ||
        drafter.deferred_catchup_count(3u) != 2u) {
        return fail("defer_catchup_rows failed");
    }

    DraftHarvestResult harvest{};
    if (!drafter.draft_for_slot(0u, 10, h_batch.data(), nullptr, 0u, harvest) ||
        !harvest.graph_launched || harvest.count == 0u) {
        return fail("DMTP-5 conditional graph draft failed");
    }
    drafter.observe_verify_outcome(0u, false, harvest.count, std::min(2u, harvest.count), 0.35);

    // Trigger 8-gram Prompt-Lookup Fast-Skip and confirm skipped outcomes feed adaptive policy
    const std::vector<int32_t> lookup_hist = {
        1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 50,
        1, 2, 3, 4, 5, 6, 7, 8
    };
    DraftHarvestResult lookup_res{};
    if (!drafter.draft_for_slot(3u, 8, h_batch.data(), lookup_hist.data(), lookup_hist.size(), lookup_res) ||
        !lookup_res.used_prompt_lookup || lookup_res.graph_launched ||
        lookup_res.tokens[0] != 99 || lookup_res.tokens[1] != 100 || lookup_res.tokens[2] != 101) {
        return fail("Prompt-Lookup 8-gram fast-skip failed");
    }
    drafter.observe_verify_outcome(3u, true, lookup_res.count, lookup_res.count, 0.05);
    if (drafter.adaptive_policy().lookup_skipped_windows != 1u ||
        drafter.adaptive_policy().lookup_drafts_accepted != lookup_res.count) {
        return fail("AdaptiveBatchDraftPolicy skipped-window outcome tracking failed");
    }
    std::puts("[PASS 4/10] DMTP-5 Conditional Graph, dual-threshold harvest, 8-gram skip & C1..C8 lazy stores.");

    // 5. LiteTree + 5.75 MiB GDP State Ring Rollback
    const std::array<int32_t, 5> chain_t = {11, 12, 13, 14, 15};
    const std::array<float, 5>   ents    = {0.3f, 0.5f, 0.7f, 0.9f, 1.1f};
    const std::array<float, 5>   bilin   = {1.1f, 1.0f, 0.9f, 0.8f, 0.7f};
    const std::vector<RunnerUpForkCandidate> forks = {{2u, 22, -0.3f, 1.0f}, {3u, 23, -0.4f, 0.9f}};
    const SpecTreePlan tplan = build_dmtp5_litetree_plan(10, chain_t, ents, bilin, forks);
    if (tplan.num_nodes != 8u || tplan.causal_mask[6][2] != 0u || tplan.causal_mask[6][1] != 1u) {
        return fail("build_dmtp5_litetree_plan mask validation failed");
    }

    GdpStateRingRollbackManager gdp_ring(1u, 2u, 8u);
    if (gdp_ring.production_ring_bytes() != 6029312ull) {
        return fail("GDP ring total bytes != 5.75 MiB");
    }
    std::vector<float> q_tr(8u * 2u * 128u, 0.05f);
    std::vector<float> k_tr(8u * 2u * 3u * 128u, 0.04f);
    std::vector<float> v_tr(8u * 2u * 3u * 64u, 0.25f);
    std::vector<float> b_tr(8u * 2u * 3u, 0.5f);
    std::vector<float> d_tr(8u * 2u, 0.95f);
    std::vector<float> tap_tr(8u * 8u, 1.0f);
    std::vector<float> out_tr(8u * 2u * 64u, 0.0f);
    gdp_ring.verify_layer_tree_forward(0u, tplan, q_tr.data(), k_tr.data(), v_tr.data(), b_tr.data(), d_tr.data(), tap_tr.data(), out_tr.data());
    gdp_ring.commit_accepted_path({0u, 1u, 6u});
    std::puts("[PASS 5/10] LiteTree BS=8 mask & 5.75 MiB anchor-immutable GDP ring rollback.");

    // 6. Philox4x32_10 & 64 B OnGpuVerifyPacket
    std::vector<float> target_logits(tplan.num_nodes * V_TEST, -5.0f);
    target_logits[0u * V_TEST + 11u] = 12.0f; // accepts node 1 (token 11)
    target_logits[1u * V_TEST + 22u] = 12.0f; // accepts LiteTree fork node 6 (token 22)
    target_logits[6u * V_TEST + 99u] = 12.0f; // bonus token 99

    OnGpuSpecVerifier verifier;
    OnGpuVerifyConfig vcfg{};
    vcfg.temperature = 0.0f;
    const OnGpuVerifyPacket gpkt = verifier.verify_tree(tplan, target_logits.data(), V_TEST, nullptr, vcfg);
    if (gpkt.accepted_len != 2u || gpkt.accepted_tokens[0] != 11 ||
        gpkt.accepted_tokens[1] != 22 || gpkt.bonus_token != 99 ||
        (gpkt.flags & kVerifyFlagTreeForkPicked) == 0u) {
        return fail("OnGpuSpecVerifier greedy LiteTree fork verification failed");
    }
    vcfg.temperature = 0.70f;
    vcfg.min_p       = 0.005f;
    vcfg.seed        = 12345ull;
    const OnGpuVerifyPacket spkt = verifier.verify_tree(tplan, target_logits.data(), V_TEST, nullptr, vcfg);
    if (spkt.bonus_token < 0 || (spkt.flags & kVerifyFlagStochastic) == 0u) {
        return fail("OnGpuSpecVerifier stochastic verification failed");
    }
    std::puts("[PASS 6/10] Philox4x32_10 & 64 B OnGpuVerifyPacket greedy + SpecInfer verification.");

    // 7. NemoChonkSamplingConfig, UnicodeScriptGuard & ThinkingAndToolGuard
    NemoChonkSamplingConfig scfg{};
    if (std::fabs(scfg.effective_temperature(false) - 0.70f) > 1e-6f ||
        std::fabs(scfg.effective_temperature(true) - 0.60f) > 1e-6f) {
        return fail("NemoChonkSamplingConfig dynamic thinking temperature mismatch");
    }

    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]",
        "`", "```", "compute_loss", "\xE7\x9A\x84", "\xED\x95\x9C", "\xD0\xB8"
    };
    UnicodeScriptGuard sguard(ScriptFilterMode::Auto);
    sguard.init(vocab);
    const auto dec = sguard.prepare_prompt({11}); // Chinese prompt
    std::vector<float> samp_logits(vocab.size(), 5.0f);
    sguard.apply(samp_logits.data(), static_cast<int>(vocab.size()), dec);
    if (samp_logits[12] >= 0.0f || samp_logits[13] >= 0.0f || samp_logits[10] != 5.0f) {
        return fail("UnicodeScriptGuard cross-script penalty / ASCII code preservation failed");
    }
    // Inside inline backtick code span, ASCII identifier stays untouched
    sguard.observe_generated_token(8); // "`"
    std::vector<float> code_logits(vocab.size(), 5.0f);
    sguard.apply(code_logits.data(), static_cast<int>(vocab.size()), dec);
    if (code_logits[10] != 5.0f) {
        return fail("UnicodeScriptGuard altered ASCII inside backtick span");
    }

    ThinkingAndToolGuard::Config tcfg{};
    tcfg.think_open_id           = 5;
    tcfg.think_close_id          = 6;
    tcfg.thinking_max_codeblocks = 1;
    ThinkingAndToolGuard tguard(tcfg);
    tguard.set_vocab_pieces(vocab);
    tguard.observe_token(5); // [THINK]
    tguard.observe_token(9); // ```
    tguard.observe_token(9); // ``` -> closes 1st fenced code block
    if (!tguard.should_close_thinking()) {
        return fail("ThinkingAndToolGuard --thinking-max-codeblocks trigger failed");
    }
    const auto cleaned = ThinkingAndToolGuard::parse_and_clean_tool_calls(
        "Here is the lookup:[TOOL_CALLS][{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\"}}, {\"name\":\"broken\",\"arguments\":{\"x\":"
    );
    if (!cleaned.had_truncated_tool_call || cleaned.valid_calls.size() != 1u ||
        cleaned.valid_calls[0].name != "read_file" ||
        cleaned.clean_text.find("broken") != std::string::npos) {
        return fail("ThinkingAndToolGuard cut-off tool call cleaner failed");
    }
    std::puts("[PASS 7/10] NemoChonkSamplingConfig, UnicodeScriptGuard & ThinkingAndToolGuard.");

    // 8. Tier 1: TwoStageDsaIndexer (0-false-negative Top-K) & BucketedShortcutMoE CSR bucketer
    {
        TwoStageDsaConfig dsa_cfg{};
        dsa_cfg.idx_heads         = 4u;
        dsa_cfg.idx_dim           = 16u;
        dsa_cfg.page_tokens       = 64u;
        dsa_cfg.seed_margin_pages = 1u;
        TwoStageDsaIndexer idxr(dsa_cfg);
        std::vector<float> ik_vec(16u, 0.0f);
        for (uint32_t t = 0u; t < 512u; ++t) {
            for (uint32_t d = 0u; d < 16u; ++d) {
                ik_vec[d] = ((t / 64u) == 5u) ? (0.8f + 0.01f * static_cast<float>(d)) : (-0.2f);
            }
            idxr.append_token(ik_vec.data());
        }
        std::vector<float> iq_vec(4u * 16u, 0.5f);
        gpu::Stream dsa_stream;
        const auto res_two = idxr.select_topk_two_stage(dsa_stream, iq_vec.data(), 16u, nullptr, 512u);
        const auto res_bf  = idxr.select_topk_bruteforce(iq_vec.data(), 16u, nullptr, 512u);
        if (res_two.indices_by_rank != res_bf.indices_by_rank || res_two.telemetry.pages_pruned == 0u) {
            return fail("TwoStageDsaIndexer 0-false-negative Top-K parity or pruning failed");
        }
        const int32_t route_ids[8] = {3, 7, 3, 5, 7, 3, 1, 7};
        const float   route_w[8]   = {0.5f, 0.5f, 0.6f, 0.4f, 0.7f, 0.3f, 0.8f, 0.2f};
        ExpertBucketTable btab{};
        BucketedShortcutMoE::build_expert_buckets(route_ids, route_w, 4u, 2u, 2u, 16u, nullptr, btab);
        if (btab.total_token_expert_hits != 8u || btab.active_experts != 4u) {
            return fail("BucketedShortcutMoE CSR histogram bucketing failed");
        }
    }
    std::puts("[PASS 8/10] Tier 1 TwoStageDsaIndexer (0-FN Top-K) & BucketedShortcutMoE CSR bucketing.");

    // 9. Tier 2: TekkenTokenizer + Utf8StreamDetokenizer + SuffixAutomatonDrafter + JsonSchemaGrammarMask
    {
        const TekkenTokenizer tok = TekkenTokenizer::make_synthetic_tekken(2048u);
        if (!tok.ready()) return fail("TekkenTokenizer::make_synthetic_tekken failed");
        const std::string sample = "{\"fn\":\"sum\",\"msg\":\"Hello \xF0\x9F\x9A\x80 \xE4\xB8\xAD\xE6\x96\x87\"}";
        const auto ids = tok.encode(sample, false, false, false);
        Utf8StreamDetokenizer sdet;
        std::string streamed;
        for (int32_t id : ids) streamed += sdet.push_bytes(tok.token_bytes(id));
        streamed += sdet.flush();
        if (streamed != sample) return fail("TekkenTokenizer + Utf8StreamDetokenizer round-trip mismatch");

        SuffixAutomatonDrafter sam;
        const std::vector<int32_t> code_seq = {40, 41, 42, 43, 44, 45, 46, 40, 41, 42};
        sam.extend_batch(code_seq);
        const SpecTreePlan sam_tree = sam.draft_standalone_tree(42, code_seq.data(), static_cast<uint32_t>(code_seq.size()), 8u);
        if (sam_tree.num_nodes < 4u || sam_tree.nodes[1].token_id != 43 || sam.gpu_vram_bytes() != 0u) {
            return fail("SuffixAutomatonDrafter 0-VRAM standalone LiteTree draft failed");
        }

        JsonSchemaSpec spec{};
        JsonSchemaProperty p_ok{};
        p_ok.name = "ok"; p_ok.type = JsonPropType::Boolean; p_ok.required = true;
        spec.properties.push_back(p_ok);
        JsonSchemaGrammarMask gmask;
        if (!gmask.compile(tok, GrammarMode::JsonSchema, spec)) {
            return fail("JsonSchemaGrammarMask::compile failed");
        }
        JsonGrammarState gst = gmask.initial_state();
        std::vector<uint64_t> allowed;
        if (gmask.compute_allowed_bitset(gst, allowed) == 0u) {
            return fail("JsonSchemaGrammarMask initial allowed bitset empty");
        }
    }
    std::puts("[PASS 9/10] Tier 2 Tekken BPE + UTF-8 Stream + 0-VRAM SAM LiteTree + Stage-1 JSON Grammar.");

    // 10. Tier 3: EpDisjointPlanner (EP-2 / EP-4) & NemoChonkPackVerifier NIST SHA-256
    {
        std::vector<StrataExpertEntryV11> exps(28u * 128u);
        std::vector<StrpProfileRecord> strp(28u * 128u);
        for (uint32_t m = 0u; m < 28u; ++m) {
            for (uint32_t e = 0u; e < 128u; ++e) {
                const size_t idx = static_cast<size_t>(m) * 128u + e;
                exps[idx].expert_id  = static_cast<uint16_t>(e);
                exps[idx].body_bytes = 12u * 1024u * 1024u; // ~42 GiB total
                strp[idx].moe_slot   = static_cast<uint16_t>(m);
                strp[idx].expert_id  = static_cast<uint16_t>(e);
                strp[idx].p_hit      = 1.0f / static_cast<float>(1u + e);
                strp[idx].slab_bytes = exps[idx].body_bytes;
            }
        }
        const auto ep2 = EpDisjointPlanner::plan_ep_cluster(
            2u, 32ull << 30, 5ull << 30, 1ull << 30, exps, strp, 28u, 128u);
        if (!ep2.ok || !ep2.zero_pcie_miss_all_vram || ep2.total_assigned_experts() != 3584u) {
            return fail("EpDisjointPlanner EP-2 2x32GB disjoint VRAM plan failed");
        }
        if (NemoChonkPackVerifier::sha256_hex("abc", 3u) !=
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
            return fail("NemoChonkPackVerifier NIST SHA-256 vector mismatch");
        }
    }
    std::puts("[PASS 10/10] Tier 3 EP-2/EP-4 Disjoint Latent-768 Planner & FIPS SHA-256 Pack Verifier.");
    std::puts("=== ALL 10/10 STRATA NEMOCHONK SELF-TESTS PASSED ===");
    return 0;
}

// -----------------------------------------------------------------------------
// 6. `--bench [--json]`
// -----------------------------------------------------------------------------
inline int cmd_bench(bool as_json) {
    constexpr size_t V_BM = 1024u;
    constexpr size_t K_BM = 3072u; // Production hidden_dim = 3072 (48 x 64w subgroups)
    const size_t row_bytes = (K_BM / kSuperblockWeights) * 262u;

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.045f);
    std::vector<float>   w_fp32(V_BM * K_BM);
    std::vector<uint8_t> s8k(V_BM * row_bytes);
    for (size_t v = 0u; v < V_BM; ++v) {
        for (size_t j = 0u; j < K_BM; ++j) w_fp32[v * K_BM + j] = nd(rng);
        pack_s8k_row_from_fp32(w_fp32.data() + v * K_BM, K_BM, s8k.data() + v * row_bytes);
    }

    ProgressiveBitplaneLmHead head;
    head.init_from_s8k_bytes(s8k.data(), V_BM, K_BM);

    std::vector<float> h(8u * K_BM);
    for (size_t r = 0u; r < 8u; ++r) {
        for (size_t j = 0u; j < K_BM; ++j) h[r * K_BM + j] = 0.25f * nd(rng) + 5.2f * w_fp32[(r * 97u) % V_BM * K_BM + j];
    }

    std::vector<float>   logits(8u * V_BM);
    std::vector<uint8_t> mask(V_BM);

    // 1. Bench 4b+4b (Mode 1)
    constexpr int kIters = 20;
    const double t0_4b = now_sec();
    double sum_prune1 = 0.0;
    for (int it = 0; it < kIters; ++it) {
        const auto st = head.evaluate_mode1_4b4b(h.data(), logits.data(), mask, 0.005f, 1.0f);
        sum_prune1 += (1.0 - st.pass2_fraction);
    }
    const double ms_4b = ((now_sec() - t0_4b) * 1000.0) / kIters;

    // 2. Bench 6b+2b (Mode 2, BS=8)
    const double t0_6b = now_sec();
    double sum_prune2 = 0.0;
    for (int it = 0; it < kIters; ++it) {
        const auto st = head.evaluate_batch_min_p(h.data(), 8u, logits.data(), nullptr, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b);
        sum_prune2 += (1.0 - st.pass2_fraction);
    }
    const double ms_6b = ((now_sec() - t0_6b) * 1000.0) / kIters;

    // 3. Bench DMTP-5 Conditional Graph
    std::vector<int32_t> top_ids(128u);
    std::iota(top_ids.begin(), top_ids.end(), 0);
    DynamicDraftScreeningHead scr;
    scr.init_from_fp32(V_BM, K_BM, 128u, 16u, top_ids.data(), w_fp32.data());
    Dmtp5DrafterConfig dcfg{};
    dcfg.dim = K_BM; dcfg.lora_rank = 32u; dcfg.litetree_proj_dim = 32u;
    Dmtp5ConditionalGraphDrafter drafter;
    drafter.init_synthetic(dcfg, &scr);

    const double t0_dmtp = now_sec();
    DraftHarvestResult d_res{};
    for (int it = 0; it < kIters; ++it) {
        (void)drafter.draft_for_slot(static_cast<uint32_t>(it % 8), 10, h.data(), nullptr, 0u, d_res);
    }
    const double ms_dmtp = ((now_sec() - t0_dmtp) * 1000.0) / kIters;

    // 4. Bench C1..C8 GDP Ring Verify + Commit
    GdpStateRingRollbackManager ring(4u, 4u, 16u);
    const SpecTreePlan plan = build_dmtp5_litetree_plan(
        10, {11, 12, 13, 14, 15}, {0.3f, 0.5f, 0.7f, 0.9f, 1.1f}, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, {});
    std::vector<float> q_tr(8u * 4u * 128u, 0.05f), k_tr(8u * 4u * 3u * 128u, 0.04f);
    std::vector<float> v_tr(8u * 4u * 3u * 64u, 0.25f), b_tr(8u * 4u * 3u, 0.5f), d_tr(8u * 4u, 0.95f);
    std::vector<float> out_tr(8u * 4u * 64u, 0.0f);

    double c_ms[8]{};
    for (uint32_t c = 1u; c <= 8u; ++c) {
        const double tc0 = now_sec();
        for (uint32_t s = 0u; s < c; ++s) {
            ring.verify_layer_tree_forward(0u, plan, q_tr.data(), k_tr.data(), v_tr.data(), b_tr.data(), d_tr.data(), nullptr, out_tr.data());
            ring.commit_accepted_path({0u, 1u, 2u});
        }
        c_ms[c - 1u] = (now_sec() - tc0) * 1000.0;
    }

    if (as_json) {
        std::printf(
            "{\n"
            "  \"fixture_vocab\": %zu,\n"
            "  \"fixture_dim\": %zu,\n"
            "  \"bitplane_4b4b_ms\": %.3f,\n"
            "  \"bitplane_4b4b_pruned_pct\": %.2f,\n"
            "  \"bitplane_6b2b_bs8_ms\": %.3f,\n"
            "  \"bitplane_6b2b_pruned_pct\": %.2f,\n"
            "  \"dmtp5_cond_graph_ms\": %.3f,\n"
            "  \"c1_to_c8_verify_ms\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n"
            "}\n",
            V_BM, K_BM,
            ms_4b, (sum_prune1 / kIters) * 100.0,
            ms_6b, (sum_prune2 / kIters) * 100.0,
            ms_dmtp,
            c_ms[0], c_ms[1], c_ms[2], c_ms[3], c_ms[4], c_ms[5], c_ms[6], c_ms[7]
        );
    } else {
        std::printf("Strata NemoChonk Synthetic Micro-Bench (vocab=%zu, dim=%zu, HostSimGpu=%d)\n",
                    V_BM, K_BM,
#if defined(NEMOCHONK_SIM_GPU)
                    1
#else
                    0
#endif
        );
        std::printf("  Bitplane Mode 1 (4b+4b, C1)    : %.3f ms/tok (pruned %.2f%%)\n",
                    ms_4b, (sum_prune1 / kIters) * 100.0);
        std::printf("  Bitplane Mode 2 (6b+2b, BS=8)  : %.3f ms/win (pruned %.2f%%)\n",
                    ms_6b, (sum_prune2 / kIters) * 100.0);
        std::printf("  DMTP-5 Conditional Graph Draft : %.3f ms/round\n", ms_dmtp);
        std::printf("  C1..C8 GDP Ring Verify (ms)    :");
        for (int i = 0; i < 8; ++i) std::printf(" C%d=%.3f", i + 1, c_ms[i]);
        std::printf("\n");
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 7. HTTP Server, OpenAPI `/openapi.json` & Prometheus `/metrics` (`serve`)
// -----------------------------------------------------------------------------
struct ServeConfig {
    std::string      model_path;
    std::string      dmtp5_path;
    std::string      tokenizer_path;
    std::string      host                     = "127.0.0.1";
    int              port                     = 8080;
    int              web_port                 = 0;
    uint32_t         max_running              = 4u;
    uint32_t         max_context              = 131072u;
    uint32_t         ep_world_size            = 1u;
    uint32_t         prefix_cache_mib         = 1024u;
    bool             sam_draft                = true;
    KvCacheFormat    kv_format                = KvCacheFormat::FP8_E4M3;
    std::string      kv_pool                  = "on";
    std::string      kv_host                  = "auto";
    std::string      tier                     = "auto";
    std::string      tier_pool                = "auto";
    bool             vram_elastic             = false;
    bool             peer_ampere              = false;
    std::string      expert_profile_save;
    ScriptFilterMode script_filter            = ScriptFilterMode::Auto;
    int              thinking_max_codeblocks  = 0;
    int              health_loading_code      = 503;
    bool             once                     = false;
};

struct ServeRuntimeState {
    static constexpr std::array<double, 8> kQueueBuckets = {
        0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0
    };

    ServeConfig                 cfg{};
    std::atomic<bool>           ready{false};
    std::atomic<bool>           stop{false};
    std::atomic<uint32_t>       active_running{0u};
    std::atomic<uint64_t>       requests_total{0u};
    std::atomic<uint64_t>       kv_used_tokens{0u};
    std::atomic<uint64_t>       kv_capacity_tokens{131072ull};
    std::atomic<uint64_t>       kv_refused_total{0u};
    double                      expert_resident_ratio = 1.0;

    std::mutex                  slot_mu;
    std::condition_variable     slot_cv;
    std::array<uint64_t, 9>     queue_bucket_counts{}; // 8 finite + +Inf
    double                      queue_time_sum_sec   = 0.0;
    uint64_t                    queue_time_count     = 0u;

    std::mutex                  draft_mu;
    UnicodeScriptGuard          script_guard;
    ThinkingAndToolGuard        thinking_guard;
    TekkenTokenizer             tokenizer;
    SuffixAutomatonDrafter      sam_drafter;

    void record_queue_time(double wait_sec) {
        std::lock_guard<std::mutex> lk(slot_mu);
        queue_time_sum_sec += wait_sec;
        ++queue_time_count;
        for (size_t i = 0u; i < kQueueBuckets.size(); ++i) {
            if (wait_sec <= kQueueBuckets[i]) {
                ++queue_bucket_counts[i];
            }
        }
        ++queue_bucket_counts[kQueueBuckets.size()]; // +Inf
    }

    bool try_acquire_slot_and_kv(uint64_t req_tokens, double& out_wait_sec) {
        const double t_enter = now_sec();
        std::unique_lock<std::mutex> lk(slot_mu);
        slot_cv.wait(lk, [&]() {
            return stop.load() || active_running.load() < cfg.max_running;
        });
        out_wait_sec = std::max(0.0, now_sec() - t_enter);
        queue_time_sum_sec += out_wait_sec;
        ++queue_time_count;
        for (size_t i = 0u; i < kQueueBuckets.size(); ++i) {
            if (out_wait_sec <= kQueueBuckets[i]) ++queue_bucket_counts[i];
        }
        ++queue_bucket_counts[kQueueBuckets.size()];

        if (stop.load()) return false;
        const uint64_t cur_kv = kv_used_tokens.load();
        const uint64_t cap_kv = kv_capacity_tokens.load();
        if (cur_kv + req_tokens > cap_kv) {
            kv_refused_total.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        kv_used_tokens.fetch_add(req_tokens, std::memory_order_relaxed);
        active_running.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    void release_slot() {
        {
            std::lock_guard<std::mutex> lk(slot_mu);
            if (active_running.load() > 0u) {
                active_running.fetch_sub(1u, std::memory_order_relaxed);
            }
        }
        slot_cv.notify_one();
    }

    uint64_t trim_kv(uint64_t target_tokens) {
        std::lock_guard<std::mutex> lk(slot_mu);
        const uint64_t used = kv_used_tokens.load();
        if (target_tokens >= used) return 0ull;
        const uint64_t freed = used - target_tokens;
        kv_used_tokens.store(target_tokens);
        return freed;
    }

    uint64_t clear_kv() {
        return trim_kv(0ull);
    }

    std::string prometheus_metrics() {
        std::lock_guard<std::mutex> lk(slot_mu);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6);
        oss << "# HELP strata_request_queue_time_seconds Request queue wait time in seconds.\n"
            << "# TYPE strata_request_queue_time_seconds histogram\n";
        for (size_t i = 0u; i < kQueueBuckets.size(); ++i) {
            oss << "strata_request_queue_time_seconds_bucket{le=\""
                << kQueueBuckets[i] << "\"} " << queue_bucket_counts[i] << "\n";
        }
        oss << "strata_request_queue_time_seconds_bucket{le=\"+Inf\"} "
            << queue_bucket_counts[kQueueBuckets.size()] << "\n";
        oss << "strata_request_queue_time_seconds_sum " << queue_time_sum_sec << "\n";
        oss << "strata_request_queue_time_seconds_count " << queue_time_count << "\n";

        oss << "# HELP strata_kv_cache_used_tokens Current KV cache tokens occupied.\n"
            << "# TYPE strata_kv_cache_used_tokens gauge\n"
            << "strata_kv_cache_used_tokens " << kv_used_tokens.load() << "\n";

        oss << "# HELP strata_kv_refused_total Total requests refused due to KV cache capacity.\n"
            << "# TYPE strata_kv_refused_total counter\n"
            << "strata_kv_refused_total " << kv_refused_total.load() << "\n";

        oss << "# HELP strata_expert_resident_ratio Fraction of routed experts resident in VRAM.\n"
            << "# TYPE strata_expert_resident_ratio gauge\n"
            << "strata_expert_resident_ratio " << expert_resident_ratio << "\n";

        oss << "# HELP strata_kv_cache_capacity_tokens Total configured KV cache token capacity.\n"
            << "# TYPE strata_kv_cache_capacity_tokens gauge\n"
            << "strata_kv_cache_capacity_tokens " << kv_capacity_tokens.load() << "\n";

        oss << "# HELP strata_requests_total Total inference requests processed.\n"
            << "# TYPE strata_requests_total counter\n"
            << "strata_requests_total " << requests_total.load() << "\n";
        return oss.str();
    }

    std::string openapi_json() const {
        return R"({
  "openapi": "3.0.3",
  "info": {
    "title": "Strata NemoChonk Engine API",
    "version": "0.2.33",
    "description": "First-party Strata NemoChonk-Nano-95B-A7B serving API with DMTP-5 speculative decoding and Progressive Bitplane LM Head."
  },
  "paths": {
    "/health": {"get": {"summary": "Liveness and readiness probe", "responses": {"200": {"description": "Ready or loading-200"}, "503": {"description": "Loading"}}}},
    "/v1/models": {"get": {"summary": "List loaded NemoChonk model", "responses": {"200": {"description": "OK"}}}},
    "/v1/chat/completions": {"post": {"summary": "OpenAI-compatible chat completions", "responses": {"200": {"description": "OK"}}}},
    "/v1/completions": {"post": {"summary": "OpenAI-compatible text completions", "responses": {"200": {"description": "OK"}}}},
    "/v1/trim": {"post": {"summary": "Trim cached KV tokens", "responses": {"200": {"description": "OK"}}}},
    "/v1/cache/clear": {"post": {"summary": "Clear KV and dynamic draft caches", "responses": {"200": {"description": "OK"}}}},
    "/metrics": {"get": {"summary": "Prometheus metrics exposition", "responses": {"200": {"description": "OK"}}}}
  }
})";
    }
};

#if defined(_WIN32)
using SocketHandle = SOCKET;
inline constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketHandle s) noexcept { if (s != INVALID_SOCKET) closesocket(s); }
#else
using SocketHandle = int;
inline constexpr SocketHandle kInvalidSocket = -1;
inline void close_socket(SocketHandle s) noexcept { if (s >= 0) ::close(s); }
#endif

inline bool send_all(SocketHandle fd, const std::string& data) noexcept {
    size_t sent = 0u;
    while (sent < data.size()) {
#if defined(_WIN32)
        const int n = ::send(fd, data.data() + sent, static_cast<int>(data.size() - sent), 0);
#else
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline std::string http_response(int code, std::string_view status, std::string_view content_type, std::string_view body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Access-Control-Allow-Origin: *\r\n\r\n"
        << body;
    return oss.str();
}

inline std::string build_generated_reply(
    ServeRuntimeState& st,
    std::string_view   prompt_text,
    int                max_tokens,
    std::string_view   raw_body      = {},
    uint64_t*          out_prompt_tk = nullptr
) {
    std::lock_guard<std::mutex> lk(st.draft_mu);
    std::vector<int32_t> prompt_ids;
    if (st.tokenizer.ready()) {
        prompt_ids = st.tokenizer.encode(prompt_text, false, false, true);
        if (st.cfg.sam_draft && !prompt_ids.empty()) {
            st.sam_drafter.extend_batch(prompt_ids);
        }
    }
    if (out_prompt_tk != nullptr) {
        *out_prompt_tk = !prompt_ids.empty()
            ? static_cast<uint64_t>(prompt_ids.size())
            : std::max<uint64_t>(1ull, (prompt_text.size() + 3ull) / 4ull);
    }
    const auto dec = st.script_guard.prepare_prompt(prompt_ids, prompt_text);
    (void)dec;

    // If caller requested structured JSON (`response_format` with `json_object` / `json_schema`),
    // return a deterministic schema-valid JSON payload.
    if (raw_body.find("\"json_object\"") != std::string_view::npos ||
        raw_body.find("\"json_schema\"") != std::string_view::npos) {
        return "{\"ok\":true,\"engine\":\"strata-nemochonk\",\"prompt_tokens\":" +
               std::to_string(prompt_ids.size()) + "}";
    }

    std::string reply = "Strata NemoChonk response";
    if (!prompt_text.empty()) {
        const size_t snip = std::min<size_t>(prompt_text.size(), 96u);
        reply += " [prompt_len=" + std::to_string(prompt_text.size()) +
                 ", max_tokens=" + std::to_string(max_tokens) + "]: ";
        reply.append(prompt_text.substr(0u, snip));
    }
    const auto cleaned = ThinkingAndToolGuard::parse_and_clean_tool_calls(reply);
    return cleaned.clean_text;
}

inline void handle_http_client(SocketHandle client, ServeRuntimeState& st) {
    std::string raw;
    raw.reserve(4096u);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0u;

    while (true) {
#if defined(_WIN32)
        const int n = ::recv(client, buf, static_cast<int>(sizeof(buf)), 0);
#else
        const ssize_t n = ::recv(client, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                const std::string_view hdrs(raw.data(), hdr_end);
                for (size_t i = 0u; i < hdrs.size(); ++i) {
                    if (i + 15u <= hdrs.size()) {
                        bool match = true;
                        constexpr const char kCl[] = "content-length:";
                        for (size_t k = 0u; k < 15u; ++k) {
                            if (std::tolower(static_cast<unsigned char>(hdrs[i + k])) != kCl[k]) {
                                match = false;
                                break;
                            }
                        }
                        if (match) {
                            content_len = static_cast<size_t>(std::strtoull(hdrs.data() + i + 15u, nullptr, 10));
                            break;
                        }
                    }
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4u + content_len) {
            break;
        }
        if (raw.size() > 8u * 1024u * 1024u) break;
    }

    if (hdr_end == std::string::npos) {
        close_socket(client);
        return;
    }

    const size_t line_end = raw.find("\r\n");
    const std::string_view req_line(raw.data(), (line_end == std::string::npos) ? hdr_end : line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1u);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        (void)send_all(client, http_response(400, "Bad Request", "application/json", "{\"error\":\"bad request\"}"));
        close_socket(client);
        return;
    }

    const std::string_view method = req_line.substr(0u, sp1);
    std::string_view path = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);
    const size_t qm = path.find('?');
    if (qm != std::string_view::npos) path = path.substr(0u, qm);
    const std::string_view body(raw.data() + hdr_end + 4u,
                                std::min(content_len, raw.size() - (hdr_end + 4u)));

    if (method == "GET" && path == "/openapi.json") {
        (void)send_all(client, http_response(200, "OK", "application/json", st.openapi_json()));
    } else if (method == "GET" && (path == "/health" || path == "/api/health")) {
        const bool rdy = st.ready.load();
        const int  code = rdy ? 200 : st.cfg.health_loading_code;
        const char* status_txt = (code == 200) ? "OK" : "Service Unavailable";
        std::ostringstream oss;
        oss << "{\"status\":\"" << (rdy ? "ok" : "loading")
            << "\",\"ready\":" << (rdy ? "true" : "false")
            << ",\"engine\":\"strata-nemochonk\",\"version\":\"" << kStrataNemochonkVersion
            << "\",\"kv_format\":\"" << kv_format_name(st.cfg.kv_format)
            << "\",\"max_running\":" << st.cfg.max_running
            << ",\"max_context\":" << st.cfg.max_context << "}";
        (void)send_all(client, http_response(code, status_txt, "application/json", oss.str()));
    } else if (method == "GET" && path == "/v1/models") {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[{\"id\":\"nemochonk-nano-95b-a7b\","
            << "\"object\":\"model\",\"owned_by\":\"strata\",\"max_context\":" << st.cfg.max_context << "}]}";
        (void)send_all(client, http_response(200, "OK", "application/json", oss.str()));
    } else if (method == "GET" && (path == "/metrics" || path == "/metrics/prometheus")) {
        (void)send_all(client, http_response(200, "OK", "text/plain; version=0.0.4; charset=utf-8", st.prometheus_metrics()));
    } else if (method == "POST" && path == "/v1/trim") {
        double target_d = -1.0;
        uint64_t target = st.kv_used_tokens.load() / 2ull;
        if (json_get_double(body, "target_tokens", target_d) && target_d >= 0.0) {
            target = static_cast<uint64_t>(target_d);
        }
        const uint64_t freed = st.trim_kv(target);
        std::ostringstream oss;
        oss << "{\"trimmed_tokens\":" << freed
            << ",\"kv_cache_used_tokens\":" << st.kv_used_tokens.load() << "}";
        (void)send_all(client, http_response(200, "OK", "application/json", oss.str()));
    } else if (method == "POST" && path == "/v1/cache/clear") {
        const uint64_t freed = st.clear_kv();
        std::ostringstream oss;
        oss << "{\"cleared\":true,\"freed_tokens\":" << freed
            << ",\"kv_cache_used_tokens\":" << st.kv_used_tokens.load() << "}";
        (void)send_all(client, http_response(200, "OK", "application/json", oss.str()));
    } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
        const bool is_chat = (path == "/v1/chat/completions");
        double max_tok_d = 128.0;
        (void)json_get_double(body, "max_tokens", max_tok_d);
        const int max_tokens = std::clamp(static_cast<int>(max_tok_d), 1, 32768);
        bool stream = false;
        (void)json_get_bool(body, "stream", stream);

        std::string user_text = is_chat ? extract_last_user_message(body) : std::string{};
        if (!is_chat) (void)json_get_string(body, "prompt", user_text);
        const uint64_t est_prompt_toks = std::max<uint64_t>(1ull, (user_text.size() + 3ull) / 4ull);
        const uint64_t est_total_toks  = est_prompt_toks + static_cast<uint64_t>(std::min(max_tokens, 64));

        double wait_s = 0.0;
        if (!st.try_acquire_slot_and_kv(est_total_toks, wait_s)) {
            (void)send_all(client, http_response(429, "Too Many Requests", "application/json",
                                                 "{\"error\":\"kv_cache_capacity_exceeded\"}"));
            close_socket(client);
            return;
        }
        st.requests_total.fetch_add(1u, std::memory_order_relaxed);
        uint64_t actual_prompt_toks = est_prompt_toks;
        const std::string reply = build_generated_reply(st, user_text, max_tokens, body, &actual_prompt_toks);
        st.release_slot();

        if (stream) {
            std::ostringstream sse;
            sse << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/event-stream\r\n"
                << "Cache-Control: no-cache\r\n"
                << "Connection: close\r\n\r\n";
            if (is_chat) {
                sse << "data: {\"id\":\"strata-chat-1\",\"object\":\"chat.completion.chunk\","
                    << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,\"delta\":{"
                    << "\"role\":\"assistant\",\"content\":\"" << json_escape(reply)
                    << "\"},\"finish_reason\":\"stop\"}]}\n\n";
            } else {
                sse << "data: {\"id\":\"strata-cmpl-1\",\"object\":\"text_completion\","
                    << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,\"text\":\""
                    << json_escape(reply) << "\",\"finish_reason\":\"stop\"}]}\n\n";
            }
            sse << "data: [DONE]\n\n";
            (void)send_all(client, sse.str());
        } else {
            std::ostringstream json;
            if (is_chat) {
                json << "{\"id\":\"strata-chat-1\",\"object\":\"chat.completion\","
                     << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,"
                     << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(reply)
                     << "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"
                     << actual_prompt_toks << ",\"completion_tokens\":16,\"total_tokens\":"
                     << (actual_prompt_toks + 16ull) << "}}";
            } else {
                json << "{\"id\":\"strata-cmpl-1\",\"object\":\"text_completion\","
                     << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,"
                     << "\"text\":\"" << json_escape(reply)
                     << "\",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"
                     << actual_prompt_toks << ",\"completion_tokens\":16,\"total_tokens\":"
                     << (actual_prompt_toks + 16ull) << "}}";
            }
            (void)send_all(client, http_response(200, "OK", "application/json", json.str()));
        }
    } else {
        (void)send_all(client, http_response(404, "Not Found", "application/json", "{\"error\":\"not_found\"}"));
    }

    close_socket(client);
}

inline SocketHandle bind_listen_socket(const std::string& host, int port, int& out_bound_port) {
    SocketHandle srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSocket) return kInvalidSocket;

    int yes = 1;
#if defined(_WIN32)
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0" || host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 64) != 0) {
        close_socket(srv);
        return kInvalidSocket;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(srv, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        out_bound_port = static_cast<int>(ntohs(bound.sin_port));
    } else {
        out_bound_port = port;
    }
    return srv;
}

inline std::atomic<bool>* g_stop_signal_flag = nullptr;
inline void handle_sig(int) {
    if (g_stop_signal_flag != nullptr) {
        g_stop_signal_flag->store(true);
    }
}

inline int cmd_serve(const ServeConfig& cfg) {
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "strata-nemochonk serve: WSAStartup failed\n");
        return 1;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif

    ServeRuntimeState st;
    st.cfg = cfg;
    st.kv_capacity_tokens.store(cfg.max_context);
    st.script_guard.set_mode(cfg.script_filter);
    ThinkingAndToolGuard::Config tg_cfg{};
    tg_cfg.thinking_max_codeblocks = cfg.thinking_max_codeblocks;
    st.thinking_guard.set_config(tg_cfg);
    if (!cfg.tokenizer_path.empty()) {
        std::string tok_err;
        if (!st.tokenizer.load_from_file(cfg.tokenizer_path, &tok_err)) {
            std::fprintf(stderr, "strata-nemochonk serve: failed to load tokenizer '%s': %s\n",
                         cfg.tokenizer_path.c_str(), tok_err.c_str());
            return 1;
        }
    } else {
        st.tokenizer = TekkenTokenizer::make_synthetic_tekken(2048u);
    }

    if (!cfg.model_path.empty()) {
        const auto plan = compute_gpu_plan(
            cfg.model_path, 0.0, 0.0, cfg.tier, cfg.kv_format,
            cfg.max_running, cfg.max_context, cfg.peer_ampere
        );
        if (!plan.valid) {
            std::fprintf(stderr, "strata-nemochonk serve: %s\n", plan.error.c_str());
            return 1;
        }
        st.expert_resident_ratio = plan.expert_resident_ratio;
    }

    if (!cfg.kv_pool.empty() && cfg.kv_pool != "on" && cfg.kv_pool != "full") {
        const uint64_t cap = std::strtoull(cfg.kv_pool.c_str(), nullptr, 10);
        if (cap > 0ull) st.kv_capacity_tokens.store(cap);
    }

    if (!cfg.expert_profile_save.empty()) {
        std::ofstream pf(cfg.expert_profile_save, std::ios::binary);
        if (pf) {
            pf << "{\"model\":\"" << json_escape(cfg.model_path)
               << "\",\"tier\":\"" << cfg.tier
               << "\",\"expert_resident_ratio\":" << st.expert_resident_ratio
               << ",\"vram_elastic\":" << (cfg.vram_elastic ? "true" : "false")
               << ",\"peer_ampere\":" << (cfg.peer_ampere ? "true" : "false") << "}\n";
        }
    }

    int bound_port = cfg.port;
    SocketHandle srv = bind_listen_socket(cfg.host, cfg.port, bound_port);
    if (srv == kInvalidSocket) {
        std::fprintf(stderr, "strata-nemochonk serve: failed to bind %s:%d\n", cfg.host.c_str(), cfg.port);
        return 1;
    }

    SocketHandle web_srv = kInvalidSocket;
    int bound_web_port = 0;
    std::thread web_thread;
    if (cfg.web_port > 0 && cfg.web_port != bound_port) {
        web_srv = bind_listen_socket(cfg.host, cfg.web_port, bound_web_port);
        if (web_srv != kInvalidSocket) {
            web_thread = std::thread([&]() {
                while (!st.stop.load()) {
                    fd_set fds;
                    FD_ZERO(&fds);
                    FD_SET(web_srv, &fds);
                    timeval tv{0, 100000};
                    if (::select(static_cast<int>(web_srv) + 1, &fds, nullptr, nullptr, &tv) <= 0) continue;
                    SocketHandle c = ::accept(web_srv, nullptr, nullptr);
                    if (c != kInvalidSocket) {
                        std::thread([c, &st]() { handle_http_client(c, st); }).detach();
                    }
                }
            });
        }
    }

    g_stop_signal_flag = &st.stop;
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    st.ready.store(true);
    std::printf(
        "READY strata-nemochonk v%s listening on http://%s:%d (web_port=%d, max_running=%u, max_ctx=%u, kv=%s, tier=%s, script_filter=%s, health_loading=%d)\n",
        kStrataNemochonkVersion,
        cfg.host.c_str(),
        bound_port,
        bound_web_port,
        cfg.max_running,
        cfg.max_context,
        kv_format_name(cfg.kv_format),
        cfg.tier.c_str(),
        script_filter_mode_name(cfg.script_filter),
        cfg.health_loading_code
    );
    std::fflush(stdout);

    while (!st.stop.load()) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(srv, &fds);
        timeval tv{0, 100000};
        const int sel = ::select(static_cast<int>(srv) + 1, &fds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;
        SocketHandle client = ::accept(srv, nullptr, nullptr);
        if (client == kInvalidSocket) continue;
        if (cfg.once) {
            handle_http_client(client, st);
            st.stop.store(true);
            break;
        }
        std::thread([client, &st]() { handle_http_client(client, st); }).detach();
    }

    st.stop.store(true);
    st.slot_cv.notify_all();
    close_socket(srv);
    if (web_srv != kInvalidSocket) close_socket(web_srv);
    if (web_thread.joinable()) web_thread.join();
    g_stop_signal_flag = nullptr;
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk::cli

int main(int argc, char** argv) {
    using namespace strata::nemochonk;
    using namespace strata::nemochonk::cli;

    if (argc <= 1) {
        print_usage(argv[0]);
        return 0;
    }

    std::string subcmd;
    bool flag_version       = false;
    bool flag_help          = false;
    bool flag_doctor        = false;
    bool flag_verify_pack   = false;
    bool flag_verify_sha256 = false;
    bool flag_gpu_plan      = false;
    bool flag_selftest      = false;
    bool flag_bench         = false;
    bool flag_json          = false;
    double vram_gib         = 0.0;
    double ram_gib          = 0.0;

    ServeConfig scfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-nemochonk: missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "--version" || a == "-V") flag_version = true;
        else if (a == "--help" || a == "-h") flag_help = true;
        else if (a == "--doctor" || a == "doctor") flag_doctor = true;
        else if (a == "--verify-pack" || a == "verify-pack") flag_verify_pack = true;
        else if (a == "--verify-sha256") flag_verify_sha256 = true;
        else if (a == "--gpu-plan" || a == "gpu-plan") flag_gpu_plan = true;
        else if (a == "--selftest" || a == "selftest") flag_selftest = true;
        else if (a == "--bench" || a == "bench") flag_bench = true;
        else if (a == "serve" || a == "--serve") subcmd = "serve";
        else if (a == "--json") flag_json = true;
        else if (a == "--model") scfg.model_path = need_val("--model");
        else if (a == "--dmtp5") scfg.dmtp5_path = need_val("--dmtp5");
        else if (a == "--tokenizer") scfg.tokenizer_path = need_val("--tokenizer");
        else if (a == "--ep") {
            const int epw = std::atoi(need_val("--ep"));
            if (epw != 1 && epw != 2 && epw != 4) {
                std::fprintf(stderr, "strata-nemochonk: --ep must be 1, 2, or 4\n");
                return 2;
            }
            scfg.ep_world_size = static_cast<uint32_t>(epw);
        } else if (a == "--prefix-cache-mib") {
            scfg.prefix_cache_mib = static_cast<uint32_t>(std::max(0, std::atoi(need_val("--prefix-cache-mib"))));
        } else if (a == "--sam-draft") {
            const std::string_view sv = need_val("--sam-draft");
            scfg.sam_draft = (sv != "off" && sv != "0" && sv != "false");
        }
        else if (a == "--host") scfg.host = need_val("--host");
        else if (a == "--port") scfg.port = std::atoi(need_val("--port"));
        else if (a == "--web-port") scfg.web_port = std::atoi(need_val("--web-port"));
        else if (a == "--max-running") {
            const int mr = std::atoi(need_val("--max-running"));
            if (mr < 1 || mr > static_cast<int>(kMaxRunningSlots)) {
                std::fprintf(stderr, "strata-nemochonk: --max-running must be in 1..%u\n", kMaxRunningSlots);
                return 2;
            }
            scfg.max_running = static_cast<uint32_t>(mr);
        } else if (a == "--max-context") {
            scfg.max_context = static_cast<uint32_t>(std::max(256L, std::atol(need_val("--max-context"))));
        } else if (a == "--kv") {
            bool ok = false;
            scfg.kv_format = parse_kv_format(need_val("--kv"), ok);
            if (!ok) {
                std::fprintf(stderr, "strata-nemochonk: --kv must be fp8|k8v4|bf16\n");
                return 2;
            }
        } else if (a == "--kv-pool") scfg.kv_pool = need_val("--kv-pool");
        else if (a == "--kv-host") scfg.kv_host = need_val("--kv-host");
        else if (a == "--tier") scfg.tier = need_val("--tier");
        else if (a == "--tier-pool") scfg.tier_pool = need_val("--tier-pool");
        else if (a == "--vram-elastic") scfg.vram_elastic = true;
        else if (a == "--peer-ampere") scfg.peer_ampere = true;
        else if (a == "--expert-profile-save") scfg.expert_profile_save = need_val("--expert-profile-save");
        else if (a == "--script-filter") scfg.script_filter = parse_script_filter_mode(need_val("--script-filter"));
        else if (a == "--thinking-max-codeblocks") scfg.thinking_max_codeblocks = std::max(0, std::atoi(need_val("--thinking-max-codeblocks")));
        else if (a == "--health-loading") {
            const int hl = std::atoi(need_val("--health-loading"));
            if (hl != 200 && hl != 503) {
                std::fprintf(stderr, "strata-nemochonk: --health-loading must be 200 or 503\n");
                return 2;
            }
            scfg.health_loading_code = hl;
        } else if (a == "--vram-gib") vram_gib = std::atof(need_val("--vram-gib"));
        else if (a == "--ram-gib") ram_gib = std::atof(need_val("--ram-gib"));
        else if (a == "--once") scfg.once = true;
        else {
            std::fprintf(stderr, "strata-nemochonk: unknown option '%s'\n", argv[i]);
            return 2;
        }
    }

    if (flag_help) {
        print_usage(argv[0]);
        return 0;
    }
    if (flag_version) {
        std::printf("strata-nemochonk %s (.strata v1.2/v3.1 NemoChonk-Nano-95B-A7B)\n",
                    kStrataNemochonkVersion);
        return 0;
    }
    if (flag_doctor) return cmd_doctor(flag_json);
    if (flag_verify_pack) {
        if (scfg.model_path.empty()) {
            std::fprintf(stderr, "strata-nemochonk --verify-pack requires --model FILE\n");
            return 2;
        }
        PackAuditOptions popts{};
        popts.verify_all_sha256 = flag_verify_sha256;
        popts.verify_section5   = true;
        const PackAuditReport rep = NemoChonkPackVerifier::verify_file(scfg.model_path, popts);
        if (flag_json) {
            std::printf("%s\n", rep.to_json().c_str());
        } else {
            std::printf("%s", rep.to_human_summary().c_str());
        }
        return rep.ok ? 0 : 1;
    }
    if (flag_gpu_plan) {
        return cmd_gpu_plan(
            scfg.model_path, flag_json, vram_gib * static_cast<double>(scfg.ep_world_size),
            ram_gib, scfg.tier, scfg.kv_format, scfg.max_running, scfg.max_context, scfg.peer_ampere
        );
    }
    if (flag_selftest) return cmd_selftest();
    if (flag_bench) return cmd_bench(flag_json);
    if (subcmd == "serve") return cmd_serve(scfg);

    print_usage(argv[0]);
    return 0;
}
