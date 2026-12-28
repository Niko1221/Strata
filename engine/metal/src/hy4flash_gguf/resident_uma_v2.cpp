// engine/metal/src/hy4flash_gguf/resident_uma_v2.cpp - see resident_uma_v2.h.
#include "resident_uma_v2.h"

#include "engine/arena_budget.h"
#include "engine/f16_auto.h"
#include "engine/stream.h"
#include "msl/hy4_flash_kernels.h"
#include "own_quant.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_set>

#ifdef __APPLE__
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash::v2 {

namespace {

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string to_upper_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    }
    return s;
}

// Strip the `#if defined(HY4_V2_ENABLE_MPP) ... #endif` block when compiling for M1-M4 / pre-macOS-26
// so the source text holds zero occurrences of MetalPerformancePrimitives (even under STRATA_METAL_EMULATE_PRE26=1).
std::string strip_mpp_blocks(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    std::istringstream iss(src);
    std::string line;
    int skip_depth = 0;
    while (std::getline(iss, line)) {
        const size_t first = line.find_first_not_of(" \t");
        const std::string trimmed = (first == std::string::npos) ? "" : line.substr(first);
        if (skip_depth == 0) {
            if (trimmed.rfind("#if", 0) == 0 && trimmed.find("HY4_V2_ENABLE_MPP") != std::string::npos) {
                skip_depth = 1;
                out += "// [non-MPP build: Metal 4 MPP section omitted]\n";
                continue;
            }
            out += line;
            out += '\n';
        } else {
            if (trimmed.rfind("#if", 0) == 0) {
                ++skip_depth;
            } else if (trimmed.rfind("#endif", 0) == 0) {
                --skip_depth;
            }
        }
    }
    return out;
}

bool has_fused_mpp_mixed_pair(int fg, int fu) {
    if (fg == fu) return true;
    auto pair_eq = [&](int a, int b) { return (fg == a && fu == b) || (fg == b && fu == a); };
    return pair_eq(hy4q::IQ2_XXS, hy4q::IQ2_S) ||
           pair_eq(hy4q::Q2_K, hy4q::Q3_K) ||
           pair_eq(hy4q::Q3_K, hy4q::Q4_K) ||
           pair_eq(hy4q::IQ2_XXS, hy4q::Q2_K) ||
           pair_eq(hy4q::IQ2_S, hy4q::Q2_K) ||
           pair_eq(hy4q::IQ2_S, hy4q::Q3_K) ||
           pair_eq(hy4q::Q2_K, hy4q::Q4_K);
}

bool has_fused_m3_mixed_pair(int fg, int fu) {
    if (fg == fu) return true;
    auto pair_eq = [&](int a, int b) { return (fg == a && fu == b) || (fg == b && fu == a); };
    return pair_eq(hy4q::IQ2_XXS, hy4q::IQ2_S) ||
           pair_eq(hy4q::Q2_K, hy4q::Q3_K) ||
           pair_eq(hy4q::Q3_K, hy4q::Q4_K) ||
           pair_eq(hy4q::IQ2_XXS, hy4q::Q2_K) ||
           pair_eq(hy4q::IQ2_S, hy4q::Q2_K) ||
           pair_eq(hy4q::IQ2_S, hy4q::Q3_K) ||
           pair_eq(hy4q::Q2_K, hy4q::Q4_K);
}

}  // namespace

// ====================================================================================================================
// 1. Apple Silicon Per-Architecture Detection, Runtime coop_k4 Probe, & Dual-Mode v2 Library Compilation
// ====================================================================================================================
const char* AppleArchProfile::tier_name() const {
    switch (tier) {
        case AppleArchTier::M5_APPLE10_MPP: return "M5_APPLE10_MPP";
        case AppleArchTier::M4_APPLE9:      return "M4_APPLE9";
        case AppleArchTier::M3_APPLE9:      return "M3_APPLE9";
        case AppleArchTier::M1M2_APPLE78:   return "M1M2_APPLE78";
    }
    return "UNKNOWN";
}

bool probe_coop_k4(mtl::Context& cx, const std::string& msl_dir) {
    if (const char* e = std::getenv("COOP_K4"); e != nullptr && *e != '\0') {
        if (std::atoi(e) == 0) return false;
    }
    if (const char* e = std::getenv("STRATA_METAL_EMULATE_PRE26"); e != nullptr && *e != '\0') {
        if (std::atoi(e) != 0) return false;
    }
    if (!cx.supports_metal4()) return false;
    const std::string probe_file = msl_dir + "/hy4_flash_coop_probe.metal";
    std::string use_file = probe_file;
    bool tmp_created = false;
    if (!std::ifstream(probe_file).good()) {
        // Self-contained inline probe (works both before and after hy4-metal-turbo merges hy4_flash_coop_probe.metal).
        static constexpr const char* kInlineProbe =
            "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace mpp::tensor_ops;\n"
            "kernel void hy4_flash_coop_layout_16_64_32(device int* out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {\n"
            "    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
            "    matmul2d<desc, execution_simdgroup> op;\n"
            "    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();\n"
            "    for (uint16_t i = 0; i < r.get_capacity() && i < 128; ++i) {\n"
            "        const auto ix = r.get_multidimensional_index(i);\n"
            "        device int* o = out + (uint(lane) * 128u + uint(i)) * 4u;\n"
            "        o[0] = ix[0]; o[1] = ix[1]; o[2] = int(r.get_capacity()); o[3] = 0;\n"
            "    }\n"
            "}\n"
            "#else\n"
            "kernel void hy4_flash_coop_layout_16_64_32(device int* out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {\n"
            "    for (uint i = 0; i < 128; ++i) {\n"
            "        device int* o = out + (uint(lane) * 128u + i) * 4u;\n"
            "        o[0] = int(i * 2u); o[1] = 0; o[2] = 4; o[3] = 0;\n"
            "    }\n"
            "}\n"
            "#endif\n";
        use_file = "/tmp/hy4_v2_coop_probe_" + std::to_string((long)::getpid()) + ".metal";
        std::ofstream ofs(use_file, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs << kInlineProbe;
        tmp_created = true;
    }
    std::string why;
    const int plib = cx.compile_try({use_file}, strata_hy4_flash_metal::hy4_flash_prelude(), false, &why);
    if (tmp_created) std::remove(use_file.c_str());
    if (plib < 0) return false;
    mtl::Pipeline p = cx.pipeline(plib, "hy4_flash_coop_layout_16_64_32");
    mtl::Buffer out = cx.alloc(32 * 128 * 4 * sizeof(int));
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out)};
    d.tg[0] = 32;
    cx.run({d});
    const int* o = out.as<int>();
    bool k4 = true;
    for (int l = 0; l < 32 && k4; ++l) {
        const int* q = o + l * 128 * 4;
        const int cap = q[2];
        if (cap < 4) { k4 = false; break; }
        for (int i = 0; i + 3 < cap && k4; i += 4) {
            for (int j = 1; j < 4; ++j) {
                if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) {
                    k4 = false;
                    break;
                }
            }
        }
    }
    cx.free(out);
    return k4;
}

AppleArchProfile detect_arch_profile(mtl::Context& cx, const std::string& msl_dir, bool resident_uma) {
    AppleArchProfile p;
    p.device_name = cx.device_name();
    p.gpu_cores = cx.gpu_core_count();
    p.phys_bytes = cx.physical_memory_bytes();
    p.working_set_bytes = cx.recommended_working_set();
    p.supports_metal4 = cx.supports_metal4();
    p.coop_k4 = probe_coop_k4(cx, msl_dir);

    const std::string upper = to_upper_ascii(p.device_name);
    const bool has_a9 = cx.has_family_apple(9);
    const bool is_m4 = upper.find("M4") != std::string::npos;

    if (p.coop_k4) {
        p.tier = AppleArchTier::M5_APPLE10_MPP;
        p.use_mpp = true;
        p.decode_once = false;
        p.m4_down_nr1 = false;
        p.moe_ms = 8;
        p.gemv16_eligible = true;
        p.resident_draft_k = 5;   // silicon-proven faster than k=7 at both 8K (+8.4%) and 128K (+3.5%) on M5 Max!
    } else if (has_a9 && is_m4) {
        p.tier = AppleArchTier::M4_APPLE9;
        p.use_mpp = false;
        p.decode_once = false;
        p.m4_down_nr1 = true;   // avoids M4 Apple9 NR=2 down-tile register spill
        p.moe_ms = 4;
        p.gemv16_eligible = true;
        p.resident_draft_k = 5;   // silicon-proven faster than k=7 at both 8K (+8.4%) and 128K (+3.5%) on M5 Max!
    } else if (has_a9) {
        p.tier = AppleArchTier::M3_APPLE9;
        p.use_mpp = false;
        p.decode_once = false;
        p.m4_down_nr1 = false;
        p.moe_ms = 4;
        p.gemv16_eligible = true;
        p.resident_draft_k = 5;   // silicon-proven faster than k=7 at both 8K (+8.4%) and 128K (+3.5%) on M5 Max!
    } else {
        p.tier = AppleArchTier::M1M2_APPLE78;
        p.use_mpp = false;
        p.decode_once = true;   // Apple7/8 M1/M2 GEMV_DECODE_ONCE
        p.m4_down_nr1 = false;
        p.moe_ms = 4;
        p.gemv16_eligible = true;
        p.resident_draft_k = 5;
    }
    (void)resident_uma;
    return p;
}

int compile_hy4_v2_library(mtl::Context& cx, const std::string& msl_dir, bool enable_mpp, std::string& err,
                           const std::string& extra_prelude) {
    // Base hy4_flash files in exact dependency order (without hy4_flash_moe_mm_mpp.metal when !enable_mpp!)
    std::vector<std::string> files = {
        msl_dir + "/hy4_flash_fp.metal",
        msl_dir + "/hy4_flash_iq2xxs_grid.metal",
        msl_dir + "/hy4_flash_iq3xxs_grid.metal",
        msl_dir + "/hy4_flash_iq_grids.metal",
        msl_dir + "/hy4_flash_quant.metal",
        msl_dir + "/hy4_flash_units.metal",
        msl_dir + "/hy4_flash_gemv.metal",
        msl_dir + "/hy4_flash_common.metal",
        msl_dir + "/hy4_flash_norm.metal",
        msl_dir + "/hy4_flash_rope.metal",
        msl_dir + "/hy4_flash_act.metal",
        msl_dir + "/hy4_flash_hc.metal",
        msl_dir + "/hy4_flash_moe.metal",
        msl_dir + "/hy4_flash_router.metal",
        msl_dir + "/hy4_flash_indexer.metal",
        msl_dir + "/hy4_flash_attn.metal",
        msl_dir + "/hy4_flash_attn_pf.metal",
        msl_dir + "/hy4_flash_engram.metal",
        msl_dir + "/hy4_flash_gemv_q8.metal",
        msl_dir + "/hy4_flash_mm.metal",
        msl_dir + "/hy4_flash_vision.metal",
        msl_dir + "/hy4_flash_dfly.metal",
    };
    const std::string base_moe_mm = msl_dir + "/hy4_flash_moe_mm.metal";
    if (enable_mpp) {
        files.push_back(base_moe_mm);
        const std::string base_mpp = msl_dir + "/hy4_flash_moe_mm_mpp.metal";
        if (std::ifstream(base_mpp).good()) files.push_back(base_mpp);
    } else if (std::ifstream(base_moe_mm).good()) {
        // Only include hy4_flash_moe_mm.metal in non-MPP builds if it has already been split free of MPP headers.
        const std::string txt = mtl::read_file(base_moe_mm);
        if (txt.find("MetalPerformancePrimitives/") == std::string::npos) files.push_back(base_moe_mm);
    }

    std::string prelude = strata_hy4_flash_metal::hy4_flash_prelude();
    if (enable_mpp) prelude += "#define HY4_V2_ENABLE_MPP 1\n";
    if (const char* sfp = std::getenv("STRATA_METAL_STRICT_FP"); sfp != nullptr && *sfp != '\0' && std::atoi(sfp) != 0)
        prelude += "#define HY4_STRICT_FP_DUMP 1\n";
    if (!extra_prelude.empty()) prelude += extra_prelude + "\n";

    if (enable_mpp) {
        files.push_back(msl_dir + "/hy4_mpp_v2.metal");
        files.push_back(msl_dir + "/hy4_gpu_route_v2.metal");
        files.push_back(msl_dir + "/hy4_indexer_v2.metal");
        files.push_back(msl_dir + "/hy4_mla_mpp_v3.metal");
        files.push_back(msl_dir + "/hy4_hcp_v3.metal");
        files.push_back(msl_dir + "/hy4_pp_turbo_v4.metal");
        return cx.compile_try(files, prelude, false, &err);
    }

    // Non-MPP (M1-M4 / macOS 15 / STRATA_METAL_EMULATE_PRE26) path:
    // Strip the `#if defined(HY4_V2_ENABLE_MPP)` blocks into temporary files so the compiled source contains
    // ZERO `MetalPerformancePrimitives/` tokens.
    static std::atomic<uint64_t> tmp_seq{0};
    const uint64_t seq_id = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string mpp_v2_src = strip_mpp_blocks(mtl::read_file(msl_dir + "/hy4_mpp_v2.metal"));
    const std::string tmp_path = "/tmp/hy4_mpp_v2_nompp_" + std::to_string((long)::getpid()) + "_" +
                                 std::to_string((unsigned long long)seq_id) + ".metal";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "failed to write stripped non-MPP shader to " + tmp_path;
            return -1;
        }
        ofs.write(mpp_v2_src.data(), (std::streamsize)mpp_v2_src.size());
    }
    const std::string mla_v3_src = strip_mpp_blocks(mtl::read_file(msl_dir + "/hy4_mla_mpp_v3.metal"));
    const std::string tmp_mla_path = "/tmp/hy4_mla_v3_nompp_" + std::to_string((long)::getpid()) + "_" +
                                     std::to_string((unsigned long long)seq_id) + ".metal";
    {
        std::ofstream ofs(tmp_mla_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::remove(tmp_path.c_str());
            err = "failed to write stripped non-MPP MLA v3 shader to " + tmp_mla_path;
            return -1;
        }
        ofs.write(mla_v3_src.data(), (std::streamsize)mla_v3_src.size());
    }
    const std::string pp_v4_src = strip_mpp_blocks(mtl::read_file(msl_dir + "/hy4_pp_turbo_v4.metal"));
    const std::string tmp_v4_path = "/tmp/hy4_pp_v4_nompp_" + std::to_string((long)::getpid()) + "_" +
                                    std::to_string((unsigned long long)seq_id) + ".metal";
    {
        std::ofstream ofs(tmp_v4_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::remove(tmp_path.c_str());
            std::remove(tmp_mla_path.c_str());
            err = "failed to write stripped non-MPP PP v4 shader to " + tmp_v4_path;
            return -1;
        }
        ofs.write(pp_v4_src.data(), (std::streamsize)pp_v4_src.size());
    }
    files.push_back(tmp_path);
    files.push_back(msl_dir + "/hy4_gpu_route_v2.metal");
    files.push_back(msl_dir + "/hy4_indexer_v2.metal");
    files.push_back(tmp_mla_path);
    files.push_back(msl_dir + "/hy4_hcp_v3.metal");
    files.push_back(tmp_v4_path);
    const int lib = cx.compile_try(files, prelude, false, &err);
    std::remove(tmp_path.c_str());
    std::remove(tmp_mla_path.c_str());
    std::remove(tmp_v4_path.c_str());
    return lib;
}

MoeV2KernelChoice select_moe_v2_kernels(const AppleArchProfile& arch, int gate_type, int up_type, int down_type,
                                        bool prefer_low_tg) {
    MoeV2KernelChoice c;
    if (arch.use_mpp) {
        c.is_mpp = true;
        c.ms = 8;
        c.tn_gu = 64;
        c.tn_dn = 128;   // M5 Max silicon verified +4%..+9% faster than TN=64 across all 4 GSQ-RCO quants!
        c.sg_gu = 8;
        c.sg_dn = 8;
        if (has_fused_mpp_mixed_pair(gate_type, up_type)) {
            c.is_split = false;
            c.gu_fn = "hy4_v2_mm_gu7_" + std::to_string(gate_type) + "_" + std::to_string(up_type) + "_8_64";
        } else {
            // Universal split MPP path: ANY arbitrary gate!=up combination still runs at full Metal 4 MPP speed!
            c.is_split = true;
            c.gate_fn = "hy4_v2_mm_gate7_" + std::to_string(gate_type) + "_8_64";
            c.up_glu_fn = "hy4_v2_mm_up_glu7_" + std::to_string(up_type) + "_8_64";
        }
        c.down_fn = "hy4_v2_mm_down7_" + std::to_string(down_type) + "_8_128";
        return c;
    }

    // Pure Metal 3 M1-M4 simdgroup_matrix path
    c.is_mpp = false;
    c.ms = 4;
    c.tn_gu = 32;
    c.tn_dn = 64;
    c.sg_gu = 4;
    c.sg_dn = 4;
    if (has_fused_m3_mixed_pair(gate_type, up_type)) {
        c.is_split = false;
        if (prefer_low_tg) {
            c.gu_fn = "hy4_v2_mm_gu6_tg_" + std::to_string(gate_type) + "_" + std::to_string(up_type) + "_4_32_128_4";
        } else {
            c.gu_fn = "hy4_v2_mm_gu6_m3_" + std::to_string(gate_type) + "_" + std::to_string(up_type) + "_4_32_64_4";
        }
    } else {
        c.is_split = true;
        // Fallback to hy4_flash_mm_gu / decode split if an exotic non-instantiated M3 pair occurs
        c.gate_fn = "hy4_flash_moe_gate_" + std::to_string(gate_type) + "_8_1_4";
        c.up_glu_fn = "hy4_flash_moe_up_glu_" + std::to_string(up_type) + "_8_1_4";
    }
    c.down_fn = "hy4_v2_mm_down6_m3_" + std::to_string(down_type) + "_4_64_64_4";
    return c;
}

void V2DispatchStats::reset() {
    mpp_dense_hits.store(0, std::memory_order_relaxed);
    mpp_moe_hits.store(0, std::memory_order_relaxed);
    m3_qmm_hits.store(0, std::memory_order_relaxed);
    m3_moe_hits.store(0, std::memory_order_relaxed);
    gpu_route_hits.store(0, std::memory_order_relaxed);
    indexer_v2_hits.store(0, std::memory_order_relaxed);
    mla_f16_hits.store(0, std::memory_order_relaxed);
    dfly_mla_batched_hits.store(0, std::memory_order_relaxed);
    gemv16_hits.store(0, std::memory_order_relaxed);
    wcache_hits.store(0, std::memory_order_relaxed);
    wcache_misses.store(0, std::memory_order_relaxed);
    engram_pool_jobs.store(0, std::memory_order_relaxed);
    trunk_mla_v3_hits.store(0, std::memory_order_relaxed);
    hcp_v3_hits.store(0, std::memory_order_relaxed);
    dfly_v2_gemv16_hits.store(0, std::memory_order_relaxed);
    v4_unabs_swa_hits.store(0, std::memory_order_relaxed);
    v4_dsa_mpp_hits.store(0, std::memory_order_relaxed);
    v4_moe_bucket_hits.store(0, std::memory_order_relaxed);
    v4_idx_mpp_hits.store(0, std::memory_order_relaxed);
    v4_hc_pf_hits.store(0, std::memory_order_relaxed);
    v4_post_hc_hits.store(0, std::memory_order_relaxed);
    engram_next_chunk_hits.store(0, std::memory_order_relaxed);
    fast_nosort_samples.store(0, std::memory_order_relaxed);
    swa_ring_ckpt_saves.store(0, std::memory_order_relaxed);
    swa_ring_ckpt_restores.store(0, std::memory_order_relaxed);
    dfly_zero_draft_skips.store(0, std::memory_order_relaxed);
}

std::string V2DispatchStats::format_dispatch_stats() const {
    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "HY4_FLASH_V2_DISPATCH_STATS mpp_dense=%llu mpp_moe=%llu m3_qmm=%llu m3_moe=%llu "
        "gpu_route=%llu idx_v2=%llu mla_f16=%llu dfly_batched=%llu gemv16=%llu "
        "wcache_hit=%llu wcache_miss=%llu engram_pool=%llu mla_v3=%llu hcp_v3=%llu dfly_gv16=%llu "
        "v4_unabs_swa=%llu v4_dsa_mpp=%llu v4_moe_bkt=%llu v4_idx_mpp=%llu v4_hc_pf=%llu v4_post_hc=%llu "
        "eng_next_pf=%llu nosort_samp=%llu swa_ckpt_sv=%llu swa_ckpt_rs=%llu dfly_k0=%llu",
        (unsigned long long)mpp_dense_hits.load(std::memory_order_relaxed),
        (unsigned long long)mpp_moe_hits.load(std::memory_order_relaxed),
        (unsigned long long)m3_qmm_hits.load(std::memory_order_relaxed),
        (unsigned long long)m3_moe_hits.load(std::memory_order_relaxed),
        (unsigned long long)gpu_route_hits.load(std::memory_order_relaxed),
        (unsigned long long)indexer_v2_hits.load(std::memory_order_relaxed),
        (unsigned long long)mla_f16_hits.load(std::memory_order_relaxed),
        (unsigned long long)dfly_mla_batched_hits.load(std::memory_order_relaxed),
        (unsigned long long)gemv16_hits.load(std::memory_order_relaxed),
        (unsigned long long)wcache_hits.load(std::memory_order_relaxed),
        (unsigned long long)wcache_misses.load(std::memory_order_relaxed),
        (unsigned long long)engram_pool_jobs.load(std::memory_order_relaxed),
        (unsigned long long)trunk_mla_v3_hits.load(std::memory_order_relaxed),
        (unsigned long long)hcp_v3_hits.load(std::memory_order_relaxed),
        (unsigned long long)dfly_v2_gemv16_hits.load(std::memory_order_relaxed),
        (unsigned long long)v4_unabs_swa_hits.load(std::memory_order_relaxed),
        (unsigned long long)v4_dsa_mpp_hits.load(std::memory_order_relaxed),
        (unsigned long long)v4_moe_bucket_hits.load(std::memory_order_relaxed),
        (unsigned long long)v4_idx_mpp_hits.load(std::memory_order_relaxed),
        (unsigned long long)v4_hc_pf_hits.load(std::memory_order_relaxed),
        (unsigned long long)v4_post_hc_hits.load(std::memory_order_relaxed),
        (unsigned long long)engram_next_chunk_hits.load(std::memory_order_relaxed),
        (unsigned long long)fast_nosort_samples.load(std::memory_order_relaxed),
        (unsigned long long)swa_ring_ckpt_saves.load(std::memory_order_relaxed),
        (unsigned long long)swa_ring_ckpt_restores.load(std::memory_order_relaxed),
        (unsigned long long)dfly_zero_draft_skips.load(std::memory_order_relaxed));
    return buf;
}

std::string format_active_features(const AppleArchProfile& arch, bool resident_uma, bool gpu_route,
                                   bool dense_pooled_idx, bool wcache_on, int engram_workers) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "HY4_FLASH_V2_ACTIVE_FEATURES arch=%s cores=%d metal4=%d coop_k4=%d mpp=%d "
        "resident_uma=%d gpu_route=%d dense_idx=%d wcache=%d gemv16=%d decode_once=%d m4_dn_nr1=%d "
        "moe_ms=%d draft_k=%d engram_pool=%d",
        arch.tier_name(), arch.gpu_cores, arch.supports_metal4 ? 1 : 0, arch.coop_k4 ? 1 : 0,
        arch.use_mpp ? 1 : 0, resident_uma ? 1 : 0, gpu_route ? 1 : 0, dense_pooled_idx ? 1 : 0,
        wcache_on ? 1 : 0, arch.gemv16_eligible ? 1 : 0, arch.decode_once ? 1 : 0, arch.m4_down_nr1 ? 1 : 0,
        arch.moe_ms, arch.resident_draft_k, engram_workers);
    return buf;
}

// ====================================================================================================================
// 2. ResidentUmaArena (Zero-Copy mmap + newBufferWithBytesNoCopy)
// ====================================================================================================================
ResidentUmaArena::~ResidentUmaArena() { release(); }

bool ResidentUmaArena::is_unused_mtp_tensor(const std::string& name, int32_t trunk_blocks) noexcept {
    if (trunk_blocks <= 0 || name.compare(0, 4, "blk.") != 0) return false;
    size_t i = 4;
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return false;
    int32_t blk_id = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        blk_id = blk_id * 10 + (int32_t) (name[i] - '0');
        ++i;
    }
    return i < name.size() && name[i] == '.' && blk_id >= trunk_blocks;
}

double ResidentUmaArena::compute_resident_overhead_gb(int32_t max_context, int32_t trunk_blocks,
                                                      int32_t n_sparse_layers, int32_t kv_lora,
                                                      int32_t rope_dim, int32_t idx_dim,
                                                      int32_t idx_kpool, uint32_t idxc_cols,
                                                      uint32_t swa_ring_len, bool dense_pooled_idx) noexcept {
    const int64_t ctx = std::max<int64_t>(max_context, 4096);
    const int64_t n_sp = std::max<int64_t>(n_sparse_layers, 0);
    const int64_t n_swa = std::max<int64_t>(trunk_blocks - n_sparse_layers, 0);
    const int64_t kv_w = (int64_t) kv_lora + (int64_t) rope_dim;
    const int64_t kpool = std::max<int64_t>(idx_kpool, 1);

    auto kv_and_idx_bytes = [&](int64_t c) -> double {
        const double swa_b = 2.0 * (double) n_swa * (double) swa_ring_len * (double) kv_w;
        const double sp_b = 2.0 * (double) n_sp * (double) c * (double) kv_w;
        const double idxc_b = 2.0 * (double) n_sp * (double) c * (double) idxc_cols * (double) idx_dim;
        const double pool_b = dense_pooled_idx ? (2.0 * (double) n_sp * (double) (c / kpool + 64) * (double) idx_dim) : 0.0;
        return swa_b + sp_b + idxc_b + pool_b;
    };

    // Baseline 12.0 GiB covers <= 128K KV+indexer (~2.7 GiB) + prefill scratch (~4.5 GiB) + DFly/Vision/runtime (~4.8 GiB).
    // Above 128K (e.g. 256K..1M), scale directly with the exact incremental KV + indexer + pooled-key footprint!
    constexpr double kBaseOverheadGiB = 12.0;
    const double base_kv = kv_and_idx_bytes(131072);
    const double cur_kv = kv_and_idx_bytes(ctx);
    const double extra_gib = std::max(0.0, (cur_kv - base_kv) / 1073741824.0);
    return kBaseOverheadGiB + extra_gib;
}

bool ResidentUmaArena::fits_resident(const gguf::File& f, const mtl::Context& cx, double overhead_gb,
                                     int32_t trunk_blocks, bool with_mtp) {
    if (const char* e = std::getenv("STRATA_METAL_STREAM"); e != nullptr && *e != '\0') {
        if (std::string(e) == "1") return false;
        if (std::string(e) == "0") return true;
    }
    // X4: exclude per_layer_token_embd.weight AND unused MTP block (blk.>=trunk_blocks, ~7.5 GB) when !with_mtp
    // so 96 GB Macs keep IQ2_CH / IQ2_S / IQ2_XXS 100% resident in unified memory!
    uint64_t trunk_bytes = 0;
    for (const auto& kv : f.tensors) {
        if (kv.first == "per_layer_token_embd.weight") continue;
        if (!with_mtp && is_unused_mtp_tensor(kv.first, trunk_blocks)) continue;
        trunk_bytes += kv.second.bytes;
    }
    double phys_f = (double)cx.physical_memory_bytes();
    double ws_f = (double)cx.recommended_working_set();
    if (const char* pe = std::getenv("STRATA_METAL_PHYS_GB"); pe && *pe) {
        phys_f = std::atof(pe) * 1073741824.0;
        ws_f = 0.78 * phys_f;
    }
    const double overhead = overhead_gb * 1073741824.0;
    return strata::metal_engine::resident_fits(phys_f, ws_f, (double)trunk_bytes, overhead);
}

uint64_t ResidentUmaArena::class_rounded_expert_bytes(const strata::metal_engine::ExpertStream& stream,
                                                      int min_slots) {
    // Uses only inline ExpertStream accessors so standalone tests don't need to link stream.cpp.
    // ExpertStream::open() always populates size classes before make_arena().
    const int n_cls = stream.n_classes();
    if (n_cls <= 0) return 0;
    std::vector<uint64_t> cls_experts((size_t)n_cls, 0);
    for (int o = 0; o < stream.n_layers(); ++o) {
        const int c = stream.size_class(o);
        if (c >= 0 && c < n_cls) cls_experts[(size_t)c] += (uint64_t)stream.n_experts();
    }
    uint64_t total = 0;
    for (int c = 0; c < n_cls; ++c) {
        const uint64_t slots = std::max<uint64_t>(cls_experts[(size_t)c], (uint64_t)std::max(0, min_slots));
        total += slots * stream.class_bytes(c);
    }
    return total;
}

bool ResidentUmaArena::map_zero_copy(const gguf::File& f, mtl::Context& cx, std::string& err,
                                     bool keep_resident_flag, int32_t trunk_blocks, bool with_mtp) {
    release();
    if (f.map == nullptr || f.map_bytes == 0) {
        err = "ResidentUmaArena: gguf::File is not mmapped";
        return false;
    }
    cx_ = &cx;
    map_base_ = f.map;
    mapped_bytes_ = f.map_bytes;
    keep_res_ = keep_resident_flag;

    constexpr size_t kPage = 16384;
    const size_t maxlen = (size_t)cx.max_buffer_length() / kPage * kPage;

    // Build page-aligned excluded byte spans:
    //  1) Embedded per_layer_token_embd.weight (Engram table), so we never wire 59+ GiB of PLE pages into UMA.
    //  2) Unused MTP block tensors (blk.>=trunk_blocks, ~7.5 GiB) when !with_mtp (X4), so 96 GB Macs never
    //     fault or wire unused MTP pages into the GPU working set!
    std::vector<std::pair<size_t, size_t>> excl;
    for (const auto& kv : f.tensors) {
        const bool is_ple = (kv.first == "per_layer_token_embd.weight");
        const bool is_mtp = (!with_mtp && is_unused_mtp_tensor(kv.first, trunk_blocks));
        if ((!is_ple && !is_mtp) || kv.second.bytes == 0) continue;
        // Shrink inward to whole pages strictly inside the excluded tensor so no adjacent needed tensor shares a page.
        const size_t t_beg = (size_t) kv.second.offset;
        const size_t t_end = std::min<size_t>((size_t) (kv.second.offset + kv.second.bytes), f.map_bytes);
        const size_t p_beg = (t_beg + kPage - 1) & ~(kPage - 1);
        const size_t p_end = t_end & ~(kPage - 1);
        if (p_end > p_beg) excl.emplace_back(p_beg, p_end);
    }
    std::sort(excl.begin(), excl.end());
    std::vector<std::pair<size_t, size_t>> merged_excl;
    for (const auto& rg : excl) {
        if (merged_excl.empty() || rg.first > merged_excl.back().second) {
            merged_excl.push_back(rg);
        } else {
            merged_excl.back().second = std::max(merged_excl.back().second, rg.second);
        }
    }

    // Compute complement ranges [0, f.map_bytes) \ merged_excl (only exclude spans >= 16 MiB to avoid tiny fragments).
    std::vector<std::pair<size_t, size_t>> big_excl;
    for (const auto& rg : merged_excl) {
        if (rg.second - rg.first >= (16ull << 20)) big_excl.push_back(rg);
    }
    std::vector<std::pair<size_t, size_t>> ranges;
    if (!big_excl.empty()) {
        size_t cur = 0;
        for (const auto& ex : big_excl) {
            if (ex.first > cur) ranges.emplace_back(cur, ex.first);
            cur = ex.second;
        }
        if (cur < f.map_bytes) ranges.emplace_back(cur, f.map_bytes);
    }
    bool can_split = !ranges.empty();
    for (const auto& rg : ranges) {
        if (rg.second - rg.first > maxlen) can_split = false;
    }

    if (can_split) {
#ifdef __APPLE__
        for (const auto& rg : ranges)
            ::madvise((uint8_t*)f.map + rg.first, rg.second - rg.first, MADV_WILLNEED);
        for (const auto& ex : big_excl)
            ::madvise((uint8_t*)f.map + ex.first, ex.second - ex.first, MADV_DONTNEED);
#endif
        wrapped_ranges_ = ranges;
        max_span_ = 0;
        W_ = cx.wrap_ranges(f.map, ranges);
        mapped_bytes_ = 0;
        for (const auto& rg : ranges) mapped_bytes_ += (rg.second - rg.first);
    } else {
#ifdef __APPLE__
        ::madvise(f.map, f.map_bytes, MADV_WILLNEED);
        for (const auto& ex : big_excl)
            ::madvise((uint8_t*)f.map + ex.first, ex.second - ex.first, MADV_DONTNEED);
#endif
        // Compute max_span = largest single active tensor bound at one offset (separate W_gate/W_up/W_down bindings
        // in hy4_mpp_v2.metal mean gate, up, and down never need to share a single maxBufferLength chunk!).
        size_t span = kPage;
        for (const auto& kv : f.tensors) {
            if (kv.first == "per_layer_token_embd.weight") continue;
            if (!with_mtp && is_unused_mtp_tensor(kv.first, trunk_blocks)) continue;
            span = std::max<size_t>(span, (size_t)kv.second.bytes);
        }
        max_span_ = span;
        wrapped_ranges_ = ranges.empty() ? std::vector<std::pair<size_t, size_t>>{{0, f.map_bytes}} : ranges;
        W_ = cx.wrap(f.map, f.map_bytes, span);
    }

    if (W_.handle == nullptr) {
        err = "ResidentUmaArena: Metal newBufferWithBytesNoCopy failed for " + f.path;
        cx_ = nullptr;
        map_base_ = nullptr;
        mapped_bytes_ = 0;
        return false;
    }
    if (keep_res_) cx.keep_resident(W_, true);
    prefault_pages_if_safe();
    return true;
}

void ResidentUmaArena::prefault_pages_if_safe() const {
#ifdef __APPLE__
    if (!map_base_ || !cx_) return;
    if (const char* e = std::getenv("STRATA_METAL_NO_PREFAULT"); e != nullptr && *e != '\0' && std::atoi(e) != 0)
        return;
    size_t total = 0;
    for (const auto& rg : wrapped_ranges_) total += (rg.second - rg.first);
    const size_t rws = (size_t)cx_->recommended_working_set();
    // Pre-touch only when mapped trunk fits cleanly inside 75% of GPU working set (matching window.cpp:1216).
    if (rws != 0 && total > (rws / 4) * 3) return;
    constexpr size_t kStep = 16384;
    const unsigned nt = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
    for (const auto& rg : wrapped_ranges_) {
        const size_t len = rg.second - rg.first;
        const uint8_t* base = (const uint8_t*)map_base_ + rg.first;
        std::vector<std::thread> th;
        th.reserve(nt);
        for (unsigned t = 0; t < nt; ++t) {
            const size_t b0 = (len * t / nt) & ~(kStep - 1);
            const size_t b1 = (t + 1 == nt) ? len : ((len * (t + 1) / nt) & ~(kStep - 1));
            th.emplace_back([base, b0, b1] {
                uint8_t acc = 0;
                for (size_t o = b0; o < b1; o += kStep) acc ^= base[o];
                volatile uint8_t sink = acc;
                (void)sink;
            });
        }
        for (auto& x : th) x.join();
    }
#endif
}

void ResidentUmaArena::release() {
    if (cx_ && W_.handle) {
        if (keep_res_) cx_->keep_resident(W_, false);
        cx_->free(W_);
    }
    cx_ = nullptr;
    map_base_ = nullptr;
    mapped_bytes_ = 0;
    max_span_ = 0;
    keep_res_ = false;
    wrapped_ranges_.clear();
}

void ResidentUmaArena::prefetch_pages() const {
#ifdef __APPLE__
    if (!map_base_) return;
    for (const auto& rg : wrapped_ranges_)
        ::madvise((uint8_t*)map_base_ + rg.first, rg.second - rg.first, MADV_WILLNEED);
#endif
}

void ResidentUmaArena::advise_dontneed() const {
#ifdef __APPLE__
    if (!map_base_) return;
    for (const auto& rg : wrapped_ranges_)
        ::madvise((uint8_t*)map_base_ + rg.first, rg.second - rg.first, MADV_DONTNEED);
#endif
}

// ====================================================================================================================
// 3. Single-CB Cached Dispatch Graph Replay (`WindowGraphCache`) & O(N) Barrier Pruner
// ====================================================================================================================
void CachedWindowGraph::patch_grid_x(uint32_t tag, uint32_t gx) noexcept {
    for (const PatchSite& ps : patches) {
        if (ps.tag == tag && ps.kind == PatchKind::kGridX && ps.dispatch_idx < flat.size())
            flat[ps.dispatch_idx].grid[0] = gx;
    }
}

void CachedWindowGraph::patch_grid_y(uint32_t tag, uint32_t gy) noexcept {
    for (const PatchSite& ps : patches) {
        if (ps.tag == tag && ps.kind == PatchKind::kGridY && ps.dispatch_idx < flat.size())
            flat[ps.dispatch_idx].grid[1] = gy;
    }
}

void CachedWindowGraph::patch_buffer_off(uint32_t tag, size_t off) noexcept {
    for (const PatchSite& ps : patches) {
        if (ps.tag == tag && ps.kind == PatchKind::kBufferOffset && ps.dispatch_idx < flat.size()) {
            mtl::FlatDispatch& d = flat[ps.dispatch_idx];
            if (ps.arg_idx < d.n_args) d.args[ps.arg_idx].off = off;
        }
    }
}

size_t prune_redundant_barriers(std::vector<mtl::Dispatch>& ds, const std::vector<uint32_t>* write_arg_masks,
                                const std::vector<const void*>* ro_handles) {
    if (ds.size() <= 1) return 0;
    auto buf_key = [](const mtl::Buffer* b) -> const void* {
        return b->chunks ? (const void*)b->chunks.get() : b->handle;
    };
    std::unordered_set<const void*> ro;
    if (ro_handles) {
        ro.reserve(ro_handles->size() * 2 + 8);
        for (const void* h : *ro_handles)
            if (h) ro.insert(h);
    }
    std::unordered_set<const void*> dirty;
    dirty.reserve(64);
    size_t removed = 0;

    auto mark_writes = [&](size_t idx) {
        const mtl::Dispatch& d = ds[idx];
        const bool has_mask = write_arg_masks != nullptr && idx < write_arg_masks->size();
        const uint32_t wmask = has_mask ? (*write_arg_masks)[idx] : 0u;
        for (size_t a = 0; a < d.args.size(); ++a) {
            if (!d.args[a].buf || !d.args[a].buf->handle) continue;
            const void* k = buf_key(d.args[a].buf);
            if (ro.count(k)) continue;
            if (!has_mask || ((wmask >> a) & 1u)) dirty.insert(k);
        }
    };

    ds[0].barrier = false;
    mark_writes(0);
    for (size_t i = 1; i < ds.size(); ++i) {
        mtl::Dispatch& d = ds[i];
        if (!d.barrier) {
            mark_writes(i);
            continue;
        }
        bool hazard = false;
        if (d.indirect && d.indirect->handle) {
            const void* ik = buf_key(d.indirect);
            if (!ro.count(ik) && dirty.count(ik)) hazard = true;
        }
        if (!hazard) {
            for (const mtl::Arg& arg : d.args) {
                if (arg.buf && arg.buf->handle) {
                    const void* k = buf_key(arg.buf);
                    if (!ro.count(k) && dirty.count(k)) {
                        hazard = true;
                        break;
                    }
                }
            }
        }
        if (hazard) {
            dirty.clear();
        } else {
            d.barrier = false;
            ++removed;
        }
        mark_writes(i);
    }
    return removed;
}

CachedWindowGraph* WindowGraphCache::find(const WindowCacheKey& key) {
    auto it = cache_.find(key);
    return it == cache_.end() ? nullptr : &it->second;
}

CachedWindowGraph& WindowGraphCache::insert(const WindowCacheKey& key, const std::vector<mtl::Dispatch>& ds,
                                            std::vector<PatchSite> patches, bool prune_barriers,
                                            const std::vector<uint32_t>* write_arg_masks,
                                            const std::vector<const void*>* ro_handles) {
    std::vector<mtl::Dispatch> work;
    const std::vector<mtl::Dispatch>* src = &ds;
    if (prune_barriers) {
        work = ds;
        prune_redundant_barriers(work, write_arg_masks, ro_handles);
        src = &work;
    }
    CachedWindowGraph& entry = cache_[key];
    entry.flat.clear();
    entry.flat.reserve(src->size());
    for (const mtl::Dispatch& d : *src) {
        mtl::FlatDispatch fd;
        fd.p = d.p;
        fd.grid[0] = d.grid[0]; fd.grid[1] = d.grid[1]; fd.grid[2] = d.grid[2];
        fd.tg[0] = d.tg[0];     fd.tg[1] = d.tg[1];     fd.tg[2] = d.tg[2];
        fd.tg_mem = d.tg_mem;
        fd.indirect = d.indirect;
        fd.ind_off = d.ind_off;
        fd.barrier = d.barrier;
        for (const mtl::Arg& a : d.args) {
            if (!a.buf && a.bytes.size() > sizeof(mtl::FlatArg::val)) {
                std::fprintf(stderr, "WindowGraphCache::insert: inline arg of %zu bytes exceeds FlatArg[64] in %s\n",
                             a.bytes.size(), d.p ? d.p->name.c_str() : "?");
                std::abort();
            }
            fd.push_arg(mtl::FlatArg::from_arg(a));
        }
        entry.flat.push_back(fd);
    }
    entry.patches = std::move(patches);
    entry.replay_count = 0;
    return entry;
}

double WindowGraphCache::replay(mtl::Context& cx, CachedWindowGraph& entry, V2DispatchStats* stats) {
    ++entry.replay_count;
    if (stats) stats->wcache_hits.fetch_add(1, std::memory_order_relaxed);
    return cx.run_graph_flat(entry.flat.data(), entry.flat.size());
}

// ====================================================================================================================
// 4. Persistent 4-Thread Engram Worker Pool
// ====================================================================================================================
EngramThreadPool::EngramThreadPool(int n_workers) {
    const int n = std::max(1, n_workers);
    slots_.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        auto s = std::make_unique<WorkerSlot>();
        WorkerSlot* raw = s.get();
        s->th = std::thread([this, raw] { worker_loop(raw); });
        slots_.push_back(std::move(s));
    }
}

EngramThreadPool::~EngramThreadPool() {
    for (auto& s : slots_) {
        {
            std::lock_guard<std::mutex> lk(s->mu);
            s->stop = true;
        }
        s->cv_work.notify_one();
    }
    for (auto& s : slots_) {
        if (s->th.joinable()) s->th.join();
    }
}

void EngramThreadPool::worker_loop(WorkerSlot* s) {
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv_work.wait(lk, [&] { return s->stop || s->submitted_gen > s->completed_gen; });
            if (s->stop && s->submitted_gen == s->completed_gen) return;
            job = std::move(s->fn);
        }
        if (job) job();
        {
            std::lock_guard<std::mutex> lk(s->mu);
            ++s->completed_gen;
        }
        jobs_completed_.fetch_add(1, std::memory_order_relaxed);
        s->cv_done.notify_one();
    }
}

void EngramThreadPool::submit(int slot, std::function<void()> fn) {
    const double t0 = now_us();
    WorkerSlot* s = slots_[(size_t)slot % slots_.size()].get();
    {
        std::unique_lock<std::mutex> lk(s->mu);
        // Ensure prior job on this slot completed before reusing slot
        s->cv_done.wait(lk, [&] { return s->completed_gen == s->submitted_gen; });
        s->fn = std::move(fn);
        ++s->submitted_gen;
    }
    jobs_submitted_.fetch_add(1, std::memory_order_relaxed);
    s->cv_work.notify_one();
    const double dt = now_us() - t0;
    std::lock_guard<std::mutex> slk(stat_mu_);
    submit_us_ += dt;
}

double EngramThreadPool::wait(int slot) {
    const double t0 = now_us();
    WorkerSlot* s = slots_[(size_t)slot % slots_.size()].get();
    {
        std::unique_lock<std::mutex> lk(s->mu);
        s->cv_done.wait(lk, [&] { return s->completed_gen == s->submitted_gen; });
    }
    const double dt = now_us() - t0;
    std::lock_guard<std::mutex> slk(stat_mu_);
    wait_us_ += dt;
    return dt;
}

void EngramThreadPool::wait_all() {
    for (int i = 0; i < (int)slots_.size(); ++i) wait(i);
}

EngramThreadPool::Stats EngramThreadPool::stats() const {
    Stats st;
    st.jobs_submitted = jobs_submitted_.load(std::memory_order_relaxed);
    st.jobs_completed = jobs_completed_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> slk(stat_mu_);
    st.submit_us = submit_us_;
    st.wait_us = wait_us_;
    return st;
}

void EngramThreadPool::reset_stats() {
    jobs_submitted_.store(0, std::memory_order_relaxed);
    jobs_completed_.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> slk(stat_mu_);
    submit_us_ = 0.0;
    wait_us_ = 0.0;
}

}  // namespace strata::hy4_flash::v2
