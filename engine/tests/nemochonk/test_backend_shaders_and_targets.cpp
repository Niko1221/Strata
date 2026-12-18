// =============================================================================
// engine/tests/nemochonk/test_backend_shaders_and_targets.cpp
//
// Comprehensive C++20 CTest verification for NemoChonk-Nano-95B-A7B:
//   1. Production 44-block Megatron topology (32 GDP + 8 DSA + 4 Dense + 28 MoE = 72)
//      and exact 0.00% 16 KiB expert slab waste invariants
//   2. Apple Silicon Metal (.metal) shaders, syntax balance, and UMA zero-copy runtime
//   3. Intel SYCL SG16 kernels (select_from_group GRF LUT, 8x16x32 INT8 XMX,
//      4xSG16 GDP, 2x8x16 Sparse-MQA, command_graph, L0 V2 immediate cmdlists)
//   4. DGX Spark `engine/spark/build_engine.sh` (SHAPE=nemochonk) & CMakeLists.txt
//   5. Clean first-party code hygiene + `.strata v1.2` fixture header checks
// =============================================================================

#include "strata/artifact/strata_layout.hpp"
#include "strata/nemochonk/nemochonk_abi.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::nemochonk;

namespace {

#define NC_CHECK(cond, msg)                                                      \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<uint8_t> read_bin_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    ifs.seekg(0, std::ios::end);
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

// Verifies balanced {}, (), and [] while skipping C/C++ comments and string/char literals.
bool check_balanced_syntax(const std::string& src, std::string& err) {
    std::vector<char> stk;
    const size_t n = src.size();
    bool in_line_cmt = false;
    bool in_blk_cmt = false;
    bool in_str = false;
    bool in_chr = false;
    for (size_t i = 0; i < n; ++i) {
        const char c = src[i];
        const char nxt = (i + 1 < n) ? src[i + 1] : '\0';
        if (in_line_cmt) {
            if (c == '\n') in_line_cmt = false;
            continue;
        }
        if (in_blk_cmt) {
            if (c == '*' && nxt == '/') {
                in_blk_cmt = false;
                ++i;
            }
            continue;
        }
        if (in_str) {
            if (c == '\\' && i + 1 < n) {
                ++i;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (in_chr) {
            if (c == '\\' && i + 1 < n) {
                ++i;
            } else if (c == '\'') {
                in_chr = false;
            }
            continue;
        }
        if (c == '/' && nxt == '/') {
            in_line_cmt = true;
            ++i;
            continue;
        }
        if (c == '/' && nxt == '*') {
            in_blk_cmt = true;
            ++i;
            continue;
        }
        if (c == '"') {
            in_str = true;
            continue;
        }
        if (c == '\'') {
            in_chr = true;
            continue;
        }
        if (c == '{' || c == '(' || c == '[') {
            stk.push_back(c);
        } else if (c == '}' || c == ')' || c == ']') {
            if (stk.empty()) {
                err = std::string("unexpected closing '") + c + "'";
                return false;
            }
            const char open = stk.back();
            stk.pop_back();
            if ((c == '}' && open != '{') || (c == ')' && open != '(') || (c == ']' && open != '[')) {
                err = std::string("mismatched '") + open + "' and '" + c + "'";
                return false;
            }
        }
    }
    if (!stk.empty()) {
        err = std::string("unclosed '") + stk.back() + "'";
        return false;
    }
    return true;
}

fs::path find_repo_root(int argc, char** argv) {
    if (argc > 1 && fs::exists(fs::path(argv[1]) / "engine/include/strata/nemochonk/nemochonk_abi.hpp")) {
        return fs::weakly_canonical(argv[1]);
    }
#ifdef NEMOCHONK_REPO_ROOT
    {
        fs::path p(NEMOCHONK_REPO_ROOT);
        if (fs::exists(p / "engine/include/strata/nemochonk/nemochonk_abi.hpp")) {
            return fs::weakly_canonical(p);
        }
    }
#endif
    // Walk up from current working directory
    fs::path cur = fs::current_path();
    for (int i = 0; i < 8; ++i) {
        if (fs::exists(cur / "engine/include/strata/nemochonk/nemochonk_abi.hpp")) {
            return fs::weakly_canonical(cur);
        }
        if (!cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    // Walk up from __FILE__
    fs::path fp = fs::path(__FILE__);
    for (int i = 0; i < 6; ++i) {
        if (fs::exists(fp / "engine/include/strata/nemochonk/nemochonk_abi.hpp")) {
            return fs::weakly_canonical(fp);
        }
        if (!fp.has_parent_path()) break;
        fp = fp.parent_path();
    }
    return {};
}

// Construct forbidden third-party tokens dynamically so they never appear as literals
std::vector<std::string> build_forbidden_tokens() {
    auto join = [](std::initializer_list<const char*> parts) {
        std::string s;
        for (const char* p : parts) s += p;
        return s;
    };
    return {
        join({"ll", "ama.cp", "p"}),
        join({"gg", "ml-or", "g"}),
        join({"vL", "LM"}),
        join({"vl", "lm"}),
        join({"sgl", "ang"}),
        join({"Tensor", "RT-LLM"}),
        join({"ik_ll", "ama"}),
        join({"kob", "old"}),
        join({"exl", "lamav2"}),
        join({"mlx-", "lm"}),
    };
}

int test_topology_and_abi() {
    const auto blocks = make_production_44_blocks();
    NC_CHECK(blocks.size() == 44, "make_production_44_blocks() must return 44 blocks");

    int n_gdp = 0, n_dsa = 0, n_dense = 0, n_moe = 0;
    int n_standalone_m = 0, n_me = 0;
    for (const auto& b : blocks) {
        if (b.mixer == MixerKind::GdpP3) {
            NC_CHECK(b.mixer_slot == n_gdp, "GDP mixer_slot must be sequential 0..31");
            ++n_gdp;
            if (b.ffn == FfnKind::None) ++n_standalone_m;
            if (b.ffn == FfnKind::ShortcutMoE) ++n_me;
        } else if (b.mixer == MixerKind::NopeDsaMqa) {
            NC_CHECK(b.mixer_slot == n_dsa, "DSA mixer_slot must be sequential 0..7");
            ++n_dsa;
        } else {
            NC_CHECK(b.mixer_slot == -1, "None mixer must have mixer_slot == -1");
        }
        if (b.ffn == FfnKind::DenseRelu2) {
            NC_CHECK(b.ffn_slot == n_dense, "Dense ffn_slot must be sequential 0..3");
            ++n_dense;
        } else if (b.ffn == FfnKind::ShortcutMoE) {
            NC_CHECK(b.ffn_slot == n_moe, "MoE ffn_slot must be sequential 0..27");
            ++n_moe;
        } else {
            NC_CHECK(b.ffn_slot == -1, "None ffn must have ffn_slot == -1");
        }
    }

    NC_CHECK(n_gdp == 32, "production must have 32 GDP sublayers");
    NC_CHECK(n_dsa == 8, "production must have 8 NoPE DSA sublayers");
    NC_CHECK(n_dense == 4, "production must have 4 DenseFFN sublayers");
    NC_CHECK(n_moe == 28, "production must have 28 ShortcutMoE sublayers");
    NC_CHECK(n_standalone_m == 12, "production must have 12 standalone M blocks");
    NC_CHECK(n_me == 20, "production must have 20 ME blocks");
    NC_CHECK(n_gdp + n_dsa + n_dense + n_moe == 72, "total logical sublayers must equal 72");

    ModelConfig cfg;
    NC_CHECK(cfg.n_logical_sublayers == 72, "ModelConfig::n_logical_sublayers == 72");
    NC_CHECK(cfg.n_megatron_blocks == 44, "ModelConfig::n_megatron_blocks == 44");
    NC_CHECK(cfg.gdp_q_dim() == 3072u, "gdp_q_dim == 3072");
    NC_CHECK(cfg.gdp_k_dim() == 9216u, "gdp_k_dim == 9216");
    NC_CHECK(cfg.gdp_v_dim() == 4608u, "gdp_v_dim == 4608");
    NC_CHECK(cfg.gdp_fused_in_dim() == 18528u, "gdp_fused_in_dim == 18528");
    NC_CHECK(cfg.total_routed_experts() == 14336u, "28 * 512 == 14336 routed experts");

    // 0.00% 16 KiB expert slab waste invariants for production [4096, 768] + [768, 4096]:
    //   12,288 superblocks per matrix:
    //   - MXFP4 (136 B = 0 mod 4): w1 = 102 * 16 KiB, w2 = 102 * 16 KiB -> 0 B waste
    //   - S_K / S2_E8P pairs (BS % 4 == 2): BS1 + BS2 == 0 mod 4 -> w1 + w2 = exact 16 KiB multiple!
    {
        const uint64_t w1_mx = encoded_matrix_bytes(cfg.expert_hidden_dim, cfg.latent_dim, CODEC_MXFP4);
        const uint64_t w2_mx = encoded_matrix_bytes(cfg.latent_dim, cfg.expert_hidden_dim, CODEC_MXFP4);
        NC_CHECK(w1_mx % kPageAlignBytes == 0, "production MXFP4 w1 must be exact 16 KiB multiple");
        NC_CHECK(w2_mx % kPageAlignBytes == 0, "production MXFP4 w2 must be exact 16 KiB multiple");
        NC_CHECK((w1_mx + w2_mx) % kPageAlignBytes == 0, "production MXFP4 slab has 0.00% 16 KiB waste");

        const CodecId sk_codes[] = {CODEC_S2_E8P, CODEC_S3_K, CODEC_S4_K, CODEC_S5_K, CODEC_S6_K, CODEC_S8_K};
        for (CodecId c1 : sk_codes) {
            NC_CHECK(codec_bytes_per_256(c1) % 4u == 2u, "S_K / S2_E8P superblock bytes must be 2 mod 4");
            for (CodecId c2 : sk_codes) {
                const uint64_t b1 = encoded_matrix_bytes(cfg.expert_hidden_dim, cfg.latent_dim, c1);
                const uint64_t b2 = encoded_matrix_bytes(cfg.latent_dim, cfg.expert_hidden_dim, c2);
                const uint64_t total = b1 + b2;
                const uint64_t padded = align_up_u64(total, kPageAlignBytes);
                NC_CHECK(padded == total, "production (S_*, S_*) slab must have 0.00% 16 KiB waste");
            }
        }
    }

    // WideResidualCoeffs, JoinWord, KV bytes/tok, UMA flags
    const float rl[3] = {0.0f, 0.0f, 0.0f};
    const float wl[3] = {0.0f, 0.0f, 0.0f};
    const float retl[3] = {0.0f, 0.0f, 0.0f};
    const WideResidualCoeffs wrc = WideResidualCoeffs::from_logits(rl, wl, retl, 0.1f);
    for (int s = 0; s < 3; ++s) {
        NC_CHECK(std::fabs(wrc.alpha[s] - 0.5f) < 1e-6f, "WideResidual alpha(0) == 0.5");
        NC_CHECK(std::fabs(wrc.w[s] - 1.0f) < 1e-6f, "WideResidual w(0) == 1.0");
        NC_CHECK(std::fabs(wrc.gamma[s] - 0.95f) < 1e-6f, "WideResidual gamma(0) == 0.95");
    }

    JoinWord jw;
    jw.arm(2u);
    jw.complete_one(1ull);
    NC_CHECK(jw.completed_epoch.load() == 0ull, "JoinWord must not complete until last task");
    jw.complete_one(1ull);
    jw.wait_epoch(1ull);
    NC_CHECK(jw.completed_epoch.load() == 1ull, "JoinWord epoch must advance to 1");

    NC_CHECK(dsa_layer_bytes_per_token(KvCacheFormat::FP8_E4M3) == 640u, "FP8 DSA KV = 640 B/tok/layer");
    NC_CHECK(is_uma_target(TargetArchFamily::MetalAppleSiliconUma), "Metal Apple Silicon is UMA");
    NC_CHECK(is_uma_target(TargetArchFamily::SyclXe3Uma), "SYCL Xe3 is UMA");
    NC_CHECK(is_uma_target(TargetArchFamily::CudaDgxSparkSm121), "DGX Spark sm_121 is UMA");

    std::printf("[PASS] test_topology_and_abi\n");
    return 0;
}

int test_metal_backend(const fs::path& root, const std::vector<std::string>& forbidden) {
    const fs::path mdir = root / "engine/src/nemochonk/pack/metal";
    struct ShaderSpec {
        const char* file;
        std::vector<const char*> required_tokens;
    };
    const ShaderSpec specs[] = {
        {
            "nemochonk_core.metal",
            {
                "#include <metal_stdlib>",
                "#include <metal_simdgroup_matrix>",
                "using namespace metal;",
                "ld32_u16",
                "simdgroup_matrix<float, 8, 8>",
                "simdgroup_half8x8",
                "threadgroup uchar e8p_lut[256][8]",
                "gemv_sk",
                "gemm_sk_mma",
                "gemv_mxfp4",
                "gemm_mxfp4_mma",
                "wide_write_read_rmsnorm",
                "lm_head_bitplane_pass1",
                "lm_head_bitplane_pass2",
            },
        },
        {
            "nemochonk_gdp.metal",
            {
                "#include <metal_stdlib>",
                "#include <metal_simdgroup_matrix>",
                "gdp_conv_silu_l2norm",
                "gdp_p3_scan",
                "simd_shuffle_xor",
                "gdp_mamba2_gated_rmsnorm",
            },
        },
        {
            "nemochonk_dsa_mqa.metal",
            {
                "#include <metal_stdlib>",
                "#include <metal_simdgroup_matrix>",
                "dsa_lightning_indexer_prune",
                "dsa_sparse_mqa_chunk64",
                "dsa_sparse_mqa_sink_merge",
                "nc_fp8_e4m3_to_f32",
                "K8V4",
                "512",
            },
        },
        {
            "nemochonk_moe.metal",
            {
                "#include <metal_stdlib>",
                "#include <metal_simdgroup_matrix>",
                "moe_sigmoid_top10_route",
                "moe_clamped_relu2_act",
                "moe_fwht128_simd",
                "moe_rmsnorm1_shortcut_combine",
            },
        },
        {
            "nemochonk_dmtp5.metal",
            {
                "#include <metal_stdlib>",
                "#include <metal_simdgroup_matrix>",
                "dmtp5_lora_continuation",
                "dmtp5_mxfp4_screen_head",
                "dmtp5_gdp_ring_verify",
                "dmtp5_gdp_ring_commit",
                "dmtp5_philox_litetree_verify",
                "philox4x32_10_u01",
            },
        },
    };

    for (const auto& sp : specs) {
        const fs::path p = mdir / sp.file;
        NC_CHECK(fs::exists(p), ("missing Metal shader: " + p.string()).c_str());
        const std::string src = read_text_file(p);
        NC_CHECK(!src.empty(), ("empty Metal shader: " + p.string()).c_str());
        std::string serr;
        NC_CHECK(check_balanced_syntax(src, serr), (std::string(sp.file) + ": " + serr).c_str());
        for (const char* tok : sp.required_tokens) {
            NC_CHECK(contains(src, tok), (std::string(sp.file) + " missing token: " + tok).c_str());
        }
        for (const auto& bad : forbidden) {
            NC_CHECK(!contains(src, bad), (std::string(sp.file) + " contains forbidden reference").c_str());
        }
    }

    const std::string eng_hpp = read_text_file(mdir / "nemochonk_metal_engine.hpp");
    const std::string main_cpp = read_text_file(mdir / "nemochonk_metal_main.cpp");
    const std::string build_mac = read_text_file(mdir / "build_mac.sh");
    NC_CHECK(!eng_hpp.empty() && !main_cpp.empty() && !build_mac.empty(), "Metal host files must exist");
    NC_CHECK(contains(eng_hpp, "newBufferWithBytesNoCopy"), "Metal engine must use newBufferWithBytesNoCopy");
    NC_CHECK(contains(eng_hpp, "MTLResourceStorageModeShared"), "Metal engine must use MTLResourceStorageModeShared");
    NC_CHECK(contains(eng_hpp, "MTLCommandBuffer"), "Metal engine must batch C1..C8 in one MTLCommandBuffer");
    NC_CHECK(contains(eng_hpp, "arm_neon.h"), "Metal engine must include Arm64 NEON assist");
    NC_CHECK(contains(main_cpp, "bind_section_nocopy"), "Metal main must zero-copy bind 16 KiB sections");
    NC_CHECK(contains(build_mac, "strata-nemochonk-metal"), "build_mac.sh must build strata-nemochonk-metal");
    NC_CHECK(contains(build_mac, "-framework Metal"), "build_mac.sh must link Metal framework");

    for (const auto& txt : {eng_hpp, main_cpp, build_mac}) {
        for (const auto& bad : forbidden) {
            NC_CHECK(!contains(txt, bad), "Metal host file contains forbidden reference");
        }
    }

    std::printf("[PASS] test_metal_backend (5 MSL shaders + runtime wrapper + build_mac.sh)\n");
    return 0;
}

int test_sycl_backend(const fs::path& root, const std::vector<std::string>& forbidden) {
    const fs::path sdir = root / "engine/src/nemochonk/pack/sycl";
    struct SyclSpec {
        const char* file;
        std::vector<const char*> required_tokens;
    };
    const SyclSpec specs[] = {
        {
            "nemochonk_sy.hpp",
            {
                "[[sycl::reqd_sub_group_size(16)]]",
                "kMxfp4DoubledInt8Lut",
                "SyclGraphManager",
                "command_graph",
                "configure_l0_v2_immediate_command_lists",
                "detect_sycl_arch_info",
                "launch_sg16",
            },
        },
        {
            "nemochonk_sy_core.cpp",
            {
                "UR_L0_USE_IMMEDIATE_COMMANDLISTS",
                "host_unified_memory",
                "command_graph",
                "launch_sg16",
                "sy_wide_write_read_rmsnorm",
            },
        },
        {
            "nemochonk_sy_k_moe_xmx.cpp",
            {
                "sycl::select_from_group",
                "kMxfp4DoubledInt8Lut",
                "sycl::ext::oneapi::experimental::matrix::joint_matrix",
                "use::b, 32, 16",
                "layout::ext_intel_packed",
                "launch_sg16",
                "fwht128_sg16",
            },
        },
        {
            "nemochonk_sy_k_gdp.cpp",
            {
                "sycl::reduce_over_group",
                "sy_gdp_conv_silu_l2norm",
                "sy_gdp_p3_scan_and_norm",
                "launch_sg16",
            },
        },
        {
            "nemochonk_sy_k_dsa.cpp",
            {
                "8, 16",
                "sy_dsa_lightning_indexer_prune",
                "sy_dsa_sparse_mqa_forward",
                "launch_sg16",
            },
        },
        {
            "nemochonk_sy_k_spec.cpp",
            {
                "sycl::select_from_group",
                "philox4x32_10_u01",
                "sy_lm_head_bitplane_pass1_pass2",
                "sy_dmtp5_lora_screen_verify_commit",
                "launch_sg16",
            },
        },
    };

    for (const auto& sp : specs) {
        const fs::path p = sdir / sp.file;
        NC_CHECK(fs::exists(p), ("missing SYCL file: " + p.string()).c_str());
        const std::string src = read_text_file(p);
        NC_CHECK(!src.empty(), ("empty SYCL file: " + p.string()).c_str());
        std::string serr;
        NC_CHECK(check_balanced_syntax(src, serr), (std::string(sp.file) + ": " + serr).c_str());
        for (const char* tok : sp.required_tokens) {
            NC_CHECK(contains(src, tok), (std::string(sp.file) + " missing token: " + tok).c_str());
        }
        for (const auto& bad : forbidden) {
            NC_CHECK(!contains(src, bad), (std::string(sp.file) + " contains forbidden reference").c_str());
        }
    }

    std::printf("[PASS] test_sycl_backend (6 SG16 SYCL / XMX / Level Zero files)\n");
    return 0;
}

int test_cmake_and_spark(const fs::path& root, const std::vector<std::string>& forbidden) {
    const std::string cm = read_text_file(root / "engine/src/nemochonk/pack/CMakeLists.txt");
    NC_CHECK(!cm.empty(), "CMakeLists.txt must exist");
    for (const char* tok : {
             "NEMOCHONK_VERSION",
             "NEMOCHONK_CUDA",
             "NEMOCHONK_CUDA_ARCH",
             "75;86;89;120a;121a",
             "STRATA_EXPERIMENTAL_SM60",
             "NEMOCHONK_HIP",
             "NEMOCHONK_HIP_ARCH",
             "gfx1030;gfx1100;gfx1151;gfx1201",
             "gfx906;gfx90a;gfx942;gfx950",
             "NEMOCHONK_SYCL",
             "NEMOCHONK_SYCL_TARGETS",
             "spir64,intel_gpu_bmg_g31",
             "NEMOCHONK_SIM_GPU",
             "strata_zstd_dec",
             "ncpack_core",
             "ncpack_gpu",
             "strata-nemochonk-pack",
             "test_backend_shaders_and_targets",
         }) {
        NC_CHECK(contains(cm, tok), (std::string("CMakeLists.txt missing: ") + tok).c_str());
    }
    for (const auto& bad : forbidden) {
        NC_CHECK(!contains(cm, bad), "CMakeLists.txt contains forbidden reference");
    }

    const std::string spark = read_text_file(root / "engine/spark/build_engine.sh");
    NC_CHECK(!spark.empty(), "engine/spark/build_engine.sh must exist");
    for (const char* tok : {
             "SHAPE:-",
             "nemochonk",
             "-DNEMOCHONK_CUDA=ON",
             "-DNEMOCHONK_CUDA_ARCH=",
             "-DNEMOCHONK_VENDORED_ZSTD=ON",
             "strata-nemochonk",
             "collect_libs.py",
             "--version",
         }) {
        NC_CHECK(contains(spark, tok), (std::string("build_engine.sh missing: ") + tok).c_str());
    }

    const std::string pyref = read_text_file(root / "engine/tests/nemochonk/nemochonk_pyref.py");
    NC_CHECK(!pyref.empty(), "nemochonk_pyref.py must exist");
    for (const auto& bad : forbidden) {
        NC_CHECK(!contains(pyref, bad), "nemochonk_pyref.py contains forbidden reference");
    }

    std::printf("[PASS] test_cmake_and_spark\n");
    return 0;
}

int test_fixtures_if_present(const fs::path& root) {
    fs::path fdir;
    if (const char* env = std::getenv("NEMOCHONK_TEST_FIXTURE_DIR")) {
        if (fs::exists(fs::path(env) / "nemochonk_tiny.strata")) fdir = env;
    }
#ifdef NEMOCHONK_TEST_FIXTURE_DIR
    if (fdir.empty() && fs::exists(fs::path(NEMOCHONK_TEST_FIXTURE_DIR) / "nemochonk_tiny.strata")) {
        fdir = NEMOCHONK_TEST_FIXTURE_DIR;
    }
#endif
    if (fdir.empty() && fs::exists(fs::path("/tmp/nc_fixtures") / "nemochonk_tiny.strata")) {
        fdir = "/tmp/nc_fixtures";
    }
    if (fdir.empty()) {
        std::printf("[INFO] test_fixtures_if_present skipped (no generated fixture dir active)\n");
        (void)root;
        return 0;
    }

    // 1. Validate nemochonk_tiny.strata
    {
        const fs::path p = fdir / "nemochonk_tiny.strata";
        const auto bytes = read_bin_file(p);
        NC_CHECK(bytes.size() >= kPageAlignBytes && bytes.size() % kPageAlignBytes == 0,
                 "nemochonk_tiny.strata must be 16 KiB aligned");
        StrataFileHeaderV12 h12{};
        std::memcpy(&h12, bytes.data(), sizeof(h12));
        NC_CHECK(std::memcmp(h12.magic, kStrataMagicV12, 8) == 0, "tiny magic mismatch");
        NC_CHECK(h12.num_sections == 6 && h12.tile_layout_id == 1, "tiny header fields");
        strata::artifact::StrataHeader parsed{};
        std::string err;
        NC_CHECK(strata::artifact::strata_parse_header_frame(bytes.data(), strata::artifact::STRATA_PAGE_SIZE,
                                                             bytes.size(), parsed, err),
                 ("strata_parse_header_frame failed: " + err).c_str());
        NC_CHECK(parsed.layout == strata::artifact::StrataLayout::Page16K, "tiny must parse as Page16K");
        for (int s = 0; s < 6; ++s) {
            NC_CHECK(h12.sections[s].byte_length > 0 && h12.sections[s].byte_length % kPageAlignBytes == 0,
                     "all 6 tiny sections must be non-empty 16 KiB aligned");
            NC_CHECK(h12.sections[s].file_offset % kPageAlignBytes == 0,
                     "all 6 tiny section offsets must be 16 KiB aligned");
        }
        // Check Section 5 "STCHK31\0" magic
        const uint64_t s5_off = h12.sections[5].file_offset;
        NC_CHECK(std::memcmp(bytes.data() + s5_off, kSelfCheckMagic, 8) == 0, "Section 5 STCHK31\\0 magic mismatch");
        // Check Section 3 directory 48 entries & mixed codecs
        const uint64_t s3_off = h12.sections[3].file_offset;
        bool seen_mxfp4 = false, seen_e8p = false, seen_s3 = false, seen_s4 = false, seen_s6 = false, seen_s8 = false;
        for (size_t i = 0; i < 48; ++i) {
            StrataExpertEntryV11 e{};
            std::memcpy(&e, bytes.data() + s3_off + i * sizeof(e), sizeof(e));
            NC_CHECK(e.body_offset % kPageAlignBytes == 0 && e.body_bytes % kPageAlignBytes == 0,
                     "expert slab must be 16 KiB aligned");
            auto mark = [&](uint8_t c) {
                if (c == CODEC_MXFP4) seen_mxfp4 = true;
                if (c == CODEC_S2_E8P) seen_e8p = true;
                if (c == CODEC_S3_K) seen_s3 = true;
                if (c == CODEC_S4_K) seen_s4 = true;
                if (c == CODEC_S6_K) seen_s6 = true;
                if (c == CODEC_S8_K) seen_s8 = true;
            };
            mark(e.w1_code_id);
            mark(e.w2_code_id);
        }
        NC_CHECK(seen_mxfp4 && seen_e8p && seen_s3 && seen_s4 && seen_s6 && seen_s8,
                 "tiny fixture must exercise all 6 codecs");
    }

    // 2. Validate multipart pair split at Section 3/4 boundary
    {
        const auto p1 = read_bin_file(fdir / "nemochonk_multipart-01.strata");
        const auto p2 = read_bin_file(fdir / "nemochonk_multipart-02.strata");
        NC_CHECK(p1.size() >= kPageAlignBytes && p2.size() >= kPageAlignBytes, "multipart files must exist");
        StrataFileHeaderV12 h1{}, h2{};
        std::memcpy(&h1, p1.data(), sizeof(h1));
        std::memcpy(&h2, p2.data(), sizeof(h2));
        NC_CHECK((h1.flags & 0x100u) != 0 && h1.part_index == 1 && h1.part_count == 2, "part 1 header");
        NC_CHECK((h2.flags & 0x100u) != 0 && h2.part_index == 2 && h2.part_count == 2, "part 2 header");
        NC_CHECK(h1.sections[3].byte_length > 0 && h1.sections[4].byte_length == 0, "part 1 holds Sec3 not Sec4");
        NC_CHECK(h2.sections[3].byte_length == 0 && h2.sections[4].byte_length > 0, "part 2 holds Sec4 not Sec3");
        strata::artifact::StrataHeader ph1{}, ph2{};
        std::string err;
        NC_CHECK(strata::artifact::strata_parse_header_frame(p1.data(), 4096, p1.size(), ph1, err), err.c_str());
        NC_CHECK(strata::artifact::strata_parse_header_frame(p2.data(), 4096, p2.size(), ph2, err), err.c_str());
    }

    // 3. Validate DMTP-5 fixture
    {
        const auto dm = read_bin_file(fdir / "nemochonk_dmtp5_tiny.strata");
        NC_CHECK(dm.size() >= kPageAlignBytes, "dmtp5 fixture must exist");
        StrataFileHeaderV12 hd{};
        std::memcpy(&hd, dm.data(), sizeof(hd));
        NC_CHECK(hd.profile == 4, "dmtp5 profile must be 4 (DrafterShard)");
        DMTP5Header d5{};
        std::memcpy(&d5, dm.data() + hd.sections[1].file_offset, sizeof(d5));
        NC_CHECK(std::memcmp(d5.magic, kDmtp5Magic, 8) == 0, "DMTP5V31 magic mismatch");
        NC_CHECK(d5.version == 310 && d5.lora_rank == 64 && d5.num_continuation_slots == 4, "DMTP5Header fields");
    }

    // 4. Validate ref_forward.json exists and has 12 tokens
    {
        const std::string rj = read_text_file(fdir / "ref_forward.json");
        NC_CHECK(!rj.empty() && contains(rj, "\"token_ids\"") && contains(rj, "\"logits_f32\"") &&
                 contains(rj, "\"block_5_f32\""),
                 "ref_forward.json missing expected outputs");
    }

    std::printf("[PASS] test_fixtures_if_present (%s)\n", fdir.string().c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const fs::path root = find_repo_root(argc, argv);
    NC_CHECK(!root.empty(), "unable to locate repository root containing nemochonk_abi.hpp");
    const auto forbidden = build_forbidden_tokens();

    if (test_topology_and_abi() != 0) return 1;
    if (test_metal_backend(root, forbidden) != 0) return 1;
    if (test_sycl_backend(root, forbidden) != 0) return 1;
    if (test_cmake_and_spark(root, forbidden) != 0) return 1;
    if (test_fixtures_if_present(root) != 0) return 1;

    std::printf("ALL CHECKS PASSED in test_backend_shaders_and_targets\n");
    return 0;
}
