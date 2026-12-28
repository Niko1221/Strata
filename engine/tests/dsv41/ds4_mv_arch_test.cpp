// engine/tests/dsv41/ds4_mv_arch_test.cpp
// Pure host C++20 unit test for multi-vendor per-architecture separation, Vision CPU/GPU policy,
// DSpark-3 adaptive backoff, Zero-VRAM Suffix Lookahead, and 4-format Engram binding.
#include "strata/dsv41/mv_arch.hpp"
#include "strata/dsv41/mv_gguf.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace strata::ds4::mv;
int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)
}  // namespace

int main() {
    // 1. Strict 4-arch AMD HIP separation: RDNA4 != RDNA3 != RDNA35 != RDNA2
    const auto r4  = hip_arch_tuning(classify_hip_gcn_arch("gfx1201"));
    const auto r3  = hip_arch_tuning(classify_hip_gcn_arch("gfx1100"));
    const auto r35 = hip_arch_tuning(classify_hip_gcn_arch("gfx1151"));
    const auto r2  = hip_arch_tuning(classify_hip_gcn_arch("gfx1031"));
    CHECK(r4.arch == HipArch::RDNA4 && r4.has_wmma_gfx12 && r4.verify_max_tokens == 64, "RDNA4 tuning mismatch");
    CHECK(r3.arch == HipArch::RDNA3 && r3.has_wmma_f16 && !r3.has_wmma_gfx12 && !r3.is_uma, "RDNA3 tuning mismatch");
    CHECK(r35.arch == HipArch::RDNA35 && r35.is_uma && r35.engram_hot_pool_mib == 2048, "RDNA35 UMA tuning mismatch");
    CHECK(r2.arch == HipArch::RDNA2 && !r2.has_wmma_f16 && r2.verify_max_tokens == 8, "RDNA2 tuning mismatch");
    CHECK(r4.q10_warps_per_block != r3.q10_warps_per_block || r4.verify_max_tokens != r3.verify_max_tokens, "RDNA4 == RDNA3");
    CHECK(r3.is_uma != r35.is_uma, "RDNA3 == RDNA35");
    CHECK(r3.has_wmma_f16 != r2.has_wmma_f16, "RDNA3 == RDNA2");

    // 2. Apple Metal M1..M5 separation
    const auto m5 = metal_arch_tuning(classify_metal_device_name("Apple M5 Max"));
    const auto m1 = metal_arch_tuning(classify_metal_device_name("Apple M1 Max"));
    CHECK(m5.arch == MetalArch::M5 && m5.has_metal4_na && m5.is_uma, "Apple M5 tuning mismatch");
    CHECK(m1.arch == MetalArch::M1 && !m1.has_metal4_na && m1.is_uma, "Apple M1 tuning mismatch");

    // 3. Intel SYCL Xe2 vs Xe-LPG vs Xe-HPG separation
    const auto b70 = sycl_arch_tuning(classify_sycl_device_name("Intel(R) Arc(TM) Pro B70 Graphics"));
    const auto lnl = sycl_arch_tuning(classify_sycl_device_name("Intel(R) Arc(TM) 140V GPU"));
    const auto a770 = sycl_arch_tuning(classify_sycl_device_name("Intel(R) Arc(TM) A770 Graphics"));
    CHECK(b70.arch == SyclArch::Xe2BMG && b70.sub_group_size == 32 && b70.has_xmx_dpas, "Xe2 BMG tuning mismatch");
    CHECK(lnl.arch == SyclArch::XeLPG && lnl.sub_group_size == 16 && !lnl.has_xmx_dpas, "Xe-LPG tuning mismatch");
    CHECK(a770.arch == SyclArch::XeHPG && a770.sub_group_size == 16 && a770.has_xmx_dpas, "Xe-HPG tuning mismatch");

    // 4. Vision CPU/GPU policy (< 22 GiB CPU, >= 24 GiB or UMA GPU)
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    CHECK(!resolve_vision_use_gpu(VisionMode::Auto, 12 * GiB, false), "RX 6700 XT 12G must default Vision CPU");
    CHECK(!resolve_vision_use_gpu(VisionMode::Auto, 20 * GiB, false), "RX 7900 XT 20G must default Vision CPU");
    CHECK(resolve_vision_use_gpu(VisionMode::Auto, 32 * GiB, false), "R9700 / B70 32G must default Vision GPU");
    CHECK(resolve_vision_use_gpu(VisionMode::Auto, 16 * GiB, true), "UMA must default Vision GPU");
    CHECK(!resolve_vision_use_gpu(VisionMode::Cpu, 128 * GiB, true), "CPU override must win");
    CHECK(resolve_vision_use_gpu(VisionMode::Gpu, 12 * GiB, false), "GPU override must win");

    // 5. Zero-VRAM Suffix Lookahead
    SuffixLookahead sfx;
    const int32_t seq[] = {10, 20, 30, 40, 50, 60, 99, 10, 20, 30};
    sfx.push_batch(seq, sizeof(seq) / sizeof(seq[0]));
    const auto pred = sfx.speculate(3, 3, 8);
    CHECK(pred.size() == 3 && pred[0] == 40 && pred[1] == 50 && pred[2] == 60, "SuffixLookahead mismatch");

    // 6. DSpark-3 adaptive backoff
    DsparkPolicy dp;
    CHECK(dp.should_keep_active(40.0, 128.0, true, 0, 0.0), "DSpark UMA default ON");
    CHECK(!dp.should_keep_active(40.0, 12.0, false, 0, 0.0), "DSpark must back off on tight 12G card");
    CHECK(!dp.should_keep_active(10.0, 32.0, false, 20, 0.3), "DSpark must back off when acceptance drops");
    CHECK(dp.should_keep_active(10.0, 32.0, false, 20, 2.5), "DSpark stays ON when acceptance is healthy");

    // 7. Native MXFP8 Safetensors Engram binding test (F8_E4M3 + F8_E8M0)
    const auto tmp = std::filesystem::temp_directory_path() / "strata_dsv41_mv_arch_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    const auto sf_path = tmp / "model-00047-of-00048.safetensors";
    {
        const std::string json =
            "{\"model.layers.1.engram.engram_embeddings.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,256],\"data_offsets\":[0,4096]},"
            "\"model.layers.1.engram.engram_embeddings.weight_scale_inv\":{\"dtype\":\"F8_E8M0\",\"shape\":[16,8],\"data_offsets\":[4096,4224]}}";
        const uint64_t hlen = json.size();
        std::ofstream f(sf_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(json.data(), static_cast<std::streamsize>(json.size()));
        std::vector<uint8_t> z(4224, 0x38);
        f.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(z.size()));
    }
    EngramBinding eb;
    std::string err;
    CHECK(bind_engram_source(sf_path.string(), eb, err), "bind_engram_source MXFP8 failed: %s", err.c_str());
    CHECK(eb.format == EngramFormat::MXFP8 && eb.num_rows == 16 && eb.head_dim == 256 && eb.scale_bytes == 128,
          "MXFP8 Engram binding metadata mismatch");
    std::filesystem::remove_all(tmp, ec);

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ds4_mv_arch_test CHECKS PASSED!\n");
    return 0;
}
