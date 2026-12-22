// =============================================================================
// engine/src/nemochonk/nemochonk_hw_policy.cpp
//
// Full hardware capability matrix, quirk guards, WDDM/UMA VRAM reservation
// calculations, RDNA4 pre-init environment enforcement, Linux amdgpu sysfs
// telemetry, and cross-platform working-set trimming.
// =============================================================================

#include "strata/nemochonk/nemochonk_hw_policy.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace strata::nemochonk {

namespace {

bool starts_with_icase(std::string_view hay, std::string_view prefix) noexcept {
    if (hay.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        const auto c1 = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(hay[i])));
        const auto c2 = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(prefix[i])));
        if (c1 != c2) return false;
    }
    return true;
}

bool contains_icase(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (hay.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        if (starts_with_icase(hay.substr(i), needle)) return true;
    }
    return false;
}

std::string_view strip_hip_arch_suffix(std::string_view gcn_arch) noexcept {
    const size_t colon = gcn_arch.find(':');
    return colon == std::string_view::npos ? gcn_arch : gcn_arch.substr(0, colon);
}

bool is_safe_pci_bdf(std::string_view bdf) noexcept {
    if (bdf.empty() || bdf.size() > 64) return false;
    if (bdf.find("..") != std::string_view::npos) return false;
    for (char ch : bdf) {
        const auto uc = static_cast<unsigned char>(ch);
        if (!(std::isalnum(uc) || ch == ':' || ch == '.')) {
            return false;
        }
    }
    return true;
}

bool read_u64_sysfs_file(const std::filesystem::path& path, uint64_t& out_val) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string token;
    ifs >> token;
    if (token.empty()) return false;
    char* end_ptr = nullptr;
    const unsigned long long parsed = std::strtoull(token.c_str(), &end_ptr, 0);
    if (end_ptr == token.c_str() || *end_ptr != '\0') return false;
    out_val = static_cast<uint64_t>(parsed);
    return true;
}

bool set_env_var(const char* name, const char* value, bool overwrite) noexcept {
    if (!name || !value) return false;
#if defined(_WIN32)
    if (!overwrite && std::getenv(name) != nullptr) return true;
    return _putenv_s(name, value) == 0;
#else
    return ::setenv(name, value, overwrite ? 1 : 0) == 0;
#endif
}

#if defined(__linux__)
uint64_t read_linux_rss_bytes() noexcept {
    std::ifstream ifs("/proc/self/statm");
    if (!ifs.is_open()) return 0u;
    unsigned long long size_pages = 0;
    unsigned long long rss_pages = 0;
    if (!(ifs >> size_pages >> rss_pages)) return 0u;
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return 0u;
    return static_cast<uint64_t>(rss_pages) * static_cast<uint64_t>(page_sz);
}
#endif

} // namespace

const std::vector<TargetArchFamily>& all_target_arch_families() noexcept {
    static const std::vector<TargetArchFamily> kAll = {
        TargetArchFamily::CudaPascalSm60_61,
        TargetArchFamily::CudaVoltaSm70,
        TargetArchFamily::CudaTuringSm75,
        TargetArchFamily::CudaAmpereSm80_86,
        TargetArchFamily::CudaAdaSm89,
        TargetArchFamily::CudaHopperSm90a,
        TargetArchFamily::CudaBlackwellSm100_120,
        TargetArchFamily::CudaDgxSparkSm121,
        TargetArchFamily::HipCdnaGfx906,
        TargetArchFamily::HipCdnaGfx90a_942,
        TargetArchFamily::HipCdna4Gfx950,
        TargetArchFamily::HipRdna2Gfx1030,
        TargetArchFamily::HipRdna3Gfx1100,
        TargetArchFamily::HipStrixHaloGfx1151,
        TargetArchFamily::HipRdna4Gfx1201,
        TargetArchFamily::MetalAppleSiliconUma,
        TargetArchFamily::SyclXeHpg,
        TargetArchFamily::SyclXe2Battlemage,
        TargetArchFamily::SyclXe3Uma,
        TargetArchFamily::HostSimGpu,
    };
    return kAll;
}

HardwareCapabilityProfile get_hw_policy(TargetArchFamily arch) noexcept {
    return query_hw_policy(arch, -1, -1);
}

HardwareCapabilityProfile query_hw_policy(TargetArchFamily arch, int cc_major, int cc_minor) noexcept {
    HardwareCapabilityProfile p{};
    p.arch = arch;
    p.arch_name = target_arch_name(arch);
    p.warp_size = kNvidiaWarpSize;
    p.sub_group_size = kNvidiaWarpSize;
    p.uma_zero_copy = is_uma_target(arch);
    p.zero_pcie_staging = p.uma_zero_copy;
    p.stack_vram_and_ram_floors = !p.uma_zero_copy;

    switch (arch) {
        case TargetArchFamily::CudaPascalSm60_61: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_60_61";
            p.matrix_isa = MatrixIsaKind::CudaDp4aOrArith;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = 32u;
            p.sub_group_size = 32u;
            // sm_61 (GTX 10-series / P40) has native dp4a; sm_60 (P100) uses arithmetic dp4a fallback.
            const bool is_sm60 = (cc_major == 6 && cc_minor == 0);
            p.has_dp4a = !is_sm60;
            p.sm60_arith_dp4a_fallback = (cc_major < 0) || is_sm60;
            p.non_cluster_gdp = true;
            p.vram_reserve_mib = kPascalVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaVoltaSm70: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_70";
            p.matrix_isa = MatrixIsaKind::CudaWmmaFp16;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.volta_latency_pipelined_attn = true;
            p.non_cluster_gdp = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaTuringSm75: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_75";
            p.matrix_isa = MatrixIsaKind::CudaMmaM16N8K8Fp16_M8N8K16Int8;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k8_fp16 = true;
            p.m8n8k16_int8 = true;
            p.turing_active_block_topk = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaAmpereSm80_86: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_80_86";
            p.matrix_isa = MatrixIsaKind::CudaMmaM16N8K16Fp16_M16N8K32Int8;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.e2m1_sw_unpack_fp16_clamp = true;
            p.cp_async = true;
            p.peer_ampere_eligible = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaAdaSm89: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_89";
            p.matrix_isa = MatrixIsaKind::CudaAdaFp8Int8M16N8K32;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.ada_3x_prmt_e2m1_unpack = true;
            p.ue8m0_fp8_int8_m16n8k32 = true;
            p.l2_cache_pin_mib = kAdaL2CachePinMib;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaHopperSm90a: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_90a";
            p.matrix_isa = MatrixIsaKind::CudaHopperFp8Wgmma;
            p.graph_mode = GraphExecutionMode::CudaGraphStandard;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.hopper_fp8_wgmma = true;
            p.tma = true;
            p.pdl = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaBlackwellSm100_120: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_100_120";
            p.matrix_isa = MatrixIsaKind::CudaBlackwellMxf8f6f4;
            p.graph_mode = GraphExecutionMode::CudaGraphConditionalIf;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.tma = true;
            p.pdl = true;
            p.pdl_prewait_loads = true;
            p.native_mxf8f6f4_m16n8k64_w4a8 = true;
            p.hardware_ue8m0 = true;
            p.s32_to_f32_bias_trick = true;
            p.cuda_graph_cond_if = true;
            p.l2_cache_pin_mib = kBlackwellL2CachePinMib;
            p.requires_sm120_vs_sm121_guard = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::CudaDgxSparkSm121: {
            p.vendor = BackendVendor::NvidiaCuda;
            p.isa_tag = "sm_121";
            p.matrix_isa = MatrixIsaKind::CudaBlackwellMxf8f6f4;
            p.graph_mode = GraphExecutionMode::CudaGraphConditionalIf;
            p.host_co_compute = HostCoComputeIsa::Arm64Neon;
            p.has_dp4a = true;
            p.fp16_wmma = true;
            p.m16n8k16_fp16 = true;
            p.m16n8k32_int8 = true;
            p.cp_async = true;
            p.tma = true;
            p.pdl = true;
            p.pdl_prewait_loads = true;
            p.native_mxf8f6f4_m16n8k64_w4a8 = true;
            p.hardware_ue8m0 = true;
            p.s32_to_f32_bias_trick = true;
            p.cuda_graph_cond_if = true;
            p.compact_64sm_bulk_copy_tiles = true;
            p.requires_sm120_vs_sm121_guard = true;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::HipCdnaGfx906: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx906";
            p.matrix_isa = MatrixIsaKind::HipCdnaMfma;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kCdnaWaveSize;
            p.sub_group_size = kCdnaWaveSize;
            p.hip_wave64 = true;
            p.cdna_wave64_mfma = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipCdnaGfx90a_942: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx90a_942";
            p.matrix_isa = MatrixIsaKind::HipCdnaMfma;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kCdnaWaveSize;
            p.sub_group_size = kCdnaWaveSize;
            p.hip_wave64 = true;
            p.cdna_wave64_mfma = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipCdna4Gfx950: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx950";
            p.matrix_isa = MatrixIsaKind::HipCdna4Fp4Mfma;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kCdnaWaveSize;
            p.sub_group_size = kCdnaWaveSize;
            p.hip_wave64 = true;
            p.cdna_wave64_mfma = true;
            p.cdna4_f8f6f4_mfma = true;
            p.hardware_ue8m0 = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipRdna2Gfx1030: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1030";
            p.matrix_isa = MatrixIsaKind::HipRdna2Dot4Dpp;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna2_v_dot4_dpp = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipRdna3Gfx1100: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1100";
            p.matrix_isa = MatrixIsaKind::HipRdna3WmmaIu8W32;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna3_wmma_iu8_w32 = true;
            p.rdna3_v_perm_e2m1_2cycle = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::HipStrixHaloGfx1151: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1151";
            p.matrix_isa = MatrixIsaKind::HipRdna3WmmaIu8W32;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx512Zen5;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna3_wmma_iu8_w32 = true;
            p.rdna3_v_perm_e2m1_2cycle = true;
            p.mall_bypass_mib = kStrixHaloMallBypassMib;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::HipRdna4Gfx1201: {
            p.vendor = BackendVendor::AmdHip;
            p.isa_tag = "gfx1201";
            p.matrix_isa = MatrixIsaKind::HipRdna4WmmaFp8Iu8W32;
            p.graph_mode = GraphExecutionMode::HipGraphWarmupPadZero;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kRdnaWaveSize;
            p.sub_group_size = kRdnaWaveSize;
            p.hip_wave32 = true;
            p.rdna3_v_perm_e2m1_2cycle = true;
            p.rdna4_wmma_fp8_iu8_w32 = true;
            p.hip_single_hw_queue_required = true;
            p.amdgpu_sysfs_vram_required = true;
            p.hip_graph_warmup_pad_zero = true;
            p.mall_bypass_mib = kRdna4MallBypassMib;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::MetalAppleSiliconUma: {
            p.vendor = BackendVendor::AppleMetal;
            p.isa_tag = "metal_uma";
            p.matrix_isa = MatrixIsaKind::MetalSimdgroup8x8;
            p.graph_mode = GraphExecutionMode::MetalCommandBuffer;
            p.host_co_compute = HostCoComputeIsa::Arm64Neon;
            p.warp_size = 32u;
            p.sub_group_size = 32u;
            p.metal_shared_zero_copy_16k = true;
            p.metal_simdgroup_8x8 = true;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::SyclXeHpg: {
            p.vendor = BackendVendor::IntelSycl;
            p.isa_tag = "xe_hpg";
            p.matrix_isa = MatrixIsaKind::SyclXeXmx8x16x32;
            p.graph_mode = GraphExecutionMode::LevelZeroCommandGraph;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kSyclMandatorySubGroupSize;
            p.sub_group_size = kSyclMandatorySubGroupSize;
            p.sycl_sg16_mandatory = true;
            p.sycl_select_from_group_e2m1_lut = true;
            p.sycl_xmx_8x16x32_int8_joint_matrix = true;
            p.level_zero_command_graph = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::SyclXe2Battlemage: {
            p.vendor = BackendVendor::IntelSycl;
            p.isa_tag = "xe2_battlemage";
            p.matrix_isa = MatrixIsaKind::SyclXeXmx8x16x32;
            p.graph_mode = GraphExecutionMode::LevelZeroCommandGraph;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kSyclMandatorySubGroupSize;
            p.sub_group_size = kSyclMandatorySubGroupSize;
            p.sycl_sg16_mandatory = true;
            p.sycl_select_from_group_e2m1_lut = true;
            p.sycl_xmx_8x16x32_int8_joint_matrix = true;
            p.level_zero_command_graph = true;
            p.vram_reserve_mib = kDiscreteBaseVramReserveMib;
            break;
        }
        case TargetArchFamily::SyclXe3Uma: {
            p.vendor = BackendVendor::IntelSycl;
            p.isa_tag = "xe3_uma";
            p.matrix_isa = MatrixIsaKind::SyclXeXmx8x16x32;
            p.graph_mode = GraphExecutionMode::LevelZeroCommandGraph;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = kSyclMandatorySubGroupSize;
            p.sub_group_size = kSyclMandatorySubGroupSize;
            p.sycl_sg16_mandatory = true;
            p.sycl_select_from_group_e2m1_lut = true;
            p.sycl_xmx_8x16x32_int8_joint_matrix = true;
            p.level_zero_command_graph = true;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
        case TargetArchFamily::HostSimGpu: {
            p.vendor = BackendVendor::HostSim;
            p.isa_tag = "host_sim";
            p.matrix_isa = MatrixIsaKind::HostSimFallback;
            p.graph_mode = GraphExecutionMode::HostSimReplay;
            p.host_co_compute = HostCoComputeIsa::X86Avx2;
            p.warp_size = 32u;
            p.sub_group_size = 32u;
            p.uma_zero_copy = true;
            p.zero_pcie_staging = true;
            p.stack_vram_and_ram_floors = false;
            p.vram_reserve_mib = 0u;
            break;
        }
    }

    return p;
}

TargetArchFamily classify_cuda_arch(int cc_major, int cc_minor) noexcept {
    const int sm = cc_major * 10 + cc_minor;
    if (sm == 121) return TargetArchFamily::CudaDgxSparkSm121;
    if (sm >= 100) return TargetArchFamily::CudaBlackwellSm100_120;
    if (sm >= 90)  return TargetArchFamily::CudaHopperSm90a;
    if (sm == 89)  return TargetArchFamily::CudaAdaSm89;
    if (sm >= 80)  return TargetArchFamily::CudaAmpereSm80_86;
    if (sm >= 75)  return TargetArchFamily::CudaTuringSm75;
    if (sm >= 70)  return TargetArchFamily::CudaVoltaSm70;
    return TargetArchFamily::CudaPascalSm60_61;
}

TargetArchFamily classify_hip_arch(std::string_view gcn_arch) noexcept {
    const std::string_view base = strip_hip_arch_suffix(gcn_arch);
    if (starts_with_icase(base, "gfx120")) return TargetArchFamily::HipRdna4Gfx1201;
    if (starts_with_icase(base, "gfx115")) return TargetArchFamily::HipStrixHaloGfx1151;
    if (starts_with_icase(base, "gfx110")) return TargetArchFamily::HipRdna3Gfx1100;
    if (starts_with_icase(base, "gfx103")) return TargetArchFamily::HipRdna2Gfx1030;
    if (starts_with_icase(base, "gfx95"))  return TargetArchFamily::HipCdna4Gfx950;
    if (starts_with_icase(base, "gfx94") || starts_with_icase(base, "gfx90a")) {
        return TargetArchFamily::HipCdnaGfx90a_942;
    }
    if (starts_with_icase(base, "gfx906") || starts_with_icase(base, "gfx908") || starts_with_icase(base, "gfx90")) {
        return TargetArchFamily::HipCdnaGfx906;
    }
    return TargetArchFamily::HostSimGpu;
}

TargetArchFamily classify_sycl_arch(std::string_view device_name, bool is_uma) noexcept {
    if (is_uma || contains_icase(device_name, "panther") || contains_icase(device_name, "xe3")) {
        return TargetArchFamily::SyclXe3Uma;
    }
    if (contains_icase(device_name, "b580") || contains_icase(device_name, "b70") ||
        contains_icase(device_name, "battlemage") || contains_icase(device_name, "xe2")) {
        return TargetArchFamily::SyclXe2Battlemage;
    }
    return TargetArchFamily::SyclXeHpg;
}

SmBinaryCompatResult check_sm_binary_compatibility(
    int compiled_sm, int runtime_cc_major, int runtime_cc_minor) noexcept {
    SmBinaryCompatResult res{};
    const int runtime_sm = runtime_cc_major * 10 + runtime_cc_minor;
    if (compiled_sm <= 0 || runtime_sm <= 0) {
        res.compatible = false;
        res.reason = "invalid compute capability specifier";
        return res;
    }

    // Explicit sm_120 != sm_121 binary mismatch guard:
    // Discrete Blackwell (sm_120) and DGX Spark GB10 (sm_121) differ in MMA/TMA cluster tiles
    // and UMA capability flags and must never cross-load compiled SASS images.
    if ((compiled_sm == 120 && runtime_sm == 121) ||
        (compiled_sm == 121 && runtime_sm == 120)) {
        res.compatible = false;
        res.reason = "binary mismatch guard: sm_" + std::to_string(compiled_sm) +
                     " image cannot run on sm_" + std::to_string(runtime_sm) +
                     " (explicit sm_120 != sm_121 guard)";
        return res;
    }

    if (compiled_sm > runtime_sm) {
        res.compatible = false;
        res.reason = "binary compiled for sm_" + std::to_string(compiled_sm) +
                     " exceeds runtime sm_" + std::to_string(runtime_sm);
        return res;
    }

    // Major architecture family check for Hopper/Blackwell family-specific instructions (e.g. sm_90a / sm_100a)
    const int compiled_major = compiled_sm / 10;
    if (compiled_major != runtime_cc_major && compiled_major >= 9) {
        res.compatible = false;
        res.reason = "architecture-specific binary sm_" + std::to_string(compiled_sm) +
                     " is incompatible with runtime major cc " + std::to_string(runtime_cc_major);
        return res;
    }

    res.compatible = true;
    res.reason = "ok";
    return res;
}

bool is_peer_pair_compatible(TargetArchFamily primary, TargetArchFamily peer) noexcept {
    if (is_uma_target(primary) || is_uma_target(peer)) return false;
    const HardwareCapabilityProfile p_primary = get_hw_policy(primary);
    const HardwareCapabilityProfile p_peer = get_hw_policy(peer);
    if (p_primary.vendor != p_peer.vendor) return false;
    if (p_primary.vendor == BackendVendor::NvidiaCuda) {
        // Explicit --peer-ampere support: Ampere (sm_80/86) as secondary expert accelerator
        // alongside Ada (sm_89), Hopper (sm_90a), or Blackwell (sm_100/120), or peer of equal/newer tier.
        if (peer == TargetArchFamily::CudaAmpereSm80_86) {
            return p_peer.peer_ampere_eligible &&
                   (primary == TargetArchFamily::CudaAdaSm89 ||
                    primary == TargetArchFamily::CudaHopperSm90a ||
                    primary == TargetArchFamily::CudaBlackwellSm100_120 ||
                    primary == TargetArchFamily::CudaAmpereSm80_86);
        }
        return primary == peer;
    }
    return primary == peer;
}

bool enforce_rdna4_single_hw_queue(bool overwrite) noexcept {
    return set_env_var("GPU_MAX_HW_QUEUES", "1", overwrite);
}

bool apply_pre_init_platform_quirks(TargetArchFamily arch) noexcept {
    if (arch == TargetArchFamily::HipRdna4Gfx1201) {
        return enforce_rdna4_single_hw_queue(true);
    }
    return true;
}

AmdgpuSysfsVramInfo read_linux_amdgpu_sysfs_vram(const std::string& pci_bdf) {
    return read_linux_amdgpu_sysfs_vram_at("/sys/bus/pci/devices", pci_bdf);
}

AmdgpuSysfsVramInfo read_linux_amdgpu_sysfs_vram_at(
    const std::string& sysfs_pci_root, const std::string& pci_bdf) {
    AmdgpuSysfsVramInfo info{};
    info.pci_bdf = pci_bdf;

    if (!is_safe_pci_bdf(pci_bdf)) {
        info.error = "invalid PCI BDF string";
        return info;
    }

    std::string norm_bdf = pci_bdf;
    for (char& c : norm_bdf) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    info.pci_bdf = norm_bdf;

    const std::filesystem::path dev_dir = std::filesystem::path(sysfs_pci_root) / norm_bdf;
    const std::filesystem::path total_path = dev_dir / "mem_info_vram_total";
    const std::filesystem::path used_path = dev_dir / "mem_info_vram_used";

    uint64_t total_b = 0;
    uint64_t used_b = 0;
    if (!read_u64_sysfs_file(total_path, total_b)) {
        info.error = "failed to read " + total_path.string();
        return info;
    }
    if (!read_u64_sysfs_file(used_path, used_b)) {
        info.error = "failed to read " + used_path.string();
        return info;
    }

    info.vram_total_bytes = total_b;
    info.vram_used_bytes = used_b;
    info.vram_free_bytes = (total_b > used_b) ? (total_b - used_b) : 0u;

    // GTT counters are optional supplemental telemetry.
    (void) read_u64_sysfs_file(dev_dir / "mem_info_gtt_total", info.gtt_total_bytes);
    (void) read_u64_sysfs_file(dev_dir / "mem_info_gtt_used", info.gtt_used_bytes);

    info.valid = true;
    return info;
}

uint64_t compute_vram_reserve_bytes(TargetArchFamily arch, bool is_windows_wddm) noexcept {
    if (is_uma_target(arch) || arch == TargetArchFamily::HostSimGpu) {
        return 0ull;
    }
    const HardwareCapabilityProfile p = get_hw_policy(arch);
    uint64_t reserve_mib = p.vram_reserve_mib;
    if (reserve_mib == 0u) {
        reserve_mib = kDiscreteBaseVramReserveMib;
    }
    if (is_windows_wddm) {
        reserve_mib += kWddmRuntimeReserveOverheadMib;
    }
    return reserve_mib << 20;
}

uint64_t compute_unified_memory_budget_bytes(
    TargetArchFamily arch,
    uint64_t         total_physical_bytes,
    uint64_t         avail_physical_bytes,
    uint64_t         os_ram_reserve_bytes,
    bool             is_windows_wddm) noexcept {
    const uint64_t base_avail = (avail_physical_bytes > 0u) ? avail_physical_bytes : total_physical_bytes;
    if (is_uma_target(arch) || arch == TargetArchFamily::HostSimGpu) {
        // Unified memory architecture: never stack a discrete VRAM floor on top of the OS RAM reserve.
        return (base_avail > os_ram_reserve_bytes) ? (base_avail - os_ram_reserve_bytes) : 0ull;
    }
    const uint64_t vram_floor = compute_vram_reserve_bytes(arch, is_windows_wddm);
    const uint64_t total_floor = vram_floor + os_ram_reserve_bytes;
    return (base_avail > total_floor) ? (base_avail - total_floor) : 0ull;
}

TrimWorkingSetResult trim_process_working_set() noexcept {
    TrimWorkingSetResult res{};

#if defined(_WIN32)
    struct WinProcessMemCounters {
        DWORD  cb;
        DWORD  PageFaultCount;
        SIZE_T PeakWorkingSetSize;
        SIZE_T WorkingSetSize;
        SIZE_T QuotaPeakPagedPoolUsage;
        SIZE_T QuotaPagedPoolUsage;
        SIZE_T QuotaPeakNonPagedPoolUsage;
        SIZE_T QuotaNonPagedPoolUsage;
        SIZE_T PagefileUsage;
        SIZE_T PeakPagefileUsage;
    };
    using GetMemFn = BOOL(WINAPI*)(HANDLE, WinProcessMemCounters*, DWORD);
    using EmptyWsFn = BOOL(WINAPI*)(HANDLE);

    HMODULE k32 = ::GetModuleHandleA("kernel32.dll");
    HMODULE psapi = nullptr;
    auto query_ws = [&](uint64_t& out_rss) {
        GetMemFn fn = nullptr;
        if (k32) fn = reinterpret_cast<GetMemFn>(reinterpret_cast<void*>(::GetProcAddress(k32, "K32GetProcessMemoryInfo")));
        if (!fn && !psapi) psapi = ::LoadLibraryA("psapi.dll");
        if (!fn && psapi) fn = reinterpret_cast<GetMemFn>(reinterpret_cast<void*>(::GetProcAddress(psapi, "GetProcessMemoryInfo")));
        if (!fn) return false;
        WinProcessMemCounters pmc{};
        pmc.cb = sizeof(pmc);
        if (!fn(::GetCurrentProcess(), &pmc, sizeof(pmc))) return false;
        out_rss = static_cast<uint64_t>(pmc.WorkingSetSize);
        return true;
    };

    (void) query_ws(res.rss_before_bytes);
    HANDLE self = ::GetCurrentProcess();
    const BOOL ws_ok = ::SetProcessWorkingSetSizeEx(
        self, static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1), 0);

    EmptyWsFn empty_fn = nullptr;
    if (k32) empty_fn = reinterpret_cast<EmptyWsFn>(reinterpret_cast<void*>(::GetProcAddress(k32, "K32EmptyWorkingSet")));
    if (!empty_fn && !psapi) psapi = ::LoadLibraryA("psapi.dll");
    if (!empty_fn && psapi) empty_fn = reinterpret_cast<EmptyWsFn>(reinterpret_cast<void*>(::GetProcAddress(psapi, "EmptyWorkingSet")));
    const BOOL emp_ok = empty_fn ? empty_fn(self) : FALSE;
    (void) query_ws(res.rss_after_bytes);
    if (psapi) ::FreeLibrary(psapi);

    res.supported = true;
    res.ok = (ws_ok != FALSE) || (emp_ok != FALSE);
    res.trimmed_bytes = (res.rss_before_bytes > res.rss_after_bytes)
        ? (res.rss_before_bytes - res.rss_after_bytes) : 0ull;
    res.platform_note = res.ok ? "windows: SetProcessWorkingSetSizeEx + EmptyWorkingSet"
                               : "windows: working set trim failed";

#elif defined(__linux__)
    res.rss_before_bytes = read_linux_rss_bytes();
    res.supported = true;
#if defined(__GLIBC__)
    (void) ::malloc_trim(0);
    res.ok = true;
    res.platform_note = "linux: glibc malloc_trim(0)";
#else
    res.ok = true;
    res.platform_note = "linux: non-glibc allocator (no malloc_trim)";
#endif
    res.rss_after_bytes = read_linux_rss_bytes();
    res.trimmed_bytes = (res.rss_before_bytes > res.rss_after_bytes)
        ? (res.rss_before_bytes - res.rss_after_bytes) : 0ull;

#elif defined(__APPLE__)
    auto query_mach_rss = []() -> uint64_t {
        mach_task_basic_info_data_t info{};
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                        reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
            return static_cast<uint64_t>(info.resident_size);
        }
        return 0ull;
    };
    res.rss_before_bytes = query_mach_rss();
    ::malloc_zone_pressure_relief(nullptr, 0);
    res.rss_after_bytes = query_mach_rss();
    res.supported = true;
    res.ok = true;
    res.trimmed_bytes = (res.rss_before_bytes > res.rss_after_bytes)
        ? (res.rss_before_bytes - res.rss_after_bytes) : 0ull;
    res.platform_note = "macos: malloc_zone_pressure_relief";

#else
    res.supported = false;
    res.ok = false;
    res.platform_note = "unsupported platform";
#endif

    return res;
}

bool release_file_mapped_working_set(const void* addr, size_t bytes) noexcept {
    if (addr == nullptr || bytes == 0u) return false;
#if defined(__linux__) || defined(__APPLE__)
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return false;
    const uintptr_t p_sz = static_cast<uintptr_t>(page_sz);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t aligned = raw & ~(p_sz - 1u);
    const size_t adj_len = bytes + static_cast<size_t>(raw - aligned);
    return ::madvise(reinterpret_cast<void*>(aligned), adj_len, MADV_DONTNEED) == 0;
#else
    (void) addr;
    (void) bytes;
    return false;
#endif
}

} // namespace strata::nemochonk
