// =============================================================================
// engine/src/nemochonk/sycl/nemochonk_sy_core.cpp
//
// Level Zero V2 Immediate Command Lists, `sycl::ext::oneapi::experimental::command_graph`
// capture/replay manager, Xe3 UMA detection, and 3-stream WideResidual SG16 kernel.
// =============================================================================

#include "nemochonk_sy.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace strata::nemochonk::sy {

void configure_l0_v2_immediate_command_lists() {
    // Enable Level Zero V2 Immediate Command Lists for ultra-low-latency dispatch
    auto set_if_unset = [](const char* name, const char* val) {
        if (!std::getenv(name)) {
#ifdef _WIN32
            _putenv_s(name, val);
#else
            setenv(name, val, 0);
#endif
        }
    };
    set_if_unset("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1");
    set_if_unset("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", "1");
}

SyclArchInfo detect_sycl_arch_info(const sycl::device& dev) {
    SyclArchInfo info{};
    info.device_name = dev.get_info<sycl::info::device::name>();
    info.max_compute_units = static_cast<int>(dev.get_info<sycl::info::device::max_compute_units>());
    info.global_mem_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    info.has_l0_v2_imm = (dev.get_backend() == sycl::backend::ext_oneapi_level_zero);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    info.is_uma = dev.get_info<sycl::info::device::host_unified_memory>();
#pragma clang diagnostic pop

#if NEMOCHONK_SYCL_HAS_GRAPH
    info.has_command_graph = dev.has(sycl::aspect::ext_oneapi_graph);
#endif

    std::string lower = info.device_name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (info.is_uma && (lower.find("xe3") != std::string::npos || lower.find("panther") != std::string::npos)) {
        info.family = TargetArchFamily::SyclXe3Uma;
        info.has_xmx_int8 = true;
    } else if (lower.find("b580") != std::string::npos || lower.find("b70") != std::string::npos ||
               lower.find("battlemage") != std::string::npos || lower.find("bmg") != std::string::npos ||
               lower.find("xe2") != std::string::npos) {
        info.family = TargetArchFamily::SyclXe2Battlemage;
        info.has_xmx_int8 = true;
    } else if (info.is_uma) {
        info.family = TargetArchFamily::SyclXe3Uma;
        info.has_xmx_int8 = true;
    } else {
        info.family = TargetArchFamily::SyclXeHpg;
        info.has_xmx_int8 = true;
    }
    return info;
}

bool SyclGraphManager::init(sycl::queue& q, std::string& err) {
    reset();
#if NEMOCHONK_SYCL_HAS_GRAPH
    try {
        bound_queue_ = &q;
        mod_graph_ = std::make_unique<ModifiableGraph>(q.get_context(), q.get_device());
        return true;
    } catch (const sycl::exception& ex) {
        err = std::string("nemochonk-sycl: command_graph init failed: ") + ex.what();
        return false;
    }
#else
    (void)q;
    err = "nemochonk-sycl: sycl::ext::oneapi::experimental::command_graph unavailable in this toolchain";
    return false;
#endif
}

bool SyclGraphManager::begin_capture(std::string& err) {
#if NEMOCHONK_SYCL_HAS_GRAPH
    if (!mod_graph_ || !bound_queue_) {
        err = "nemochonk-sycl: SyclGraphManager not initialized";
        return false;
    }
    try {
        mod_graph_->begin_recording(*bound_queue_);
        recording_ = true;
        return true;
    } catch (const sycl::exception& ex) {
        err = std::string("nemochonk-sycl: command_graph begin_recording failed: ") + ex.what();
        return false;
    }
#else
    err = "nemochonk-sycl: command_graph unavailable";
    return false;
#endif
}

bool SyclGraphManager::end_capture(std::string& err) {
#if NEMOCHONK_SYCL_HAS_GRAPH
    if (!mod_graph_ || !bound_queue_ || !recording_) {
        err = "nemochonk-sycl: command_graph not currently recording";
        return false;
    }
    try {
        mod_graph_->end_recording(*bound_queue_);
        recording_ = false;
        exec_graph_ = std::make_unique<ExecutableGraph>(mod_graph_->finalize());
        captured_ = true;
        return true;
    } catch (const sycl::exception& ex) {
        recording_ = false;
        err = std::string("nemochonk-sycl: command_graph finalize failed: ") + ex.what();
        return false;
    }
#else
    err = "nemochonk-sycl: command_graph unavailable";
    return false;
#endif
}

bool SyclGraphManager::replay(sycl::queue& q, std::string& err) {
#if NEMOCHONK_SYCL_HAS_GRAPH
    if (!captured_ || !exec_graph_) {
        err = "nemochonk-sycl: no finalized executable command_graph to replay";
        return false;
    }
    try {
        q.submit([&](sycl::handler& h) {
            h.ext_oneapi_graph(*exec_graph_);
        });
        return true;
    } catch (const sycl::exception& ex) {
        err = std::string("nemochonk-sycl: command_graph replay failed: ") + ex.what();
        return false;
    }
#else
    (void)q;
    err = "nemochonk-sycl: command_graph unavailable";
    return false;
#endif
}

void SyclGraphManager::reset() {
#if NEMOCHONK_SYCL_HAS_GRAPH
    exec_graph_.reset();
    mod_graph_.reset();
    bound_queue_ = nullptr;
#endif
    captured_ = false;
    recording_ = false;
}

// -----------------------------------------------------------------------------
// 3-Stream WideResidual Fused Write + Read + RMSNorm (SG16)
// -----------------------------------------------------------------------------
void sy_wide_write_read_rmsnorm(float* H_streams, const float* sub_out, const float* norm_w,
                                float* norm_out, const WideResidualCoeffs& coeffs,
                                int N, int D, float eps, bool do_write, cudaStream_t s) {
    constexpr int kThreads = 256;
    constexpr int kNumSg = kThreads / kSg; // 16 sub-groups of 16 lanes
    const float a0 = coeffs.alpha[0], a1 = coeffs.alpha[1], a2 = coeffs.alpha[2];
    const float w0 = coeffs.w[0], w1 = coeffs.w[1], w2 = coeffs.w[2];
    const float g0 = coeffs.gamma[0], g1 = coeffs.gamma[1], g2 = coeffs.gamma[2];

    launch_sg16(s, N, kThreads, kNumSg * sizeof(float), [=](Blk b, char* smemp) {
        float* sm = reinterpret_cast<float*>(smemp);
        const int t = b.bid();
        const int tid = b.tid();
        float* h0 = H_streams + (static_cast<size_t>(t) * 3u + 0u) * D;
        float* h1 = H_streams + (static_cast<size_t>(t) * 3u + 1u) * D;
        float* h2 = H_streams + (static_cast<size_t>(t) * 3u + 2u) * D;
        const float* yr = sub_out + static_cast<size_t>(t) * D;
        float* out_r = norm_out + static_cast<size_t>(t) * D;

        float ss = 0.0f;
        for (int d = tid; d < D; d += kThreads) {
            float s0 = h0[d], s1 = h1[d], s2 = h2[d];
            if (do_write) {
                const float yv = yr[d];
                s0 = g0 * s0 + w0 * yv;
                s1 = g1 * s1 + w1 * yv;
                s2 = g2 * s2 + w2 * yv;
                h0[d] = s0;
                h1[d] = s1;
                h2[d] = s2;
            }
            const float mix = a0 * s0 + a1 * s1 + a2 * s2;
            ss += mix * mix;
        }
        const float sg_part = b.sg_sum(ss);
        if (b.lane() == 0) sm[b.sg_id()] = sg_part;
        b.sync();
        float tot_ss = 0.0f;
        for (int i = 0; i < kNumSg; ++i) tot_ss += sm[i];

        const float inv_rms = sycl::rsqrt(tot_ss / static_cast<float>(D) + eps);
        for (int d = tid; d < D; d += kThreads) {
            const float mix = a0 * h0[d] + a1 * h1[d] + a2 * h2[d];
            out_r[d] = mix * inv_rms * norm_w[d];
        }
    });
}

} // namespace strata::nemochonk::sy
