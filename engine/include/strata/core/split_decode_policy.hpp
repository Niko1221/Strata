// include/strata/core/split_decode_policy.hpp - opt-in decode scheduling gates for multi-GPU layer splits.
#pragma once

#include <cstdlib>

namespace strata::core {

struct SplitDeviceHitsConfig {
    bool multi_gpu = false;
    bool all_stages_have_cache = false;
    bool spec_split = false;
    bool peer = false;
    bool remote_opt = false;
    int remote_count = 0;
    bool adapt_async = false;
    int pipeline_windows = 0;
    int batch = 0;
    bool adapt_overlap = false;
    bool cyclic = false;
    bool pcie_auto = false;
    bool all_stages_pcie_zero = false;
    bool fs_swap = false;
    bool pcie_balance = false;
};

inline bool env_flag_nonzero(const char* v) {
    return v != nullptr && std::atoi(v) != 0;
}

inline bool split_commit_async_allowed(bool multi_gpu, bool split_same, int pipeline_windows, bool cyclic,
                                       const char* env_split_commit_async, const char* env_commit_sync) {
    if (!multi_gpu || split_same || pipeline_windows > 0 || cyclic) return false;
    if (env_commit_sync != nullptr) return false;
    return env_flag_nonzero(env_split_commit_async);
}

inline bool split_device_hits_env_on(const char* env_split_device_hits, const char* env_device_hits) {
    return env_flag_nonzero(env_split_device_hits) && env_flag_nonzero(env_device_hits);
}

inline bool split_device_hits_allowed(const SplitDeviceHitsConfig& cfg, const char* env_split_device_hits,
                                      const char* env_device_hits) {
    if (!split_device_hits_env_on(env_split_device_hits, env_device_hits)) return false;
    if (!cfg.multi_gpu || !cfg.all_stages_have_cache) return false;
    if (cfg.spec_split || cfg.peer || cfg.remote_opt || cfg.remote_count > 0) return false;
    if (cfg.adapt_async || cfg.pipeline_windows > 0 || cfg.batch > 0 || cfg.adapt_overlap || cfg.cyclic) return false;
    if (cfg.pcie_auto || !cfg.all_stages_pcie_zero || cfg.fs_swap || cfg.pcie_balance) return false;
    return true;
}

}  // namespace strata::core
