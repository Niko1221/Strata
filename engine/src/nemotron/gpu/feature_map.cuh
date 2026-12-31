// nemotron feature map: the startup ledger records of the nemotron CUDA path (our file, SRP).
// gpu/init.cu only calls these; the texts and branching live here.
#pragma once

#include <cstdlib>
#include <string>

#include "strata/core/feature_ledger.hpp"

namespace strata::nemotron::nemo_features {

inline void report_staging_v2(bool on) {
    strata::core::feature("nemo.staging-v2", on,
                          on ? "STRATA_NEMO_STAGE_V2=1: non-blocking arm/commit and one packed H2D"
                             : "unset: the blocking staging path, byte-identical to the default");
}

inline void report_pinned_expert_cache(long long hc_mb, long long hc_want, long long hc_n) {
    using strata::core::FeatureStatus;
    const std::string hd = std::to_string(hc_mb) + " of the requested " + std::to_string(hc_want) +
                           " MiB pinned in " + std::to_string(hc_n) + " slots (STRATA_NEMO_HCACHE_MB)";
    strata::core::feature("nemo.pinned-expert-cache", hc_mb >= hc_want ? FeatureStatus::On : FeatureStatus::Degraded,
                          hd.c_str());
}

inline void report_kv_mix(int kv8_n, int kv16_n) {
    const std::string kd = std::to_string(kv8_n) + " fp8 + " + std::to_string(kv16_n) +
                           " fp16 attention layers (STRATA_NEMO_KV_MIX)";
    strata::core::feature("nemo.kv-mix", kv8_n > 0,
                          kv8_n > 0 ? kd.c_str()
                                    : "unset: every attention layer keeps fp16 KV (STRATA_NEMO_KV_MIX)");
}

inline void report_async_routing(bool on) {
    strata::core::feature("nemo.async-routing", on,
                          on ? "default: routing read-back stays async and the chain is per band"
                             : "STRATA_NEMOTRON_NOSYNC_ROUTING=0: the blocking read-back and the shared chain");
}

inline void report_expert_prefetch(int depth) {
    strata::core::feature("nemo.expert-prefetch", depth > 0,
                          depth > 0 ? (std::string("STRATA_NEMOTRON_PREFETCH depth ") + std::to_string(depth) +
                                       " pinned experts staged ahead of compute").c_str()
                                    : "STRATA_NEMOTRON_PREFETCH=0: experts are staged serially, one at a time");
}

inline void report_band_prefill(int chunks) {
    strata::core::feature("nemo.band-prefill", chunks > 0,
                          chunks > 0 ? (std::string("STRATA_NEMOTRON_BAND=") + std::to_string(chunks) +
                                       " chunks held in VRAM while the layers sweep a band").c_str()
                                     : "STRATA_NEMOTRON_BAND unset (0): chunk-sequential prefill re-reads the experts per chunk");
}

inline void report_sparse_prefill(const char* sp) {
    const bool sparse = sp && std::atoi(sp) > 0;
    strata::core::feature("nemo.sparse-prefill", sparse,
                          sparse ? (std::string("STRATA_NEMO_SPARSE=") + sp + " top-k blocks per row block in prefill FA").c_str()
                                 : "unset: prefill attention stays dense for every row block");
}

inline void report_chat_reuse_v2(bool on) {
    strata::core::feature("nemo.chat-reuse-v2", on,
                          on ? "STRATA_NEMO_REUSE_V2=1: a device snapshot ring resumed on the longest exact prefix"
                             : "unset: chat reuse keeps host snapshots and compares them with memcmp");
}

}  // namespace strata::nemotron::nemo_features
