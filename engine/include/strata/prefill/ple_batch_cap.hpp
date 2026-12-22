// include/strata/prefill/ple_batch_cap.hpp - opt-in 0-ULP PLE & draft_kv sub-batch cap (header-only, C++17).
//
// STRATA_PLE_BATCH_CAP=<tokens> (strictly default OFF; unset, "0", or invalid -> 100% byte-identical stock):
//   In Prefill::run_impl and Prefill::lm_run, the Layer-1 PLE batched block sizes its sub-batch SB from
//   m.region_bytes / per_token.  Because m.region_bytes scales with the layout chunk m.T, a borrowed prefill
//   that relayouts to m.T=4096 for a 4096-token suffix (SB=3792+304 on q4_lite) splits the PLE BF16 GEMMs
//   differently from a permanent owned m.T=8192 layout (SB=4096), causing cuBLAS tile/split-K 1-ULP drift in
//   Layer 1 residual m.R that cascades into Layer 3+ QSA selection.  Prefill::draft_kv has the same m.region_bytes
//   dependence for MTP draft KV batch B (2112 vs 3904).
//
//   Setting STRATA_PLE_BATCH_CAP=2048 clamps:
//     * PLE SB to min(T, cap, m.region_bytes / per_token) -> 2x2048 for T=4096 (and 4x2048 for T=8192) across
//       all m.T >= 4096 (tail=-1 or tail=0) on both q4_lite and Flash-Next.
//     * draft_kv B (when cap >= 128) to min(B, max(64, (cap / 2) & ~63)) -> B=1024 across all m.T >= 4096,
//       never inflating B when B < 64 so the caller's 64-row decline guard stays exact.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill {

/// Strict opt-in parser for STRATA_PLE_BATCH_CAP.
/// Returns a positive token cap only for a clean base-10 positive integer with no leading sign/zero/whitespace
/// and no trailing characters; returns 0 (disabled) for nullptr, empty, "0", negative, malformed, or overflow.
inline int64_t ple_batch_cap_parse(const char* env) {
    if (env == nullptr || env[0] < '1' || env[0] > '9') return 0;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (errno == ERANGE || end == env || *end != '\0' || val <= 0) return 0;
    return static_cast<int64_t>(val);
}

/// Process-wide STRATA_PLE_BATCH_CAP value (0 = off / byte-identical stock).
inline int64_t ple_batch_cap() {
    static const int64_t cap = ple_batch_cap_parse(std::getenv("STRATA_PLE_BATCH_CAP"));
    return cap;
}

/// Compute Layer-1 PLE sub-batch size SB for a chunk of T tokens and idle scratch region_bytes.
/// When cap <= 0, matches stock std::min<int64_t>(T, (int64_t)(region_bytes / per_token)) bit-for-bit
/// (while guarding per_token == 0 and uint64_t -> int64_t overflow).
/// Returns 0 if T <= 0, per_token == 0, or region_bytes < per_token (caller must not loop on SB == 0).
inline int64_t ple_batch_size(int64_t T, uint64_t region_bytes, uint64_t per_token, int64_t cap) {
    if (T <= 0 || per_token == 0) return 0;
    const uint64_t fit_u = region_bytes / per_token;
    constexpr uint64_t max_i64 = static_cast<uint64_t>(INT64_MAX);
    const int64_t fit = fit_u > max_i64 ? INT64_MAX : static_cast<int64_t>(fit_u);
    int64_t sb = T < fit ? T : fit;
    if (cap > 0 && cap < sb) sb = cap;
    return sb;
}

/// Companion draft_kv batch cap derived from STRATA_PLE_BATCH_CAP:
/// floor((cap / 2) to a 64-row multiple, at least 64) when cap >= 128; 0 (uncapped) otherwise.
inline int64_t draft_kv_batch_cap(int64_t cap) {
    if (cap < 128) return 0;
    const int64_t aligned = (cap / 2) & ~int64_t(63);
    return aligned >= 64 ? aligned : 64;
}

/// Clamp Prefill::draft_kv batch B without ever inflating B (so B < 64 still triggers the 64-row decline,
/// and kv_mode == 2 ring limits / n - r0 bounds are strictly preserved).
inline int64_t draft_kv_batch_size(int64_t B, int64_t cap) {
    const int64_t dcap = draft_kv_batch_cap(cap);
    if (dcap <= 0) return B;
    return B < dcap ? B : dcap;
}

/// Emit a one-time diagnostic banner when STRATA_PLE_BATCH_CAP is active (cap > 0).
/// Emits nothing when cap <= 0 (default OFF).
inline void ple_batch_cap_log_once(int64_t cap) {
    if (cap <= 0) return;
    static const bool logged = [cap] {
        const int64_t dcap = draft_kv_batch_cap(cap);
        if (dcap > 0) {
            std::fprintf(stderr,
                         "strata prefill: STRATA_PLE_BATCH_CAP=%lld active (PLE SB<=%lld, draft_kv B<=%lld)\n",
                         static_cast<long long>(cap), static_cast<long long>(cap), static_cast<long long>(dcap));
        } else {
            std::fprintf(stderr,
                         "strata prefill: STRATA_PLE_BATCH_CAP=%lld active (PLE SB<=%lld, draft_kv uncapped)\n",
                         static_cast<long long>(cap), static_cast<long long>(cap));
        }
        return true;
    }();
    (void) logged;
}

}  // namespace strata::prefill
