// The indexer's score buffer of a Hy4-Flash prefill chunk (#6744). The runner's work arena holds, besides its other scratch, `chunk x (max_ctx / 4 + 8)` floats
// (the IndexPool scores of every chunk row against every pooled key). It grows with the context: 8.59 GB at a 1M context and a chunk of 8192 (the reporter's
// "HIP error 2 (out of memory)" at the first dalloc after the experts), 4.29 GB at 512K, 1.07 GB at 128K. plan_memory did not count it, so the reserve for the
// buffers was too small at 256K and above and the experts took the memory this buffer needed. Plain arithmetic: no GPU, no HIP header.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hy4 {

inline uint64_t score_buffer_bytes(uint64_t chunk, uint64_t max_ctx) { return chunk * (max_ctx / 4 + 8) * 4ull; }

// The work arena's size in bytes, as Runner::init allocates it: the largest of the activation scratch, the score buffer and the MoE workspace.
inline uint64_t work_arena_bytes(uint64_t activation_bytes, uint64_t chunk, uint64_t max_ctx, uint64_t moe_ws_bytes) {
    return std::max({activation_bytes, score_buffer_bytes(chunk, max_ctx), moe_ws_bytes});
}

#ifdef _WIN32
inline constexpr bool kHy4IsWin32 = true;
#else
inline constexpr bool kHy4IsWin32 = false;
#endif

// Free-VRAM floor (decimal GB) preserved for OS display compositor / WDDM VidMm residency, HIP/CUDA Graphs, and elastic KV growth.
// Thresholds include a VBIOS carveout margin (e.g. 20 GiB cards report ~19.98 GiB, 32 GiB report ~31.8 GiB, 12 GiB report ~11.98 GiB).
inline double vram_floor_gb_for_platform(size_t total_bytes, bool is_win32) {
    const double tot_gib = static_cast<double>(total_bytes) / 1073741824.0;
    if (is_win32) {
        if (tot_gib >= 30.0) return 2.15;   // 2.00 GiB
        if (tot_gib >= 19.0) return 1.61;   // 1.50 GiB (20-30 GiB cards after VBIOS carveout)
        if (tot_gib >= 11.0) return 1.074;  // 1.00 GiB
        if (tot_gib >= 5.5)  return 0.644;  // 600 MiB
        return 0.483;                       // 450 MiB
    }
    if (tot_gib >= 30.0) return 2.15;   // 2.00 GiB
    if (tot_gib >= 19.0) return 1.074;  // 1.00 GiB
    if (tot_gib >= 11.0) return 0.65;
    if (tot_gib >= 5.5)  return 0.35;
    return 0.25;
}

// Per-token device scratch required by 1-Pass Layer-Major Superchunk prefill (`Runner::sc_ensure`):
// sc_x(49152) + sc_cur_h(6144) + sc_z_h(3072) + sc_zout_d(12288) + sc_post/sc_idx/sc_w(144) = 70,800 B/tok.
inline constexpr size_t kSuperchunkBytesPerTok = 70800u;

inline size_t superchunk_scratch_bytes(int T) {
    return T > 0 ? static_cast<size_t>(T) * kSuperchunkBytesPerTok : 0u;
}

// Minimum free VRAM that must remain AFTER `sc_ensure` allocates superchunk scratch.
// On Windows WDDM, `hipMalloc` does not fail when Dedicated VRAM runs low; WDDM VidMm silently overcommits into Shared
// System Memory and evicts idle Dedicated VRAM buffers (such as `d_dfly_buf` / `lm_head`) over PCIe for the session.
inline size_t superchunk_keep_margin_bytes(size_t total_bytes, bool is_win32) {
    const size_t base = (total_bytes <= (size_t(14) << 30)) ? (size_t(320) << 20) : (size_t(512) << 20);
    const size_t floor_b = static_cast<size_t>(vram_floor_gb_for_platform(total_bytes, is_win32) * 1.0e9);
    return std::max(base, floor_b);
}

inline bool superchunk_can_alloc(int T_need, size_t free_bytes, size_t total_bytes, bool is_win32) {
    if (T_need <= 0) return false;
    const size_t need = superchunk_scratch_bytes(T_need);
    const size_t margin = superchunk_keep_margin_bytes(total_bytes, is_win32);
    return free_bytes >= margin && (free_bytes - margin) >= need;
}

inline int pick_superchunk_tokens(int T_rem, int Tc, int max_sc, int sc_cap,
                                  size_t free_bytes, size_t total_bytes, bool is_win32) {
    if (Tc <= 0 || T_rem <= Tc) return std::min( std::max(Tc, 0), std::max(T_rem, 0) );
    const int eff_max = std::max(Tc, max_sc);
    const int want = std::min(T_rem, eff_max);
    if (want <= Tc) return want;
    if (want <= sc_cap) return want;
    const size_t margin = superchunk_keep_margin_bytes(total_bytes, is_win32);
    if (free_bytes <= margin + superchunk_scratch_bytes(Tc + 1)) return std::min(Tc, T_rem);
    const int fit_tok = static_cast<int>((free_bytes - margin) / kSuperchunkBytesPerTok);
    const int chosen = (want <= fit_tok) ? want : ((fit_tok / Tc) * Tc);
    if (chosen <= Tc) return std::min(Tc, T_rem);
    return std::min(T_rem, chosen);
}

}  // namespace hy4
