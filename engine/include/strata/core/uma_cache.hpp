// include/strata/core/uma_cache.hpp - sizing the GPU expert cache on a device whose memory IS the system RAM.
//
// On a Strix Halo (or any APU) "free VRAM" is the GPU-addressable pool: the BIOS carve-out plus the GTT, up to nearly all of the RAM when
// the kernel was told ttm.pages_limit (docs/STRIX_HALO.md recommends 112 GiB of a 128 GiB box).  The expert arena (every expert, in RAM) is
// already counted in what the OS has used, but the cache copies experts INTO that same RAM, so a cache sized from the pool alone can ask for
// more bytes than the OS has left - the OOM killer then takes the engine, or the desktop.  The auto cache is therefore sized from
// min(what the GPU says is free, the RAM the OS says is available - a reserve for the desktop).  Only the AUTO size: --expert-cache N is
// kept as asked (the engine warns).  STRATA_UMA_RESERVE_GIB=N sets the reserve (0 = no reserve: the old sizing).
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// The RAM an integrated GPU's expert cache leaves to the OS and the desktop: STRATA_UMA_RESERVE_GIB when set (0 = none), else the larger of
/// 8 GiB and 8% of the installed RAM (a desktop session with a browser needs ~6 GiB; 8% is ~10 GiB on 128 GB).
inline uint64_t uma_desktop_reserve_bytes(uint64_t total_ram, const char* env_gib = std::getenv("STRATA_UMA_RESERVE_GIB")) {
    constexpr uint64_t GiB = 1ull << 30;
    if (env_gib != nullptr && env_gib[0] != '\0') {
        char* end = nullptr;
        const double v = std::strtod(env_gib, &end);
        if (end != env_gib && v >= 0.0) return (uint64_t) (v * (double) GiB);
    }
    const uint64_t pct = total_ram / 100 * 8;
    return pct > 8 * GiB ? pct : 8 * GiB;
}

/// The bytes the auto cache may use: the RAM available now, less the reserve (0 when that is already gone).
inline uint64_t uma_cache_room_bytes(uint64_t available, uint64_t reserve) {
    return available > reserve ? available - reserve : 0;
}

/// G16 (Q4-P8, 2026-11-08): the reserve the auto cache keeps free on Windows HIP when none was given.  A DISCRETE card of 15 GiB or more gets the floor (#1376: a
/// 20 GB card ended with 323 MiB free at the default 700 and Windows paged); an INTEGRATED GPU (the device property `integrated`, the same test the UMA sizing above
/// uses) does not: its pool is the RAM, the room the floor frees is taken straight back by the RAM budget's page-locked complement, and on a Strix Halo with
/// UD-Q4_K_XL the prompt path's own buffers then found 0 MiB and the engine stepped its chunk down for ever.  `current_mib` is what the engine would use without
/// the floor (the default 700); a reserve given on the command line never comes here.
inline int wddm_auto_reserve_mib(bool integrated, uint64_t total_bytes, int current_mib, int floor_mib = 2560) {
    constexpr uint64_t GiB = 1ull << 30;
    if (integrated || total_bytes < 15 * GiB || current_mib >= floor_mib) return current_mib;
    return floor_mib;
}

/// BATCH SLOTS ON THE STRIX HALO (Windows HIP, integrated GPU): the page-locked memory of a start is the RAM copy of experts (the pinned complement) plus the streamed
/// K/V that every session pins for the whole --max-context (1.55 GiB a session at 131,072; the main session and every slot).  UD-Q4_K_XL, 131,072 tokens, 4 slots,
/// head 4e1e5f248, complement + pinned K/V in GiB: 20.33 + 7.75 = 28.1 (job strix-20261112-1836-e6f0 / -1854-a210 / -1903-afc9) and 18.00 + 7.75 = 25.75
/// (-1923-8a6a: the prompt path's 16,384 chunk did not fit, the 6,144 chunk did, then "the OS gave no more page-locked memory" at the verify window) FAILED;
/// 15.00 + 7.75 = 22.75 (-1937-7dbd) and 8.00 + 7.75 = 15.75 (-1928-0caf) STARTED and served with the 16,384 chunk; three slots at 16.40 + 6.20 = 22.60
/// (-1834-6629) started.  So the RAM copy is capped to what leaves complement + pinned K/V at the level of the largest start that worked, 22.75 GiB (the
/// largest budget that started, 15 GiB, plus 4 slots' K/V).  One bracket (15 works, 18 fails), not a derived limit.  The experts left out are read from the SSD.
inline uint64_t uma_pinned_complement_cap_bytes(uint64_t kv_pinned_bytes) {
    constexpr uint64_t level = (1ull << 30) * 2275 / 100;   // 22.75 GiB
    return level > kv_pinned_bytes ? level - kv_pinned_bytes : 0;   // 0 = keep no expert in RAM: every expert outside the GPU cache is read from the SSD (a start, not a refusal)
}

/// The cap as the budget that pin_cache_complement takes: a budget of 0 there means "no limit", so "nothing in RAM" is the smallest real budget, 1 byte (no expert's blob
/// fits in it: the copy is empty and every expert the cache does not hold is read from the SSD).  Never an error, never a negative size.
inline uint64_t uma_pinned_complement_budget_bytes(uint64_t kv_pinned_bytes) {
    const uint64_t cap = uma_pinned_complement_cap_bytes(kv_pinned_bytes);
    return cap > 0 ? cap : 1;
}

/// STRIX HALO 96/32 BIOS SPLIT (Windows & Linux HIP, integrated gfx1151, #9719): when the BIOS carve-out holds >= 60 GiB
/// (`gpu_free_bytes >= 60 GiB`) while the OS sees < 40 GiB of system RAM (`host_total_bytes < 40 GiB`), and the entire
/// expert pack (`expert_bytes`) plus 16 GiB of headroom for prefill/KV/MTP fits inside `gpu_free_bytes` with
/// `no_prefill_borrow` active (no cache slots lent to prefill), every expert lives permanently in the dedicated GPU
/// carve-out (`xcache`). Skipping the duplicate host RAM arena (`o.mmap_experts = true` for the one-shot startup fill
/// into `xcache`) keeps ~20 GiB of scarce host RAM free for KV, MTP, PLE row cache and the OS instead of hitting the
/// host RAM floor or sizing the Linux auto cache to 0 slots. A 64/64 split (`host_total_bytes >= 40 GiB`) keeps its
/// existing shared-RAM rule.
constexpr bool uma_carveout_all_vram_default(bool igpu_gfx1151, bool no_prefill_borrow, bool shared_arena_requested,
                                             uint64_t host_total_bytes, uint64_t gpu_free_bytes, uint64_t expert_bytes,
                                             uint64_t gpu_pool_free_bytes = 0) {
    constexpr uint64_t GiB = 1ull << 30;
    if (!igpu_gfx1151 || !no_prefill_borrow || shared_arena_requested || expert_bytes == 0) return false;
    if (host_total_bytes == 0 || host_total_bytes >= 40 * GiB) return false;
    const uint64_t pool_free = gpu_pool_free_bytes > gpu_free_bytes ? gpu_pool_free_bytes : gpu_free_bytes;
    if (pool_free < 60 * GiB) return false;
    return expert_bytes + 16 * GiB <= gpu_free_bytes;
}

/// #9719 (A19) / #12545: on a Linux 96/32 BIOS carve-out Strix Halo (`gfx1151`), the 96 GiB GPU memory is a dedicated
/// hardware carve-out excluded from `/proc/meminfo` (`MemTotal < 40 GiB`), NOT a GTT pool competing with `MemAvailable`.
/// Identify the 96/32 carve-out from `max(gpu_pool_free_bytes, gpu_free_bytes) >= 60 GiB` (so allocating batch slot
/// sessions beforehand does not hide the 96 GiB pool when post-slot free dips just below 60 GiB, #12545), while still
/// verifying `expert_bytes + 16 GiB <= gpu_free_bytes` against current free VRAM. A 64/64 split (`host_total_bytes >= 40 GiB`)
/// keeps the standard shared-RAM clamp.
constexpr bool uma_carveout_skip_host_ram_clamp(bool igpu_gfx1151, uint64_t host_total_bytes,
                                                uint64_t gpu_free_bytes, uint64_t expert_bytes,
                                                uint64_t gpu_pool_free_bytes = 0) {
    constexpr uint64_t GiB = 1ull << 30;
    if (!igpu_gfx1151 || expert_bytes == 0) return false;
    if (host_total_bytes == 0 || host_total_bytes >= 40 * GiB) return false;
    const uint64_t pool_free = gpu_pool_free_bytes > gpu_free_bytes ? gpu_pool_free_bytes : gpu_free_bytes;
    if (pool_free < 60 * GiB) return false;
    return expert_bytes + 16 * GiB <= gpu_free_bytes;
}

/// #8724: MiB an integrated GPU's load allocates AFTER the auto cache, out of system RAM, that the device figures do not show.  Radeon 890M (gfx1150,
/// 64 GB, Linux, Qwen4-35B-A3B UD-Q4_K_XL, 262,144 context, MTP): MemAvailable fell 2.4-2.5 GiB from the cache's sizing to the end of the verify
/// windows' capture (almost all of it at the first, 1-token window), against the 256 MiB kLateAllocMib prices, and the start ended 3.3 GiB under
/// the desktop reserve.  STRATA_UMA_LATE_MIB=N sets it (0: only kLateAllocMib).
constexpr int64_t kUmaLateAllocMib = 2560;
inline int64_t uma_late_alloc_mib(const char* env_mib = std::getenv("STRATA_UMA_LATE_MIB")) {
    if (env_mib != nullptr && env_mib[0] != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(env_mib, &end, 10);
        if (end != env_mib && *end == '\0' && v >= 0) return (int64_t) v;
    }
    return kUmaLateAllocMib;
}

/// #10935: byte cap for the native-pack sizing loop on an integrated GPU whose auto cache was sized from system RAM.
/// Using `slots * blob` (where `blob` is the floored mean layer size) can be a few KiB below the true sum of per-layer
/// strided slot sizes when every expert fits, dropping the last expert (e.g. 10,239 of 10,240) and turning off the
/// all-resident paths and zero-doorbell verify graph.  Pricing the cap from the actual UMA room `auto_cache_slots`
/// itself used (`uma_free_b - reserve_b - post_cache_late_b`, or 0 when `auto_slots <= 0`) preserves the #8724 desktop
/// and late-allocation reserves while letting all-resident packs open every slot.
inline int64_t uma_auto_cache_cap_bytes(int64_t auto_slots, int64_t uma_free_b, int64_t reserve_b, int64_t post_cache_late_b) noexcept {
    if (auto_slots <= 0) return 0;
    const int64_t kept = reserve_b + (post_cache_late_b > 0 ? post_cache_late_b : 0);
    return uma_free_b > kept ? (uma_free_b - kept) : 0;
}

/// #8724: the byte cap of the native-pack sizing loop, which walks the profile's pairs with each layer's own slot size.  `asked_budget`: the
/// slots asked for, priced at the largest slot (an explicit --expert-cache N); `free_room`: the device's free figure less what stays free;
/// `uma_cache_b`: the bytes an integrated GPU's auto sizing gave the cache, -1 when that sizing did not run.  With auto the device figure is
/// the cap, except on an integrated GPU, whose device figure is the GTT pool (nearly all of the RAM): there the UMA bytes are kept, or the
/// loop fills the whole profile into the RAM the auto sizing left to the OS.
inline uint64_t native_cache_cap_bytes(bool auto_cache, uint64_t asked_budget, uint64_t free_room, int64_t uma_cache_b) {
    if (!auto_cache) return asked_budget < free_room ? asked_budget : free_room;
    if (uma_cache_b >= 0) return (uint64_t) uma_cache_b < free_room ? (uint64_t) uma_cache_b : free_room;
    return free_room;
}

}  // namespace strata::core
