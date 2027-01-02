// include/strata/core/expert_cache.hpp - R4: the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and `test_expert_pool`
// says the pipeline hides **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST THE PLAN'S ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]** (`tools/routing_kfold.py`).
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. `strata-device`'s planner agrees and says
//     FITS, but the planner runs before the dense arena exists, so the live figure is the one that counts.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS.** The SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it from the host
// arena, and answers `(layer, expert) -> slot or -1`. It computes nothing itself: the GPU computes the experts it
// holds in the verify window's grouped kernels and the prompt path (the hit/miss split), and the CPU pool the rest.
// (Written when nothing consumed the slots yet and `--expert-cache` defaulted to 0; setup's configs use `auto`.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/vmm.hpp"

namespace strata::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The frequency table is not returned: it is the profile's own working, and the engine measures `h` by
/// running rather than by re-deriving what the file claims.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

/// Free device memory for the expert cache.  On a unified memory system - one memory for the CPU and the GPU, such as
/// the DGX Spark (GB10); CUDA reports it as cudaDevAttrIntegrated - cudaMemGetInfo counts only MemFree, not the page cache - which, with the experts read from the GGUF in place, is mostly those
/// files' clean pages and gives way to a device allocation.  There the figure is MemAvailable less 6 GiB for the OS
/// and the engine's host side (STRATA_UMA_HEADROOM_GIB).  Elsewhere it is cudaMemGetInfo's.  On Windows with an NVIDIA
/// card STRATA_VRAM_FREE=device (opt-in) takes the smaller of that and NVML's figure for the whole card: under WDDM
/// cudaMemGetInfo does not count what other processes hold.  It can only make the figure smaller.
/// --vram-physical (STRATA_VRAM_FREE=physical) takes NVML's figure as it is, also where it is the larger one: under WDDM
/// cudaMemGetInfo stops at Windows' budget for this process, about 1 GiB short of an 8 GB card that drives no display.
size_t device_free_bytes();
/// --vram-physical: as STRATA_VRAM_FREE=physical.  Call it before the first free-memory read.
void set_vram_physical();
/// True when --vram-physical or STRATA_VRAM_FREE=physical is active.
bool vram_physical_enabled();
/// For a place that reads cudaMemGetInfo itself and sizes from it: `cuda_free` as it is, or with --vram-physical the
/// current card's own free VRAM (NVML).  Past Windows' budget cudaMemGetInfo reads 0 while the card still has room.
size_t sizing_free_bytes(size_t cuda_free);
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4_LITE) && defined(__linux__) && defined(SYCL_LANGUAGE_VERSION)
/// Call once at process startup before SYCL/UR initializes core-only drivers so zesInit(0) succeeds.
void ensure_sysman_vram_init() noexcept;
#endif
#endif

/// One piece of an expert blob that lives contiguously in a source's own memory: `n` bytes at `p`, to land `at` bytes into the blob.
struct BlobPart { const uint8_t* p; uint64_t n; uint64_t at; };

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err);
    /// Plan v0.3 P6: slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size).
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    bool valid() const { return base_ != nullptr; }
    /// The slots usable now: all of them, unless `shrink` gave the tail's VRAM back (#533) - then the ones wholly
    /// inside the VRAM still backed, always a prefix.  The prompt path's loan (the last slots) and every report
    /// follow this; `full_slots()` is what `open` allocated.
    int64_t slots() const { return live_slots_; }
    int64_t full_slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return per_layer_ ? admitted_ : next_free_; }
    /// The bytes of `slots()` (all of the arena unless shrunk); `full_bytes()`: of every slot.
    int64_t bytes() const { return slot_end(live_slots_); }
    int64_t full_bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / 1073741824.0; }

    /// **#533: HOT VRAM RESIZE, OPT-IN (--vram-elastic).**  With a segment size set before `open`/`open_sized`, the
    /// arena is one reserved address range backed by physical segments of that size (CUDA virtual memory
    /// management) instead of one cudaMalloc, so `shrink` can give the tail's VRAM back to the driver - for another
    /// program - and `grow` can take it again, while every slot keeps its address (the captured graphs, the verify
    /// plan's pointers and the prompt path's loan all hold addresses into it).  0 (the default): one cudaMalloc, as
    /// always.  CUDA only: a HIP build refuses it at open.  The slots past `slots()` after a shrink must hold no
    /// resident expert and no loan: the CALLER evicts them first (they become CPU misses).
    void set_segment_bytes(int64_t seg_bytes) { seg_req_ = seg_bytes > 0 ? seg_bytes : 0; }
    /// STRATA_MMQ_DIRECT: `open_sized` leaves at least `g` bytes of room after each slot's blob (the prompt MMQ
    /// reads a little past a down matrix when it reads an expert in its slot).  Set before opening, like
    /// `set_segment_bytes`; `close` keeps it.  0 (the default): no guard.  The uniform `open` ignores it, and so does
    /// the SYCL engine's open_sized (its slots then have no guard, and `slot_tail` finds no room).
    void set_slot_guard(int64_t g) { guard_req_ = g > 0 ? g : 0; }
    /// The guard the open slots were laid out with: what `open_sized` applied (0 for uniform slots, when closed, and
    /// on SYCL, whose open_sized applies none).
    int64_t slot_guard() const { return guard_; }
    /// A sized slot's arena bytes: the blob plus the guard, 256-byte aligned.
    static int64_t slot_stride(int64_t blob, int64_t guard = 0) { return (blob + guard + 255) / 256 * 256; }
    bool segmented() const {
#if defined(STRATA_Q4_LITE)
        return !segs_.empty() || arena_mode_ == ArenaMode::VmmUnified || arena_mode_ == ArenaMode::BankedSlabs;
#else
        return !segs_.empty();
#endif
    }
#if defined(STRATA_Q4_LITE)
    bool banked() const { return arena_mode_ == ArenaMode::BankedSlabs; }
    bool vmm_unified() const { return arena_mode_ == ArenaMode::VmmUnified; }
    bool vmm_chunk_shrunk(int64_t chunk) const {
        return chunk >= 0 && (size_t) chunk < vmm_shrunk_.size() && vmm_shrunk_[(size_t) chunk] != 0;
    }
#if defined(STRATA_Q4_LITE)
    /// True when every physical page backing `slot` is currently mapped (guards against writing into
    /// VMM chunks unmapped for elastic K/V growth `[kvg.lo, kvg.top)` or shrunk slabs).
    bool slot_mapped(int32_t slot) const {
        if (slot < 0 || slot >= live_slots_) return false;
        if (arena_mode_ == ArenaMode::BankedSlabs) {
            const int32_t k = slot_slab_[(size_t) slot];
            return k >= 0 && k < live_slabs_ && slabs_[(size_t) k] != nullptr;
        }
        if (vmm_) {
            const uint64_t G = vmm_granularity();
            if (G == 0) return false;
            const uint64_t lo = slot_offset(slot), hi = slot_offset(slot + 1);
            if (hi <= lo) return false;
            const int64_t c0 = (int64_t) (lo / G);
            const int64_t c1 = (int64_t) ((hi + G - 1) / G);
            for (int64_t c = c0; c < c1; ++c) {
                if (!vmm_->mapped(c) || vmm_chunk_shrunk(c)) return false;
            }
        }
        return base_ != nullptr;
    }
#endif
    /// Per-slot byte offsets relative to `device_slot(0)` for GPU kernel addressing (handles non-contiguous BankedSlabs).
    const uint64_t* device_slot_offsets() const {
        if (arena_mode_ == ArenaMode::BankedSlabs) return dev_off_.empty() ? nullptr : dev_off_.data();
        return slot_offsets();
    }
    uint64_t layout_epoch() const { return layout_epoch_; }
    bool zero_all();
    /// Maximum contiguous byte span from `first_slot` to the end of `live_slots_` (always whole tail in contiguous/VMM,
    /// single-slab tail only in BankedSlabs).
    uint64_t contiguous_tail_bytes(int64_t first_slot) const;
    /// BankedSlabs prefill-borrow helpers (#12878/#12885/#12814):
    /// Find the highest slab boundary `first_slot` (keeping slab 0 intact) whose tail slabs cover `need_bytes`,
    /// return total bytes of those tail slabs, and temporarily swap tail slabs for one contiguous prefill region.
    int64_t banked_borrow_first_slot(uint64_t need_bytes) const;
    uint64_t banked_tail_bytes(int64_t first_slot) const;
    void* borrow_banked_region(int64_t first_slot, uint64_t need_bytes, uint64_t& out_bytes, std::string& err);
    bool return_banked_region(std::string& err);
    bool banked_borrowed() const { return banked_borrow_ptr_ != nullptr; }
#endif
    int64_t segment_bytes() const { return seg_; }
    /// Bytes of the arena backed by VRAM now (a whole number of segments; the arena when not segmented).
    int64_t mapped_bytes() const;
    /// Unmaps every segment past the first `keep_bytes` (rounded UP to a segment boundary): `slots()` becomes the
    /// slots wholly inside what stays.  Waits for the device first.  False with `err` when not segmented or a driver
    /// call failed.
    bool shrink(int64_t keep_bytes, std::string& err);
    /// Maps segments again up to `want_bytes` (rounded DOWN to a segment, at most the arena; the last, shorter
    /// segment only when `want_bytes` covers the arena).  Stops at the first segment the driver cannot back (false,
    /// `err`: what was mapped by then stays).  The new slots are empty until the caller fills them.
    bool grow(int64_t want_bytes, std::string& err);
    /// The number of leading slots that fit wholly inside the first `bytes` bytes.
    int64_t slots_within(int64_t bytes) const;
    /// Exact `slots()` that `shrink(keep_bytes)` would leave (segment-aligned), without mutating the cache.
    int64_t slots_after_shrink(int64_t keep_bytes) const;
    /// The bytes the first `n` slots span.
    int64_t bytes_of(int64_t n) const { return slot_end(n < 0 ? 0 : n > slots_ ? slots_ : n); }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**, because eviction policy is a measured question (`R4.1`'s LFU-decay vs LRU
    /// sweep) and a placeholder policy would set the hit rate that everything downstream is then sized against.
    int32_t admit(int64_t layer, int64_t expert);
#ifdef STRATA_Q4_LITE

    /// Publish a whole residency table after its slot copies have completed (deterministic request-scoped tier, #12179).
    void set_residency(const std::vector<int32_t>& res) {
        if (res.size() == residency_.size()) residency_ = res;
    }
#endif

    /// Publish a same-layer replacement after its slot copy has completed.
    void replace(int64_t layer, int32_t old_expert, int32_t new_expert) {
        auto& old = residency_[(size_t) layer * n_expert_ + old_expert];
        residency_[(size_t) layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }
#if defined(STRATA_HAVE_Q4S)
    /// Publish a cross-layer replacement after its slot copy has completed (used when Q4S variable-size victims
    /// must be chosen from another layer whose slot capacity >= candidate blob bytes).
    void replace_any(int64_t old_layer, int32_t old_expert, int64_t new_layer, int32_t new_expert) {
        auto& old = residency_[(size_t) old_layer * n_expert_ + old_expert];
        residency_[(size_t) new_layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }
#endif

    /// **R4.2g: GIVE EACH LAYER ITS OWN SLOTS.  ROUND 328 MEASURED WHY THE GLOBAL FORM CANNOT WORK.**
    ///
    /// `admit`'s original policy hands out slots in ARRIVAL ORDER from one counter shared by every layer
    /// (`if (next_free_ >= slots_) return kNotResident;`).  A position looks at 10 experts in each of 48
    /// layers, so the first `n_slots` distinct (layer, expert) pairs are **about 26 layers of POSITION 0** -
    /// the cache fills entirely inside the first position it ever sees and never changes again, so hits are
    /// confined to those few layers for the rest of the run.
    ///
    /// Measured, `--expert-cache 256`: **1781 of 60000 = 2.97%**.  `Memory/cache_allocation.py` scores the
    /// same run's routing and says **8 slots per layer is worth 21.4%** and 64 is worth **70.4%**.  The cache
    /// was never short of capacity - it was handing all of it to two layers.
    ///
    /// With this on, layer `l` may only use slots `[l*q, (l+1)*q)` where `q = slots()/n_layers`, the last
    /// layer taking the remainder.  **EVICTION IS STILL ABSENT** - the property the comment above calls
    /// deliberate is preserved exactly; only WHICH slot a layer may take changes.  Default off, so every
    /// caller that predates this flag is bit-for-bit unaffected.
    void set_per_layer_admission(bool on) { per_layer_ = on; }
    bool per_layer_admission() const { return per_layer_; }
    /// The slot range layer `l` may admit into under per-layer admission.  Exposed so a test can check it.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const;

    /// The device address of one slot, and its byte capacity inside the arena.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;
    size_t slot_capacity(int32_t slot) const;

    /// Zeros up to 512 boundary bytes at the start of `first_lent_slot` after a prefill loan ends, so vectorized
    /// row-padded quantized kernels reading the tail of `first_lent_slot - 1` never overread leftover NaN scratch.
    bool scrub_loan_boundary(int32_t first_lent_slot, std::string& err, void* stream = nullptr);

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes` (plan v0.3 P6): the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);
#if defined(STRATA_HAVE_Q4S)
    /// Asynchronous multi-part copy on `stream` (mirrors `fill_slot_queued_parts`): each `parts[i].n` bytes at
    /// `parts[i].p` land at byte `parts[i].at` of `slot`. Checks `slot_capacity(slot) >= max_end`.
    bool fill_slot_parts(int32_t slot, const BlobPart* parts, int n, void* stream, std::string& err);
#endif

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// `fill_slot_queued` for a blob that is not in one piece: each `parts[i].n` bytes at `parts[i].p` go to byte `parts[i].at`
    /// of the slot (the pieces tile the blob).  Same queue, same `sync_queued`.
    bool fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err);
    bool sync_queued(std::string& err);

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): called once the startup fill has written every slot
    /// (some of them as 4-bit codes, not GGUF blocks) and checked them.  From then on no slot may be written through
    /// this class: the fill_slot calls stop the engine (they would write GGUF bytes, possibly into a 4-bit slot, and a
    /// wrong expert gives a plausible token, never an error), and `admit` claims nothing.  Never called with the switch
    /// off: an unsealed cache is the one above.
    void seal() { sealed_ = true; }
    bool sealed() const { return sealed_; }

    /// The elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V can take
    /// single chunks of it and give them back. Applies to the next `open`; ignored where VMM is not available.
    static void set_vmm(bool enabled);
    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }
    /// The arena bytes of slot `s` (its blob, any slack and the guard).
    uint64_t slot_room(int32_t s) const { return slot_offset(s + 1) - slot_offset(s); }
    /// STRATA_MMQ_DIRECT: the address `blob` bytes into slot `s` when the slot has room for `need` more bytes there
    /// (null otherwise, or for a bad slot).  Uniform slots too: their stride is the largest blob.
    uint8_t* slot_tail(int32_t s, uint64_t blob, uint64_t need) const {
        if (s < 0 || s >= slots_ || base_ == nullptr) return nullptr;
#if defined(STRATA_Q4_LITE)
        const uint8_t* p = device_slot(s);
        return (p != nullptr && slot_room(s) >= blob + need) ? const_cast<uint8_t*>(p) + blob : nullptr;
#else
        return slot_room(s) >= blob + need ? base_ + slot_offset(s) + blob : nullptr;
#endif
    }

private:
#if defined(STRATA_Q4_LITE)
    enum class ArenaMode : uint8_t { Contiguous = 0, SegmentedLegacy = 1, VmmUnified = 2, BankedSlabs = 3 };
    bool should_use_banked_slabs() const;
    bool open_vmm_unified(uint64_t want, std::string& err);
    bool open_banked(const std::vector<int64_t>& slot_strides, int64_t uniform_count, int64_t uniform_blob,
                     int64_t n_layers, int64_t n_expert, std::string& err);
    void release_banked();
    void refresh_banked_dev_offsets(int64_t slab_idx);
    ArenaMode arena_mode_ = ArenaMode::Contiguous;
    std::vector<uint8_t> vmm_shrunk_;      ///< VmmUnified: 1 where shrink() unmapped chunk (distinct from --kv-grow)
    std::vector<uint8_t*> slabs_;          ///< BankedSlabs: independent device slabs (nullptr when shrunk)
    std::vector<int64_t> slab_bytes_;      ///< BankedSlabs: byte capacity of each slab
    std::vector<int64_t> slab_start_slot_; ///< BankedSlabs: first slot index in slab k
    std::vector<int64_t> slab_end_slot_;   ///< BankedSlabs: one-past-last slot index in slab k
    std::vector<int32_t> slot_slab_;       ///< BankedSlabs: slab index holding slot s
    std::vector<uint64_t> slot_in_slab_;   ///< BankedSlabs: byte offset of slot s within its slab
    std::vector<uint64_t> dev_off_;        ///< BankedSlabs: (uintptr_t)slot_ptr - (uintptr_t)base_
    int64_t live_slabs_ = 0;               ///< BankedSlabs: leading live slabs [0, live_slabs_)
    uint64_t layout_epoch_ = 0;            ///< incremented whenever BankedSlabs changes device pointers
    uint8_t* banked_borrow_ptr_ = nullptr; ///< BankedSlabs: active contiguous prefill borrow region
    uint64_t banked_borrow_bytes_ = 0;
    int64_t banked_borrow_first_ = -1;
    int64_t banked_borrow_k0_ = -1;
    int64_t banked_borrow_prev_live_ = 0;
#endif
#if defined(STRATA_USE_HIP)
    bool ensure_blocking_staging(std::size_t bytes, std::string& err);
    uint8_t* blocking_staging_ = nullptr;
    std::size_t blocking_staging_bytes_ = 0;
#endif
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    bool open_segmented(uint64_t want, std::string& err);
    void release_segmented();
    uint8_t* base_ = nullptr;
    int64_t live_slots_ = 0;            ///< #533: slots() - all of them unless shrunk
    int64_t seg_req_ = 0;               ///< #533: the segment size asked for (0: one cudaMalloc)
    int64_t guard_req_ = 0;             ///< STRATA_MMQ_DIRECT: bytes kept after each sized slot's blob (set_slot_guard)
    int64_t guard_ = 0;                 ///< ...the guard open_sized applied to the open slots (0: none)
    int64_t seg_ = 0;                   ///< #533: the segment size used (a multiple of the driver's granularity)
    uint64_t reserved_ = 0;             ///< #533: the reserved address range's size
    std::vector<unsigned long long> segs_;   ///< #533: each segment's physical handle (0: unmapped)
    std::vector<int64_t> seg_size_;     ///< #533: each segment's size (the last one may be shorter)
    int64_t mapped_segs_ = 0;           ///< #533: segments [0, mapped_segs_) are backed
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (set_vmm)
#if defined(_WIN32)
    std::shared_ptr<class SyclFixedExpertArena> sycl_fixed_arena_;
#endif
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    /// R4.2g.  `per_layer_` off (the default) leaves `next_free_` as the only admission counter, so the
    /// pre-existing path is untouched.
    bool per_layer_ = false;
    std::vector<int32_t> layer_next_;   ///< [n_layers] -> that layer's next free slot
    std::vector<uint64_t> off_;         ///< plan v0.3 P6: slot offsets (slots + 1 entries) when sized
    int64_t admitted_ = 0;
    bool sealed_ = false;               ///< STRATA_EXPERT_NIBBLE: `seal` was called (no slot is written after it)
};

}  // namespace strata::core
