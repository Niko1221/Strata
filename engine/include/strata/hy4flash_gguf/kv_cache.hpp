#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::hy4_flash {

/// Store one compressed latent and rotary key per token and layer.
/// For sliding-window attention (SWA) blocks whose reserved context exceeds
/// sliding_window + kSwaVerifyMargin, each SWA block uses a bounded ring buffer
/// of (sliding_window + kSwaVerifyMargin) slots with a per-slot logical position
/// table, prompt-tile staging for chunked prefill, and a compact rollback journal
/// for speculative draft rejection. Sparse blocks retain full history.
struct KvCache {
    static constexpr int kSwaVerifyMargin = 32;          ///< extra ring slots so verify windows (w <= 32, C11) never clobber live predecessors
    static constexpr int32_t kInvalidPos = 0x3fffffff;   ///< sentinel for unwritten ring slots (always > q_pos)

    int n_blocks = 0, kv_lora = 0, n_rot = 0, max_tokens = 0;
    int len = 0;                      ///< logical tokens appended so far
    int swa_window = 0;               ///< sliding window size when ring mode is active (512 for Hy4.1)
    int ring_valid_lo = 0;            ///< #12174: monotonic surviving physical SWA ring floor across consecutive rewinds
    /// Storage format (KvFormat: kKvF32..kKvNvfp4).
    int format = 1;
    /// In F16/quantized mode rotary keys use half precision.
    bool fp16 = true;
    /// Legacy alias: true iff format == kKvQ8.
    bool q8 = false;
    /// True when full-history blocks are backed by CUDA Virtual Memory Management (--elastic).
    bool elastic = false;
    /// True when sparse full-history blocks live in pinned device-mapped host RAM with a hot
    /// VRAM resident window of `resident_cells` tokens (--kv-resident <cells>).
    bool resident_streaming = false;
    int resident_cells = 0;           ///< VRAM resident capacity (`res_l0_cells + res_l1_cells`)
    int res_l0_cells = 0;             ///< W2-2: Zone L0 permanent prefix VRAM slots [0..L0)
    int res_l1_cells = 0;             ///< W2-2: Zone L1 circular recent-token VRAM ring [L0..L0+L1)
    bool res_l1_wrapped = false;      ///< W2-2: true once any append writes past resident_cells (L1 ring wrapped)
    bool ssd_spill = false;           ///< E12: DSA-indexed cold-KV SSD spill tier active (<=16-24 GB RAM)
    int ssd_ram_cells = 0;            ///< E12: compact pinned host RAM ring when `ssd_spill` is true
    static constexpr int kGatherCap = 2080;         ///< W2-2: 2048 DSA selected + 32 verify/draft slots (DFly slab cap)
    static constexpr int kGatherBatchCap = 16384;   ///< W2-2: shared batch gather slab for nt=1..8 verify (0 overflow!)
    static constexpr int kGatherHashSize = 32768;   ///< W2-2: L2-resident power-of-2 dedup hash table (256 KiB)
    static constexpr int kDflySlabLayers = 5;       ///< W2-2: 5 DFly2.1 shared sparse layers {25,29,33,37,41}
    static constexpr int kDflySlabBlocks[5] = {25, 29, 33, 37, 41};
    std::vector<void*> kv_cmpr;       ///< per block, authoritative device-accessible [kv_lora, block_cap[b]] in `format`
    std::vector<void*> k_pe;          ///< per block, authoritative device-accessible [n_rot, block_cap[b]] (or float[cap] scales for kKvFp8)
    std::vector<void*> host_kv_cmpr;  ///< pinned host backing when `resident_streaming` is true
    std::vector<void*> host_k_pe;     ///< pinned host backing when `resident_streaming` is true
    std::vector<void*> res_kv_cmpr;   ///< compact VRAM resident window (L0 prefix + L1 ring) per sparse block
    std::vector<void*> res_k_pe;      ///< compact VRAM resident window (L0 prefix + L1 ring) per sparse block
    std::vector<int32_t*> res_l1_pos; ///< W2-2: per sparse block device [res_l1_cells] logical position tags for L1 ring
    void* gather_lat = nullptr;       ///< W2-2: shared VRAM coalesced gather slab for sparse layers
    void* gather_pe = nullptr;
    int32_t* gather_pos = nullptr;
    int gather_cap = 0;
    int32_t* gather_ht_key = nullptr;    ///< W2-2: device [kGatherHashSize] dedup hash keys
    int32_t* gather_ht_val = nullptr;    ///< W2-2: device [kGatherHashSize] dedup hash slot indices
    int32_t* gather_unique = nullptr;    ///< W2-2: device [kGatherBatchCap] unique logical positions
    int32_t* gather_sel_local = nullptr; ///< W2-2: device [8 * kGatherCap] local slot indices in gather slab
    int32_t* gather_n_unique = nullptr;  ///< W2-2: device [1] count of unique gathered rows
    int32_t* gather_pq_n_kv = nullptr;   ///< W2-2: device [8] = {gather_cap, ...} for pq_merged gathered slab
    void* dfly_slab_lat[kDflySlabLayers] = {};      ///< W2-2: 6.8 MiB DFly-paired VRAM slabs (0 PCIe bytes for DFly2.1!)
    void* dfly_slab_pe[kDflySlabLayers] = {};
    int32_t* dfly_slab_pos[kDflySlabLayers] = {};
    int dfly_slab_n[kDflySlabLayers] = {};
    int dfly_slab_anchor_pos[kDflySlabLayers] = {-1, -1, -1, -1, -1};
    struct SsdSpillState;
    SsdSpillState* ssd = nullptr;     ///< E12: non-null iff `ssd_spill` is active
    void* res_stage_lat = nullptr;    ///< shared one-layer VRAM stage for bulk prompt DMA unstage
    void* res_stage_pe = nullptr;
    int res_stage_cap = 0;
    /// Optional Blackwell sm_120a planar Q8_0 mirror ([576 int8] + [18 fp16 scales] per token) for Task 18c.
    bool sm120_planar_q8 = false;
    std::vector<void*> sm120_q8_codes;
    std::vector<void*> sm120_q8_scales;
    struct VmmState;
    VmmState* vmm = nullptr;          ///< non-null iff `elastic` is active
    std::vector<int> block_cap;       ///< allocated physical slots per block (ring size for SWA, max_tokens for sparse)
    std::vector<uint8_t> is_ring;     ///< 1 when block b uses a bounded SWA ring buffer
    std::vector<int32_t*> ring_kv_pos;///< per ring block: device [block_cap[b]] logical position stored at each slot

    // Compact rollback journal for SWA ring slots overwritten during speculative verification.
    std::vector<void*> rb_lat;        ///< per ring block: device [kSwaVerifyMargin] saved latent rows
    std::vector<void*> rb_pe;         ///< per ring block: device [kSwaVerifyMargin] saved rotary key rows
    std::vector<int32_t*> rb_pos;     ///< per ring block: device [kSwaVerifyMargin] saved ring_kv_pos entries
    int rb_base = -1;                 ///< logical start position of the active snapshot (-1 = none)
    int rb_count = 0;                 ///< number of slots saved in the active snapshot

    // Reusable prompt-tile staging buffer for chunked prefill (nt > kSwaVerifyMargin) on SWA ring blocks.
    void* stage_lat = nullptr;
    void* stage_pe = nullptr;
    int32_t* stage_pos = nullptr;
    int stage_cap = 0;

    bool has_rings() const {
        for (uint8_t r : is_ring)
            if (r) return true;
        return false;
    }
    bool block_is_ring(int b) const {
        return b >= 0 && static_cast<std::size_t>(b) < is_ring.size() && is_ring[static_cast<std::size_t>(b)] != 0;
    }
    int capacity_of(int b) const {
        return (b >= 0 && static_cast<std::size_t>(b) < block_cap.size()) ? block_cap[static_cast<std::size_t>(b)] : max_tokens;
    }
    /// True when E12 SSD spill has evicted at least one row from sparse block `b`'s host RAM ring.
    bool ssd_has_evicted(int b) const noexcept;

    ~KvCache();
    KvCache() = default;
    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;
};

/// The cache formats `mla_attention` takes. Numbered so that a `bool fp16` still converts to the right one.
/// kKvFp8 (Decision #3 / Task 18c): opt-in FP8 E4M3 packed [kv_lora + n_rot] bytes + float[1] scale in k_pe.
enum KvFormat : int { kKvF32 = 0, kKvF16 = 1, kKvQ8 = 2, kKvQ5 = 3, kKvQ4 = 4, kKvNvfp4 = 5, kKvFp8 = 6 };

inline int kv_format(const KvCache& c) { return c.format; }

/// Human-readable name for a KvFormat.
inline const char* kv_format_name(int format) {
    switch (format) {
        case kKvF32:   return "F32";
        case kKvF16:   return "F16";
        case kKvQ8:    return "Q8_0";
        case kKvQ5:    return "Q5_0";
        case kKvQ4:    return "Q4_0";
        case kKvNvfp4: return "NVFP4";
        case kKvFp8:   return "FP8";
        default:       return "F16";
    }
}

/// Parse a KV format string (q8_0, q5_0, q4_0, nvfp4, fp8, f16, f32). Returns false if unrecognized.
bool kv_cache_parse_format(const char* name, int& out);

/// Bytes one token's latent occupies in one block.
/// For kKvFp8, kv_cmpr stores the packed [kv_lora + n_rot] E4M3 codes (576 B for Hy4.1) and k_pe stores the float scale (4 B).
inline std::size_t kv_cache_lat_row_bytes(int kv_lora, int format, int n_rot = 64) {
    switch (format) {
        case kKvQ8:    return (std::size_t) kv_lora + (std::size_t) (kv_lora / 32) * 2;
        case kKvQ5:    return (std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 8) + (std::size_t) (kv_lora / 32) * 2;
        case kKvQ4:    return (std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 32) * 2;
        case kKvNvfp4: return (std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 16);
        case kKvFp8:   return (std::size_t) (kv_lora + n_rot);
        case kKvF16:   return (std::size_t) kv_lora * 2;
        default:       return (std::size_t) kv_lora * 4;
    }
}

/// Bytes one token's rope key occupies in one block; F16 for F16/quantized, 4 B float row-scale for kKvFp8.
inline std::size_t kv_cache_pe_row_bytes(int n_rot, int format) {
    if (format == kKvFp8) return sizeof(float);
    return (std::size_t) n_rot * (format == kKvF32 ? 4 : 2);
}

/// Safe host pinned-memory ceiling in bytes (respects Windows GlobalMemoryStatusEx and Linux cgroup v1/v2).
uint64_t kv_host_pin_ceiling_bytes();

/// Pure planner for `--kv-resident <cells>` (explicit or auto OOTB on tight discrete cards at 128K-1M context).
struct KvResidentDecision {
    bool enabled = false;
    bool ssd_spill = false;
    int resident_cells = 0;
    uint64_t full_host_bytes = 0;
    uint64_t vram_res_bytes = 0;
    const char* reason = "off";
};

/// Zero-env telemetry for W2-2 (3-Zone Tiered --kv-resident + 6.8 MiB DFly VRAM slab) & E12 (DSA Cold-KV SSD Spill).
struct KvResident3ZoneStats {
    uint64_t gather_calls = 0;
    uint64_t dfly_slab_hits = 0;
    uint64_t l0_l1_vram_rows = 0;
    uint64_t pcie_gather_rows = 0;
    uint64_t ssd_pages_written = 0;
    uint64_t ssd_pages_fetched = 0;
    uint64_t ssd_bytes_read = 0;
};
KvResident3ZoneStats kv_resident_3zone_stats();

/// Return DFly slab index [0..4] for block id in {25, 29, 33, 37, 41}, or -1 otherwise.
inline int kv_dfly_slab_index(int block) noexcept {
    for (int i = 0; i < KvCache::kDflySlabLayers; ++i)
        if (KvCache::kDflySlabBlocks[i] == block) return i;
    return -1;
}

/// W2-2 + E12: Coalesced uint4 3-zone gather (L0 VRAM prefix + L1 VRAM ring + pinned RAM / E12 SSD pages)
/// into a compact VRAM slab (or persistent 6.8 MiB DFly-paired VRAM slab for layers {25,29,33,37,41}).
bool kv_cache_3zone_gather(KvCache& c, int block, const int32_t* sel_slots, int n_sel, int active_len,
                           const void*& out_lat, const void*& out_pe, const int32_t*& out_pos, int& out_n_kv,
                           void* stream, int dfly_anchor_pos = -1);

/// W2-2 + E12: Deduplicated batch 3-zone gather for `n_tok = 2..8` verify windows (zero host sync on
/// pinned RAM; also refreshes the 6.8 MiB DFly VRAM slab for token `n_tok - 1` on layers {25,29,33,37,41}!).
bool kv_cache_3zone_gather_batch(KvCache& c, int block, const int32_t* sel_slots, int n_sel, int n_tok,
                                 int active_len, int dfly_anchor_pos,
                                 const void*& out_lat, const void*& out_pe, const int32_t*& out_pos,
                                 const int32_t*& out_sel_local, const int32_t*& out_pq_n_kv, int& out_stride,
                                 void* stream);

/// W2-2: Bind DFly2.1 directly to the 6.8 MiB VRAM slab for draft layer `dfly_idx` (0 PCIe bytes at 512K-1M!),
/// appending the `w` newly projected draft KV rows from VRAM into slots [n_ctx .. n_ctx + w).
bool kv_cache_dfly_slab_bind(KvCache& c, int block, int dfly_idx, int source_pos, int a, int w,
                             const int32_t* ctx_sel, int n_ctx,
                             const void*& out_lat, const void*& out_pe, const int32_t*& out_pos, int& out_n_kv,
                             void* stream);

/// Standalone unit/parity self-test for W2-2 3-Zone Gather + E12 DSA Cold-KV SSD Spill.
bool kv_ssd_spill_selftest(std::string& err);

KvResidentDecision kv_resident_plan(double vram_total_gib, double vram_free_gib, int max_tokens,
                                    int n_sparse_blocks, int kv_lora, int n_rot, int format,
                                    bool integrated, int cli_kv_resident, bool elastic_requested);

/// Return the active device pointers for attention over block `b` at length `active_len`.
/// Serves short chats (`active_len <= resident_cells`) 100% out of VRAM with zero PCIe traffic,
/// and switches transparently to authoritative pinned host RAM beyond `resident_cells` (bit-exact!).
inline void kv_cache_active_ptrs(const KvCache& c, int block, int active_len,
                                 const void*& out_lat, const void*& out_pe, int& out_stride) {
    if (c.resident_streaming && !c.res_l1_wrapped && !c.block_is_ring(block) && active_len <= c.resident_cells &&
        static_cast<std::size_t>(block) < c.res_kv_cmpr.size() && c.res_kv_cmpr[(std::size_t) block] != nullptr) {
        out_lat = c.res_kv_cmpr[(std::size_t) block];
        out_pe = c.res_k_pe[(std::size_t) block];
        out_stride = c.resident_cells;
        return;
    }
    out_lat = c.kv_cmpr[(std::size_t) block];
    out_pe = c.k_pe[(std::size_t) block];
    out_stride = c.capacity_of(block);
}

/// Allocate for `n_blocks` blocks and `max_tokens` positions. False (with `err`) when the device has no room.
/// The format is STRATA_HY4_FLASH_KV's (kv_cache_format_default); the second form names it.
bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err);
bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format, std::string& err,
                   bool elastic = false, int resident_cells = 0);

/// Allocate with 30x512 SWA ring buffers on sliding layers (`sliding_mask[b] != 0`) and full history on sparse layers.
/// When `resident_cells > 0 && resident_cells < max_tokens`, sparse blocks use the W2-2 3-zone tiered
/// resident architecture (L0 prefix + L1 ring + coalesced VRAM gather + 6.8 MiB DFly slab), backed by
/// pinned host RAM or (when `ssd_spill` is true) the E12 DSA-indexed cold-KV SSD spill tier.
bool kv_cache_init_swa(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                       const std::vector<uint8_t>& sliding_mask, int sliding_window, std::string& err,
                       bool elastic = false, int resident_cells = 0,
                       bool ssd_spill = false, const std::string& ssd_dir = {});

/// Ensure physical VRAM chunks are mapped for at least `needed_tokens` when `c.elastic` is true (no-op otherwise).
bool kv_cache_ensure_mapped(KvCache& c, int needed_tokens, std::string& err);

/// Unmap and release physical VRAM chunks beyond `keep_tokens` when `c.elastic` is true (no-op otherwise).
void kv_cache_shrink(KvCache& c, int keep_tokens);

/// Total physical bytes currently mapped on device (equals full reserved bytes when not elastic).
std::size_t kv_cache_mapped_bytes(const KvCache& c);

/// Virtual sparse KV bytes reserved but not yet physically mapped (0 when not elastic).
std::size_t kv_cache_unmapped_bytes(const KvCache& c);

/// Reset logical length to 0 and mark all SWA ring slots invalid (safe before starting a fresh sequence).
bool kv_cache_reset(KvCache& c, void* stream = nullptr);

/// Mark any SWA ring slot holding logical position >= keep_len as invalid (safe prefix truncation within ring margin).
bool kv_cache_swa_truncate(KvCache& c, int keep_len, void* stream = nullptr);

/// Snapshot SWA ring slots [base, base + count) before speculative verification (count <= kSwaVerifyMargin).
bool kv_cache_swa_snapshot(KvCache& c, int base, int count, void* stream);

/// Roll back SWA ring slots [keep_len, rb_base + rb_count) after draft rejection, restoring overwritten entries
/// bit-exact across 511/512/513 wrap boundaries.
bool kv_cache_swa_rollback(KvCache& c, int keep_len, void* stream);

/// Stage chronological predecessor rows from a ring block plus `n_tok` new prefill rows into `c.stage_*`
/// without overwriting unread history during chunked prefill (nt > kSwaVerifyMargin).
bool kv_cache_swa_stage_prefill(KvCache& c, int block, int base_pos, const float* kv_cmpr, const float* k_pe,
                                int n_tok, int& out_n_kv, std::string& err, void* stream);

/// Commit the tail min(block_cap[block], base_pos + n_tok) rows from `c.stage_*` back into ring block `block`.
bool kv_cache_swa_commit_prefill(KvCache& c, int block, int base_pos, int n_tok, std::string& err, void* stream);

/// STRATA_HY4_FLASH_KV=q8_0 | q5_0 | q4_0 | nvfp4 | f16 | f32, read once a process.
int kv_cache_format_default();

/// STRATA_HY4_FLASH_ELASTIC=1, read once a process.
bool kv_cache_elastic_default();

/// Append `n_tok` tokens' rows for one block at offset `at`, from the tensors `mla_project` produced.
/// `at + n_tok` must be within `max_tokens`.
bool kv_cache_append(KvCache& c, int block, int at, const float* kv_cmpr, const float* k_pe, int n_tok,
                     std::string& err, void* stream);

/// The same, with the position read from the DEVICE - what a captured graph needs, since the offset grows
/// by one every token and a graph bakes its node parameters.
bool kv_cache_append_dev(KvCache& c, int block, const int32_t* d_at, const float* kv_cmpr,
                         const float* k_pe, int n_tok, std::string& err, void* stream);

/// Bytes a cache of this shape occupies, for a budget line.
/// `format` is a KvFormat; a bool still means F32 / F16.
std::size_t kv_cache_bytes(int n_blocks, int kv_lora, int n_rot, int max_tokens, int format);

/// Bytes occupied by a mixed sparse + SWA-ring KV cache.
std::size_t kv_cache_bytes_swa(int n_blocks, int n_swa_blocks, int sliding_window, int kv_lora, int n_rot,
                               int max_tokens, int format);

}  // namespace strata::hy4_flash
