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
    static constexpr int kSwaVerifyMargin = 16;          ///< extra ring slots so verify windows (w <= 16) never clobber live predecessors
    static constexpr int32_t kInvalidPos = 0x3fffffff;   ///< sentinel for unwritten ring slots (always > q_pos)

    int n_blocks = 0, kv_lora = 0, n_rot = 0, max_tokens = 0;
    int len = 0;                      ///< logical tokens appended so far
    int swa_window = 0;               ///< sliding window size when ring mode is active (512 for Hy4.1)
    /// Storage format (KvFormat: kKvF32..kKvNvfp4).
    int format = 1;
    /// In F16/quantized mode rotary keys use half precision.
    bool fp16 = true;
    /// Legacy alias: true iff format == kKvQ8.
    bool q8 = false;
    /// True when full-history blocks are backed by CUDA Virtual Memory Management (--elastic).
    bool elastic = false;
    std::vector<void*> kv_cmpr;       ///< per block, device [kv_lora, block_cap[b]] in `format`
    std::vector<void*> k_pe;          ///< per block, device [n_rot, block_cap[b]], `fp16` ? __half : float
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

    ~KvCache();
    KvCache() = default;
    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;
};

/// The cache formats `mla_attention` takes. Numbered so that a `bool fp16` still converts to the right one.
enum KvFormat : int { kKvF32 = 0, kKvF16 = 1, kKvQ8 = 2, kKvQ5 = 3, kKvQ4 = 4, kKvNvfp4 = 5 };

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
        default:       return "F16";
    }
}

/// Parse a KV format string (q8_0, q5_0, q4_0, nvfp4, f16, f32). Returns false if unrecognized.
bool kv_cache_parse_format(const char* name, int& out);

/// Bytes one token's latent occupies in one block.
inline std::size_t kv_cache_lat_row_bytes(int kv_lora, int format) {
    switch (format) {
        case kKvQ8:    return (std::size_t) kv_lora + (std::size_t) (kv_lora / 32) * 2;
        case kKvQ5:    return (std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 8) + (std::size_t) (kv_lora / 32) * 2;
        case kKvQ4:    return (std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 32) * 2;
        case kKvNvfp4: return (std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 16);
        case kKvF16:   return (std::size_t) kv_lora * 2;
        default:       return (std::size_t) kv_lora * 4;
    }
}

/// Bytes one token's rope key occupies in one block; F16 for F16 and all quantized latent formats.
inline std::size_t kv_cache_pe_row_bytes(int n_rot, int format) {
    return (std::size_t) n_rot * (format == kKvF32 ? 4 : 2);
}

/// Allocate for `n_blocks` blocks and `max_tokens` positions. False (with `err`) when the device has no room.
/// The format is STRATA_HY4_FLASH_KV's (kv_cache_format_default); the second form names it.
bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err);
bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format, std::string& err,
                   bool elastic = false);

/// Allocate with 30x512 SWA ring buffers on sliding layers (`sliding_mask[b] != 0`) and full history on sparse layers.
bool kv_cache_init_swa(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                       const std::vector<uint8_t>& sliding_mask, int sliding_window, std::string& err,
                       bool elastic = false);

/// Ensure physical VRAM chunks are mapped for at least `needed_tokens` when `c.elastic` is true (no-op otherwise).
bool kv_cache_ensure_mapped(KvCache& c, int needed_tokens, std::string& err);

/// Unmap and release physical VRAM chunks beyond `keep_tokens` when `c.elastic` is true (no-op otherwise).
void kv_cache_shrink(KvCache& c, int keep_tokens);

/// Total physical bytes currently mapped on device (equals full reserved bytes when not elastic).
std::size_t kv_cache_mapped_bytes(const KvCache& c);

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
