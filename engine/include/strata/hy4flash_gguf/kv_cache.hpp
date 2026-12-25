#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::hy4_flash {

/// Store one compressed latent and rotary key per token and layer.
struct KvCache {
    int n_blocks = 0, kv_lora = 0, n_rot = 0, max_tokens = 0;
    int len = 0;                      ///< tokens appended so far
    /// Storage format (KvFormat: kKvF32..kKvNvfp4).
    int format = 1;
    /// In F16/quantized mode rotary keys use half precision.
    bool fp16 = true;
    /// Legacy alias: true iff format == kKvQ8.
    bool q8 = false;
    /// True when backed by CUDA Virtual Memory Management (--elastic): virtual address ranges are reserved for
    /// max_tokens, and physical 2 MiB chunks are mapped on demand as context grows.
    bool elastic = false;
    std::vector<void*> kv_cmpr;       ///< per block, device [kv_lora, max_tokens] in `format`
    std::vector<void*> k_pe;          ///< per block, device [n_rot, max_tokens], `fp16` ? __half : float

    struct VmmState;
    VmmState* vmm = nullptr;          ///< non-null iff `elastic` is active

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

/// Ensure physical VRAM chunks are mapped for at least `needed_tokens` when `c.elastic` is true (no-op otherwise).
bool kv_cache_ensure_mapped(KvCache& c, int needed_tokens, std::string& err);

/// Unmap and release physical VRAM chunks beyond `keep_tokens` when `c.elastic` is true (no-op otherwise).
void kv_cache_shrink(KvCache& c, int keep_tokens);

/// Total physical bytes currently mapped on device (equals full reserved bytes when not elastic).
std::size_t kv_cache_mapped_bytes(const KvCache& c);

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

}  // namespace strata::hy4_flash
