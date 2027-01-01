#pragma once
// include/strata/core/mongrelkv.hpp - Mindfall MongrelKV (MKKV v1/v2 sparse global-only KV,
// MHSP v1/v2 Qwen4 hybrid recurrent/QSA/PLE state, and CHSP v1/v2 fail-closed validation) for Strata.
//
// Consumes the canonical single-header `mongrelkv.h` library directly (zero duplicated wire codec code).
// Pure C++20, zero GPU dependency, zero external runtime dependencies.

#include "strata/bridge/strata_bridge_file.hpp"
#include "strata/core/conversation_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::glimmer {
struct SharedKvPageCore;
}

namespace strata::core {

enum class MongrelKvStatus : int {
    Ok = 0,
    Disabled = 1,
    InvalidRequest = 2,
    SecurityViolation = 3,
    UnsupportedArchitecture = 4,
    CapacityExceeded = 5,
    IoError = 6,
};

const char* mongrelkv_status_name(MongrelKvStatus st) noexcept;

enum class MongrelKvFormat : int {
    Unknown = 0,
    Mkkv = 1,   // Attention-only sparse global-only KV (SWA+Global models such as Muse-Glimmer / Gemma4)
    Mhsp = 2,   // Qwen4 hybrid state (GDN recurrent + conv + PLE conv + QSA KV + indexer + MTP)
    Chsp = 3,   // Cascade / Mamba-2 hybrid state (validated fail-closed UnsupportedArchitecture in Strata)
};

// Fail-closed security policy per MongrelKV spec/SECURITY.md.
// Default-constructed policy is DISABLED (empty allowed_dirs and allow_inline_pages == false):
// zero overhead on the standard inference path.
struct MongrelKvPolicy {
    std::vector<std::string> allowed_dirs;
    bool allow_inline_pages = false;
    size_t max_inline_bytes = 1024ull * 1024ull * 1024ull;
    size_t max_page_bytes = 1024ull * 1024ull * 1024ull;

    std::string hmac_key;
    bool require_hmac = false;

    std::string expected_system_prompt_sha256;
    bool require_system_prompt_sha256 = false;

    std::string expected_base_fingerprint;   // 64-hex vo_basis_sha256
    bool require_base_fingerprint = false;

    bool check_is_oscar_rv_folded = false;
    bool expected_is_oscar_rv_folded = false;

    std::string expected_model_fingerprint;      // 64-hex
    std::string expected_tokenizer_fingerprint;  // 64-hex
    std::string expected_adapter_fingerprint;    // 64-hex

    // Wave 2 caching knobs (immutable_page_cache defaults false for TOCTOU safety on mutable dirs).
    bool immutable_page_cache = false;
    bool strict_disk_reverify = false;
    size_t path_meta_cache_max_entries = 1024u;
    size_t hydrated_cache_max_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    size_t hydrated_cache_max_entries = 16u;
    size_t gpu_cache_max_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    size_t gpu_cache_max_entries = 8u;

    bool enabled() const noexcept {
        return !allowed_dirs.empty() || allow_inline_pages;
    }

    bool manifest_required() const noexcept {
        return require_hmac || !hmac_key.empty() || require_system_prompt_sha256 ||
               !expected_system_prompt_sha256.empty() || require_base_fingerprint ||
               !expected_base_fingerprint.empty() || check_is_oscar_rv_folded;
    }
};

struct MongrelKvLoadRequest {
    bool is_inline = false;
    std::string page_path;                  // Relative path inside allowed_dirs
    std::vector<uint8_t> inline_bytes;      // Raw bytes when is_inline == true
    int64_t pos_offset = 0;                 // Target position offset (must be 0 for MHSP/CHSP or local SWA)
    std::string tenant_id = "default";
    bool check_crc32 = false;
    uint32_t expected_crc32 = 0;
    std::string expected_sha256;            // Optional 64-hex pin
};

struct MongrelKvLoadedPage {
    MongrelKvFormat format = MongrelKvFormat::Unknown;
    std::vector<uint8_t> wire_bytes;
    std::string sha256_hex;
    uint32_t crc32 = 0;
    std::string observed_system_prompt_sha256;
    std::string observed_vo_basis_sha256;
    bool has_observed_oscar_rv_folded = false;
    bool observed_oscar_rv_folded = false;
    bool has_captured_token_origin = false;
    uint32_t captured_token_origin = 0;
    std::string isolation_salt;             // "mongrelkv:<64-hex>"
    uint64_t isolation_tag = 0;             // Non-zero 64-bit tag derived from isolation_salt
};

// Load authoritative mindfall_base_fingerprint.json from the TRUSTED serving model directory
// (never from untrusted page allowed_dirs; per spec/SECURITY.md section 2.2). No-op if absent;
// fails closed on symlink/non-regular/malformed/conflicting expectations.
MongrelKvStatus mongrelkv_apply_model_dir_base_fingerprint(const std::string& model_dir,
                                                           MongrelKvPolicy& policy,
                                                           std::string& err);

// Load an HMAC verification key from a 0600 regular file with O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC.
MongrelKvStatus mongrelkv_read_hmac_key_file(const std::string& path,
                                             std::string& out_key,
                                             std::string& err);

// Base64 decoder for `--serve` GEN `mongrel_kv_b64=...` payloads (bounded before allocation).
bool mongrelkv_base64_decode(const std::string& b64, size_t max_bytes,
                             std::vector<uint8_t>& out, std::string& err);

// Strict ASCII hex parser for IEEE CRC32 (1..8 hex digits with optional 0x/0X prefix).
// Rejects empty strings, whitespace, signs (+/-), octal prefixes, >8 hex digits, trailing garbage, and non-hex chars.
bool mongrelkv_parse_crc32_hex(std::string_view text, uint32_t& out) noexcept;

// Eagerly warm up MongrelKV CPU ISA dispatch (CRC32/SHA-256 fast paths) at engine startup.
// Strata has no NVRTC/HIPRTC runtime-compiled MongrelKV kernels; CUDA/HIP kernels are AOT-compiled.
void mongrelkv_warmup() noexcept;

// Deterministic SHA-256 of security-relevant policy fields (never leaks raw HMAC key).
std::string mongrelkv_policy_digest(const MongrelKvPolicy& policy);

// Fast hardware-accelerated IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320;
// runtime-dispatched x86_64 PCLMULQDQ / ARM64 HW CRC32 / slicing-by-8 fallback).
uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept;
uint32_t mongrelkv_crc32(const uint8_t* data, size_t len) noexcept;

// Fast hardware-accelerated FIPS 180-4 SHA-256 (runtime-dispatched x86_64 SHA-NI /
// ARM64 SHA2 / portable scalar fallback). Bit-exact parity with mk_sha256.
struct MongrelKvSha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t total_bits = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    void reset() noexcept;
    void update(const uint8_t* data, size_t len) noexcept;
    void final(uint8_t out_digest[32]) noexcept;
};

void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept;

// Cryptographic cache-isolation salt per spec/SECURITY.md section 5 ("mongrelkv:<64-hex>").
std::string mongrelkv_compute_cache_salt(const std::string& tenant_id,
                                         int64_t pos_offset,
                                         const std::string& system_prompt_sha256,
                                         const std::string& vo_basis_sha256,
                                         const std::vector<std::string>& page_sha256_list);

// Derive a non-zero 64-bit isolation tag from a canonical isolation salt for integer key namespaces.
uint64_t mongrelkv_isolation_tag(const std::string& isolation_salt) noexcept;

// Standard callers attempting to forge a `mongrelkv:` prefix on cache_salt are deterministically escaped.
std::string mongrelkv_escape_standard_salt(const std::string& caller_salt);

// Load, confine (openat O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC + fstat S_ISREG), verify manifest/HMAC/.raw/provenance,
// and return verified wire bytes + cryptographic isolation salt.
MongrelKvStatus mongrelkv_load_and_verify(const MongrelKvPolicy& policy,
                                          const MongrelKvLoadRequest& req,
                                          MongrelKvLoadedPage& out,
                                          std::string& err);

// Validate CHSP v1/v2 structurally + envelope fingerprints, then fail closed with UnsupportedArchitecture
// (Strata does not implement Mamba-2 / Nemotron-H / Cascade 3 SSM).
MongrelKvStatus mongrelkv_validate_chsp_fail_closed(const uint8_t* wire,
                                                    size_t wire_len,
                                                    const MongrelKvPolicy& policy,
                                                    std::string& err);

// Validate MKKV v1/v2 structurally first (corrupt/NaN -> InvalidRequest/SecurityViolation), then fail closed
// with UnsupportedArchitecture when submitted to a non-attention-only engine (such as Qwen4 GDN/PLE).
MongrelKvStatus mongrelkv_validate_mkkv_fail_closed(const uint8_t* wire,
                                                    size_t wire_len,
                                                    std::string& err);

// ---- Sparse global-only MKKV v1/v2 hydration + FP64 RoPE rebasing + empty-SWA semantics ----

enum class SparseRopeStyle : int {
    None = 0,               // Pure NoPE (e.g. Muse-Glimmer 1.5 global attention layers)
    Norm = 1,               // Interleaved pairs (2k, 2k+1)
    Neox = 2,               // Split halves (i, i + rot/2)
    Gemma4Proportional = 3, // Proportional frequency stride with bit-exact unrotated tail
};

struct SparseRopeConfig {
    SparseRopeStyle style = SparseRopeStyle::Gemma4Proportional;
    uint32_t head_dim = 0;
    uint32_t rot_dim = 0;
    double freq_base = 1000000.0;
    double freq_scale = 1.0;
    double yarn_ext_factor = 0.0;     // Non-zero -> fail-closed UnsupportedArchitecture on rebase
    bool post_rope_k_norm = false;    // True -> fail-closed UnsupportedArchitecture on rebase
};

struct SparseLayerConfig {
    uint16_t layer_id = 0;
    bool is_global = true;
    uint16_t n_kv_heads = 0;
    uint16_t head_dim = 0;
    uint32_t swa_window = 0;          // Sliding window width when !is_global
};

struct SparseSwaSkipSpan {
    int64_t begin = 0;
    int64_t end = 0;                  // Exclusive; SWA layers have NO valid KV in [begin, end)
};

struct SparseKvLayerBuffer {
    SparseLayerConfig cfg;
    std::vector<float> k;             // [max_tokens, n_kv_heads * head_dim]
    std::vector<float> v;             // [max_tokens, n_kv_heads * head_dim]
    std::vector<uint8_t> populated;   // [max_tokens]: 1 if valid KV populated, 0 otherwise
};

// Concrete sparse global-only KV cache supporting hybrid SWA + Global architectures
// (e.g. Strata Muse-Glimmer 1.5 `sw_pattern` and Gemma4-style proportional RoPE SWA+Global models).
class SparseGlobalKvCache {
public:
    SparseGlobalKvCache(std::vector<SparseLayerConfig> layers, uint32_t max_tokens);

    uint32_t max_tokens() const noexcept { return max_tokens_; }
    uint32_t seq_len() const noexcept { return seq_len_; }
    const std::string& isolation_salt() const noexcept { return isolation_salt_; }
    uint64_t isolation_tag() const noexcept { return isolation_tag_; }
    const std::vector<SparseSwaSkipSpan>& swa_skip_spans() const noexcept { return swa_skips_; }
    const std::vector<SparseKvLayerBuffer>& layers() const noexcept { return layers_; }
    std::vector<SparseKvLayerBuffer>& mutable_layers() noexcept { return layers_; }

    void clear();
    bool append_token_kv(uint16_t layer_id, const float* k_row, const float* v_row, size_t elems);
    void advance_seq_len(uint32_t new_len);

    // Two-phase atomic MKKV v1/v2 hydration:
    //   1. Parses & validates MKKV v1/v2 via `mk_mkkv_parse()` (finite/overflow/geometry checks).
    //   2. Dequantizes all global layers via `mk_mkkv_dequantize_layer()`.
    //   3. Enforces spec/MKKV-v2.md section 6 fail-closed RoPE guards and rebases K in FP64
    //      via `mk_rope_rebase_keys_f32()` by delta_pos = pos_offset - captured_token_origin.
    //   4. Atomically commits global layers, scrubs prior-tenant data in omitted SWA layers
    //      across [pos_offset, pos_offset + n_tokens), records SWA skip spans (zero softmax
    //      denominator dilution), and optionally marks a Glimmer SharedKvPageCore slot isolated.
    MongrelKvStatus hydrate_mkkv(const uint8_t* wire,
                                 size_t wire_len,
                                 int64_t pos_offset,
                                 int64_t captured_token_origin,
                                 const SparseRopeConfig& rope,
                                 const std::string& isolation_salt,
                                 bool strict_bolt_geometry,
                                 std::string& err,
                                 strata::glimmer::SharedKvPageCore* glimmer_pool = nullptr,
                                 int glimmer_slot = -1);

    // Exact causal positions visible to query at `query_pos` on `layer_id`.
    // Omitted SWA spans are strictly excluded (zero phantom-zero softmax denominator dilution).
    std::vector<int64_t> visible_positions(uint16_t layer_id, int64_t query_pos) const;

    // Exact FP32 scaled dot-product attention for one query head over visible_positions().
    bool attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                     const float* q_vec, std::vector<float>& out_vec, std::string& err) const;

private:
    const SparseKvLayerBuffer* find_layer(uint16_t layer_id) const;
    SparseKvLayerBuffer* find_layer_mut(uint16_t layer_id);

    std::vector<SparseKvLayerBuffer> layers_;
    uint32_t max_tokens_ = 0;
    uint32_t seq_len_ = 0;
    std::string isolation_salt_;
    uint64_t isolation_tag_ = 0;
    std::vector<SparseSwaSkipSpan> swa_skips_;
};

// ---- Native MHSP v1/v2 <-> Strata Qwen4 `SavedConversation` hydration & extraction ----

struct Qwen4MhspOptions {
    bool gdn_state_row_head_col = true;     // true: Strata GdnState::S [dk][hv][dv]; false: [hv][dk][dv]
    bool gdn_pairing_tiled = false;         // false: .strata grouped (vh/vpk); true: GGUF tiled (vh%hk)
    uint32_t ple_hc_dim = 0;                // 0 -> derived as mh.hc * geom.d_embed
    uint32_t ple_conv_k = 0;                // Optional explicit PLE conv kernel for MHSP export (0 -> auto)
    uint32_t ple_ngram = 0;                 // Optional explicit PLE n-gram size for MHSP export (0 -> auto)
    bool expect_ple_state = true;           // false when session has no ple_hist buffer (e.g. --no-ple)
    bool has_mtp = false;                   // Model has trailing NextN / MTP layer
    bool verify_prefix_token_sha256 = true; // Verify envelope.prefix_token_sha256 == SHA256(le32(tok_hist))
    int64_t kv_page_size = 4;               // Strata QsaShapes::page_size (default 4 = one indexer block)
    int target_kv_format = 0;               // 0 = Strata FP16, 1 = Strata INT8-g64; others fail closed
    bool has_model_geometry_key = false;    // When true, copy 18-element conversation_state geometry_key(g)
    std::array<int64_t, 18> model_geometry_key{};
};

struct Qwen4MhspHydrationMeta {
    uint32_t n_pos = 0;
    uint32_t n_layers = 0;
    uint32_t kv_type = 0;                   // 0 = F16, 1 = Q8_0
    uint32_t recurrent_quant = 0;           // 0 = FP32, 1 = Int8Group32, 2 = BF16
    uint32_t ple_conv_k = 0;
    uint32_t ple_ngram = 0;
    uint32_t hc = 0;
    std::vector<float> last_h_nextn;
    bool has_mtp_layer = false;
    std::vector<uint8_t> mtp_k_bytes;
    std::vector<uint8_t> mtp_v_bytes;
};

// Two-phase atomic hydration of MHSP v1/v2 into Strata's `SavedConversation` (`ConversationCheckpoint`
// + `ConversationKv`). Marks `out_conv.mongrel_kv_isolated = true` and binds `cache_isolation_tag` so
// `ConversationCache`, `ConversationSpill`, and `session_file_write` never alias or persist it.
// On any error, `out_conv` is untouched.
MongrelKvStatus mongrelkv_mhsp_to_saved_conversation(const uint8_t* wire,
                                                     size_t wire_len,
                                                     const strata::bridge::HybridGeometry& geom,
                                                     const Qwen4MhspOptions& opts,
                                                     int64_t pos_offset,
                                                     const MongrelKvPolicy& policy,
                                                     const std::string& isolation_salt,
                                                     SavedConversation& out_conv,
                                                     Qwen4MhspHydrationMeta& out_meta,
                                                     std::string& err);

// Extract a Strata `SavedConversation` back into an MHSP v1/v2 wire page (for round-trip / export).
// `recurrent_quant`: 0 = FP32 (v1), 1 = Int8Group32 (v2), 2 = BF16 (v2).
// `kv_type`: 0 = F16, 1 = Q8_0.
MongrelKvStatus mongrelkv_saved_conversation_to_mhsp(const SavedConversation& conv,
                                                     const strata::bridge::HybridGeometry& geom,
                                                     const Qwen4MhspOptions& opts,
                                                     uint8_t kv_type,
                                                     int recurrent_quant,
                                                     const uint8_t model_fp[32],
                                                     const uint8_t tokenizer_fp[32],
                                                     const uint8_t adapter_fp[32],
                                                     const std::vector<float>& last_h_nextn,
                                                     std::vector<uint8_t>& out_mhsp,
                                                     std::string& err);

// ---- Bounded C++ Disk-Verified + Hydrated SavedConversation LRU Cache (I6/I7) ----

struct MongrelKvVerifiedMeta {
    MongrelKvFormat format = MongrelKvFormat::Unknown;
    std::string sha256_hex;
    uint32_t crc32 = 0;
    std::string observed_system_prompt_sha256;
    std::string observed_vo_basis_sha256;
    bool has_observed_oscar_rv_folded = false;
    bool observed_oscar_rv_folded = false;
    bool has_captured_token_origin = false;
    uint32_t captured_token_origin = 0;
    std::string isolation_salt;
    uint64_t isolation_tag = 0;
};

struct MongrelKvFileIdentity {
    bool valid = false;
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
    int64_t ctime_sec = 0;
    int64_t ctime_nsec = 0;

    bool operator==(const MongrelKvFileIdentity& o) const noexcept {
        return valid && o.valid && dev == o.dev && ino == o.ino && size == o.size &&
               mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec &&
               ctime_sec == o.ctime_sec && ctime_nsec == o.ctime_nsec;
    }
    bool operator!=(const MongrelKvFileIdentity& o) const noexcept {
        return !(*this == o);
    }
};

struct MongrelKvBundleIdentity {
    std::string matched_dir;
    MongrelKvFileIdentity page;
    bool has_manifest = false;
    MongrelKvFileIdentity manifest;
    bool has_raw_sidecar = false;
    MongrelKvFileIdentity raw_sidecar;

    bool operator==(const MongrelKvBundleIdentity& o) const noexcept {
        if (matched_dir != o.matched_dir || page != o.page ||
            has_manifest != o.has_manifest || has_raw_sidecar != o.has_raw_sidecar) {
            return false;
        }
        if (has_manifest && manifest != o.manifest) return false;
        if (has_raw_sidecar && raw_sidecar != o.raw_sidecar) return false;
        return true;
    }
    bool operator!=(const MongrelKvBundleIdentity& o) const noexcept {
        return !(*this == o);
    }
};

struct MongrelKvCacheStats {
    uint64_t disk_digest_hits = 0;
    uint64_t disk_digest_misses = 0;
    uint64_t immutable_path_hits = 0;
    uint64_t immutable_path_misses = 0;
    uint64_t stat_fast_path_hits = 0;
    uint64_t stat_fast_path_misses = 0;
    uint64_t stat_stale_evictions = 0;
    uint64_t disk_reads = 0;
    uint64_t hydrated_hits = 0;
    uint64_t hydrated_misses = 0;
    uint64_t evictions = 0;
    size_t hydrated_entries = 0;
    size_t hydrated_bytes = 0;
    size_t disk_digest_entries = 0;
    size_t immutable_path_entries = 0;
    size_t path_meta_entries = 0;
    uint64_t immutable_generation = 0;
};

// Thread-safe bounded LRU cache for verified disk metadata (TOCTOU-safe stat-verified
// hydrated-first fast path + digest cache by default, plus opt-in immutable path caching
// when `policy.immutable_page_cache == true`) and hydrated immutable `SavedConversation` snapshots.
class MongrelKvHydratedCache {
public:
    explicit MongrelKvHydratedCache(size_t max_hydrated_bytes = 2ull * 1024ull * 1024ull * 1024ull,
                                    size_t max_hydrated_entries = 16u,
                                    size_t max_meta_entries = 512u,
                                    size_t max_path_meta_entries = 1024u);

    // Load, verify, and hydrate an MHSP page (or fail closed for MKKV/CHSP/security violations)
    // using bounded TOCTOU-safe stat-verified hydrated-first fast path, digest caching, opt-in
    // immutable path caching, and hydrated `SavedConversation` reuse.
    MongrelKvStatus hydrate_mhsp_cached(const MongrelKvPolicy& policy,
                                        const MongrelKvLoadRequest& req,
                                        const strata::bridge::HybridGeometry& geom,
                                        const Qwen4MhspOptions& opts,
                                        std::shared_ptr<const SavedConversation>& out_conv,
                                        MongrelKvVerifiedMeta& out_verified,
                                        Qwen4MhspHydrationMeta& out_meta,
                                        std::string& err);

    // Atomically bump generation and purge opt-in immutable path entries (and path-meta entries).
    uint64_t invalidate_immutable_path_cache();

    // Atomically bump path-meta generation and purge all stat-verified path-metadata entries.
    uint64_t invalidate_path_meta_cache();

    // Evict path-meta, immutable-path, and hydrated entries for a single tenant.
    void invalidate_tenant(const std::string& tenant_id);

    // Evict path-meta and immutable-path entries for a specific tenant and page path.
    void invalidate_path(const std::string& tenant_id, const std::string& page_path);

    // Atomically bump generation and purge all metadata and hydrated entries.
    uint64_t invalidate();

    MongrelKvCacheStats stats() const;
    size_t hydrated_bytes() const;
    size_t hydrated_entries() const;

private:
    struct HydratedEntry {
        std::string key;
        std::string tenant_id;
        std::shared_ptr<const SavedConversation> conv;
        Qwen4MhspHydrationMeta meta;
        size_t bytes = 0;
    };
    struct MetaEntry {
        std::string key;
        std::string tenant_id;
        std::string page_path;
        MongrelKvVerifiedMeta meta;
    };
    struct PathMetaEntry {
        std::string key;
        std::string tenant_id;
        std::string page_path;
        MongrelKvBundleIdentity bundle_id;
        MongrelKvVerifiedMeta meta;
    };

    bool lookup_hydrated_locked(const std::string& key,
                                std::shared_ptr<const SavedConversation>& out_conv,
                                Qwen4MhspHydrationMeta& out_meta);
    bool lookup_hydrated_hit_only_locked(const std::string& key,
                                         std::shared_ptr<const SavedConversation>& out_conv,
                                         Qwen4MhspHydrationMeta& out_meta);
    void insert_hydrated_locked(const std::string& key,
                                const std::string& tenant_id,
                                std::shared_ptr<const SavedConversation> conv,
                                const Qwen4MhspHydrationMeta& meta);
    bool lookup_meta_locked(std::list<MetaEntry>& lru,
                            std::unordered_map<std::string, std::list<MetaEntry>::iterator>& idx,
                            const std::string& key,
                            MongrelKvVerifiedMeta& out_meta);
    void insert_meta_locked(std::list<MetaEntry>& lru,
                            std::unordered_map<std::string, std::list<MetaEntry>::iterator>& idx,
                            const std::string& key,
                            const std::string& tenant_id,
                            const std::string& page_path,
                            const MongrelKvVerifiedMeta& meta);
    void insert_path_meta_locked(const std::string& key,
                                 const std::string& tenant_id,
                                 const std::string& page_path,
                                 const MongrelKvBundleIdentity& bundle_id,
                                 const MongrelKvVerifiedMeta& meta);

    size_t max_hydrated_bytes_ = 0;
    size_t max_hydrated_entries_ = 0;
    size_t max_meta_entries_ = 512u;
    size_t max_path_meta_entries_ = 1024u;

    mutable std::mutex mu_;
    std::list<HydratedEntry> hydrated_lru_;
    std::unordered_map<std::string, std::list<HydratedEntry>::iterator> hydrated_idx_;
    size_t hydrated_bytes_ = 0;

    std::list<MetaEntry> disk_digest_lru_;
    std::unordered_map<std::string, std::list<MetaEntry>::iterator> disk_digest_idx_;

    std::list<MetaEntry> immutable_path_lru_;
    std::unordered_map<std::string, std::list<MetaEntry>::iterator> immutable_path_idx_;

    std::list<PathMetaEntry> path_meta_lru_;
    std::unordered_map<std::string, std::list<PathMetaEntry>::iterator> path_meta_idx_;

    uint64_t immutable_generation_ = 0;
    uint64_t path_meta_generation_ = 0;
    uint64_t disk_digest_hits_ = 0;
    uint64_t disk_digest_misses_ = 0;
    uint64_t immutable_path_hits_ = 0;
    uint64_t immutable_path_misses_ = 0;
    uint64_t stat_fast_path_hits_ = 0;
    uint64_t stat_fast_path_misses_ = 0;
    uint64_t stat_stale_evictions_ = 0;
    uint64_t disk_reads_ = 0;
    uint64_t hydrated_hits_ = 0;
    uint64_t hydrated_misses_ = 0;
    uint64_t evictions_ = 0;
};

// ---- Bounded GPU Hydrated Buffer Cache (device-ops abstracted; zero CUDA header dependency) ----

struct MongrelKvDeviceOps {
    void* (*alloc_fn)(size_t bytes, void* user) = nullptr;
    void (*free_fn)(void* ptr, size_t bytes, void* user) noexcept = nullptr;
    bool (*copy_d2d_fn)(void* dst, const void* src, size_t bytes, void* user) = nullptr;
    size_t (*free_mem_fn)(void* user) = nullptr;  // Optional headroom query (0 = unknown)
    void* user = nullptr;
};

struct MongrelKvGpuBufferSpan {
    void* ptr = nullptr;
    size_t bytes = 0;
};

struct MongrelKvGpuCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t captures = 0;
    uint64_t evictions = 0;
    uint64_t skipped_budget = 0;
    size_t entries = 0;
    size_t bytes = 0;
};

// Bounded LRU cache packing each hydrated MHSP snapshot's GPU buffers into a single contiguous
// read-only device slab for fast D2D restore on repeated requests.
class MongrelKvGpuHydratedCache {
public:
    explicit MongrelKvGpuHydratedCache(MongrelKvDeviceOps ops = {},
                                       size_t max_bytes = 2ull * 1024ull * 1024ull * 1024ull,
                                       size_t max_entries = 8u,
                                       size_t min_free_headroom_bytes = 512u * 1024u * 1024u);
    ~MongrelKvGpuHydratedCache();

    MongrelKvGpuHydratedCache(const MongrelKvGpuHydratedCache&) = delete;
    MongrelKvGpuHydratedCache& operator=(const MongrelKvGpuHydratedCache&) = delete;

    bool enabled() const noexcept {
        return ops_.alloc_fn != nullptr && ops_.free_fn != nullptr && ops_.copy_d2d_fn != nullptr &&
               max_bytes_ > 0u && max_entries_ > 0u;
    }

    // Two-phase lookup & D2D restore: validates all target span sizes BEFORE issuing any copy.
    bool lookup_and_restore(const std::string& key,
                            const std::vector<MongrelKvGpuBufferSpan>& target_spans,
                            std::vector<int32_t>& out_ids,
                            std::string& err);

    // Pack source GPU spans into one contiguous device slab under VRAM budget & headroom guards.
    bool capture(const std::string& key,
                 const std::vector<MongrelKvGpuBufferSpan>& source_spans,
                 const std::vector<int32_t>& ids,
                 std::string& err);

    void clear();
    void invalidate() { clear(); }
    MongrelKvGpuCacheStats stats() const;

private:
    struct GpuEntry {
        std::string key;
        void* device_slab = nullptr;
        size_t slab_bytes = 0;
        std::vector<size_t> span_offsets;
        std::vector<size_t> span_sizes;
        std::vector<int32_t> ids;
    };

    void evict_oldest_locked();

    MongrelKvDeviceOps ops_{};
    size_t max_bytes_ = 0;
    size_t max_entries_ = 0;
    size_t min_free_headroom_bytes_ = 0;

    mutable std::mutex mu_;
    std::list<GpuEntry> lru_;
    std::unordered_map<std::string, std::list<GpuEntry>::iterator> idx_;
    size_t cur_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t captures_ = 0;
    uint64_t evictions_ = 0;
    uint64_t skipped_budget_ = 0;
};

}  // namespace strata::core
