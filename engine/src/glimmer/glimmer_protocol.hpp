#pragma once
// engine/src/glimmer/glimmer_protocol.hpp - Serve line-protocol policy & multimodal prefix-cache helpers

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

constexpr int32_t kGlimmerImgStartId = 200080;
constexpr int32_t kGlimmerImgEndId   = 200081;
constexpr int32_t kGlimmerImgId      = 200090;
constexpr int32_t kGlimmerPatchId    = 200092;

// A single image may use the documented head fallback when the template has no placeholder,
// but any other count mismatch must fail before the first KV write.
inline const char* image_placeholder_error(size_t placeholders, size_t images) {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

// Mix vision encoder geometry into an image's content hash so prefix identity also reflects
// preprocessing/projector configuration.
inline uint64_t mix_vision_config_hash(uint64_t content_hash, int image_size, int patch_size,
                                       int merge_size, int proj_dim) {
    uint64_t x = content_hash;
    const uint64_t cfg = (static_cast<uint64_t>(static_cast<uint32_t>(image_size)) << 32) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(patch_size)) << 16) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(merge_size)) << 8) ^
                         static_cast<uint64_t>(static_cast<uint32_t>(proj_dim));
    x ^= cfg * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline std::vector<uint16_t> pack_f32_to_bf16_rne(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &src[i], sizeof(float));
        out[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }
    return out;
}

inline std::vector<float> unpack_bf16_to_f32(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
    return out;
}

// Read one immutable byte snapshot from disk so hashing and decoding observe identical bytes.
inline bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "failed to open image: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "failed to stat image: " + path;
        return false;
    }
    if (sz == 0) {
        err = "empty image file: " + path;
        return false;
    }
    if (sz > static_cast<std::streamoff>(std::numeric_limits<int>::max())) {
        err = "image file too large: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        out.clear();
        err = "failed to read image: " + path;
        return false;
    }
    return true;
}

// 64-bit FNV-1a mixed with length; matches nc_bytes_hash / nc_file_hash byte-for-byte.
inline uint64_t hash_image_bytes(const uint8_t* data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
}

// Content-addressed synthetic prefix ID for vision token `j` of an image with 64-bit hash `h`.
// Strictly >= vocab_size (disjoint from all real token IDs in [0, vocab_size)) and < INT32_MAX,
// matching nc_image_id() so prefix matching sees exact image identity and patch position.
inline int32_t glimmer_image_prefix_id(uint64_t h, int j, int vocab_size) {
    uint64_t x = h ^ (static_cast<uint64_t>(j + 1) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return vocab_size + static_cast<int32_t>(x & 0x3FFFFFFFull);
}

struct MultimodalSegment {
    bool is_image = false;
    int start_pos = 0;               // expanded KV position (inclusive)
    int end_pos = 0;                 // expanded KV position (exclusive)
    size_t image_idx = 0;            // index into request images when is_image == true
    std::vector<int32_t> tokens;     // text token IDs when is_image == false
};

struct MultimodalPlan {
    std::vector<MultimodalSegment> segments;
    std::vector<int32_t> expanded_ids; // text token IDs + synthetic glimmer_image_prefix_id() for image tokens
    int total_tokens = 0;
};

// Expand a multimodal request into ordered text/image KV segments plus content-addressed expanded_ids.
// Precondition: image_placeholder_error(placeholders, image_hashes.size()) == nullptr,
//               image_hashes.size() == image_token_counts.size() > 0, and every count > 0.
inline MultimodalPlan build_multimodal_plan(const std::vector<int32_t>& ids,
                                            const std::vector<uint64_t>& image_hashes,
                                            const std::vector<int>& image_token_counts,
                                            int vocab_size,
                                            int req_pos0 = 0) {
    MultimodalPlan plan;
    int64_t cur_pos = static_cast<int64_t>(req_pos0);
    size_t img_idx = 0;
    std::vector<int32_t> seg;

    auto advance_checked = [&](int64_t delta) -> int {
        if (delta < 0 || cur_pos > static_cast<int64_t>(std::numeric_limits<int>::max()) - delta) {
            throw std::overflow_error("multimodal plan position exceeds int32 range");
        }
        cur_pos += delta;
        return static_cast<int>(cur_pos);
    };

    auto flush_text = [&]() {
        if (seg.empty()) return;
        MultimodalSegment s;
        s.is_image = false;
        s.start_pos = static_cast<int>(cur_pos);
        s.end_pos = advance_checked(static_cast<int64_t>(seg.size()));
        plan.expanded_ids.insert(plan.expanded_ids.end(), seg.begin(), seg.end());
        s.tokens = std::move(seg);
        seg.clear();
        plan.segments.push_back(std::move(s));
    };

    auto emit_image = [&](size_t idx) {
        const int n_img = image_token_counts[idx];
        MultimodalSegment s;
        s.is_image = true;
        s.start_pos = static_cast<int>(cur_pos);
        s.end_pos = advance_checked(static_cast<int64_t>(n_img));
        s.image_idx = idx;
        for (int j = 0; j < n_img; ++j) {
            plan.expanded_ids.push_back(glimmer_image_prefix_id(image_hashes[idx], j, vocab_size));
        }
        plan.segments.push_back(std::move(s));
    };

    for (size_t i = 0; i < ids.size(); ++i) {
        if ((ids[i] == kGlimmerPatchId || ids[i] == kGlimmerImgId) && img_idx < image_hashes.size()) {
            if (seg.empty() || seg.back() != kGlimmerImgStartId) {
                seg.push_back(kGlimmerImgStartId);
            }
            flush_text();
            emit_image(img_idx++);
            if (i + 1 >= ids.size() || ids[i + 1] != kGlimmerImgEndId) {
                seg.push_back(kGlimmerImgEndId);
            }
        } else {
            seg.push_back(ids[i]);
        }
    }

    if (img_idx == 0 && !image_hashes.empty()) {
        // Head-fallback mode: no placeholder in prompt, prepend <|image_start|> + image + <|image_end|>.
        std::vector<int32_t> rest = std::move(seg);
        seg.clear();
        seg.push_back(kGlimmerImgStartId);
        flush_text();
        emit_image(0);
        seg.push_back(kGlimmerImgEndId);
        seg.insert(seg.end(), rest.begin(), rest.end());
    }

    flush_text();
    plan.total_tokens = static_cast<int>(plan.expanded_ids.size());
    return plan;
}

// Clamp a raw longest-common-prefix match so multimodal reuse never splits inside an image span
// and always leaves at least 1 trailing text token for generate() to compute logits on.
inline int clamp_multimodal_prefix_reuse(const MultimodalPlan& plan, int matched_tokens) {
    if (matched_tokens <= 0 || plan.total_tokens <= 1 || plan.segments.empty()) return 0;
    if (plan.segments.back().is_image) return 0;
    int reused = std::min(matched_tokens, plan.total_tokens - 1);
    for (const auto& seg : plan.segments) {
        if (seg.is_image && seg.start_pos < reused && reused < seg.end_pos) {
            reused = seg.start_pos;
            break;
        }
    }
    return std::max(0, reused);
}

// Validate a candidate reused prefix length against the live target SWA ring and DFlash-2 KV ring.
inline int validate_prefix_reuse(int cached, int total_prompt_tokens,
                                 int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
                                 bool use_dflash, int draft_sw_win, int draft_block_size,
                                 int64_t draft_kv_oldest, int64_t draft_kv_valid_from) {
    if (cached <= 0) return 0;
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const int64_t earliest_target = std::max<int64_t>(
            0, static_cast<int64_t>(cached) + 1 - target_sw_win);
        if (earliest_target < target_swa_oldest) return 0;
    }
    if (use_dflash) {
        const int64_t earliest_df = (draft_sw_win > 0)
            ? std::max<int64_t>(
                  0, static_cast<int64_t>(total_prompt_tokens) + draft_block_size - draft_sw_win)
            : 0;
        const int64_t df_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        if (earliest_df < df_floor) return 0;
    }
    return cached;
}

// Longest-common-prefix match + optional boundary clamp + SWA/DFlash-2 ring validation.
inline int match_prefix_ids(const std::vector<int32_t>& cached_prompt,
                            const std::vector<int32_t>& expanded_ids,
                            bool can_reuse,
                            const std::function<int(int)>& clamp_fn,
                            int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
                            bool use_dflash, int draft_sw_win, int draft_block_size,
                            int64_t draft_kv_oldest, int64_t draft_kv_valid_from) {
    const int n_prompt = static_cast<int>(expanded_ids.size());
    if (!can_reuse || cached_prompt.empty() || n_prompt <= 1) return 0;
    int cached = 0;
    const int lim = std::min(n_prompt - 1, static_cast<int>(cached_prompt.size()));
    while (cached < lim &&
           cached_prompt[static_cast<size_t>(cached)] == expanded_ids[static_cast<size_t>(cached)]) {
        ++cached;
    }
    if (cached > 0 && clamp_fn) cached = clamp_fn(cached);
    return validate_prefix_reuse(
        cached, n_prompt,
        target_sw_win, target_swa_ring_cap, target_swa_oldest,
        use_dflash, draft_sw_win, draft_block_size,
        draft_kv_oldest, draft_kv_valid_from);
}

// Validate explicit pos0 > 0 continuation against KV corruption, initialized extent, target SWA ring,
// and (when check_draft_floor is true at generate()) DFlash-2 draft KV ring bounds.
// Uses 64-bit position arithmetic so callers never overflow pos0 + T before capacity checks.
inline const char* validate_explicit_continuation(
    int64_t pos0, int64_t total_end_pos, bool kv_corrupted, int kv_valid_end,
    int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
    bool use_dflash, int draft_sw_win, int draft_block_size,
    int64_t draft_kv_oldest, int64_t draft_kv_valid_from,
    bool check_draft_floor) {
    if (pos0 <= 0) return nullptr;
    if (kv_corrupted) {
        return "KV cache invalidated by previous cancellation; start from pos0=0";
    }
    if (pos0 > static_cast<int64_t>(kv_valid_end)) {
        return "Explicit pos0 exceeds initialized KV extent";
    }
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const int64_t earliest_target = std::max<int64_t>(0, pos0 + 1 - target_sw_win);
        if (earliest_target < target_swa_oldest) {
            return "Explicit pos0 needs SWA keys older than the live ring";
        }
    }
    if (check_draft_floor && use_dflash) {
        const int64_t earliest_df = (draft_sw_win > 0)
            ? std::max<int64_t>(0, total_end_pos + draft_block_size - draft_sw_win)
            : 0;
        const int64_t df_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        if (earliest_df < df_floor) {
            return "Explicit pos0 needs DFlash-2 draft keys older than the live ring";
        }
    }
    return nullptr;
}

} // namespace strata::glimmer
