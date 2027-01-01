#pragma once
// Cleanroom Opt-In Non-Destructive MoE Expert Masking & Compact RAM Arena Planner for Hy4.1-Flash.
//
// Zero GPU dependencies, header-only, portable across CUDA, HIP, SYCL, Metal, and CPU backends.
// When no mask is loaded (or zero experts are masked), active() == false and layer_data() == nullptr,
// giving a zero-overhead, 0-ULP bit-identical stock execution path.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::hy4_flash {

inline constexpr uint64_t kMaskedExpertOffset = ~uint64_t{0};
inline constexpr uint32_t kExpertMaskMagic = 0x4D525453u;  // "STRM" little-endian
inline constexpr uint32_t kExpertMaskVersion = 1u;
inline constexpr uint32_t kStrmFlagByteMask = 0u;          // 1 byte/expert (0 = masked, 1 = active)
inline constexpr uint32_t kStrmFlagBitset = 1u;            // 1 bit/expert, LSB-first per byte
inline constexpr std::size_t kStrmHeaderBytes = 28u;

namespace detail {

inline uint32_t expert_mask_crc32_update(uint32_t crc, const uint8_t* data, std::size_t len) noexcept {
    uint32_t c = ~crc;
    for (std::size_t i = 0; i < len; ++i) {
        c ^= static_cast<uint32_t>(data[i]);
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = 0u - (c & 1u);
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~c;
}

inline void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    if (align <= 1u) return v;
    const uint64_t rem = v % align;
    return rem == 0u ? v : (v + (align - rem));
}

}  // namespace detail

/// Compact host-RAM expert arena layout omitting masked (and optionally VRAM-resident) experts.
struct CompactArenaPlan {
    std::vector<uint64_t> comp_off;  ///< size = n_layers * n_experts; kMaskedExpertOffset if omitted
    uint64_t full_bytes = 0;         ///< Unmasked total expert bytes across all layers
    uint64_t compact_bytes = 0;      ///< Active compacted RAM bytes to allocate & VirtualLock/mlock
    uint64_t saved_bytes = 0;        ///< full_bytes - compact_bytes
    int64_t active_experts = 0;      ///< Experts placed in compact RAM arena
    int64_t masked_experts = 0;      ///< Experts omitted due to mask
    int64_t extra_omitted = 0;       ///< Active experts omitted via extra_omit_pairs (e.g., VRAM-resident)
};

/// One contiguous disk read range mapping GGUF file bytes directly into the compact RAM arena.
struct DiskReadRange {
    int32_t layer = 0;
    int32_t role = -1;               ///< -1 for combined expert blob, or 0=gate / 1=up / 2=down
    int32_t first_expert = 0;
    int32_t expert_count = 0;
    uint64_t file_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t byte_length = 0;
};

/// Coalesced disk read plan that skips ReadFile/pread for every masked expert and fully-masked chunk.
struct DiskReadPlan {
    std::vector<DiskReadRange> ranges;
    uint64_t total_file_bytes = 0;
    uint64_t read_bytes = 0;
    uint64_t skipped_bytes = 0;
    int64_t skipped_experts = 0;
    int64_t skipped_chunks = 0;
};

/// Non-destructive MoE expert mask for (n_layers x n_experts) routing tables (e.g., 41 x 512 for Hy4.1-Flash).
class ExpertMask {
public:
    ExpertMask() = default;

    /// True iff a mask was loaded AND at least one expert is masked (fast-path gate for zero-cost stock mode).
    bool active() const noexcept { return active_; }
    /// True iff a valid mask (even all-active) was loaded.
    bool loaded() const noexcept { return loaded_; }

    int32_t n_layers() const noexcept { return n_layers_; }
    int32_t n_experts() const noexcept { return n_experts_; }
    int64_t total_experts() const noexcept {
        return static_cast<int64_t>(n_layers_) * static_cast<int64_t>(n_experts_);
    }
    int64_t active_count() const noexcept { return active_count_; }
    int64_t masked_count() const noexcept { return masked_count_; }
    double masked_fraction() const noexcept {
        const int64_t tot = total_experts();
        return tot > 0 ? static_cast<double>(masked_count_) / static_cast<double>(tot) : 0.0;
    }

    void clear() noexcept {
        mask_.clear();
        layer_active_.clear();
        n_layers_ = 0;
        n_experts_ = 0;
        active_count_ = 0;
        masked_count_ = 0;
        loaded_ = false;
        active_ = false;
    }

    /// True if expert (layer, expert) is active. Zero-cost fast path returns true when !active().
    bool is_active(int32_t layer, int32_t expert) const noexcept {
        if (!active_) return true;
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        return mask_[static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_) +
                     static_cast<std::size_t>(expert)] != 0u;
    }

    bool is_masked(int32_t layer, int32_t expert) const noexcept { return !is_active(layer, expert); }

    int32_t layer_active_count(int32_t layer) const noexcept {
        if (!loaded_ || layer < 0 || layer >= n_layers_) return 0;
        return layer_active_[static_cast<std::size_t>(layer)];
    }

    int32_t layer_masked_count(int32_t layer) const noexcept {
        if (!loaded_ || layer < 0 || layer >= n_layers_) return 0;
        return n_experts_ - layer_active_[static_cast<std::size_t>(layer)];
    }

    /// Per-layer byte mask pointer (0 = masked, 1 = active). Returns nullptr when !active() for 0-cost bypass.
    const uint8_t* layer_data(int32_t layer) const noexcept {
        if (!active_ || layer < 0 || layer >= n_layers_) return nullptr;
        return mask_.data() + static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_);
    }

    /// Full flat (n_layers * n_experts) byte mask pointer. Returns nullptr when !active().
    const uint8_t* raw_data() const noexcept { return active_ ? mask_.data() : nullptr; }

    /// Initialize and strictly validate from an in-memory byte vector (each entry must be 0 or 1).
    /// Rejects any layer with fewer than `min_active` active experts (must be >= top_k, e.g., 16 for Hy4.1-Flash).
    bool init_from_bytes(int32_t n_layers, int32_t n_experts, std::vector<uint8_t> mask,
                         int32_t min_active, std::string& err) {
        err.clear();
        if (n_layers <= 0 || n_experts <= 0) {
            err = "expert_mask: n_layers and n_experts must be positive";
            return false;
        }
        if (min_active < 1 || min_active > n_experts) {
            err = "expert_mask: invalid min_active threshold (" + std::to_string(min_active) +
                  " for n_experts=" + std::to_string(n_experts) + ")";
            return false;
        }
        const uint64_t total_u64 = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_experts);
        if (total_u64 > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max()) ||
            mask.size() != static_cast<std::size_t>(total_u64)) {
            err = "expert_mask: mask size mismatch (got " + std::to_string(mask.size()) +
                  ", expected " + std::to_string(total_u64) + ")";
            return false;
        }

        std::vector<int32_t> per_layer(static_cast<std::size_t>(n_layers), 0);
        int64_t act_total = 0;
        for (int32_t l = 0; l < n_layers; ++l) {
            int32_t act = 0;
            const std::size_t row_base = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts);
            for (int32_t e = 0; e < n_experts; ++e) {
                const uint8_t v = mask[row_base + static_cast<std::size_t>(e)];
                if (v > 1u) {
                    err = "expert_mask: invalid mask entry " + std::to_string(static_cast<int>(v)) +
                          " at layer " + std::to_string(l) + " expert " + std::to_string(e) + " (expected 0 or 1)";
                    return false;
                }
                act += static_cast<int32_t>(v);
            }
            if (act < min_active) {
                err = "expert_mask: layer " + std::to_string(l) + " has only " + std::to_string(act) +
                      " active experts (minimum required: " + std::to_string(min_active) + ")";
                return false;
            }
            per_layer[static_cast<std::size_t>(l)] = act;
            act_total += act;
        }

        mask_ = std::move(mask);
        layer_active_ = std::move(per_layer);
        n_layers_ = n_layers;
        n_experts_ = n_experts;
        active_count_ = act_total;
        masked_count_ = static_cast<int64_t>(total_u64) - act_total;
        loaded_ = true;
        active_ = (masked_count_ > 0);
        return true;
    }

    /// Parse plain-text n_layers x n_experts 0/1 matrix.
    /// Accepts comments starting with '#', blank lines, and either contiguous bitstrings ("1101...")
    /// or whitespace/comma-separated 0/1 tokens per layer row.
    bool load_text(const std::string& text, int32_t expected_layers, int32_t expected_experts,
                   int32_t min_active, std::string& err) {
        err.clear();
        std::istringstream in(text);
        std::string line;
        std::vector<uint8_t> rows;
        int32_t inferred_experts = expected_experts;
        int32_t row_idx = 0;
        int line_no = 0;

        while (std::getline(in, line)) {
            ++line_no;
            const std::size_t hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            // Trim whitespace
            std::size_t b = 0;
            while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
            std::size_t e = line.size();
            while (e > b && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
            if (b == e) continue;

            std::vector<uint8_t> row;
            if (inferred_experts > 0) row.reserve(static_cast<std::size_t>(inferred_experts));
            for (std::size_t i = b; i < e; ++i) {
                const unsigned char ch = static_cast<unsigned char>(line[i]);
                if (std::isspace(ch) || ch == ',') continue;
                if (ch == '0' || ch == '1') {
                    row.push_back(static_cast<uint8_t>(ch - '0'));
                } else {
                    err = "expert_mask: unexpected character '" + std::string(1, static_cast<char>(ch)) +
                          "' on line " + std::to_string(line_no);
                    return false;
                }
            }
            if (row.empty()) continue;
            if (inferred_experts <= 0) {
                inferred_experts = static_cast<int32_t>(row.size());
            } else if (static_cast<int32_t>(row.size()) != inferred_experts) {
                err = "expert_mask: row " + std::to_string(row_idx) + " (line " + std::to_string(line_no) +
                      ") has " + std::to_string(row.size()) + " entries, expected " +
                      std::to_string(inferred_experts);
                return false;
            }
            rows.insert(rows.end(), row.begin(), row.end());
            ++row_idx;
        }

        if (row_idx <= 0 || inferred_experts <= 0) {
            err = "expert_mask: text mask is empty";
            return false;
        }
        if (expected_layers > 0 && row_idx != expected_layers) {
            err = "expert_mask: layer count mismatch (got " + std::to_string(row_idx) +
                  ", expected " + std::to_string(expected_layers) + ")";
            return false;
        }
        return init_from_bytes(row_idx, inferred_experts, std::move(rows), min_active, err);
    }

    /// Parse binary STRM v1 buffer with strict magic, version, size, CRC32, and min_active checks.
    bool load_binary(const uint8_t* data, std::size_t size, int32_t expected_layers,
                     int32_t expected_experts, int32_t min_active, std::string& err) {
        err.clear();
        if (data == nullptr || size < kStrmHeaderBytes) {
            err = "expert_mask: binary STRM buffer truncated (< 28 bytes)";
            return false;
        }
        const uint32_t magic = detail::read_u32_le(data + 0);
        if (magic != kExpertMaskMagic) {
            err = "expert_mask: invalid STRM magic";
            return false;
        }
        const uint32_t version = detail::read_u32_le(data + 4);
        if (version != kExpertMaskVersion) {
            err = "expert_mask: unsupported STRM version " + std::to_string(version);
            return false;
        }
        const uint32_t nl = detail::read_u32_le(data + 8);
        const uint32_t ne = detail::read_u32_le(data + 12);
        const uint32_t flags = detail::read_u32_le(data + 16);
        const uint32_t payload_bytes = detail::read_u32_le(data + 20);
        const uint32_t expected_crc = detail::read_u32_le(data + 24);

        if (nl == 0 || ne == 0 ||
            nl > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
            ne > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            err = "expert_mask: invalid STRM dimensions";
            return false;
        }
        if (expected_layers > 0 && static_cast<int32_t>(nl) != expected_layers) {
            err = "expert_mask: STRM layer count mismatch (got " + std::to_string(nl) +
                  ", expected " + std::to_string(expected_layers) + ")";
            return false;
        }
        if (expected_experts > 0 && static_cast<int32_t>(ne) != expected_experts) {
            err = "expert_mask: STRM expert count mismatch (got " + std::to_string(ne) +
                  ", expected " + std::to_string(expected_experts) + ")";
            return false;
        }
        if (kStrmHeaderBytes + static_cast<std::size_t>(payload_bytes) != size) {
            err = "expert_mask: STRM file size mismatch (header payload_bytes=" +
                  std::to_string(payload_bytes) + ", file_bytes=" + std::to_string(size) + ")";
            return false;
        }

        uint32_t crc = detail::expert_mask_crc32_update(0u, data, 24u);
        crc = detail::expert_mask_crc32_update(crc, data + kStrmHeaderBytes, payload_bytes);
        if (crc != expected_crc) {
            err = "expert_mask: STRM CRC32 checksum mismatch";
            return false;
        }

        const uint64_t total = static_cast<uint64_t>(nl) * static_cast<uint64_t>(ne);
        if (total > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
            err = "expert_mask: STRM dimensions overflow address space";
            return false;
        }
        std::vector<uint8_t> bytes(static_cast<std::size_t>(total), 0u);
        const uint8_t* payload = data + kStrmHeaderBytes;

        if (flags == kStrmFlagByteMask) {
            if (static_cast<uint64_t>(payload_bytes) != total) {
                err = "expert_mask: STRM byte-mask payload length mismatch";
                return false;
            }
            std::copy(payload, payload + payload_bytes, bytes.begin());
        } else if (flags == kStrmFlagBitset) {
            const uint64_t need_bytes = (total + 7ull) / 8ull;
            if (static_cast<uint64_t>(payload_bytes) != need_bytes) {
                err = "expert_mask: STRM bitset payload length mismatch";
                return false;
            }
            for (std::size_t i = 0; i < static_cast<std::size_t>(total); ++i) {
                bytes[i] = static_cast<uint8_t>((payload[i >> 3] >> (i & 7u)) & 1u);
            }
        } else {
            err = "expert_mask: unknown STRM flags=" + std::to_string(flags);
            return false;
        }

        return init_from_bytes(static_cast<int32_t>(nl), static_cast<int32_t>(ne), std::move(bytes),
                               min_active, err);
    }

    /// Auto-detect binary STRM v1 vs plain-text 0/1 matrix from file path.
    bool load_file(const std::string& path, int32_t expected_layers, int32_t expected_experts,
                   int32_t min_active, std::string& err) {
        err.clear();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "expert_mask: cannot open file '" + path + "'";
            return false;
        }
        const std::streamoff sz = f.tellg();
        if (sz <= 0) {
            err = "expert_mask: file '" + path + "' is empty";
            return false;
        }
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> raw(static_cast<std::size_t>(sz));
        if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
            err = "expert_mask: failed to read '" + path + "'";
            return false;
        }
        if (raw.size() >= 4u && detail::read_u32_le(raw.data()) == kExpertMaskMagic) {
            return load_binary(raw.data(), raw.size(), expected_layers, expected_experts, min_active, err);
        }
        std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
        return load_text(text, expected_layers, expected_experts, min_active, err);
    }

    /// Serialize to plain-text (n_layers rows of n_experts 0/1 entries).
    std::string serialize_text(bool spaced = false) const {
        if (!loaded_) return {};
        std::string out;
        out.reserve(static_cast<std::size_t>(n_layers_) *
                    static_cast<std::size_t>(n_experts_ * (spaced ? 2 : 1) + 1));
        for (int32_t l = 0; l < n_layers_; ++l) {
            const std::size_t base = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts_);
            for (int32_t e = 0; e < n_experts_; ++e) {
                if (spaced && e > 0) out.push_back(' ');
                out.push_back(mask_[base + static_cast<std::size_t>(e)] ? '1' : '0');
            }
            out.push_back('\n');
        }
        return out;
    }

    bool save_text(const std::string& path, std::string& err, bool spaced = false) const {
        err.clear();
        if (!loaded_) {
            err = "expert_mask: cannot save unloaded mask";
            return false;
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "expert_mask: cannot open '" + path + "' for writing";
            return false;
        }
        const std::string txt = serialize_text(spaced);
        f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
        if (!f) {
            err = "expert_mask: write failed for '" + path + "'";
            return false;
        }
        return true;
    }

    /// Serialize to binary STRM v1 (default bitset=true packs 41x512 into 2,652 bytes with CRC32).
    bool serialize_binary(std::vector<uint8_t>& out, std::string& err, bool bitset = true) const {
        out.clear();
        err.clear();
        if (!loaded_) {
            err = "expert_mask: cannot serialize unloaded mask";
            return false;
        }
        const std::size_t total = mask_.size();
        const uint32_t flags = bitset ? kStrmFlagBitset : kStrmFlagByteMask;
        const std::size_t payload_bytes = bitset ? ((total + 7u) / 8u) : total;
        if (payload_bytes > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
            err = "expert_mask: payload exceeds STRM v1 u32 size limit";
            return false;
        }
        out.assign(kStrmHeaderBytes + payload_bytes, 0u);
        detail::write_u32_le(out.data() + 0, kExpertMaskMagic);
        detail::write_u32_le(out.data() + 4, kExpertMaskVersion);
        detail::write_u32_le(out.data() + 8, static_cast<uint32_t>(n_layers_));
        detail::write_u32_le(out.data() + 12, static_cast<uint32_t>(n_experts_));
        detail::write_u32_le(out.data() + 16, flags);
        detail::write_u32_le(out.data() + 20, static_cast<uint32_t>(payload_bytes));

        uint8_t* payload = out.data() + kStrmHeaderBytes;
        if (bitset) {
            for (std::size_t i = 0; i < total; ++i) {
                if (mask_[i] != 0u) payload[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
            }
        } else {
            std::copy(mask_.begin(), mask_.end(), payload);
        }

        uint32_t crc = detail::expert_mask_crc32_update(0u, out.data(), 24u);
        crc = detail::expert_mask_crc32_update(crc, payload, payload_bytes);
        detail::write_u32_le(out.data() + 24, crc);
        return true;
    }

    bool save_binary(const std::string& path, std::string& err, bool bitset = true) const {
        std::vector<uint8_t> buf;
        if (!serialize_binary(buf, err, bitset)) return false;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "expert_mask: cannot open '" + path + "' for writing";
            return false;
        }
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!f) {
            err = "expert_mask: write failed for '" + path + "'";
            return false;
        }
        return true;
    }

    /// Build a masked selection-bias row for layer L (sets masked entries to -INFINITY) so unmodified
    /// sigmoid+bias routers can never select a masked expert even with positive bias or saturated logits.
    void build_masked_bias_row(int32_t layer, const float* src_bias, float* dst_bias,
                               int32_t n_experts_override = 0) const noexcept {
        const int32_t ne = n_experts_override > 0 ? n_experts_override : n_experts_;
        if (dst_bias == nullptr || ne <= 0) return;
        for (int32_t e = 0; e < ne; ++e) {
            if (active_ && is_masked(layer, e)) {
                dst_bias[e] = -std::numeric_limits<float>::infinity();
            } else {
                dst_bias[e] = src_bias != nullptr ? src_bias[e] : 0.0f;
            }
        }
    }

    /// Build compact RAM arena offset table `comp_off_[L * n_experts + E]` omitting all masked experts
    /// (and any optional `extra_omit_pairs`, e.g., VRAM-resident experts from cache_complement.hpp).
    /// Works identically when !active() (producing contiguous stock layout with saved_bytes = 0).
    bool build_compact_arena_plan(
        int32_t n_layers, int32_t n_experts,
        const std::vector<uint64_t>& layer_blob_bytes,
        CompactArenaPlan& out, std::string& err,
        uint64_t slot_align = 1u,
        const std::vector<std::pair<int32_t, int32_t>>* extra_omit_pairs = nullptr) const {
        out = CompactArenaPlan{};
        err.clear();
        if (n_layers <= 0 || n_experts <= 0 ||
            layer_blob_bytes.size() != static_cast<std::size_t>(n_layers)) {
            err = "expert_mask: invalid compact arena geometry";
            return false;
        }
        if (active_ && (n_layers != n_layers_ || n_experts != n_experts_)) {
            err = "expert_mask: compact arena geometry does not match loaded mask";
            return false;
        }
        const std::size_t total = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        std::vector<uint8_t> extra_omit(total, 0u);
        if (extra_omit_pairs != nullptr) {
            for (const auto& p : *extra_omit_pairs) {
                if (p.first < 0 || p.first >= n_layers || p.second < 0 || p.second >= n_experts) {
                    err = "expert_mask: extra_omit_pairs entry out of range";
                    return false;
                }
                extra_omit[static_cast<std::size_t>(p.first) * static_cast<std::size_t>(n_experts) +
                           static_cast<std::size_t>(p.second)] = 1u;
            }
        }

        out.comp_off.assign(total, kMaskedExpertOffset);
        uint64_t full_off = 0;
        uint64_t comp_off = 0;
        for (int32_t l = 0; l < n_layers; ++l) {
            const uint64_t bb = layer_blob_bytes[static_cast<std::size_t>(l)];
            if (bb == 0u) {
                err = "expert_mask: zero-sized layer blob at layer " + std::to_string(l);
                return false;
            }
            const uint64_t stride = detail::align_up_u64(bb, slot_align);
            for (int32_t e = 0; e < n_experts; ++e) {
                const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts) +
                                        static_cast<std::size_t>(e);
                if (full_off > std::numeric_limits<uint64_t>::max() - stride) {
                    err = "expert_mask: full arena byte count overflow";
                    return false;
                }
                full_off += stride;
                if (is_masked(l, e)) {
                    ++out.masked_experts;
                    continue;
                }
                if (extra_omit[idx] != 0u) {
                    ++out.extra_omitted;
                    continue;
                }
                if (comp_off > std::numeric_limits<uint64_t>::max() - stride) {
                    err = "expert_mask: compact arena byte count overflow";
                    return false;
                }
                out.comp_off[idx] = comp_off;
                comp_off += stride;
                ++out.active_experts;
            }
        }

        out.full_bytes = full_off;
        out.compact_bytes = comp_off;
        out.saved_bytes = full_off - comp_off;
        return true;
    }

    /// Build a coalesced disk read plan for combined per-expert blobs (skipping ReadFile/pread &
    /// VirtualLock/mlock on every masked expert and counting completely skipped chunks).
    bool build_disk_read_plan(
        int32_t n_layers, int32_t n_experts,
        const std::vector<uint64_t>& layer_file_offsets,
        const std::vector<uint64_t>& layer_blob_bytes,
        const CompactArenaPlan& arena,
        DiskReadPlan& out, std::string& err,
        uint64_t max_read_bytes = 64ull * 1024ull * 1024ull,
        uint64_t chunk_bytes = 16ull * 1024ull * 1024ull) const {
        out = DiskReadPlan{};
        err.clear();
        const std::size_t total = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        if (n_layers <= 0 || n_experts <= 0 ||
            layer_file_offsets.size() != static_cast<std::size_t>(n_layers) ||
            layer_blob_bytes.size() != static_cast<std::size_t>(n_layers) ||
            arena.comp_off.size() != total) {
            err = "expert_mask: invalid disk read plan arguments";
            return false;
        }
        if (max_read_bytes == 0u) max_read_bytes = 64ull * 1024ull * 1024ull;

        for (int32_t l = 0; l < n_layers; ++l) {
            const uint64_t bb = layer_blob_bytes[static_cast<std::size_t>(l)];
            const uint64_t fbase = layer_file_offsets[static_cast<std::size_t>(l)];
            out.total_file_bytes += bb * static_cast<uint64_t>(n_experts);

            // Track chunk-level skips (e.g., 16 MiB disk read chunks where every expert is masked).
            if (chunk_bytes >= bb && bb > 0u) {
                const int32_t exp_per_chunk = static_cast<int32_t>(chunk_bytes / bb);
                if (exp_per_chunk > 0) {
                    for (int32_t c0 = 0; c0 < n_experts; c0 += exp_per_chunk) {
                        const int32_t c1 = std::min(n_experts, c0 + exp_per_chunk);
                        bool any_active = false;
                        for (int32_t e = c0; e < c1; ++e) {
                            const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts) +
                                                    static_cast<std::size_t>(e);
                            if (arena.comp_off[idx] != kMaskedExpertOffset) { any_active = true; break; }
                        }
                        if (!any_active) ++out.skipped_chunks;
                    }
                }
            }

            int32_t e = 0;
            while (e < n_experts) {
                const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts) +
                                        static_cast<std::size_t>(e);
                if (arena.comp_off[idx] == kMaskedExpertOffset) {
                    out.skipped_bytes += bb;
                    ++out.skipped_experts;
                    ++e;
                    continue;
                }
                const int32_t run_start = e;
                const uint64_t run_file = fbase + static_cast<uint64_t>(e) * bb;
                const uint64_t run_dst = arena.comp_off[idx];
                uint64_t run_len = bb;
                ++e;
                while (e < n_experts) {
                    const std::size_t nidx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts) +
                                             static_cast<std::size_t>(e);
                    if (arena.comp_off[nidx] != run_dst + run_len) break;
                    if (run_len + bb > max_read_bytes) break;
                    run_len += bb;
                    ++e;
                }
                out.ranges.push_back(DiskReadRange{
                    l, -1, run_start, e - run_start, run_file, run_dst, run_len});
                out.read_bytes += run_len;
            }
        }
        return true;
    }

    /// Build a coalesced disk read plan for GGUF planar tensors (separate gate/up/down tensors per layer,
    /// where role r in {0,1,2} starts at `layer_role_file_offsets[3*l + r]` with stride `layer_role_bytes[3*l + r]`).
    bool build_planar_disk_read_plan(
        int32_t n_layers, int32_t n_experts,
        const std::vector<uint64_t>& layer_role_file_offsets,
        const std::vector<uint64_t>& layer_role_bytes,
        const CompactArenaPlan& arena,
        DiskReadPlan& out, std::string& err,
        uint64_t max_read_bytes = 64ull * 1024ull * 1024ull) const {
        out = DiskReadPlan{};
        err.clear();
        const std::size_t total = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        if (n_layers <= 0 || n_experts <= 0 ||
            layer_role_file_offsets.size() != static_cast<std::size_t>(n_layers) * 3u ||
            layer_role_bytes.size() != static_cast<std::size_t>(n_layers) * 3u ||
            arena.comp_off.size() != total) {
            err = "expert_mask: invalid planar disk read plan arguments";
            return false;
        }
        if (max_read_bytes == 0u) max_read_bytes = 64ull * 1024ull * 1024ull;

        for (int32_t l = 0; l < n_layers; ++l) {
            uint64_t role_in_blob[3] = {
                0u,
                layer_role_bytes[static_cast<std::size_t>(l) * 3u + 0u],
                layer_role_bytes[static_cast<std::size_t>(l) * 3u + 0u] +
                    layer_role_bytes[static_cast<std::size_t>(l) * 3u + 1u],
            };
            for (int32_t r = 0; r < 3; ++r) {
                const uint64_t rb = layer_role_bytes[static_cast<std::size_t>(l) * 3u + static_cast<std::size_t>(r)];
                const uint64_t fbase = layer_role_file_offsets[static_cast<std::size_t>(l) * 3u + static_cast<std::size_t>(r)];
                out.total_file_bytes += rb * static_cast<uint64_t>(n_experts);

                int32_t e = 0;
                while (e < n_experts) {
                    const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts) +
                                            static_cast<std::size_t>(e);
                    if (arena.comp_off[idx] == kMaskedExpertOffset) {
                        out.skipped_bytes += rb;
                        if (r == 0) ++out.skipped_experts;
                        ++e;
                        continue;
                    }
                    // For interleaved destination blobs, each expert's role lands at comp_off[idx] + role_in_blob[r].
                    out.ranges.push_back(DiskReadRange{
                        l, r, e, 1, fbase + static_cast<uint64_t>(e) * rb,
                        arena.comp_off[idx] + role_in_blob[r], rb});
                    out.read_bytes += rb;
                    ++e;
                }
            }
        }
        return true;
    }

    /// Filter a ranked (layer, expert) hot-pool or Zipf `--expert-profile` list, preserving exact order
    /// of active experts and stripping every masked expert so VRAM slots are never wasted.
    std::vector<std::pair<int32_t, int32_t>> filter_hot_pairs(
        const std::vector<std::pair<int32_t, int32_t>>& pairs) const {
        if (!active_) return pairs;
        std::vector<std::pair<int32_t, int32_t>> filtered;
        filtered.reserve(pairs.size());
        for (const auto& p : pairs) {
            if (is_active(p.first, p.second)) filtered.push_back(p);
        }
        return filtered;
    }

    /// Zero out floating-point heat / Zipf prior weights for every masked (L, E).
    void filter_heat_scores(std::vector<float>& heat_scores) const noexcept {
        if (!active_) return;
        const std::size_t n = std::min(heat_scores.size(), mask_.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (mask_[i] == 0u) heat_scores[i] = 0.0f;
        }
    }

    /// Zero out uint16 persisted ExpertHeat prior scores for every masked (L, E).
    void filter_heat_scores_u16(std::vector<uint16_t>& heat_scores) const noexcept {
        if (!active_) return;
        const std::size_t n = std::min(heat_scores.size(), mask_.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (mask_[i] == 0u) heat_scores[i] = 0u;
        }
    }

    /// Select up to `max_slots` highest-heat ACTIVE (layer, expert) pairs for the VRAM hot pool.
    /// Guarantees zero overlap with masked experts (vramTop_masked == 0).
    std::vector<std::pair<int32_t, int32_t>> select_vram_hot_pool(
        const std::vector<float>& heat_scores, std::size_t max_slots,
        int32_t n_layers_override = 0, int32_t n_experts_override = 0) const {
        const int32_t nl = n_layers_override > 0 ? n_layers_override : n_layers_;
        const int32_t ne = n_experts_override > 0 ? n_experts_override : n_experts_;
        if (nl <= 0 || ne <= 0 || max_slots == 0u) return {};
        const std::size_t total = static_cast<std::size_t>(nl) * static_cast<std::size_t>(ne);
        if (heat_scores.size() < total) return {};

        struct Item {
            float score;
            int32_t l;
            int32_t e;
        };
        std::vector<Item> items;
        items.reserve(total);
        for (int32_t l = 0; l < nl; ++l) {
            const std::size_t base = static_cast<std::size_t>(l) * static_cast<std::size_t>(ne);
            for (int32_t e = 0; e < ne; ++e) {
                if (is_masked(l, e)) continue;
                items.push_back(Item{heat_scores[base + static_cast<std::size_t>(e)], l, e});
            }
        }
        const std::size_t take = std::min(max_slots, items.size());
        std::partial_sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(take), items.end(),
                          [](const Item& a, const Item& b) {
                              if (a.score != b.score) return a.score > b.score;
                              if (a.l != b.l) return a.l < b.l;
                              return a.e < b.e;
                          });
        std::vector<std::pair<int32_t, int32_t>> out;
        out.reserve(take);
        for (std::size_t i = 0; i < take; ++i) out.emplace_back(items[i].l, items[i].e);
        return out;
    }

private:
    std::vector<uint8_t> mask_;
    std::vector<int32_t> layer_active_;
    int32_t n_layers_ = 0;
    int32_t n_experts_ = 0;
    int64_t active_count_ = 0;
    int64_t masked_count_ = 0;
    bool loaded_ = false;
    bool active_ = false;
};

}  // namespace strata::hy4_flash
