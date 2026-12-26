#pragma once
// Cleanroom atomic disk-backed session parking for Hy4.1-Flash (Plan 2 Wave 2 G5 + Plan 3 S10).
//
// Saves KV cache rows, bounded SWA ring snapshots, sparse indexer pooled keys, optional MTP
// hidden state, and the compact 42 KB expert heat summary (S10) to one checked binary file per
// parked prefix under `<session_dir>/`, keyed by (model_fingerprint, kv_format, geometry_hash,
// token_prefix_hash).
//
// Crash & corruption guarantees:
//   - Atomic write: writes to `<file>.tmp.<pid>.<seq>`, flushes + fsync / FlushFileBuffers,
//     then atomically renames into place. Mid-write kills leave zero readable partial files.
//   - Integrity check: fixed magic ("STHY4PK1"), version, header FNV-1a-64 + payload FNV-1a-64
//     checksums verified on every load. Damaged bytes, truncated files, or model/KV-format
//     mismatches are cleanly rejected without throwing or corrupting live state.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash {

struct SessionDiskHeader {
    char magic[8] = {'S', 'T', 'H', 'Y', '4', 'P', 'K', '1'};
    uint32_t version = 1;
    uint32_t kv_format = 0;
    uint64_t model_key = 0;        ///< fingerprint of GGUF path/size/geometry
    uint64_t geometry_key = 0;     ///< hash of layers, hidden_dim, kv_lora, kpool, swa_window, mtp_flag
    uint32_t n_tokens = 0;
    int32_t  ring_min_pos = 0;
    uint64_t rows_bytes = 0;
    uint64_t rings_bytes = 0;
    uint64_t heat_bytes = 0;       ///< Plan 3 S10: compact uint16_t expert heat vector (~42 KB)
    uint64_t payload_hash = 0;     ///< FNV-1a 64-bit checksum over ids + rows + rings + heat
    uint64_t header_hash = 0;      ///< FNV-1a 64-bit checksum over bytes [0 .. offsetof(header_hash))
};
static_assert(sizeof(SessionDiskHeader) == 80, "SessionDiskHeader layout must stay packed and stable");

inline uint64_t session_fnv1a_init() noexcept { return 14695981039346656037ULL; }
inline uint64_t session_fnv1a_update(uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t session_header_checksum(const SessionDiskHeader& hdr) noexcept {
    return session_fnv1a_update(session_fnv1a_init(), &hdr, offsetof(SessionDiskHeader, header_hash));
}

inline uint64_t session_hash_tokens(const std::vector<int32_t>& ids, std::size_t n) noexcept {
    uint64_t h = session_fnv1a_init();
    const std::size_t count = std::min(n, ids.size());
    h = session_fnv1a_update(h, &count, sizeof(count));
    if (count > 0) h = session_fnv1a_update(h, ids.data(), count * sizeof(int32_t));
    return h;
}

inline uint64_t session_hash_string(const std::string& s, uint64_t seed = 14695981039346656037ULL) noexcept {
    return session_fnv1a_update(seed, s.data(), s.size());
}

struct SessionDiskRecord {
    uint32_t kv_format = 0;
    uint64_t model_key = 0;
    uint64_t geometry_key = 0;
    int32_t  ring_min_pos = 0;
    std::vector<int32_t> ids;
    std::vector<uint8_t> rows;
    std::vector<uint8_t> rings;
    std::vector<uint16_t> heat;   ///< Plan 3 S10: per-expert heat scores (~42 KB)
};

class SessionDiskStore {
public:
    SessionDiskStore() = default;
    explicit SessionDiskStore(std::string dir, std::size_t max_bytes = 8ull << 30, int max_files = 16)
        : dir_(std::move(dir)), max_bytes_(max_bytes), max_files_(std::max(1, max_files)) {}

    bool enabled() const noexcept { return !dir_.empty(); }
    const std::string& dir() const noexcept { return dir_; }

    /// Atomically write a checked parked session file. Returns false on I/O failure without
    /// leaving any corrupted final file behind.
    bool save(const SessionDiskRecord& rec, std::string* out_path = nullptr) const {
        if (dir_.empty() || rec.ids.empty()) return false;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) return false;

        SessionDiskHeader hdr{};
        hdr.version = 1;
        hdr.kv_format = rec.kv_format;
        hdr.model_key = rec.model_key;
        hdr.geometry_key = rec.geometry_key;
        hdr.n_tokens = static_cast<uint32_t>(rec.ids.size());
        hdr.ring_min_pos = rec.ring_min_pos;
        hdr.rows_bytes = rec.rows.size();
        hdr.rings_bytes = rec.rings.size();
        hdr.heat_bytes = rec.heat.size() * sizeof(uint16_t);

        uint64_t ph = session_fnv1a_init();
        ph = session_fnv1a_update(ph, rec.ids.data(), rec.ids.size() * sizeof(int32_t));
        if (!rec.rows.empty()) ph = session_fnv1a_update(ph, rec.rows.data(), rec.rows.size());
        if (!rec.rings.empty()) ph = session_fnv1a_update(ph, rec.rings.data(), rec.rings.size());
        if (!rec.heat.empty()) ph = session_fnv1a_update(ph, rec.heat.data(), rec.heat.size() * sizeof(uint16_t));
        hdr.payload_hash = ph;
        hdr.header_hash = session_header_checksum(hdr);

        const uint64_t prefix_hash = session_hash_tokens(rec.ids, rec.ids.size());
        char fname[128];
        std::snprintf(fname, sizeof(fname), "hy4sess_%016llx_%016llx_%u.stpark",
                      static_cast<unsigned long long>(rec.model_key),
                      static_cast<unsigned long long>(prefix_hash),
                      hdr.n_tokens);
        const std::filesystem::path final_path = std::filesystem::path(dir_) / fname;
        static std::atomic<uint64_t> seq{0};
        const uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
        const std::filesystem::path tmp_path =
            std::filesystem::path(dir_) / (std::string(fname) + ".tmp." + std::to_string(pid) + "." + std::to_string(s));

        auto write_all = [](std::FILE* f, const void* buf, std::size_t n) -> bool {
            if (n == 0) return true;
            return std::fwrite(buf, 1, n, f) == n;
        };

        std::FILE* f = std::fopen(tmp_path.string().c_str(), "wb");
        if (!f) return false;
        bool ok = write_all(f, &hdr, sizeof(hdr)) &&
                  write_all(f, rec.ids.data(), rec.ids.size() * sizeof(int32_t)) &&
                  write_all(f, rec.rows.data(), rec.rows.size()) &&
                  write_all(f, rec.rings.data(), rec.rings.size()) &&
                  write_all(f, rec.heat.data(), rec.heat.size() * sizeof(uint16_t));
        if (ok) ok = (std::fflush(f) == 0);
        if (ok) {
#ifdef _WIN32
            const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(f)));
            if (h != INVALID_HANDLE_VALUE) ok = (FlushFileBuffers(h) != 0);
#else
            ok = (::fsync(fileno(f)) == 0);
#endif
        }
        if (std::fclose(f) != 0) ok = false;
        if (!ok) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }

#ifdef _WIN32
        if (!MoveFileExA(tmp_path.string().c_str(), final_path.string().c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#else
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#endif
        prune_disk();
        if (out_path) *out_path = final_path.string();
        return true;
    }

    /// Inspect only header + token IDs of a parked file to check model/KV/geometry match and shared prefix length
    /// without reading gigabytes of KV payload first.
    static bool peek_header_and_ids(const std::filesystem::path& path, uint64_t expected_model_key,
                                    uint64_t expected_geom_key, uint32_t expected_kv_format,
                                    SessionDiskHeader& hdr_out, std::vector<int32_t>& ids_out) {
        std::FILE* f = std::fopen(path.string().c_str(), "rb");
        if (!f) return false;
        SessionDiskHeader hdr{};
        if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { std::fclose(f); return false; }
        if (std::memcmp(hdr.magic, "STHY4PK1", 8) != 0 || hdr.version != 1 ||
            hdr.header_hash != session_header_checksum(hdr) ||
            hdr.model_key != expected_model_key ||
            hdr.geometry_key != expected_geom_key ||
            hdr.kv_format != expected_kv_format ||
            hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22)) {
            std::fclose(f);
            return false;
        }
        // Verify total file length matches header exactly (catches truncated writes immediately).
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(path, ec);
        const uint64_t want = sizeof(hdr) + uint64_t(hdr.n_tokens) * sizeof(int32_t) +
                              hdr.rows_bytes + hdr.rings_bytes + hdr.heat_bytes;
        if (ec || fsz != want) { std::fclose(f); return false; }

        ids_out.resize(hdr.n_tokens);
        const bool ok = std::fread(ids_out.data(), sizeof(int32_t), hdr.n_tokens, f) == hdr.n_tokens;
        std::fclose(f);
        if (!ok) { ids_out.clear(); return false; }
        hdr_out = hdr;
        return true;
    }

    /// Load and fully checksum-verify a parked session file. Returns false on any corruption or mismatch.
    static bool load_verified(const std::filesystem::path& path, uint64_t expected_model_key,
                              uint64_t expected_geom_key, uint32_t expected_kv_format,
                              SessionDiskRecord& rec_out) {
        std::FILE* f = std::fopen(path.string().c_str(), "rb");
        if (!f) return false;
        SessionDiskHeader hdr{};
        if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { std::fclose(f); return false; }
        if (std::memcmp(hdr.magic, "STHY4PK1", 8) != 0 || hdr.version != 1 ||
            hdr.header_hash != session_header_checksum(hdr) ||
            hdr.model_key != expected_model_key ||
            hdr.geometry_key != expected_geom_key ||
            hdr.kv_format != expected_kv_format ||
            hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22) ||
            (hdr.heat_bytes % sizeof(uint16_t)) != 0) {
            std::fclose(f);
            return false;
        }
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(path, ec);
        const uint64_t want = sizeof(hdr) + uint64_t(hdr.n_tokens) * sizeof(int32_t) +
                              hdr.rows_bytes + hdr.rings_bytes + hdr.heat_bytes;
        if (ec || fsz != want) { std::fclose(f); return false; }

        SessionDiskRecord rec;
        rec.kv_format = hdr.kv_format;
        rec.model_key = hdr.model_key;
        rec.geometry_key = hdr.geometry_key;
        rec.ring_min_pos = hdr.ring_min_pos;
        rec.ids.resize(hdr.n_tokens);
        rec.rows.resize(static_cast<std::size_t>(hdr.rows_bytes));
        rec.rings.resize(static_cast<std::size_t>(hdr.rings_bytes));
        rec.heat.resize(static_cast<std::size_t>(hdr.heat_bytes / sizeof(uint16_t)));

        auto read_all = [](std::FILE* fp, void* buf, std::size_t n) -> bool {
            if (n == 0) return true;
            return std::fread(buf, 1, n, fp) == n;
        };
        const bool ok = read_all(f, rec.ids.data(), rec.ids.size() * sizeof(int32_t)) &&
                        read_all(f, rec.rows.data(), rec.rows.size()) &&
                        read_all(f, rec.rings.data(), rec.rings.size()) &&
                        read_all(f, rec.heat.data(), rec.heat.size() * sizeof(uint16_t));
        std::fclose(f);
        if (!ok) return false;

        uint64_t ph = session_fnv1a_init();
        ph = session_fnv1a_update(ph, rec.ids.data(), rec.ids.size() * sizeof(int32_t));
        if (!rec.rows.empty()) ph = session_fnv1a_update(ph, rec.rows.data(), rec.rows.size());
        if (!rec.rings.empty()) ph = session_fnv1a_update(ph, rec.rings.data(), rec.rings.size());
        if (!rec.heat.empty()) ph = session_fnv1a_update(ph, rec.heat.data(), rec.heat.size() * sizeof(uint16_t));
        if (ph != hdr.payload_hash) return false;

        rec_out = std::move(rec);
        return true;
    }

    /// Scan `dir_` for the best verified parked session matching `(model_key, geom_key, kv_format)`
    /// whose aligned shared prefix with `prompt` exceeds `min_prefix`.
    bool find_best_and_load(uint64_t model_key, uint64_t geom_key, uint32_t kv_format,
                            const std::vector<int32_t>& prompt, int align_group, int min_prefix,
                            SessionDiskRecord& rec_out, int& matched_prefix_out) const {
        matched_prefix_out = 0;
        if (dir_.empty() || prompt.size() < 2) return false;
        std::error_code ec;
        if (!std::filesystem::exists(dir_, ec)) return false;

        const int group = std::max(1, align_group);
        const int last = static_cast<int>(prompt.size()) - 1;
        std::filesystem::path best_path;
        int best_n = min_prefix;

        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() != ".stpark") continue;
            SessionDiskHeader hdr{};
            std::vector<int32_t> ids;
            if (!peek_header_and_ids(entry.path(), model_key, geom_key, kv_format, hdr, ids)) continue;
            const int lim = std::min({static_cast<int>(ids.size()), last});
            int common = 0;
            while (common < lim && ids[static_cast<std::size_t>(common)] == prompt[static_cast<std::size_t>(common)])
                ++common;
            const int aligned = common - (common % group);
            if (aligned > best_n) {
                best_n = aligned;
                best_path = entry.path();
            }
        }
        if (best_path.empty()) return false;
        if (!load_verified(best_path, model_key, geom_key, kv_format, rec_out)) return false;
        matched_prefix_out = best_n;
        return true;
    }

    void prune_disk() const {
        if (dir_.empty()) return;
        std::error_code ec;
        struct Item {
            std::filesystem::path path;
            std::filesystem::file_time_type mtime;
            uint64_t size = 0;
        };
        std::vector<Item> items;
        uint64_t total = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const auto ext = entry.path().extension();
            if (ext != ".stpark") continue;
            const uint64_t sz = entry.file_size(ec);
            const auto mt = entry.last_write_time(ec);
            if (ec) continue;
            items.push_back({entry.path(), mt, sz});
            total += sz;
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.mtime < b.mtime; });
        std::size_t idx = 0;
        while (idx < items.size() &&
               (static_cast<int>(items.size() - idx) > max_files_ || total > max_bytes_)) {
            std::filesystem::remove(items[idx].path, ec);
            total -= items[idx].size;
            ++idx;
        }
    }

private:
    std::string dir_;
    std::size_t max_bytes_ = 8ull << 30;
    int max_files_ = 16;
};

} // namespace strata::hy4_flash
