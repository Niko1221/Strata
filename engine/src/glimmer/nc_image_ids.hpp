// engine/src/nemochonk/nc_image_ids.hpp - Content ids and encode caches for pictures in a prompt.
//
// Vision tokens have no token ids, so the prefix tracker could not tell two prompts with the same picture apart
// from two with different ones, and no checkpoint covered a picture. Each vision token is recorded under an id
// above the vocabulary derived from a hash of the picture and its position (nc_image_id), so checkpoints and
// the host-RAM conversation cache match through pictures like through text. NcImageCache keeps the encoded
// pictures by the same hash (--image-cache-mib), so a picture a conversation sends with every turn is encoded once;
// NcImageDiskCache (--image-cache-dir) keeps them on disk too, so they outlive a restart.
#pragma once

#if !defined(_WIN32)
#include <unistd.h>
#else
#include <process.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace {

// Process id for temp-file names: getpid() is POSIX, MSVC has _getpid().
inline long long nc_own_pid() {
#if defined(_WIN32)
    return (long long)_getpid();
#else
    return (long long)::getpid();
#endif
}

// 64-bit FNV-1a of a byte string (a data: URI carries the picture itself), mixed with its length.
inline uint64_t nc_bytes_hash(const char* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ull;
    }
    return h ^ ((uint64_t)n * 0x9E3779B97F4A7C15ull);
}

// 64-bit FNV-1a of a file's bytes, mixed with its size.
inline bool nc_file_hash(const std::string& path, uint64_t& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t h = 1469598103934665603ull;
    uint64_t n = 0;
    std::vector<char> buf(1 << 16);
    while (f) {
        f.read(buf.data(), (std::streamsize)buf.size());
        const std::streamsize got = f.gcount();
        for (std::streamsize i = 0; i < got; ++i) {
            h ^= (uint8_t)buf[(size_t)i];
            h *= 1099511628211ull;
        }
        n += (uint64_t)got;
    }
    out = h ^ (n * 0x9E3779B97F4A7C15ull);
    return true;
}

// The id of vision token j of an image with content hash h: above the vocabulary (never a real token), so the
// prefix tracker, checkpoints and the conversation cache tell pictures apart and match them like text.
inline int nc_image_id(uint64_t h, int j, int vocab) {
    uint64_t x = h ^ ((uint64_t)(j + 1) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return vocab + (int)(x & 0x3FFFFFFFull);
}

// Encoded pictures on disk: <root>/<identity>/<hash>.ncimg, one file each, least recently used out first.
//  - identity: a hash of the projector file (size, modification time, first 4 MiB), the encoder settings and this
//    format; folders of another identity in <root> are removed at start, so a new projector never reads old entries.
//  - size cap (--image-cache-disk-mib): after each write and at start the oldest files go until the folder fits.
//  - age (--image-cache-disk-days): files unused that long are removed at start. A read refreshes a file's time.
//  - each file carries its hash, token count, width and a checksum of its data; one that does not match is removed
//    and the picture is encoded again. Writes go to a .tmp file that is renamed, so a crash leaves no partial entry.
//  - the folders are created owner-only (0700): the entries are derived from the user's pictures.
struct NcImageDiskCache {
    struct Header {
        char magic[8];       // "NCIMG\0\0\0"
        uint32_t version;    // kVersion
        int32_t tokens;
        int32_t dim;
        uint32_t reserved;
        uint64_t hash;
        uint64_t count;      // tokens * dim BF16 values
        uint64_t checksum;   // nc_bytes_hash of the data
    };
    static constexpr uint32_t kVersion = 1;
    static constexpr const char* kOwnerSubdir = "strata-glimmer-imgcache-v1";
    static constexpr const char* kOwnerMarker = ".strata-glimmer-imgcache-v1";
    static constexpr int32_t kMaxTokens = 1 << 20;
    struct Item {
        size_t bytes = 0;
        std::filesystem::file_time_type mtime;
    };
    std::filesystem::path dir;
    size_t cap = 0;
    int dim = 0;
    std::unordered_map<uint64_t, Item> index;
    size_t total = 0;
    uint64_t hits = 0, writes = 0, evictions = 0;

    bool on() const { return cap > 0 && !dir.empty(); }

    static std::string hex16(uint64_t v) {
        char b[17];
        std::snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
        return b;
    }
    static bool is_hex16(const std::string& s) {
        return s.size() == 16 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
    }
    std::filesystem::path file_of(uint64_t h) const { return dir / (hex16(h) + ".ncimg"); }

    // The identity of a projector file plus the encoder settings that shape its output.
    static uint64_t identity(const std::string& mmproj_path, int image_size, int patch_size, int merge, int dim_) {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string key = "ncimg-v" + std::to_string(kVersion);
        key += "|" + std::to_string(image_size) + "|" + std::to_string(patch_size) + "|" + std::to_string(merge) +
               "|" + std::to_string(dim_);
        key += "|" + std::to_string((unsigned long long)fs::file_size(mmproj_path, ec));
        const auto mt = fs::last_write_time(mmproj_path, ec);
        key += "|" + std::to_string((long long)mt.time_since_epoch().count());
        std::ifstream f(mmproj_path, std::ios::binary);
        std::vector<char> head(4u << 20);
        f.read(head.data(), (std::streamsize)head.size());
        key.append(head.data(), (size_t)std::max<std::streamsize>(0, f.gcount()));
        return nc_bytes_hash(key.data(), key.size());
    }

    // Returns a line for the log; on failure the cache stays off.
    std::string open(const std::string& root, uint64_t ident, size_t cap_bytes, int days, int dim_) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path owned_root = fs::path(root) / kOwnerSubdir;
        fs::create_directories(owned_root, ec);
        if (ec) return "image disk cache off: cannot create " + owned_root.string() + " (" + ec.message() + ")";
#ifndef _WIN32
        fs::permissions(owned_root, fs::perms::owner_all, fs::perm_options::replace, ec);
#endif
        const std::string id = hex16(ident);
        int stale = 0;
        for (const auto& e : fs::directory_iterator(owned_root, ec)) {
            const std::string n = e.path().filename().string();
            std::error_code ec2;
            if (n != id && is_hex16(n) && e.is_directory(ec2)) {
                const fs::path marker = e.path() / kOwnerMarker;
                if (fs::is_regular_file(marker, ec2)) {
                    fs::remove_all(e.path(), ec2);
                    ++stale;
                }
            }
        }
        const fs::path d = owned_root / id;
        fs::create_directories(d, ec);
        if (ec) return "image disk cache off: cannot create " + d.string() + " (" + ec.message() + ")";
#ifndef _WIN32
        fs::permissions(d, fs::perms::owner_all, fs::perm_options::replace, ec);
#endif
        {
            const fs::path marker = d / kOwnerMarker;
            std::ofstream mf(marker, std::ios::binary | std::ios::trunc);
            if (mf) {
                mf << "strata-glimmer-imgcache-v1\n";
                mf.flush();
            }
        }
        dir = d;
        cap = cap_bytes;
        dim = dim_;
        const auto now = fs::file_time_type::clock::now();
        int aged = 0;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            const fs::path p = e.path();
            const std::string n = p.filename().string();
            std::error_code ec2;
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {  // a write that never finished
                fs::remove(p, ec2);
                continue;
            }
            if (n.size() != 16 + 6 || n.compare(16, 6, ".ncimg") != 0 || !is_hex16(n.substr(0, 16))) continue;
            const auto mt = e.last_write_time(ec2);
            const auto sz = e.file_size(ec2);
            if (ec2) continue;
            if (days > 0 && now - mt > std::chrono::hours(24 * (int64_t)days)) {
                fs::remove(p, ec2);
                ++aged;
                continue;
            }
            index[std::stoull(n.substr(0, 16), nullptr, 16)] = Item{(size_t)sz, mt};
            total += (size_t)sz;
        }
        const uint64_t ev0 = evictions;
        evict_to(cap);
        char line[768];
        std::snprintf(line, sizeof line,
                      "image disk cache: %zu picture(s), %.0f of %.0f MiB in %s (removed: %d unused over %d days, "
                      "%llu over the size cap, %d folder(s) of another projector)",
                      index.size(), (double)total / 1048576.0, (double)cap / 1048576.0, dir.string().c_str(), aged,
                      days, (unsigned long long)(evictions - ev0), stale);
        return line;
    }

    void forget(uint64_t h) {
        auto it = index.find(h);
        if (it == index.end()) return;
        std::error_code ec;
        std::filesystem::remove(file_of(h), ec);
        total -= it->second.bytes;
        index.erase(it);
    }

    bool get(uint64_t h, std::vector<uint16_t>& bf16, int& tokens) {
        if (!on() || !index.count(h)) return false;
        const auto p = file_of(h);
        std::error_code sz_ec;
        const uintmax_t file_sz = std::filesystem::file_size(p, sz_ec);
        std::ifstream f(p, std::ios::binary);
        Header hd{};
        bool ok = !sz_ec && file_sz >= sizeof(Header) && file_sz <= static_cast<uintmax_t>(cap) &&
                  f && f.read(reinterpret_cast<char*>(&hd), sizeof hd) &&
                  std::memcmp(hd.magic, "NCIMG\0\0\0", 8) == 0 &&
                  hd.version == kVersion && hd.hash == h && hd.dim == dim &&
                  hd.tokens > 0 && hd.tokens <= kMaxTokens && dim > 0 &&
                  hd.count == static_cast<uint64_t>(hd.tokens) * static_cast<uint64_t>(hd.dim);
        uint64_t payload_bytes = 0;
        if (ok) {
            if (hd.count > (std::numeric_limits<uint64_t>::max() - sizeof(Header)) / 2ULL) {
                ok = false;
            } else {
                payload_bytes = hd.count * 2ULL;
                const uint64_t expected_sz = sizeof(Header) + payload_bytes;
                ok = (expected_sz == static_cast<uint64_t>(file_sz)) &&
                     (expected_sz <= static_cast<uint64_t>(cap)) &&
                     (hd.count <= static_cast<uint64_t>(bf16.max_size()));
            }
        }
        if (ok) {
            bf16.resize(static_cast<size_t>(hd.count));
            ok = static_cast<bool>(f.read(reinterpret_cast<char*>(bf16.data()),
                                          static_cast<std::streamsize>(payload_bytes))) &&
                 f.peek() == std::char_traits<char>::eof() &&
                 nc_bytes_hash(reinterpret_cast<const char*>(bf16.data()),
                               static_cast<size_t>(payload_bytes)) == hd.checksum;
        }
        f.close();
        if (!ok) {
            std::fprintf(stderr, "[nc] image disk cache: %s is damaged or does not match, removed\n", p.string().c_str());
            forget(h);
            bf16.clear();
            return false;
        }
        tokens = hd.tokens;
        std::error_code ec;
        const auto now = std::filesystem::file_time_type::clock::now();
        std::filesystem::last_write_time(p, now, ec);
        index[h].mtime = now;
        ++hits;
        return true;
    }

    void put(uint64_t h, const std::vector<uint16_t>& bf16, int tokens) {
        if (!on() || index.count(h) || tokens <= 0 || bf16.size() != (size_t)tokens * (size_t)dim) return;
        const size_t bytes = sizeof(Header) + bf16.size() * 2;
        if (bytes > cap) return;
        Header hd{};
        std::memcpy(hd.magic, "NCIMG\0\0\0", 8);
        hd.version = kVersion;
        hd.tokens = tokens;
        hd.dim = dim;
        hd.hash = h;
        hd.count = bf16.size();
        hd.checksum = nc_bytes_hash(reinterpret_cast<const char*>(bf16.data()), bf16.size() * 2);
        const auto dst = file_of(h);
        const auto tmp = dir / (hex16(h) + "." + std::to_string(nc_own_pid()) + ".tmp");
        std::error_code ec;
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(&hd), sizeof hd);
            f.write(reinterpret_cast<const char*>(bf16.data()), (std::streamsize)(bf16.size() * 2));
            f.flush();
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                std::fprintf(stderr, "[nc] image disk cache: writing %s failed\n", tmp.string().c_str());
                return;
            }
        }
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return;
        }
        index[h] = Item{bytes, std::filesystem::file_time_type::clock::now()};
        total += bytes;
        ++writes;
        evict_to(cap);
    }

    void evict_to(size_t limit) {
        while (total > limit && !index.empty()) {
            auto lru = index.begin();
            for (auto it = index.begin(); it != index.end(); ++it)
                if (it->second.mtime < lru->second.mtime) lru = it;
            const uint64_t h = lru->first;
            forget(h);
            ++evictions;
        }
    }
};

inline NcImageDiskCache& nc_image_disk() {
    static NcImageDiskCache d;
    return d;
}

// Encoded images kept by content (--image-cache-mib), so a picture a conversation sends again with every turn is
// not encoded again; least recently used out first. A miss falls back to the disk cache when it is on.
struct NcImageCache {
    struct Entry {
        std::vector<uint16_t> bf16;
        int tokens = 0;
        uint64_t last_use = 0;
    };
    std::unordered_map<uint64_t, Entry> map;
    size_t bytes = 0, budget = 0;
    uint64_t clock = 0;
    int disk_hits = 0;  // of the last request's pictures (the caller resets it)
    const Entry* get(uint64_t h) {
        auto it = map.find(h);
        if (it != map.end()) {
            it->second.last_use = ++clock;
            return &it->second;
        }
        auto& disk = nc_image_disk();
        if (!disk.on()) return nullptr;
        Entry e;
        if (!disk.get(h, e.bf16, e.tokens)) return nullptr;
        ++disk_hits;
        if (budget == 0 || e.bf16.size() * sizeof(uint16_t) > budget) {  // no room in RAM: hand out this copy once
            spare = std::move(e);
            return &spare;
        }
        insert(h, std::move(e));
        return &map[h];
    }
    // `persist`: also to the disk cache (not for a picture shrunk because GPU memory was short).
    void put(uint64_t h, const std::vector<uint16_t>& bf16, int tokens, bool persist = true) {
        if (persist) nc_image_disk().put(h, bf16, tokens);
        if (budget == 0 || map.count(h)) return;
        insert(h, Entry{bf16, tokens, 0});
    }

private:
    Entry spare;
    void insert(uint64_t h, Entry e) {
        const size_t b = e.bf16.size() * sizeof(uint16_t);
        if (b > budget) return;
        while (bytes + b > budget && !map.empty()) {
            auto lru = map.begin();
            for (auto it = map.begin(); it != map.end(); ++it)
                if (it->second.last_use < lru->second.last_use) lru = it;
            bytes -= lru->second.bf16.size() * sizeof(uint16_t);
            map.erase(lru);
        }
        e.last_use = ++clock;
        map[h] = std::move(e);
        bytes += b;
    }
};

}  // namespace
