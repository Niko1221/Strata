// engine/src/nemochonk/nc_image_ids.hpp - Content ids and an encode cache for pictures in a prompt.
//
// Vision tokens have no token ids, so the prefix tracker could not tell two prompts with the same picture apart
// from two with different ones, and no checkpoint covered a picture. Each vision token is recorded under an id
// above the vocabulary derived from a hash of the picture and its position (nc_image_id), so checkpoints and
// the host-RAM conversation cache match through pictures like through text. NcImageCache keeps the encoded
// pictures by the same hash (--image-cache-mib), so a picture a conversation sends with every turn is encoded once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
// Encoded images kept by content (--image-cache-mib), so a picture a conversation sends again with every turn is
// not encoded again; least recently used out first.
struct NcImageCache {
    struct Entry {
        std::vector<uint16_t> bf16;
        int tokens = 0;
        uint64_t last_use = 0;
    };
    std::unordered_map<uint64_t, Entry> map;
    size_t bytes = 0, budget = 0;
    uint64_t clock = 0;
    const Entry* get(uint64_t h) {
        auto it = map.find(h);
        if (it == map.end()) return nullptr;
        it->second.last_use = ++clock;
        return &it->second;
    }
    void put(uint64_t h, const std::vector<uint16_t>& bf16, int tokens) {
        const size_t b = bf16.size() * sizeof(uint16_t);
        if (budget == 0 || b > budget || map.count(h)) return;
        while (bytes + b > budget && !map.empty()) {
            auto lru = map.begin();
            for (auto it = map.begin(); it != map.end(); ++it)
                if (it->second.last_use < lru->second.last_use) lru = it;
            bytes -= lru->second.bf16.size() * sizeof(uint16_t);
            map.erase(lru);
        }
        map[h] = Entry{bf16, tokens, ++clock};
        bytes += b;
    }
};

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

// 64-bit FNV-1a of a byte string (a data: URI carries the picture itself), mixed with its length.
inline uint64_t nc_bytes_hash(const char* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ull;
    }
    return h ^ ((uint64_t)n * 0x9E3779B97F4A7C15ull);
}
}  // namespace
