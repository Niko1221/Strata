#pragma once
// A small Julietta network scores possible next IDs from visible history and
// an optional transition prior. Slot 0 means the target should decode normally.
// The weights never replace the Muse head. Every emitted ID comes from Muse.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::muse_glimmer::draft {
constexpr int window = 2048, slots = 16, features = 24, hidden = 32;
constexpr int table_size = 4096, vocab = 202048, rows = 8;

struct Prior {
    int32_t key, id[3];
    float p[3], support;
};
struct Network {
    float w[hidden][features], out[hidden];
    Prior table[table_size];
};
static_assert(sizeof(Prior) == 32 && sizeof(Network) == 134272);

inline uint32_t checksum(const unsigned char* data, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i=0; i<n; ++i) h = (h ^ data[i]) * 16777619u;
    return h;
}
inline uint32_t bucket(int32_t id) { return uint32_t(id) * 2654435761u >> 20; }

inline Network read(const std::string& path) {
    constexpr size_t bytes = 8 + sizeof(Network) + 4;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    std::vector<unsigned char> raw(bytes);
    if (!in || in.tellg() != bytes || !in.seekg(0).read(reinterpret_cast<char*>(raw.data()), bytes) ||
        std::memcmp(raw.data(), "MGDRAFT1", 8))
        throw std::runtime_error("invalid Julietta proposal file");
    uint32_t expected;
    std::memcpy(&expected, raw.data()+bytes-4, 4);
    if (checksum(raw.data(), bytes-4) != expected)
        throw std::runtime_error("Julietta proposal checksum mismatch");
    Network net;
    std::memcpy(&net, raw.data()+8, sizeof(net));
    auto weight = [](float x) {
        if (!std::isfinite(x) || std::fabs(x) > 16)
            throw std::runtime_error("invalid Julietta proposal weight");
    };
    for (const auto& row : net.w) for (float x : row) weight(x);
    for (float x : net.out) weight(x);
    for (uint32_t i=0; i<table_size; ++i) {
        const auto& r = net.table[i];
        if (r.key < -1 || r.key >= vocab || (r.key >= 0 && bucket(r.key) != i) ||
            !(r.support >= 0 && r.support <= 1) || (r.key == -1) != (r.support == 0))
            throw std::runtime_error("invalid Julietta prior key");
        float total = 0;
        for (int j=0; j<3; ++j) {
            if (r.id[j] < -1 || r.id[j] >= vocab || !(r.p[j] >= 0 && r.p[j] <= 1) ||
                (r.id[j] == -1) != (r.p[j] == 0) || (r.key < 0 && r.id[j] >= 0))
                throw std::runtime_error("invalid Julietta prior");
            for (int k=0; k<j; ++k)
                if (r.id[j] >= 0 && r.id[j] == r.id[k])
                    throw std::runtime_error("duplicate Julietta prior");
            total += r.p[j];
        }
        if (total > 1.000001f) throw std::runtime_error("invalid Julietta probabilities");
    }
    return net;
}
} // namespace strata::muse_glimmer::draft
