#pragma once
// Compact zero-dependency binary persistence for strata::d4q4::OnlineResidualMemory.
// Preserves suffix tokens, sparse KKT deltas, superseded/pending belief trails,
// provenance IDs, Ebbinghaus strength, and confidence across restarts.

#include "d4q4_online_residual.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::d4q4 {

inline constexpr char kOnlineStoreMagic[4] = {'D', '4', 'O', 'M'};
inline constexpr uint32_t kOnlineStoreVersion = 1;

struct OnlineStoreSnapshot {
    uint8_t min_order = 2;
    uint8_t max_order = 5;
    float min_ebbinghaus = 0.25f;
    std::vector<OnlineMemoryEntry> entries;
};

namespace detail {

template <typename T>
inline void write_pod(std::ofstream& fp, const T& v) {
    fp.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
inline T read_pod(std::ifstream& fp) {
    T v{};
    fp.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!fp) throw std::runtime_error("Unexpected EOF in OnlineStoreSnapshot");
    return v;
}

inline void write_deltas(std::ofstream& fp, const std::vector<SparseLogitDelta>& ds) {
    const uint32_t n = static_cast<uint32_t>(ds.size());
    write_pod(fp, n);
    if (n > 0) {
        fp.write(reinterpret_cast<const char*>(ds.data()), static_cast<std::streamsize>(n * sizeof(SparseLogitDelta)));
    }
}

inline std::vector<SparseLogitDelta> read_deltas(std::ifstream& fp) {
    const uint32_t n = read_pod<uint32_t>(fp);
    std::vector<SparseLogitDelta> ds(n);
    if (n > 0) {
        fp.read(reinterpret_cast<char*>(ds.data()), static_cast<std::streamsize>(n * sizeof(SparseLogitDelta)));
        if (!fp) throw std::runtime_error("Failed reading SparseLogitDelta array");
    }
    return ds;
}

} // namespace detail

inline void save_online_snapshot(const std::string& path, const OnlineStoreSnapshot& snap) {
    std::ofstream fp(path, std::ios::binary | std::ios::trunc);
    if (!fp) throw std::runtime_error("Cannot open snapshot for write: " + path);
    fp.write(kOnlineStoreMagic, 4);
    detail::write_pod(fp, kOnlineStoreVersion);
    detail::write_pod(fp, snap.min_order);
    detail::write_pod(fp, snap.max_order);
    detail::write_pod(fp, snap.min_ebbinghaus);
    const uint64_t count = static_cast<uint64_t>(snap.entries.size());
    detail::write_pod(fp, count);

    for (const auto& e : snap.entries) {
        detail::write_pod(fp, e.key.hash);
        detail::write_pod(fp, e.key.order);
        detail::write_pod(fp, static_cast<uint8_t>(e.state));
        detail::write_pod(fp, e.provenance_id);
        detail::write_pod(fp, e.pending_provenance_id);
        detail::write_pod(fp, e.ebbinghaus_strength);
        detail::write_pod(fp, e.confidence);
        detail::write_pod(fp, e.primary_token);
        detail::write_pod(fp, e.pending_token);

        const uint32_t ns = static_cast<uint32_t>(e.suffix_tokens.size());
        detail::write_pod(fp, ns);
        if (ns > 0) {
            fp.write(reinterpret_cast<const char*>(e.suffix_tokens.data()),
                     static_cast<std::streamsize>(ns * sizeof(int32_t)));
        }
        detail::write_deltas(fp, e.active_deltas);
        detail::write_deltas(fp, e.pending_deltas);
        detail::write_deltas(fp, e.superseded_deltas);
    }
    if (!fp) throw std::runtime_error("Write failure in save_online_snapshot: " + path);
}

inline OnlineStoreSnapshot load_online_snapshot(const std::string& path) {
    std::ifstream fp(path, std::ios::binary);
    if (!fp) throw std::runtime_error("Cannot open snapshot for read: " + path);
    char magic[4]{};
    fp.read(magic, 4);
    if (std::memcmp(magic, kOnlineStoreMagic, 4) != 0) {
        throw std::runtime_error("Invalid D4OM snapshot magic");
    }
    const uint32_t ver = detail::read_pod<uint32_t>(fp);
    if (ver != kOnlineStoreVersion) throw std::runtime_error("Unsupported D4OM snapshot version");

    OnlineStoreSnapshot snap;
    snap.min_order = detail::read_pod<uint8_t>(fp);
    snap.max_order = detail::read_pod<uint8_t>(fp);
    snap.min_ebbinghaus = detail::read_pod<float>(fp);
    const uint64_t count = detail::read_pod<uint64_t>(fp);
    snap.entries.reserve(static_cast<size_t>(count));

    for (uint64_t i = 0; i < count; ++i) {
        OnlineMemoryEntry e;
        e.key.hash = detail::read_pod<uint64_t>(fp);
        e.key.order = detail::read_pod<uint8_t>(fp);
        e.state = static_cast<BeliefState>(detail::read_pod<uint8_t>(fp));
        e.provenance_id = detail::read_pod<uint64_t>(fp);
        e.pending_provenance_id = detail::read_pod<uint64_t>(fp);
        e.ebbinghaus_strength = detail::read_pod<float>(fp);
        e.confidence = detail::read_pod<float>(fp);
        e.primary_token = detail::read_pod<int32_t>(fp);
        e.pending_token = detail::read_pod<int32_t>(fp);

        const uint32_t ns = detail::read_pod<uint32_t>(fp);
        e.suffix_tokens.resize(ns);
        if (ns > 0) {
            fp.read(reinterpret_cast<char*>(e.suffix_tokens.data()),
                    static_cast<std::streamsize>(ns * sizeof(int32_t)));
            if (!fp) throw std::runtime_error("Failed reading suffix_tokens");
        }
        e.active_deltas = detail::read_deltas(fp);
        e.pending_deltas = detail::read_deltas(fp);
        e.superseded_deltas = detail::read_deltas(fp);
        snap.entries.push_back(std::move(e));
    }
    return snap;
}

} // namespace strata::d4q4
