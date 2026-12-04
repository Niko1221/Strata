// src/q4lite/q4_tier.cpp - see q4_tier.hpp (CPU side: the expert ranking)
#include "strata/q4lite/q4_file.hpp"

#include "q4_tier.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace strata::q4lite {

std::string describe_profile(const Q4File& f) {
    std::string r;
    char b[256];
    for (const char* name : {"sq.expert_profile_strp", "sq.rank_map"}) {
        const TensorInfo* t = f.man().find(name);
        if (!t) { r += std::string(name) + ": absent\n"; continue; }
        std::vector<uint8_t> v;
        std::string err;
        if (!f.read_tensor(*t, 1, v, err)) { r += std::string(name) + ": " + err + "\n"; continue; }
        std::snprintf(b, sizeof b, "%s: %zu bytes, fmt %s, first 64 bytes:", name, v.size(), t->fmt_str.c_str());
        r += b;
        for (size_t i = 0; i < std::min<size_t>(64, v.size()); ++i) { std::snprintf(b, sizeof b, " %02x", v[i]); r += b; }
        r += "\n";
    }
    return r;
}

namespace {
// `sq.expert_profile_strp`: "STRP", u32 count, then count records of 16 bytes: u16 layer, u16 expert, f32 score (importance, larger = hotter), f32 aux, u32 slab bytes.
bool order_from_strp(const Q4File& f, std::vector<uint32_t>& order) {
    const TensorInfo* t = f.man().find("sq.expert_profile_strp");
    if (!t) return false;
    std::vector<uint8_t> v;
    std::string err;
    if (!f.read_tensor(*t, 1, v, err) || v.size() < 8 || std::memcmp(v.data(), "STRP", 4) != 0) return false;
    uint32_t cnt;
    std::memcpy(&cnt, v.data() + 4, 4);
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    const size_t n = static_cast<size_t>(L) * E;
    if (cnt != n || v.size() != 8 + static_cast<size_t>(cnt) * 16) return false;
    struct Rec { float score; uint32_t k, idx; };
    std::vector<Rec> r(n);
    std::vector<uint8_t> seen(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = v.data() + 8 + i * 16;
        uint16_t il, eid;
        float sc;
        uint32_t bytes;
        std::memcpy(&il, p, 2);
        std::memcpy(&eid, p + 2, 2);
        std::memcpy(&sc, p + 4, 4);
        std::memcpy(&bytes, p + 12, 4);
        if (il >= L || eid >= E) return false;
        const uint32_t k = static_cast<uint32_t>(il) * E + eid;
        if (seen[k] || bytes != f.expert(il, eid).body_bytes) return false;   // a pair twice, or a record that is not about this file's slab
        seen[k] = 1;
        r[i] = {sc, k, static_cast<uint32_t>(i)};
    }
    std::stable_sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.score > b.score; });
    order.resize(n);
    for (size_t i = 0; i < n; ++i) order[i] = r[i].k;
    return true;
}

// `sq.rank_map` I16 [layers, experts] read as rank -> expert id per layer; ranks interleaved over the layers (all rank-0 experts first, ...).  Direction not verified.
bool order_from_rank_map(const Q4File& f, std::vector<uint32_t>& order) {
    const TensorInfo* t = f.man().find("sq.rank_map");
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    if (!t) return false;
    std::vector<uint8_t> v;
    std::string err;
    if (!f.read_tensor(*t, 1, v, err) || v.size() != static_cast<size_t>(L) * E * 2) return false;
    const uint16_t* m = reinterpret_cast<const uint16_t*>(v.data());
    order.clear();
    for (int r = 0; r < E; ++r)
        for (int il = 0; il < L; ++il) {
            const int eid = m[static_cast<size_t>(il) * E + r];
            if (eid >= E) return false;
            order.push_back(static_cast<uint32_t>(il) * E + eid);
        }
    return true;
}
}  // namespace

bool expert_hot_order(const Q4File& f, std::vector<uint32_t>& order, std::string& how) {
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    const size_t n = static_cast<size_t>(L) * E;
    if (order_from_strp(f, order)) { how = "STRP profile"; return true; }
    if (order_from_rank_map(f, order)) { how = "rank map (STRP profile unusable)"; return true; }
    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    how = "expert id order (no usable profile)";
    return true;
}

}  // namespace strata::q4lite
