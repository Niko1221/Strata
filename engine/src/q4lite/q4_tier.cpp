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
        if (std::string(name) == "sq.expert_profile_strp" && v.size() >= 8 && std::memcmp(v.data(), "STRP", 4) == 0) {   // the records decoded: which field the order should follow
            uint32_t cnt = 0;
            std::memcpy(&cnt, v.data() + 4, 4);
            struct Rec { uint16_t il, eid; float p, pb; uint32_t bytes; };
            std::vector<Rec> rec;
            for (uint32_t i = 0; i < cnt && 8 + (static_cast<size_t>(i) + 1) * 16 <= v.size(); ++i) {
                const uint8_t* q = v.data() + 8 + static_cast<size_t>(i) * 16;
                Rec x;
                std::memcpy(&x.il, q, 2); std::memcpy(&x.eid, q + 2, 2); std::memcpy(&x.p, q + 4, 4); std::memcpy(&x.pb, q + 8, 4); std::memcpy(&x.bytes, q + 12, 4);
                rec.push_back(x);
            }
            double ratio_sum = 0; int ok = 0;
            for (const Rec& x : rec) if (x.p > 0 && x.bytes) { ratio_sum += static_cast<double>(x.pb) * x.bytes / x.p; ++ok; }
            std::snprintf(b, sizeof b, "  strp: %zu records; first (il %u, eid %u, p_hit %g, per_byte %g, bytes %u); mean of per_byte * bytes / p_hit = %g over %d records\n", rec.size(), rec.empty() ? 0u : rec[0].il, rec.empty() ? 0u : rec[0].eid, rec.empty() ? 0.0 : rec[0].p, rec.empty() ? 0.0 : rec[0].pb, rec.empty() ? 0u : rec[0].bytes, ok ? ratio_sum / ok : 0.0, ok);
            r += b;
            double tot_p = 0, tot_b = 0;
            for (const Rec& x : rec) { tot_p += x.p; tot_b += x.bytes; }
            std::vector<uint32_t> by_p(rec.size()), by_pb(rec.size());
            for (size_t i = 0; i < rec.size(); ++i) by_p[i] = by_pb[i] = static_cast<uint32_t>(i);
            std::stable_sort(by_p.begin(), by_p.end(), [&](uint32_t a, uint32_t c) { return rec[a].p > rec[c].p; });
            std::stable_sort(by_pb.begin(), by_pb.end(), [&](uint32_t a, uint32_t c) { return rec[a].pb > rec[c].pb; });
            for (double frac : {0.2, 0.3, 0.4, 0.5, 0.7, 0.9}) {   // the hit mass the card holds when it has this share of the expert bytes, by each order
                double bp = 0, mp = 0, bpb = 0, mpb = 0;
                for (uint32_t i : by_p) { if (bp + rec[i].bytes > frac * tot_b) break; bp += rec[i].bytes; mp += rec[i].p; }
                for (uint32_t i : by_pb) { if (bpb + rec[i].bytes > frac * tot_b) break; bpb += rec[i].bytes; mpb += rec[i].p; }
                std::snprintf(b, sizeof b, "  strp: card holds %2.0f %% of the bytes: p_hit order captures %.2f %% of the hit mass, per_byte order %.2f %%\n", frac * 100, 100.0 * mp / tot_p, 100.0 * mpb / tot_p);
                r += b;
            }
        }
    }
    return r;
}

namespace {
// `sq.expert_profile_strp`: "STRP", u32 count, then count records of 16 bytes: u16 layer, u16 expert, f32 p_hit, f32 p_hit_per_byte (= p_hit / slab bytes, the sort key), u32 slab bytes.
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
        std::memcpy(&sc, p + 8, 4);   // the hit rate per byte of the slab (p_hit / bytes), the owner's "STRP marginal hit per byte": a card of fixed size holds the most hits that way (the p_hit order, field 3, captures 0.4 to 0.9 points less of the hit mass at 20 to 30 percent of the bytes: --info)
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
