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

bool expert_hot_order(const Q4File& f, std::vector<uint32_t>& order, std::string& how) {
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    const size_t n = static_cast<size_t>(L) * E;
    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    how = "expert id order";
    return true;
}

}  // namespace strata::q4lite
