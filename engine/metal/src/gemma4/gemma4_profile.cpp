// metal/src/gemma4/gemma4_profile.cpp - see gemma4_profile.h.  Modeled on
// q36_metal.cpp::save_expert_profile, as a standalone unit the Gemma engine calls; q36 code is untouched.
#include "gemma4_profile.h"

#include <cstdio>
#include <cstring>

namespace strata::metal_gemma4 {

bool save_expert_profile(const std::string& path,
                         const std::vector<std::pair<uint16_t, uint16_t>>& pairs,
                         std::string& err,
                         int n_layers,
                         int n_expert) {
    for (const auto& p : pairs) {
        if (p.first >= n_layers || p.second >= n_expert) {
            err = "save_expert_profile: pair (" + std::to_string(p.first) + ", " + std::to_string(p.second) +
                  ") is outside " + std::to_string(n_layers) + "x" + std::to_string(n_expert);
            return false;
        }
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot open profile for write: " + path;
        return false;
    }
    const char magic[4] = {'S', 'T', 'R', 'P'};
    const uint32_t hdr[5] = {(uint32_t) 1, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) 0,
                             (uint32_t) pairs.size()};
    bool ok = std::fwrite(magic, 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5;
    for (const auto& p : pairs) {
        const uint16_t pair[2] = {p.first, p.second};
        if (ok && std::fwrite(pair, 2, 2, f) != 2) ok = false;
    }
    std::fclose(f);
    if (!ok) {
        err = "failed writing profile: " + path;
        return false;
    }
    return true;
}

bool load_expert_profile(const std::string& path,
                         int n_layers,
                         int n_expert,
                         std::vector<std::pair<uint16_t, uint16_t>>& pairs,
                         std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open profile for read: " + path;
        return false;
    }
    char magic[4];
    uint32_t hdr[5];
    const bool hdr_ok = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, 4, 5, f) == 5;
    if (!hdr_ok || std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "profile is not an STRP file: " + path;
        return false;
    }
    if (hdr[0] != 1 || (int) hdr[1] != n_layers || (int) hdr[2] != n_expert) {
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "profile %s is %u layers x %u experts version %u, not %d layers x %d experts version 1",
                      path.c_str(), hdr[1], hdr[2], hdr[0], n_layers, n_expert);
        std::fclose(f);
        err = msg;
        return false;
    }
    pairs.clear();
    pairs.reserve(hdr[4]);
    for (uint32_t i = 0; i < hdr[4]; ++i) {
        uint16_t p[2];
        if (std::fread(p, 2, 2, f) != 2) {
            std::fclose(f);
            err = "profile truncated at pair " + std::to_string(i) + ": " + path;
            return false;
        }
        if (p[0] >= n_layers || p[1] >= n_expert) {
            std::fclose(f);
            err = "profile pair (" + std::to_string(p[0]) + ", " + std::to_string(p[1]) + ") is outside " +
                  std::to_string(n_layers) + "x" + std::to_string(n_expert) + ": " + path;
            return false;
        }
        pairs.push_back({p[0], p[1]});
    }
    std::fclose(f);
    return true;
}

}  // namespace strata::metal_gemma4
