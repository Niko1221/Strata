// sycl/include/strata/core/sycl_hc_q8.hpp - X1-Arc strict dual-Q8_0 guard for STRATA_HC_Q8=1 on SYCL.
//
// Reads the GGUF tensor directories and accepts a hyper-connection pair (down + up) ONLY when BOTH matrices
// of that pair are stored natively as Q8_0 (ggml type 8) in the file. Non-Q8_0 matrices (BF16, Q4_K, Q6_K,
// etc. in mixed Unsloth UD-IQ files) are never re-quantized to Q8_0.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

inline bool sycl_hc_q8_dual_names(const std::vector<std::string>& shards, std::set<std::string>& out,
                                  std::string& err) {
    out.clear();
    try {
        std::map<std::string, unsigned> seen_mask;  // prefix -> bit 0 = down is Q8_0, bit 1 = up is Q8_0
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (tensor.type != 8 || tensor.shape.size() != 2 || tensor.shape[0] == 0 ||
                    tensor.shape[1] == 0 || (tensor.shape[0] % 32) != 0)
                    continue;
                const auto& name = tensor.name;
                if (name == "output_hc_down.weight") {
                    seen_mask["output_hc_"] |= 1u;
                } else if (name == "output_hc_up.weight") {
                    seen_mask["output_hc_"] |= 2u;
                } else if (name.rfind("blk.", 0) == 0) {
                    static constexpr const char* kDownSuf[] = {".hc_attn_down.weight", ".hc_ffn_down.weight"};
                    static constexpr const char* kUpSuf[] = {".hc_attn_up.weight", ".hc_ffn_up.weight"};
                    static constexpr const char* kPrefSuf[] = {".hc_attn_", ".hc_ffn_"};
                    for (int h = 0; h < 2; ++h) {
                        const std::string ds(kDownSuf[h]);
                        const std::string us(kUpSuf[h]);
                        if (name.size() > ds.size() && name.compare(name.size() - ds.size(), ds.size(), ds) == 0) {
                            seen_mask[name.substr(0, name.size() - ds.size()) + kPrefSuf[h]] |= 1u;
                        } else if (name.size() > us.size() && name.compare(name.size() - us.size(), us.size(), us) == 0) {
                            seen_mask[name.substr(0, name.size() - us.size()) + kPrefSuf[h]] |= 2u;
                        }
                    }
                }
            }
        }
        for (const auto& [prefix, mask] : seen_mask) {
            if (mask == 3u) {
                out.insert(prefix + "down.weight");
                out.insert(prefix + "up.weight");
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("sycl_hc_q8_dual_names: ") + e.what();
        return false;
    }
}

inline bool sycl_add_hc_skip(const std::vector<std::string>& shards, const std::string& pack_dir,
                             std::set<std::string>& skip, std::string& err) {
    std::set<std::string> dual;
    if (!sycl_hc_q8_dual_names(shards, dual, err)) return false;
    if (dual.empty()) return true;
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return true;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (dual.count(n)) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

}  // namespace strata::core
