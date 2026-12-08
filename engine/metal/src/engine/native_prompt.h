// Shared resident/streaming native .strata prompt configuration and scratch.
#pragma once

#include "mtl_rt.h"
#include "msl_libs.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata_metal {

struct NativePromptConfig {
    bool matrix = false, hilo = false;
    int ms = 4;
    int gu[3] = {16, 32, 4}, dn[3] = {32, 32, 4}; // TN, TK, SG
};

// q4m_mm.metal exports only these tile combinations. Keep the validation here,
// so resident and streaming prompts cannot request different/missing pipelines.
inline NativePromptConfig native_prompt_config(bool k4, bool balanced) {
    NativePromptConfig c;
    const char* mm = std::getenv("Q4M_PF_MM");
    c.matrix = k4 && !(mm && std::strcmp(mm, "0") == 0);
    if (!c.matrix) return c;
    const char* hl = std::getenv("Q4M_PF_HL");
    c.hilo = hl ? std::atoi(hl) != 0 : balanced;
    if (const char* e = std::getenv("Q4M_PF_MS")) {
        if (std::strcmp(e, "2") == 0) c.ms = 2;
        else if (std::strcmp(e, "4") != 0) std::fprintf(stderr, "strata metal: unsupported Q4M_PF_MS=%s; using 4\n", e);
    }
    if (const char* e = std::getenv("Q4M_PF_GU")) {
        int tn, tk, sg;
        if (std::sscanf(e, "%d,%d,%d", &tn, &tk, &sg) == 3 && (tn == 16 || tn == 32) && tk == 32 && sg == 4) {
            c.gu[0] = tn; c.gu[1] = tk; c.gu[2] = sg;
        } else std::fprintf(stderr, "strata metal: unsupported Q4M_PF_GU=%s; using 16,32,4\n", e);
    }
    if (const char* e = std::getenv("Q4M_PF_DN")) {
        int tn, tk, sg;
        if (std::sscanf(e, "%d,%d,%d", &tn, &tk, &sg) == 3 && tk == 32 &&
            ((tn == 32 && sg == 4) || (c.ms == 4 && tn == 32 && sg == 2) || (c.ms == 2 && tn == 64 && sg == 2))) {
            c.dn[0] = tn; c.dn[1] = tk; c.dn[2] = sg;
        } else std::fprintf(stderr, "strata metal: unsupported Q4M_PF_DN=%s; using 32,32,4\n", e);
    }
    return c;
}

inline NativePromptConfig prepare_native_prompt(mtl::Context& cx, int& lib, bool k4, bool balanced) {
    auto c = native_prompt_config(k4, balanced);
    if (c.matrix && lib < 0) {
        const auto kernels = lib_q4m_mm();
        lib = cx.compile(kernels.files, kernels.prelude);
    }
    return c;
}

struct NativePromptScratch {
    mtl::Buffer xr, gu, act, ye, group;
};

// Both paths supply their own allocator (resident workspace ownership or
// streaming arena measurement/placement). Only the pair path needs pair scratch.
template <class Alloc>
void alloc_native_prompt(NativePromptScratch& s, const NativePromptConfig& c, size_t rows,
                         int topk, int n, int nff, Alloc alloc) {
    s.xr = alloc(4 * rows * n);
    if (!c.matrix) {
        s.gu = alloc(4 * rows * topk * 2 * nff);
        s.act = alloc(4 * rows * topk * nff);
        s.ye = alloc(4 * rows * topk * n);
        s.group = alloc(4 * (776 + rows * topk));
    }
}

}  // namespace strata_metal
