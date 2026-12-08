// metal/tests/coop_probe.h - which element layout this GPU gives matmul2d's single-simdgroup right-input cooperative
// tensor: true = runs of 4 consecutive k at one n per lane (the M5), false = anything else (the M4: runs of 2 n at one
// k).  The kernels that fill right inputs per lane (mm_gu3, mm_down3, qsa_attn_mm, qsa_flash) take it as function
// constant 7.  COOP_K4=0/1 in the environment overrides.
#pragma once
#include "mtl_rt.h"

#include <cstdlib>

// Native q4m_mm kernels also use TN=16 and rely on the paired k+16 runs.
inline bool coop_k4(mtl::Context& cx, bool native = false) {
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
    const int lib = cx.compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    const char* tiles[] = {"coop_layout_16_64_32", "coop_layout_16_32_32", "coop_layout_16_16_32"};
    for (int t = 0; t < (native ? 3 : 2); ++t) {
        mtl::Pipeline p = cx.pipeline(lib, tiles[t]);
        mtl::Buffer out = cx.alloc(4 * 3 * 32 * 128 * 4);
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(out)};
        d.tg[0] = 32;
        cx.run({d});
        // Every lane has two halves of four consecutive k values at one n;
        // the second half starts k+16 (the paired-run quant decoders rely on it).
        const int* o = out.as<int>();
        bool ok = true;
        for (int l = 0; l < 32 && ok; ++l) {
            const int* q = o + l * 128 * 4;
            const int cap = q[2];
            if (cap <= 0 || cap > 128 || cap % 8 != 0) { ok = false; break; }
            for (int i = 0; i + 3 < cap && ok; i += 4)
                for (int j = 1; j < 4; ++j)
                    if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) { ok = false; break; }
            for (int i = 0; i < cap / 2 && ok; i += 4)
                if (q[(i + cap / 2) * 4] != q[i * 4] + 16 || q[(i + cap / 2) * 4 + 1] != q[i * 4 + 1] || (q[i * 4] & 31) >= 16)
                    ok = false;
        }
        cx.free(out);
        if (!ok) return false;
    }
    return true;
}
