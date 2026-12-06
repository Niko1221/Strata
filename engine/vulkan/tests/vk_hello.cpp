// engine/vulkan/tests/vk_hello.cpp - Phase 1 smoke test: Context up, alloc,
// runtime-compile xprep.comp, dispatch, readback, compare to a CPU reference.
// Exit 0 = compile->pipeline->dispatch->readback works end to end.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s (coopmat=%d, maxbuf=%llu)\n", ctx.device_name().c_str(),
                 (int)ctx.has_cooperative_matrix(),
                 (unsigned long long)ctx.max_buffer_length());

    const uint32_t n = 256, n_tok = 2;
    std::vector<float> x((size_t)n * n_tok);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float)i * 0.01f);

    const size_t plane = (size_t)n_tok * n;
    const size_t xp_words = 4 * plane + plane / 16 + 3 * plane / 2 + 64;
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer bxp = ctx.alloc(xp_words * 4);
    std::memcpy(bx.ptr, x.data(), x.size() * 4);

    ctx.kernel_dir = "shaders";
    int lib = ctx.compile({"xprep.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "xprep");

    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(bxp));
    d.args.push_back(vk::Arg::V(n));
    d.args.push_back(vk::Arg::V(n_tok));
    const uint32_t ninv = (n / 16) * n_tok;
    d.grid[0] = (ninv + 255) / 256;
    d.tg[0] = 256;
    double gpu = ctx.run({d});
    std::fprintf(stderr, "xprep: %.3f ms (%u invocations)\n", gpu * 1e3, ninv);

    // CPU reference: kind-0 plane is a raw copy; s16 slot holds per-16 sums.
    const float* xp = bxp.as<float>();
    int bad = 0;
    for (size_t i = 0; i < x.size(); ++i)
        if (xp[i] != x[i] && ++bad < 5)
            std::fprintf(stderr, "raw mismatch at %zu: %g != %g\n", i, xp[i], x[i]);
    for (uint32_t t = 0; t < n_tok; ++t)
        for (uint32_t i = 0; i < n / 16; ++i) {
            float want = 0;
            for (int j = 0; j < 16; ++j) want += x[t * n + 16 * i + j];
            float got = xp[4 * plane + t * (n / 16) + i];
            if (std::fabs(got - want) > 1e-4 && ++bad < 5)
                std::fprintf(stderr, "s16 mismatch t=%u i=%u: %g != %g\n", t, i, got, want);
        }
    if (bad) {
        std::fprintf(stderr, "FAIL: %d mismatches\n", bad);
        return 1;
    }
    std::fprintf(stderr, "ok\n");
    return 0;
}
