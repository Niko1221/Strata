// Host-only checks for the shared native prefill configuration and scratch plan.
#include "engine/native_prompt.h"
#include "engine/prompt_dq.h"
#include <cstdio>
#include <vector>

using namespace strata_metal;

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
        failed += !ok;
    };
    for (const char* key : {"Q4M_PF_MM", "Q4M_PF_HL", "Q4M_PF_MS", "Q4M_PF_GU", "Q4M_PF_DN"}) unsetenv(key);
    auto c = native_prompt_config(true, false);
    check(c.matrix && !c.hilo && c.ms == 4 && c.gu[0] == 16 && c.dn[0] == 32, "default Compact tiles");
    check(native_prompt_config(true, true).hilo, "Balanced activates hi/lo");
    setenv("Q4M_PF_HL", "0", 1);
    check(!native_prompt_config(true, true).hilo, "hi/lo override");
    unsetenv("Q4M_PF_HL");
    setenv("Q4M_PF_MS", "3", 1);
    setenv("Q4M_PF_GU", "0,32,4", 1);
    setenv("Q4M_PF_DN", "64,32,4", 1);
    c = native_prompt_config(true, false);
    check(c.ms == 4 && c.gu[0] == 16 && c.gu[1] == 32 && c.gu[2] == 4 &&
          c.dn[0] == 32 && c.dn[1] == 32 && c.dn[2] == 4, "invalid overrides use exported defaults");
    setenv("Q4M_PF_MS", "2", 1);
    setenv("Q4M_PF_GU", "32,32,4", 1);
    setenv("Q4M_PF_DN", "64,32,2", 1);
    c = native_prompt_config(true, false);
    check(c.ms == 2 && c.gu[0] == 32 && c.dn[0] == 64 && c.dn[2] == 2, "valid MS=2 alternate");
    setenv("Q4M_PF_DN", "32,32,2", 1);
    check(native_prompt_config(true, false).dn[2] == 4, "MS=2 rejects MS=4-only down tile");
    setenv("Q4M_PF_MM", "0", 1);
    auto pair = native_prompt_config(true, true);
    check(!pair.matrix && !pair.hilo, "forced pair fallback");
    unsetenv("Q4M_PF_MM");
    check(!native_prompt_config(false, true).matrix, "automatic pair fallback without K4");

    // No GPU is needed: the caller's allocator records the requested byte counts.
    std::vector<size_t> sizes;
    auto alloc = [&](size_t bytes) { sizes.push_back(bytes); mtl::Buffer b; b.bytes = bytes; return b; };
    NativePromptScratch matrix_scratch, pair_scratch;
    alloc_native_prompt(matrix_scratch, c, 64, 8, 2048, 640, alloc);
    check(sizes.size() == 1 && matrix_scratch.xr.bytes == 4 * 64 * 2048 &&
          !matrix_scratch.gu.bytes && !matrix_scratch.act.bytes && !matrix_scratch.ye.bytes &&
          !matrix_scratch.group.bytes, "matrix mode allocates only native rotated rows");
    sizes.clear();
    alloc_native_prompt(pair_scratch, pair, 64, 8, 2048, 640, alloc);
    check(sizes.size() == 5 && pair_scratch.gu.bytes == 4 * 64 * 8 * 2 * 640 &&
          pair_scratch.act.bytes == 4 * 64 * 8 * 640 && pair_scratch.ye.bytes == 4 * 64 * 8 * 2048 &&
          pair_scratch.group.bytes == 4 * (776 + 64 * 8), "pair mode allocates the pair-specific scratch");
    check(prompt_dq_unit(ref::NVFP4) == 16 && prompt_dq_unit(ref::IQ3_XXS) == 16 &&
          prompt_dq_unit(ref::Q8_0) == 32 && prompt_dq_unit(ref::Q4_K) == 32,
          "dense dequant units match quant.metal");
    return failed ? 1 : 0;
}
