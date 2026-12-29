// engine/metal/tests/f16_auto_test.cpp - host unit test for per-generation STRATA_METAL_F16 auto-selection (U7 part 4).
#undef NDEBUG
#include "engine/f16_auto.h"

#include <cstdio>

using strata::metal_engine::f16_auto_for;

int main() {
    int fail = 0;
    auto check = [&](const char* path, bool streaming, bool is_m5, bool expect) {
        const bool got = f16_auto_for(path, streaming, is_m5);
        if (got != expect) {
            std::printf("FAIL f16_auto_for(%s, stream=%d, m5=%d) = %d, want %d\n",
                        path, (int) streaming, (int) is_m5, (int) got, (int) expect);
            ++fail;
        }
    };

    // M5 (is_m5 = true): must preserve exact existing policy (0 change on M5!)
    check("/models/trunk40-GSQ-RCO-Q3_K.gguf", false, true, false);
    check("/models/trunk40-GSQ-RCO-Q3_K.gguf", true, true, false);
    check("/models/trunk40-GSQ-RCO-Q3_K_XXS.gguf", false, true, false);
    check("/models/trunk40-GSQ-RCO-Q3_K_XL.gguf", false, true, false);
    check("/models/trunk40-GSQ-RCO-Q4_K_S.gguf", false, true, false);
    check("/models/trunk40-GSQ-RCO-Q4_K_S.gguf", true, true, false);
    check("/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", false, true, false);
    check("/models/trunk40-GSQ-RCO-IQ3_XXS.gguf", false, true, false);
    check("/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", true, true, true);
    check("/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", false, true, false);
    check("/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", false, true, true);
    check("/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", true, true, false);
    check("/models/Qwen4-35B-A3B-Q2_0-00001-of-00002.gguf", false, true, true);
    check("/models/Qwen4-35B-A3B-Compact-v3.gguf", false, true, false);

    // M1-M4 resident (is_m5 = false, streaming = false): K builds & IQ3_XXS auto-enable FP16 decode.
    check("/models/trunk40-GSQ-RCO-Q3_K.gguf", false, false, true);
    check("/models/trunk40-GSQ-RCO-Q3_K_XXS.gguf", false, false, true);
    check("/models/trunk40-GSQ-RCO-Q3_K_XL.gguf", false, false, true);
    check("/models/trunk40-GSQ-RCO-Q4_K_S.gguf", false, false, true);
    check("/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", false, false, true);
    check("/models/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf", false, false, true);
    check("/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", false, false, true);
    check("/models/trunk40-GSQ-RCO-IQ3_XXS.gguf", false, false, true);
    check("/models/trunk40-GSQ-RCO-IQ3_S.gguf", false, false, true);
    check("/models/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", false, false, false);
    check("/models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", false, false, false);
    check("/models/Qwen4-35B-A3B-Compact-v3.gguf", false, false, false);
    check("/models/trunk40-GSQ-RCO-IQ2_S.gguf", false, false, false);
    check("/models/trunk40-UD-IQ1_S.gguf", false, false, false);

    // M1-M4 streaming (is_m5 = false, streaming = true): only IQ4_XS keeps F16; streamed K builds stay FP32.
    check("/models/trunk40-GSQ-RCO-Q3_K.gguf", true, false, false);
    check("/models/trunk40-GSQ-RCO-Q3_K_XL.gguf", true, false, false);
    check("/models/trunk40-GSQ-RCO-Q4_K_S.gguf", true, false, false);
    check("/models/trunk40-GSQ-RCO-IQ3_XXS.gguf", true, false, false);
    check("/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", true, false, true);

    // Path with parent dir containing Q3_K should only inspect basename!
    check("/tmp/Q3_K/Qwen4-35B-A3B-Compact-v3.gguf", false, false, false);

    std::printf("f16_auto_test: %s (%d failed)\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail == 0 ? 0 : 1;
}
