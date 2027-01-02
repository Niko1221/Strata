// AVX2 + F16C tier of Strata's own CPU row kernels (see own_rows_x86.inc).  Compiled with /arch:AVX2 or -mavx2 -mf16c,
// floating-point contraction off.  Only called after own_rows.cpp's cpuid probe says the CPU has the features.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#define OWN_VNNI 0
#include "own_rows_x86.inc"

namespace strata::hy4_flash::cpu::own_rows {
const Kernels& avx2_kernels() {
    static const Kernels k = {
        Tier::Avx2, "avx2", quant_x86,
        q4k_rows, q6k_rows, q8_0_rows,
        q2k_rows, q3k_rows, q5k_rows,
        iq2_xxs_rows, iq2_xs_rows, iq2_s_rows,
        iq3_xxs_rows, iq3_s_rows, iq4_xs_rows,
        mxfp4_rows, nvfp4_rows, q1_0_rows,
    };
    return k;
}
}  // namespace strata::hy4_flash::cpu::own_rows
