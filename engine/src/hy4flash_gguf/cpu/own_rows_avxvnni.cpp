// AVX-VNNI tier of Strata's own CPU row kernels: the 256-bit AVX2 code with VEX-encoded AVX-VNNI byte dot products
// (see own_rows_x86.inc).  Compiled with -mavx2 -mf16c -mfma -mavxvnni (MSVC: /arch:AVX2; clang-cl: /arch:AVX2
// /clang:-mavxvnni), contraction off.  Only called after own_rows.cpp's cpuid probe says the CPU has AVX-VNNI.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#define OWN_VNNI 0
#define OWN_AVXVNNI 1
#include "own_rows_x86.inc"

namespace strata::hy4_flash::cpu::own_rows {
const Kernels& avxvnni_kernels() {
    static const Kernels k = {
        Tier::AvxVnni, "avxvnni", quant_x86,
        q4k_rows, q6k_rows, q8_0_rows,
        q2k_rows, q3k_rows, q5k_rows,
        iq2_xxs_rows, iq2_xs_rows, iq2_s_rows,
        iq3_xxs_rows, iq3_s_rows, iq4_xs_rows,
        mxfp4_rows, nvfp4_rows, q1_0_rows,
    };
    return k;
}
}  // namespace strata::hy4_flash::cpu::own_rows
