// AVX-512 VNNI tier of Strata's own CPU row kernels: the AVX2 code with 256-bit VNNI byte dot products (see
// own_rows_x86.inc).  Compiled with -mavx2 -mf16c -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512vnni (MSVC:
// /arch:AVX512), contraction off.  Only called after the cpuid probe says the CPU and the OS support it.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#define OWN_VNNI 1
#include "own_rows_x86.inc"

namespace strata::hy4_flash::cpu::own_rows {
const Kernels& vnni_kernels() {
    static const Kernels k = {
        Tier::Vnni, "vnni", quant_x86,
        q4k_rows, q6k_rows, q8_0_rows,
        q2k_rows, q3k_rows, q5k_rows,
        iq2_xxs_rows, iq2_xs_rows, iq2_s_rows,
        iq3_xxs_rows, iq3_s_rows, iq4_xs_rows,
        mxfp4_rows, nvfp4_rows, q1_0_rows,
    };
    return k;
}
}  // namespace strata::hy4_flash::cpu::own_rows
