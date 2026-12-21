"""Tests for tools/check_isa_guard.py's policy (#795): which functions may hold wider-ISA instructions.  No binary, no GPU.

    python -m unittest tools.test_check_isa_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa_guard as G  # noqa: E402


class WideInstruction(unittest.TestCase):
    def test_evex_prefix_is_wide(self):
        self.assertTrue(G.is_wide(0x62, "vmovups", "zmm0, zmmword ptr [rcx]"))
        self.assertTrue(G.is_wide(0x62, "vpmullq", "xmm0, xmm0, xmm6"))      # EVEX with xmm0-15 operands only

    def test_vex_avx2_is_not(self):
        self.assertFalse(G.is_wide(0xC4, "vpinsrd", "xmm1, xmm1, dword ptr [r13 + r9*4 + 0x405fc0], 3"))
        self.assertFalse(G.is_wide(0xC5, "vmovdqu", "ymm0, ymmword ptr [r14]"))

    def test_avx_vnni_and_registers_above_15(self):
        self.assertTrue(G.is_wide(0xC4, "vpdpbusd", "ymm0, ymm1, ymm2"))
        self.assertTrue(G.is_wide(0xC5, "vpxor", "ymm17, ymm17, ymm17"))
        self.assertTrue(G.is_wide(0xC5, "kmovb", "k1, eax"))

    def test_strip_insn_prefix_catches_vex_vpdpbusd(self):
        mn, ops = G.strip_insn_prefix("{vex} vpdpbusd %ymm10,%ymm1,%ymm2")
        self.assertEqual(mn, "vpdpbusd")
        self.assertTrue(G.is_wide(0xC4, mn, ops))
        mn2, ops2 = G.strip_insn_prefix("data16 {evex} vpdpwssd %zmm0,%zmm1,%zmm2")
        self.assertEqual(mn2, "vpdpwssd")
        self.assertTrue(G.is_wide(0x62, mn2, ops2))


class Policy(unittest.TestCase):
    def test_kernel_in_an_anonymous_namespace_of_a_wide_file_is_fine(self):
        self.assertIsNone(G.judge("??$gu_rows@$0BA@$00@?A0xa1d599f5@cpu@kernels@strata@@YAXXZ",
                                  "strata_kernels_cpu:iq_avx512.cpp.obj", "", False, False, False))
        self.assertIsNone(G.judge("strata::kernels::cpu::(anonymous namespace)::gu_rows<18, 1>(int)", None, "", False,
                                  False, True))

    def test_trellis_rows_entry_point_is_fine(self):
        """#3358: tq_avx512.cpp's rows function is behind cpu_avx512_ok() like the other wide kernels."""
        name = "strata::kernels::cpu::tq_detail::tq_rows_avx512(int, unsigned char const*, unsigned long, int)"
        self.assertIsNone(G.judge(name, "tq_avx512.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(name, "tq_cpu.cpp.o", "", False, False, True))      # the same code elsewhere is not

    def test_listed_public_entry_point_is_fine(self):
        self.assertIsNone(G.judge("?act_quant_q8_1@cpu@kernels@strata@@YAXPEBMHAEAUActQ@123@@Z",
                                  "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))

    def test_the_probe_must_not_be_wide(self):
        self.assertIsNotNone(G.judge("?cpu_features@cpu@kernels@strata@@YA?AUCpuFeatures@123@XZ",
                                     "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::cpu_features()", None, "", False, False, True))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::iq512_supported(int)", None, "", False, False, True))

    def test_weak_symbol_is_a_violation_even_in_a_wide_file(self):
        why = G.judge("std::vector<float, std::allocator<float> >::_M_realloc_insert(float const&)", None, "", False,
                      True, True)
        self.assertIn("weak", why)

    def test_wide_code_in_another_object_is_a_violation(self):
        self.assertIsNotNone(G.judge("?f@@YAXXZ", "strata_kernels_cpu:pool.cpp.obj", "", False, False, False))

    def test_msvc_vectorizer_guard_is_accepted(self):
        self.assertIsNone(G.judge("?bench@@YAHXZ", "iq_avx2_parity.cpp.obj", "", True, False, False))

    def test_sk_avx512_namespace_is_scoped_to_avx512_tier(self):
        elf = "strata::quant::sk::avx512::dot_sk_q8_1_row(unsigned char const*, strata::quant::sk::SkCode, strata::quant::sk::BlockQ8_1_G64 const*, unsigned long)"
        msvc = "?dot_sk_q8_1_row@avx512@sk@quant@strata@@YAMPEBEW4SkCode@234@PEBUBlockQ8_1_G64@234@_K@Z"
        self.assertIsNone(G.judge(elf, "sk_codecs_avx512.cpp.o", "", False, False, True))
        self.assertIsNone(G.judge(elf, None, "", False, False, True))
        self.assertIsNone(G.judge(msvc, "nemochonk_core:sk_codecs_avx512.cpp.obj", "", False, False, False))
        self.assertIsNotNone(G.judge(elf, "sk_codecs_avx2.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(elf, "sk_codecs_avx512.cpp.o", "", False, True, True))
        avx2_elf = "strata::quant::sk::avx2::dot_sk_q8_1_row(unsigned char const*, strata::quant::sk::SkCode, strata::quant::sk::BlockQ8_1_G64 const*, unsigned long)"
        self.assertIsNotNone(G.judge(avx2_elf, None, "", False, False, True))

    def test_ncx_wide_entrypoints_and_non_wide_rejection(self):
        cases = (
            ("ncx::cpux::post128_avx512(float*, int)", "ncx_cpu_expert_avx512.cpp.o"),
            ("ncx::cpux::rows_dot_avx512(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, float*)", "ncx_cpu_expert_avx512.cpp.o"),
            ("ncx::cpux::rows_dot_q_avx512vnni(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", "ncx_cpu_expert_avx512vnni.cpp.o"),
            ("ncx::cpux::rows_dot_q_avxvnni(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", "ncx_cpu_expert_avx2q.cpp.o"),
            ("ncx::cpux::rows_dot_qm_avxvnni(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const* const*, ncx::cpux::QAct const*, int, float* const*)", "ncx_cpu_expert_avx2q.cpp.o"),
            ("void ncxv::ukr512<1>(float const*, unsigned long, float const*, float const*, int, float*, unsigned long, bool)", None),
        )
        for name, obj in cases:
            self.assertIsNone(G.judge(name, obj, "", False, False, True), (name, obj))
        self.assertIsNotNone(G.judge("ncx::cpux::quant_act_code_avx2(float const*, int, int, signed char*, signed char*, signed char*, float*, float*)", "ncx_cpu_expert_avx2q.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge("ncx::cpux::rows_dot_q_avx2(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", "ncx_cpu_expert_avx2q.cpp.o", "", False, False, True))
        self.assertIsNone(G.judge("ncx::cpux::ncx_avxvnni::rows_dot_q_impl(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", "ncx_cpu_expert_avx2q.cpp.o", "", False, False, True))
        self.assertIsNone(G.judge("ncx::cpux::ncx_avxvnni::rows_dot_q_impl(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", None, "", False, False, True))
        self.assertIsNotNone(G.judge("ncx::cpux::ncx_avx2_plain::rows_dot_q_impl(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", "ncx_cpu_expert_avx2q.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge("ncx::cpux::ncx_avx2_plain::rows_dot_q_impl(ncx::cpux::Tables const&, int, unsigned char const*, int, int, int, int, float const*, ncx::cpux::QAct const&, float*)", None, "", False, False, True))
        self.assertIsNotNone(G.judge("ncx::cpux::(anonymous namespace)::helper()", "ncx_cpu_expert_avx2q.cpp.o", "", False, False, True))


if __name__ == "__main__":
    unittest.main()
