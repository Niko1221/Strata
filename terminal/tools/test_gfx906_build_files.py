"""#3172 #3271: the gfx906 (HIP wave64 compat) build stays buildable. The real check is a compile for gfx906 (done on a box with ROCm: the
`strata` target links); these cover what a text check can: the pieces of CMakeLists.txt / cmake/*.cmake a 0.1.44+ gfx906 build was missing."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# CMakeLists.txt is cut into cmake/*.cmake macros (cleanup 5.4): the text checks read all of them
HIP_TEXT = (ROOT.parent / "engine" / "cmake" / "backends" / "hip.cmake").read_text(encoding="utf-8").replace("\r\n", "\n")
TEXT = "\n".join(p.read_text(encoding="utf-8").replace("\r\n", "\n")
                 for p in [ROOT.parent / "engine" / "CMakeLists.txt", *sorted((ROOT.parent / "engine" / "cmake").glob("*.cmake")), *sorted((ROOT.parent / "engine" / "cmake" / "backends").glob("*.cmake"))])


class Gfx906CMake(unittest.TestCase):
    def test_qwen35_is_not_built_for_gfx906(self):
        # q36_engine.cu calls cublasSgemm / cublasGemmStridedBatchedEx, which the wave64 compat layer does not map; main() guards every use
        # with STRATA_HAVE_QWEN35, so leaving the library out gives a gfx906 build that links
        block = re.search(r"if\(NOT STRATA_HIP_GFX906\)\n  add_library\(strata_qwen35.*?target_compile_definitions\(strata PRIVATE STRATA_HAVE_QWEN35=1\)\n  endif\(\)", TEXT, re.S)
        self.assertIsNotNone(block)
        self.assertIn("add_executable(strata-q36 ", block.group(0))
        self.assertIn("target_link_libraries(strata PRIVATE strata_qwen35)", block.group(0))

    def test_every_use_of_qwen35_in_the_engine_is_guarded(self):
        text = (ROOT.parent / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
        for match in re.finditer(r"qwen35::|strata/qwen35/engine\.hpp", text):
            before = text[:match.start()]
            self.assertGreater(before.rfind("#if defined(STRATA_HAVE_QWEN35)"), before.rfind("#endif"), match.group(0))

    def test_the_compat_build_reports_archs_and_cannot_run(self):
        # #7440: the terminal's Automatic card choice and setup's card detection read `arch gfx…, N GiB` and
        # `cannot run:` back out of `strata-device --list-devices`.  A gfx906 build printed only "compute capability
        # 9.0, 32.0 GiB", so on a gfx906 box the fit had no card to follow while the engine skipped the card it has no
        # code for by itself.  Both lines read STRATA_HIP_ARCHS, the list the wave32 backend exports as well.
        start = HIP_TEXT.index("macro(strata_hip_gfx906_toolchain)")
        block = HIP_TEXT[start:HIP_TEXT.index("endmacro()", start)]
        self.assertIn('string(REPLACE ";" "," _strata_hip_archs_list "${CMAKE_HIP_ARCHITECTURES}")', block)
        self.assertIn('add_compile_definitions(STRATA_HIP_ARCHS="${_strata_hip_archs_list}")', block)
        dev = (ROOT.parent / "engine" / "src" / "core" / "device.cu").read_text(encoding="utf-8").replace("\r\n", "\n")
        hpp = (ROOT.parent / "engine" / "include" / "strata" / "core" / "device.hpp").read_text(encoding="utf-8").replace("\r\n", "\n")
        self.assertIn("#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)\n#define STRATA_HIP_ARCH_REPORTING 1", hpp)
        # the arch line of the probe, and the "cannot run" line, are the reporting switch's, not wave32's alone
        self.assertIn('#if defined(STRATA_HIP_ARCH_REPORTING)\n    std::snprintf(buf, sizeof(buf), "arch %s, %.1f GiB, wave%d"', dev)
        self.assertIn("std::string gpu_arch_problem(int ordinal) {\n#if defined(STRATA_HIP_ARCH_REPORTING)", dev)
        self.assertIn("const char* compiled_gpu_archs() {\n#if defined(STRATA_HIP_ARCH_REPORTING)", dev)
        # arch_problem (the text of the refusal) sits in the block that the switch opens, with the arch list checked there
        self.assertIn("#if defined(STRATA_HIP_ARCH_REPORTING)\n#if !defined(STRATA_HIP_ARCHS)", dev)
        self.assertGreater(dev.index("std::string arch_problem"), dev.index("#if defined(STRATA_HIP_ARCH_REPORTING)\n#if !defined(STRATA_HIP_ARCHS)"))
        # the wave check follows the backend: wave32 kernels need wave32, the compat layer needs wave64
        self.assertIn("Strata's HIP kernels need wave32", dev)
        self.assertIn("the gfx906 compat build needs wave64", dev)

    def test_the_compat_build_refuses_a_wrong_card_with_the_plain_sentence(self):
        # device.hpp promises that device_info throws on a card the binary cannot run; the gfx906 branch only set d.arch
        # and left the card to fail at its first kernel launch with hipErrorInvalidDeviceFunction.  The start's
        # used-card check and the probe's summary were wave32-only as well, and a HIP build without a card still said
        # it "needs an NVIDIA GPU".
        dev = (ROOT.parent / "engine" / "src" / "core" / "device.cu").read_text(encoding="utf-8").replace("\r\n", "\n")
        gen = (ROOT.parent / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
        main = (ROOT.parent / "engine" / "src" / "core" / "device_main.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
        start = dev.index("#if defined(STRATA_HIP_GFX906)")
        block = dev[start:dev.index("#elif defined(STRATA_USE_HIP)", start)]
        self.assertIn("if (const std::string why = arch_problem(p, ordinal); !why.empty()) throw CudaError(why, -1);", block)
        self.assertIn("#if defined(STRATA_HIP_ARCH_REPORTING)\n        throw CudaError(std::string(\"no HIP device is present; "
                      "this engine was compiled for \") + STRATA_HIP_ARCHS, -1);", dev)
        self.assertIn("#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)\n    {\n"
                      "        // every GPU this run uses must be an architecture the binary has code for", gen)
        self.assertIn('"  HIP arch            %s wave%d (compiled for %s)\\n"', main)
        self.assertIn("d.arch.c_str(), d.warp_size,", main)

    def test_the_f16_stub_is_in_the_gfx906_build(self):
        # 0.2.16: llama.cpp's MMQ (and with it the trellis overlay and the W4A4 unit) is out of the tree; strata_pf_own, Strata's own prompt
        # kernels, takes moe_f16_kq.cu and moe_p1a.cu on gfx906 (moe_fused_iq.cu calls them), and every .cu of src/ is compiled as HIP
        own = re.search(r"macro\(strata_cuda_pf_own\).*?endmacro\(\)", TEXT, re.S)
        self.assertIsNotNone(own)
        block = own.group(0)[own.group(0).index("if(STRATA_HIP_GFX906)"):]
        self.assertIn("target_sources(strata_pf_own PRIVATE src/prefill/moe_f16_kq.cu)", block)
        self.assertIn("target_sources(strata_pf_own PRIVATE src/prefill/moe_p1a.cu)", block)
        tail = HIP_TEXT[HIP_TEXT.index("# HIP gfx906: every CUDA source"):]
        self.assertIn("set_source_files_properties(${_strata_cu} PROPERTIES LANGUAGE HIP)", tail)
        self.assertNotIn("strata_mmq", TEXT.replace("strata_mmq_ids", ""))

if __name__ == "__main__":
    unittest.main()
