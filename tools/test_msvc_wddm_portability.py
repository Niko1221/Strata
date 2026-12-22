#!/usr/bin/env python3
"""Unit tests for tools/validators/msvc_wddm_portability.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATORS_DIR = HERE / "validators"
if str(VALIDATORS_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATORS_DIR))

from msvc_wddm_portability import main as portability_main  # noqa: E402
from msvc_wddm_portability import run_validator, scan_unit  # noqa: E402


def _rules(src: str, name: str = "test.cu") -> list[tuple[str, int]]:
    return [(f.rule, f.line) for f in scan_unit(name, list(enumerate(src.splitlines(), 1)), src)]


class PortabilityValidatorTests(unittest.TestCase):
    def test_clean_guarded_cuda_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clean_kernel.cu"
            src.write_text(
                "\n".join(
                    [
                        "#if defined(__linux__)",
                        "#include <dlfcn.h>",
                        "#include <unistd.h>",
                        "#endif",
                        "void launch(const cudaDeviceProp& prop) {",
                        '  const char* msg = "cuGreenCtxCreate(prefill) failed";',
                        "  int sm_count = prop.multiProcessorCount;",
                        "  int ok = 0;",
                        "  cuDeviceGetAttribute(&ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0);",
                        "  if (ok) { cuMemAddressReserve(nullptr, 0, 0, 0, 0); }",
                        "}",
                        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200",
                        '__device__ void f() { asm volatile("mma.sync.aligned.mxf8f6f4"); }',
                        "#endif",
                    ]
                ),
                encoding="utf-8",
            )
            code, payload = run_validator([src], strict=True)
            self.assertEqual(code, 0, payload)
            self.assertTrue(payload["passed"])
            self.assertIsNone(payload["failure_class"])

    def test_catches_msvc_and_non_5090_traps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "broken_5090_only.cu"
            bad.write_text(
                "\n".join(
                    [
                        "#include <unistd.h>",
                        "__attribute__((always_inline)) void fast() {}",
                        "void split() { int sm_count = 170; }",
                        '__device__ void raw_ptx() { asm volatile("tcgen05.mma"); }',
                    ]
                ),
                encoding="utf-8",
            )
            code, payload = run_validator([bad])
            self.assertEqual(code, 1)
            self.assertFalse(payload["passed"])
            rules = {f["rule"] for f in payload["findings"]}  # type: ignore[index]
            self.assertIn("msvc_posix_header", rules)
            self.assertIn("msvc_gnu_ext", rules)
            self.assertIn("cuda_hardcoded_5090_sms", rules)
            self.assertIn("cuda_unguarded_arch_ptx", rules)

    def test_scans_unified_patch_added_lines_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            patch = Path(td) / "pr.patch"
            patch.write_text(
                "\n".join(
                    [
                        "diff --git a/src/foo.cu b/src/foo.cu",
                        "--- a/src/foo.cu",
                        "+++ b/src/foo.cu",
                        "@@ -10,3 +10,4 @@",
                        " void ok() {",
                        "-  int old_bad = 170;",
                        "+  int sm_count = 170;",
                        " }",
                    ]
                ),
                encoding="utf-8",
            )
            code, payload = run_validator([patch])
            self.assertEqual(code, 1)
            self.assertEqual(payload["failure_class"], "cuda_hardcoded_5090_sms")

    def test_hip_and_underspecified_guards(self) -> None:
        call = "cudaFuncGetAttributes(&fa, kernel);"
        self.assertEqual(_rules("#if WIDTH > 8\n" + call + "\n#endif"), [("hip_cuda_attributes", 2)])
        for guard in (
            "#ifndef __HIPCC__",
            "#if !defined(__HIPCC__) && WIDTH > 8",
            "#if defined(__HIPCC__) || defined(STRATA_USE_HIP)\nreturn false;\n#else",
        ):
            self.assertEqual(_rules(guard + "\n" + call + "\n#endif"), [])
        self.assertEqual(_rules("#if !defined(__HIPCC__) || OTHER\n" + call), [("hip_cuda_attributes", 2)])
        self.assertEqual(_rules("#ifdef __HIPCC__\n" + call), [("hip_cuda_attributes", 2)])

    def test_msvc_branch_direction_and_scoping(self) -> None:
        src = """#ifdef _WIN32
_putenv_s(k,v);
#elif OTHER
setenv(k,v,1);
#else
unsetenv(k);
#endif
#if !defined(_WIN32)
setenv(k,v,1);
#else
unsetenv(k);
#endif
__atomic_load_n(p, order);"""
        self.assertEqual(_rules(src), [("msvc_environment", 11), ("msvc_atomic", 13)])

    def test_braced_range_and_comments(self) -> None:
        src = '/* setenv(\n cudaFuncAttributes fa; */\nputs("unsetenv(x)");\nfor (int i : {1, 2}) {}'
        self.assertEqual(_rules(src), [("msvc_initializer_list", 4)])
        self.assertEqual(_rules("#include <initializer_list>\n" + src), [])

    def test_strict_requires_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.cu"
            self.assertEqual(run_validator([missing], strict=True)[1]["failure_class"], "missing_source")
            self.assertEqual(run_validator([Path(td)], strict=True)[1]["failure_class"], "empty_scan")

    def test_patch_context_and_hunk_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.diff"
            p.write_text(
                """--- a/test.cu
+++ b/test.cu
@@ -1,2 +1,3 @@
 setenv(k,v,1);
 #ifndef __HIPCC__
+cudaFuncAttributes guarded;
@@ -20,1 +21,2 @@
 // no guard here
+cudaFuncAttributes exposed;
""",
                encoding="utf-8",
            )
            code, report = run_validator([p], strict=True)
            self.assertEqual(code, 1)
            self.assertEqual([(x["rule"], x["line"]) for x in report["findings"]], [("hip_cuda_attributes", 22)])

    def test_cli_json_output_and_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "ok.cpp"
            src.write_text("int add(int a, int b) { return a + b; }\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = portability_main([str(src), "--strict", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["metrics"]["error_count"], 0.0)


if __name__ == "__main__":
    unittest.main()
