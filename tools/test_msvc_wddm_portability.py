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
    def test_inverted_windows_include(self) -> None:
        for condition, expected in [("!defined(_WIN32)", []), ("defined(_WIN32)", [("msvc_posix_header", 4)])]:
            src = f"""#if defined(__APPLE__)
#include <crt_externs.h>
#elif {condition}
#include <unistd.h>
#endif"""
            self.assertEqual(_rules(src), expected)

    def test_branch_direction_for_posix_and_gnu(self) -> None:
        for statement, rule in [
            ("#include <unistd.h>", "msvc_posix_header"),
            ("munmap(ptr, len);", "msvc_posix_api"),
            ("int x = __builtin_ctz(i);", "msvc_gnu_ext"),
            ("int v = ({ int y = 1; y; });", "msvc_gnu_stmt_expr"),
        ]:
            with self.subTest(rule=rule):
                self.assertEqual(_rules(f"#ifdef _WIN32\n{statement}\n#endif"), [(rule, 2)])
                self.assertEqual(_rules(f"#ifndef _WIN32\n{statement}\n#else\n{statement}\n#endif"), [(rule, 4)])
                self.assertEqual(_rules(f"#if defined(__GNUC__)\n#endif\n// _WIN32\n{statement}"), [(rule, 4)])
                self.assertEqual(_rules(f"#if OTHER || !defined(_WIN32)\n{statement}"), [(rule, 2)])
                self.assertEqual(_rules(f"#if !defined(_WIN32) && (A || B)\n{statement}"), [])

    def test_local_device_switch_tracks_value_separately_from_defined(self) -> None:
        switch = ("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && TOOLKIT\n"
                  "#define DEVICE 1\n#else\n#define DEVICE 0\n#endif\n")
        probe = 'asm("tcgen05.mma");'
        for condition, present in (("DEVICE", False), ("defined(DEVICE)", True),
                                   ("!DEVICE", True), ("DEVICE || EXTRA", True)):
            with self.subTest(condition=condition):
                src = switch + f"#if {condition}\n{probe}\n#endif"
                self.assertEqual(_rules(src), [("cuda_unguarded_arch_ptx", 7)] if present else [])
        self.assertEqual(_rules(switch.replace(">= 1200", "< 1200") +
                                f"#if DEVICE\n{probe}\n#endif"), [("cuda_unguarded_arch_ptx", 7)])

    def test_unknown_macro_changes_keep_diagnostics(self) -> None:
        src = '#define FAST 0\n{}\n#if FAST\nasm("tcgen05.mma");\n#endif'
        for change in ("#undef FAST\n#define FAST 1", "#define FAST FEATURE",
                       "#if OPTION\n#define FAST 1\n#endif", '#include "options.h"',
                       '#pragma pop_macro("FAST")', "#define FAST 0 \\\n || 1"):
            with self.subTest(change=change):
                self.assertEqual(_rules(src.format(change)), [("cuda_unguarded_arch_ptx", 4 + change.count("\n"))])
        self.assertEqual(_rules(src.format("#if 0\n#define FAST 1\n#endif")), [])

    def test_nested_guards_and_continuations(self) -> None:
        src = """#if defined(_WIN32)
# if defined(__linux__) || \\
    defined(__APPLE__)
#include <unistd.h>
# elif OTHER
#include <unistd.h>
# else
#include <unistd.h>
# endif
#endif"""
        self.assertEqual(_rules(src), [("msvc_posix_header", 6), ("msvc_posix_header", 8)])
        ext = "using v = float __attribute__((ext_vector_type(2)));"
        self.assertEqual(_rules("#if defined(__HIP_DEVICE_COMPILE__) && GFX\n" + ext), [])
        self.assertEqual(_rules("#if defined(__HIPCC__)\n" + ext + "\n#else\n" + ext), [("msvc_gnu_ext", 4)])

    def test_comments_and_literals_never_supply_evidence(self) -> None:
        src = '''/*
#include <unistd.h>
__builtin_ctz(i);
*/
auto message = R"str(
#include <unistd.h>
sm_count = 170;
)str";
puts("https://server"); munmap(p, size); // _WIN32
puts("fallback"); cuMemCreate(handle, size, opts, 0);
'''
        self.assertEqual(_rules(src), [("msvc_posix_api", 9), ("wddm_cuda_no_fallback", 10)])

    def test_ptx_requires_an_assembly_template(self) -> None:
        op = "mma.sync.aligned.mxf8f6f4"
        self.assertEqual(_rules(f'printf("BW ({op})");'), [])
        self.assertEqual(_rules(f'// asm volatile("{op}");'), [])
        self.assertEqual(_rules(f'asm volatile(\n"part " /* note */\n"{op}");'), [("cuda_unguarded_arch_ptx", 3)])
        self.assertEqual(_rules('asm volatile(R"ptx(\ntcgen05.mma;\n)ptx");'), [("cuda_unguarded_arch_ptx", 2)])
        guarded = '#if __CUDA_ARCH__ >= 1200\nasm("tcgen05.mma");\n#else\nasm("tcgen05.mma");\n#endif'
        self.assertEqual(_rules(guarded), [("cuda_unguarded_arch_ptx", 4)])
        self.assertEqual(_rules('#if __CUDA_ARCH__ >= 1200\n#endif\nasm("tcgen05.mma");'),
                         [("cuda_unguarded_arch_ptx", 3)])

    def test_assignment_and_dispatch_are_different(self) -> None:
        for line in ("int x = prop.multiProcessorCount;", "// multiProcessorCount", 'puts("multiProcessorCount");'):
            self.assertEqual(_rules(line + "\nint sm_count = 170;"), [("cuda_hardcoded_5090_sms", 2)])
        self.assertEqual(_rules("if (card.sm_count == 170) launch();"), [])
        self.assertEqual(_rules("auto count = 170, other = 0;"), [])

    def test_windows_header_position_and_scope(self) -> None:
        src = "// header\n#include <windows.h>\nint m = std::min(x, y);"
        self.assertEqual(_rules(src), [("msvc_windows_minmax", 3)])
        self.assertEqual(_rules("#define NOMINMAX\n" + src), [])
        self.assertEqual(_rules("#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n" + src), [])
        self.assertEqual(_rules(src.replace("std::min(", "std::min<int>(")), [])
        self.assertEqual(_rules("// NOMINMAX\n" + src), [("msvc_windows_minmax", 4)])
        self.assertEqual(_rules("#ifndef _WIN32\n" + src + "\n#endif"), [])
        self.assertEqual(_rules("#ifndef _WIN32\n#define NOMINMAX\n#endif\n" + src),
                         [("msvc_windows_minmax", 6)])

    def test_windows_crt_header_does_not_imply_posix_io(self) -> None:
        self.assertEqual(_rules("#include <fcntl.h>\nint flags = O_DIRECT;"), [("msvc_posix_api", 2)])

    def test_wddm_evidence_is_local(self) -> None:
        src = """void f() {
    if (enabled) {
        cuDeviceGetAttribute(&ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
        if (ok) cuMemCreate(&p, size, prop, 0);
    }
    cuMemCreate(&p, size, prop, 0);
}
void g() { cuMemCreate(&p, size, prop, 0); }"""
        self.assertEqual(_rules(src), [("wddm_cuda_no_fallback", 6), ("wddm_cuda_no_fallback", 8)])

    def test_conditional_windows_header_protection(self) -> None:
        guard = "#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n"
        use = "#include <windows.h>\nint n = std::max(x, y);"
        self.assertEqual(_rules("#if FEATURE\n" + guard + use + "\n#endif"), [])
        self.assertEqual(_rules("#if FEATURE\n" + guard + "#endif\n" + use), [("msvc_windows_minmax", 7)])
        self.assertEqual(_rules("#if FEATURE\n#define NOMINMAX\n#else\n" + use), [("msvc_windows_minmax", 5)])

    def test_device_guards_and_host_alternatives(self) -> None:
        self.assertEqual(_rules('#if __CUDA_ARCH__ < 1200\n#else\nasm("tcgen05.mma");\n#endif'), [])
        self.assertEqual(_rules("#if !defined(__HIPCC__)\ncudaFuncAttributes attr;\n#else\ncudaFuncAttributes alt;\n#endif"),
                         [("hip_cuda_attributes", 4)])
        self.assertEqual(_rules("#if 0\nint sm_count = 170;\n#endif"), [])

    def test_each_rule_detects_an_isolated_mutation(self) -> None:
        cases = [
            ("msvc_posix_header", "#include <fcntl.h>", "#include <unistd.h>"),
            ("msvc_posix_api", "int x = O_RDONLY;", "int x = O_DIRECT;"),
            ("msvc_gnu_ext", "int x = f(n);", "int x = __builtin_ctz(n);"),
            ("msvc_gnu_stmt_expr", "int x = (1);", "int x = ({1;});"),
            ("msvc_environment", "_putenv_s(k,v);", "setenv(k,v,1);"),
            ("msvc_atomic", "x.load();", "__atomic_load_n(&x,0);"),
            ("msvc_initializer_list", "for (int i : list) {}", "for (int i : {1,2}) {}"),
            ("msvc_windows_minmax", "#define NOMINMAX\n#include <windows.h>\nstd::max(x,y);",
             "#include <windows.h>\nstd::max(x,y);"),
            ("hip_cuda_attributes", "#ifndef __HIPCC__\ncudaFuncAttributes a;\n#endif", "cudaFuncAttributes a;"),
            ("cuda_unguarded_arch_ptx", 'puts("tcgen05.mma");', 'asm volatile("tcgen05.mma");'),
            ("cuda_hardcoded_5090_sms", "if (sm_count == 170) f();", "sm_count = 170;"),
            ("wddm_cuda_no_fallback", "void f() {\nif (vmm_supported) cuMemCreate(h,s,p,0);\n}",
             "void f() {\ncuMemCreate(h,s,p,0);\n}"),
        ]
        for rule, clean, broken in cases:
            with self.subTest(rule=rule):
                self.assertEqual(_rules(clean), [])
                self.assertEqual([r for r, _ in _rules(broken)], [rule])

    def test_diff_guard_direction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            patch = Path(td) / "update.patch"
            patch.write_text("""--- a/file.cpp
+++ b/file.cpp
@@ -1,2 +1,3 @@
 #ifndef _WIN32
+#include <unistd.h>
 #endif
@@ -30,2 +31,3 @@
 #ifdef _WIN32
+#include <unistd.h>
 #endif
""")
            code, result = run_validator([patch])
            self.assertEqual(code, 1)
            self.assertEqual([item["line"] for item in result["findings"]], [32])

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


class BaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(contextlib.chdir(tmp.name))
        self.base = Path("main/src")
        self.src = Path("src")
        self.base.mkdir(parents=True)
        self.src.mkdir()

    def compare(self, *args: str) -> tuple[int, dict]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = portability_main(["--baseline", "main", "src", "--json", *args])
        return rc, json.loads(buf.getvalue())

    def test_shift_and_duplicate_past_display_limit(self) -> None:
        issue = "#include <unistd.h>\n"
        (self.base / "a.cpp").write_text(issue * 60)
        (self.src / "a.cpp").write_text("\n" + issue * 60)
        rc, result = self.compare("--strict")
        self.assertEqual(rc, 0)
        self.assertEqual(result["comparison"]["inherited"]["error"], 60)
        self.assertEqual(run_validator([self.src])[1]["metrics"]["error_count"], 60)
        (self.src / "a.cpp").write_text("\n" + issue * 61)
        rc, result = self.compare()
        self.assertEqual(rc, 1)
        self.assertEqual(result["metrics"]["error_count"], 1)
        self.assertEqual(result["findings"][0]["line"], 62)

    def test_removals_cannot_cancel_different_files_or_truncated_lines(self) -> None:
        line = " " + "int n = " + "1 + " * 35
        old = line + "__builtin_clz(x);\n"
        (self.base / "a.cpp").write_text(old + "#include <unistd.h>\n")
        (self.src / "a.cpp").write_text(line + "__builtin_ctz(x);\n")
        (self.src / "b.cpp").write_text("#include <unistd.h>\n")
        rc, result = self.compare()
        self.assertEqual(rc, 1)
        self.assertEqual(result["comparison"]["resolved"]["error"], 2)
        self.assertEqual(result["comparison"]["added"]["error"], 2)

    def test_removing_guard_and_strict_warning(self) -> None:
        issue = "#include <unistd.h>\n"
        (self.base / "a.cpp").write_text("#ifndef _WIN32\n" + issue + "#endif\n")
        (self.src / "a.cpp").write_text(issue)
        self.assertEqual(self.compare()[0], 1)
        (self.src / "a.cpp").write_text("#ifdef _WIN32\n" + issue + "#endif\n")
        self.assertEqual(self.compare("--strict")[0], 1)
        (self.src / "a.cpp").write_text("for (int n : {1, 2}) {}\n")
        self.assertEqual(self.compare()[0], 0)
        self.assertEqual(self.compare("--strict")[0], 1)

    def test_cmake_targets_are_advisory_and_cover_all_findings(self) -> None:
        (self.base / "ok.cpp").write_text("int ok;")
        (self.src / "a.h").write_text("#include <unistd.h>\n" * 51)
        (self.src / "linux.cpp").write_text("#include <unistd.h>\n")
        database = Path("compile_commands.json")
        database.write_text(json.dumps([
            {"directory": str(Path.cwd()), "file": "src/linux.cpp", "command": "unused",
             "output": f"build/CMakeFiles/{target}.dir/src/linux.cpp.o"} for target in ("second", "first", "first")
        ] + [{"directory": str(Path.cwd()), "file": "other/linux.cpp",
              "output": "CMakeFiles/unrelated.dir/linux.cpp.o"}]))
        rc, report = self.compare("--compile-commands", str(database))
        self.assertEqual(rc, 1)
        self.assertEqual(report["comparison"]["added"]["error"], 52)
        self.assertEqual(len(report["findings"]), 52)
        coverage = report["compilation"]
        self.assertEqual(coverage["status"], "unverified")
        self.assertEqual(coverage["targets"], {"src/linux.cpp": ["first", "second"]})
        self.assertEqual(coverage["unmapped"], ["src/a.h"])
        database.write_text("[{}]")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.compare("--compile-commands", str(database))
        self.assertEqual(exc.exception.code, 2)

    def test_overlapping_targets_rejected(self) -> None:
        for tree in self.base, self.src:
            (tree / "nested").mkdir()
            (tree / "nested/a.cpp").write_text("int x;\n")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.compare("src/nested")
        self.assertEqual(exc.exception.code, 2)

    def test_invalid_comparison_never_passes(self) -> None:
        (self.src / "a.cpp").write_text("int x;\n")
        for root, target in [("missing", "src"), ("main", "src"), (".", "src"),
                             ("main", "../src"), ("main", "src/a.cpp"), ("main", "a.diff")]:
            with self.subTest(root=root, target=target), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    portability_main(["--baseline", root, target])
                self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
