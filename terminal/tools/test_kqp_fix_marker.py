"""tools/packaging/kqp_fix.py and the build recipes that write its "kqp_fix" mark into BUILD.json.

The Control's KQP defaults (NVIDIA, R9700, B70) need the mark: a package built from a source without the KQP fixes (the release 0.2.34
X / X4 packages, the unfixed wide-window test builds) must never carry it, and every CUDA / HIP / SYCL recipe must write it for a source
that has the fix.

    python -m unittest tools.test_kqp_fix_marker -v
"""
from __future__ import annotations

import io
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "tools" / "packaging"))
import kqp_fix  # noqa: E402

# the shape of engine/include/strata/core/mtp.hpp before and after the drafter graph fix
GRAPH_OLD = "class MtpDrafter {\n    cudaGraphExec_t step_exec_[2][9] = {};\n    cudaGraphExec_t prefill_exec_[9] = {};\n};\n"
GRAPH_NEW = ("constexpr int kMtpGraphT = 65;\n\nclass MtpDrafter {\n    cudaGraphExec_t step_exec_[2][kMtpGraphT] = {};\n"
             "    cudaGraphExec_t prefill_exec_[kMtpGraphT] = {};\n};\n")
# engine/sycl: the header declares draft_long, generate.cpp calls it
SYCL_HPP_OLD = "    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err);\n"
SYCL_HPP_NEW = SYCL_HPP_OLD + "    bool draft_long(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err);\n"
SYCL_GEN_OLD = "    ok = mtp->draft(T, toks, p, a, drafts, err);\n"
SYCL_GEN_NEW = "    ok = mtp->draft_long(T, toks, p, a, drafts, err);\n"


def tree(base: Path, graph: str | None = None, sycl_hpp: str | None = None, sycl_gen: str | None = None) -> Path:
    for rel, text in (("engine/include/strata/core/mtp.hpp", graph), ("engine/sycl/include/strata/core/mtp.hpp", sycl_hpp),
                      ("engine/sycl/src/program/generate.cpp", sycl_gen)):
        if text is not None:
            p = base / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
    return base


class Level(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kqpfix-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_the_unfixed_source_has_no_mark(self):
        r = tree(self.tmp, GRAPH_OLD, SYCL_HPP_OLD, SYCL_GEN_OLD)
        for b in kqp_fix.BACKENDS:
            self.assertIsNone(kqp_fix.level(b, r), b)

    def test_the_graph_fix_marks_cuda_and_hip_only(self):
        r = tree(self.tmp, GRAPH_NEW, SYCL_HPP_OLD, SYCL_GEN_OLD)
        self.assertEqual(kqp_fix.level("cuda", r), 1)
        self.assertEqual(kqp_fix.level("hip", r), 1)
        self.assertIsNone(kqp_fix.level("sycl", r))

    def test_the_sycl_fix_marks_sycl_only(self):
        r = tree(self.tmp, GRAPH_OLD, SYCL_HPP_NEW, SYCL_GEN_NEW)
        self.assertEqual(kqp_fix.level("sycl", r), 1)
        self.assertIsNone(kqp_fix.level("cuda", r))
        self.assertIsNone(kqp_fix.level("hip", r))

    def test_a_declared_but_unused_draft_long_is_no_fix(self):
        self.assertIsNone(kqp_fix.level("sycl", tree(self.tmp, None, SYCL_HPP_NEW, SYCL_GEN_OLD)))

    def test_graph_arrays_still_9_wide_are_no_fix(self):
        self.assertIsNone(kqp_fix.level("cuda", tree(self.tmp, "constexpr int kMtpGraphT = 9;\n")))

    def test_a_tree_without_the_engine_has_no_mark(self):
        for b in kqp_fix.BACKENDS:
            self.assertIsNone(kqp_fix.level(b, self.tmp))

    def test_an_unknown_backend_is_refused(self):
        with self.assertRaises(ValueError):
            kqp_fix.level("metal", self.tmp)

    def test_the_command_line_prints_the_level_or_nothing(self):
        fixed = tree(self.tmp / "a", GRAPH_NEW, SYCL_HPP_NEW, SYCL_GEN_NEW)
        old = tree(self.tmp / "b", GRAPH_OLD, SYCL_HPP_OLD, SYCL_GEN_OLD)
        for b in kqp_fix.BACKENDS:
            for repo, want in ((fixed, "1\n"), (old, "")):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(kqp_fix.main([b, "--repo", str(repo)]), 0)
                self.assertEqual(out.getvalue(), want, (b, repo.name))

    def test_this_checkout_agrees_with_its_own_sources(self):
        # whatever the branch: the mark follows the code (an X / X4 tree has none, an X5 tree has both)
        hpp = (REPO / "engine/include/strata/core/mtp.hpp").read_text(encoding="utf-8")
        self.assertEqual(kqp_fix.level("cuda", REPO) == 1, "constexpr int kMtpGraphT" in hpp)


class Recipes(unittest.TestCase):
    """Every recipe of a KQP-capable package (CUDA, HIP, SYCL; Windows and Linux) writes the mark from kqp_fix.py, never from a flag."""

    def read(self, rel: str) -> str:
        return (REPO / rel).read_text(encoding="utf-8")

    def test_the_windows_python_recipes_use_kqp_fix(self):
        for rel, backend in (("tools/packaging/build_cuda_windows.py", "cuda"), ("tools/packaging/build_sycl_windows.py", "sycl"),
                             ("terminal/tools/hip/package_windows.py", "hip")):
            text = self.read(rel)
            self.assertIn("import kqp_fix", text, rel)
            self.assertRegex(text, r'kqp_fix\.level\("%s"' % backend, rel)
            self.assertIn("kqp_fix.KEY", text, rel)

    def test_the_linux_recipes_use_kqp_fix(self):
        for rel, backend in (("tools/packaging/build_cuda_linux.sh", "cuda"), ("tools/packaging/build_sycl_linux.sh", "sycl"),
                             ("tools/packaging/build_hip_linux.sh", "hip")):
            text = self.read(rel)
            self.assertRegex(text, r"tools/packaging/kqp_fix\.py %s --repo" % backend, rel)
            self.assertIn('\\"kqp_fix\\": $', text, rel)

    def test_no_recipe_takes_the_mark_from_the_environment(self):
        for rel in ("tools/packaging/build_cuda_linux.sh", "tools/packaging/build_sycl_linux.sh", "tools/packaging/build_hip_linux.sh"):
            self.assertIsNone(re.search(r"\$\{?KQP_FIX\b", self.read(rel)), rel)

    def test_the_cuda_windows_build_info_gets_the_mark(self):
        import build_cuda_windows as B
        self.assertIs(B.kqp_fix, kqp_fix)
        self.assertEqual(kqp_fix.KEY, "kqp_fix")


if __name__ == "__main__":
    unittest.main()
