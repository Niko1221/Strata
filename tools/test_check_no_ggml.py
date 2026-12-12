"""tools/check_no_ggml.py: the bytes look finds ggml's runtime and llama.cpp's API in a binary and passes the file-format key names and our own
identifiers; the sources look wants every file with provenance wording in the allowlist (nm is left out here: the ctest no_ggml_symbols runs it on a real build)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "check_no_ggml.py"


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


class Binaries(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def bin(self, *files):
        return run("--nm", "", *files)

    def test_the_runtime_is_found(self):
        r = self.bin(self.write("eng", b"\x7fELF..ggml_vec_dot_q4_K_q8_K\0..."))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("ggml_vec_dot_q4_K_q8_K", r.stdout)

    def test_the_assert_text_and_mmq_names_are_found(self):
        self.assertEqual(self.bin(self.write("a.exe", b"MZ..GGML_ASSERT(x) failed..")).returncode, 1)
        self.assertEqual(self.bin(self.write("b", b"..._Z9mul_mat_qIL9ggml_type23E...")).returncode, 1)

    def test_the_llama_api_and_mtmd_are_found(self):
        self.assertEqual(self.bin(self.write("a", b"..llama_model_load_from_file..")).returncode, 1)
        self.assertEqual(self.bin(self.write("b", b"..mtmd_tokenize..")).returncode, 1)

    def test_an_unknown_ggml_name_is_a_hit(self):
        r = self.bin(self.write("a", b"..ggml_something_new.."))
        self.assertEqual(r.returncode, 1, r.stdout)

    def test_the_file_format_keys_and_our_own_names_pass(self):
        p = self.write("ok", b"tokenizer.ggml.tokens\0tokenizer.ggml.merges\0ggml_type_name\0_Z8ggml_hsum8Dv8_f\0row_dot_ggml_oneILi118EEEvPKhm\0")
        r = self.bin(p)
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_a_message_that_names_the_reference_is_listed_but_no_hit(self):
        p = self.write("msg", b"built without llama.cpp's MMQ prompt kernels\0ggml-cpu (older-CPU build)\0GGML\0_ZN6strata14ggml_type_nameEj\0")
        r = self.bin(p)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("mentions in messages", r.stdout)
        self.assertIn("llama.cpp", r.stdout)
        self.assertEqual(run("--nm", "", "--strict-mentions", p).returncode, 1)

    # opt-in HIP build option: the dense-MMQ build (-DSTRATA_MMQ=ON) holds the MMQ kernels and ggml-base on purpose
    def test_dense_mmq_allowed_accepts_the_mmq_and_ggml_names_but_not_the_llama_api(self):
        data = b"..._Z9mul_mat_qIL9ggml_type23E..ggml_cuda_info..GGML_TYPE_Q4_K..ggml_type_size.."
        self.assertEqual(self.bin(self.write("a", data)).returncode, 1)                                # a default build: still a hit
        self.assertEqual(run("--nm", "", "--dense-mmq-allowed", self.write("b", data)).returncode, 0)    # the dense build: accepted
        self.assertEqual(run("--nm", "", "--dense-mmq-allowed", self.write("c", data + b"..llama_model_load_from_file..")).returncode, 1)
        self.assertEqual(run("--nm", "", "--dense-mmq-allowed", self.write("d", data + b"..mtmd_tokenize..")).returncode, 1)

    def test_a_clean_file_passes(self):
        self.assertEqual(self.bin(self.write("clean", b"strata engine \x00\x01 quant::dequant_row")).returncode, 0)

    def test_the_allow_file_adds_names_but_not_the_runtime(self):
        allow = self.write("allow.txt", b"# ours\nggml_something_new\nggml_vec_dot\n")
        self.assertEqual(run("--nm", "", "--allow", allow, self.write("a", b"..ggml_something_new..")).returncode, 0)
        self.assertEqual(run("--nm", "", "--allow", allow, self.write("b", b"..ggml_vec_dot_q4_0..")).returncode, 1)

    def test_a_missing_file_is_a_usage_error(self):
        self.assertEqual(self.bin(os.path.join(self.dir, "nope")).returncode, 2)


class Sources(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.allow = os.path.join(self.root, "allow.txt")

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)

    def src(self, *extra):
        return run("--sources", "--root", self.root, "--allowlist", self.allow, *extra)

    def test_a_clean_tree_passes(self):
        self.put("engine/src/a.cpp", "// our own code\nint f();\n")
        open(self.allow, "w").close()
        r = self.src()
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_new_wording_without_an_entry_is_a_hit(self):
        self.put("engine/src/new.cu", "// Adapted from llama.cpp's vecdotq.cuh\n__global__ void k();\n")
        open(self.allow, "w").close()
        r = self.src()
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("engine/src/new.cu", r.stdout)

    def test_the_licence_line_of_the_ggml_authors_counts(self):
        self.put("engine/src/lic.hpp", "// Copyright (c) 2023-2026 The ggml authors\n")
        open(self.allow, "w").close()
        self.assertEqual(self.src().returncode, 1)

    def test_an_entry_lets_the_file_pass(self):
        self.put("engine/src/new.cu", "// transcribed from ggml-quants.c\n")
        with open(self.allow, "w") as f:
            f.write("engine/src/new.cu  # kept until its rewrite\n")
        self.assertEqual(self.src().returncode, 0)

    def test_the_word_supported_is_not_the_word_ported(self):
        self.put("engine/src/s.cpp", "// ggml types are supported here\nbool ggml_type_supported(int);\n")
        open(self.allow, "w").close()
        self.assertEqual(self.src().returncode, 0)

    def test_third_party_and_docs_are_not_read(self):
        self.put("engine/third_party/strata-ggml/x.c", "// The ggml authors\n")
        self.put("docs/x.md", "adapted from llama.cpp\n")
        open(self.allow, "w").close()
        self.assertEqual(self.src().returncode, 0)

    def test_a_stale_entry_is_a_note_and_a_failure_with_strict(self):
        with open(self.allow, "w") as f:
            f.write("engine/src/gone.cpp\n")
        r = self.src()
        self.assertEqual(r.returncode, 0)
        self.assertIn("gone.cpp", r.stdout)
        self.assertEqual(self.src("--strict-stale").returncode, 1)

    def test_a_llama_cpp_tree_in_the_repository_is_a_hit(self):
        self.put("engine/third_party/strata-llama/src/llama.cpp", "int x;\n")
        open(self.allow, "w").close()
        r = self.src()
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("strata-llama", r.stdout)

    def test_write_allowlist_then_check(self):
        self.put("engine/src/a.cu", "// adapted from llama.cpp\n")
        self.put("tools/b.py", "# The ggml authors\n")
        self.assertEqual(self.src().returncode, 1)
        r = self.src("--write-allowlist")
        self.assertEqual(r.returncode, 0, r.stdout)
        text = Path(self.allow).read_text(encoding="utf-8")
        self.assertIn("engine/src/a.cu", text)
        self.assertIn("tools/b.py", text)
        self.assertEqual(self.src().returncode, 0)

    def test_derived_entries_survive_a_rewrite_of_the_list(self):
        self.put("engine/src/a.cu", "// adapted from llama.cpp\n")
        self.put("engine/src/d.cpp", "int silent_copy();\n")
        with open(self.allow, "w") as f:
            f.write("derived: engine/src/d.cpp\n")
        self.assertEqual(self.src("--write-allowlist").returncode, 0)
        self.assertIn("derived: engine/src/d.cpp", Path(self.allow).read_text(encoding="utf-8"))
        self.assertEqual(self.src().returncode, 0)


def _code(prefix):
    lines = []
    for i in range(60):
        lines.append("    %s_acc += %s_a[%d] * %s_b[%d] ^ 0x%x;" % (prefix, prefix, i, prefix, (i * 7) % 61, 0x1234 + i * 977))
    return "int %s_f(const int* %s_a, const int* %s_b) {\n    int %s_acc = 0;\n%s\n    return %s_acc;\n}\n" % (prefix, prefix, prefix, prefix, "\n".join(lines), prefix)


class Similar(unittest.TestCase):
    """--similar-ref: a file with no provenance wording that repeats the reference token for token (names changed or not) is a hit."""

    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy is not installed")
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.ref = os.path.join(self.root, "ref")
        os.makedirs(self.ref)
        Path(self.ref, "quants.c").write_text(_code("ref"), encoding="utf-8")
        Path(self.root, "allow.txt").write_text("", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, rel, text):
        p = Path(self.root, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def run_sim(self):
        return run("--sources", "--root", self.root, "--allowlist", os.path.join(self.root, "allow.txt"), "--similar-ref", self.ref)

    def test_a_copy_with_other_names_is_found(self):
        self.put("engine/src/copy.cpp", _code("mine"))
        r = self.run_sim()
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("engine/src/copy.cpp", r.stdout)

    def test_a_different_file_passes(self):
        self.put("engine/src/other.cpp", "int g(int x) {\n" + "\n".join("    x = (x * %d + %d) %% 977;" % (3 + i, 11 * i) for i in range(80)) + "\n    return x;\n}\n")
        self.assertEqual(self.run_sim().returncode, 0)

    def test_a_listed_copy_passes(self):
        self.put("engine/src/copy.cpp", _code("mine"))
        Path(self.root, "allow.txt").write_text("derived: engine/src/copy.cpp\n", encoding="utf-8")
        self.assertEqual(self.run_sim().returncode, 0)


if __name__ == "__main__":
    unittest.main()
