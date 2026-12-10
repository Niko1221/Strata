"""#8779: the version list names who published each version and links its Hugging Face repository.

strata_control/publisher.py reads it from setup.py's download tables (the repository the files come from; its owner is the publisher), and the model table
(strata_mcp.Strata.model_table, which the app's catalog is) carries it on every size as "publisher": {"name", "repo"}.

    python -I terminal/tests/terminal/test_publisher.py
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import publisher as P  # noqa: E402
import setup  # noqa: E402


class Publisher(unittest.TestCase):
    def test_every_family_names_its_publisher_and_repository(self):
        want = {
            ("qwen", "IQ3_S"): ("ISTA-DASLab", "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
            ("coder", "IQ1_M"): ("ISTA-DASLab", "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF"),
            ("swift", "IQ2_XS"): ("UkisAI", "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
            ("unsloth", "UD-Q4_K_XL"): ("Unsloth", "unsloth/Qwen3.8-Flash-Next-GGUF"),
            ("gyro", "Gyro-M"): ("agentionai", "agentionai/Qwen3.8-Flash-Next-Gyro-GGUF"),
            ("nvfp4", "NVFP4-QAD"): ("NVIDIA", "nvidia/Qwen3.8-Flash-Next-FP4-Local"),
            ("qwen36", "UD-Q4_K_XL"): ("Unsloth", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"),
            ("ornith", "Q4_K_M"): ("Ornith AI", "ornith-ai/Ornith-1.5-35B-A3B-GGUF"),
            ("inkling-2-mini", "SQ-20"): ("Strata", "strata-engine/Inkling-2-Mini-Strata"),
            ("inkling-2-mini", "GSQ-RCO-IQ3_S"): ("ISTA-DASLab", "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"),
            ("inkling-2-mini", "UD-Q4_K_XL"): ("Unsloth", "unsloth/Inkling-2-Mini-GGUF"),
            ("qwen4-35b-a3b", "UD-Q4_K_XL"): ("Unsloth", "unsloth/Qwen4-35B-A3B-GGUF"),
            ("qwen4-35b-a3b", "GSQ-RCO-IQ3_S"): ("ISTA-DASLab", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"),
        }
        for (family, model), (name, repo) in want.items():
            self.assertEqual(P.of(family, model, setup), {"name": name, "repo": repo}, f"{family} {model}")

    def test_nvfp4_sizes_have_a_repository_each(self):
        for model, d in setup.MODELS.items():
            if "nvfp4" in d.get("families", ()):
                self.assertEqual(P.of("nvfp4", model, setup)["repo"], d["repo"], model)

    def test_strata_builds_without_a_public_repository_link_nothing(self):
        for family, model in (("qwen4-35b-a3b", "Compact"), ("ling-3.2-air", "SQ-96"), ("hy4-flash", "SQ-128")):
            self.assertEqual(P.of(family, model, setup), {"name": "Strata", "repo": None}, f"{family} {model}")

    def test_a_family_not_known_here_gets_nothing(self):
        self.assertIsNone(P.of("some-feed-model", "X", setup))
        self.assertIsNone(P.of("qwen", "Q2_0", None), "no setup tables: no guess")

    def test_a_mirror_endpoint_gives_the_same_repository(self):
        self.assertEqual(P.repo_in_url("https://hf-mirror.com/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/" + "a" * 40 + "/{q}/"), "unsloth/Qwen3.8-Flash-Next-GGUF")
        self.assertIsNone(P.repo_in_url(None))

    def test_annotate_adds_the_field_only_where_known(self):
        table = [{"family": "unsloth", "sizes": [{"model": "UD-Q4_K_XL"}]}, {"family": "some-feed-model", "sizes": [{"model": "X"}]}]
        P.annotate(table, setup)
        self.assertEqual(table[0]["sizes"][0]["publisher"]["name"], "Unsloth")
        self.assertNotIn("publisher", table[1]["sizes"][0])


class ModelTable(unittest.TestCase):
    def test_the_model_table_carries_the_publisher_on_every_known_size(self):
        from tools import strata_mcp as M
        s = M.Strata(ROOT)
        s.configs = lambda: []
        table = s.model_table({"ram_gb": 64.0, "gpus": []})
        sizes = {(f["family"], x["model"]): x for f in table for x in f["sizes"]}
        self.assertEqual(sizes[("qwen", "IQ3_S")]["publisher"], {"name": "ISTA-DASLab", "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"})
        self.assertEqual(sizes[("unsloth", "UD-Q4_K_XL")]["publisher"]["name"], "Unsloth")
        for (family, model), x in sizes.items():
            if family in ("qwen", "swift", "coder", "unsloth", "gyro", "nvfp4", "qwen36", "ornith"):
                self.assertIn("publisher", x, f"{family} {model}")


if __name__ == "__main__":
    unittest.main()
