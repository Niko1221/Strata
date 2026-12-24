"""`strata models remote`: optional Hugging Face Hub discovery, its architecture filter, cache and offline path."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from strata_control import hf_discovery


class HubDownloadTests(unittest.TestCase):
    def test_pinned_shards(self):
        from strata_control.download_files import urls_for
        repo, revision = "org/Uncensored", "c" * 40
        parts = [{"rfilename": f"Q2/M-Q2_K-{i:05d}-of-00002.gguf", "lfs": {"size": 123, "sha256": "b" * 64}}
                 for i in (1, 2)]
        info = {"id": repo, "sha": revision, "gguf": {"architecture": "glm-loop"}, "siblings": parts}

        def fetch(url, timeout):
            self.assertEqual(url, f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
            return info

        with tempfile.TemporaryDirectory() as dest:
            def plan():
                return hf_discovery.download_files(repo, revision, parts[0]["rfilename"], dest, fetch=fetch)
            files = plan()
            self.assertEqual(len(files), 2)
            self.assertEqual(urls_for(None, {}, files[1]),
                             [f"https://huggingface.co/{repo}/resolve/{revision}/{parts[1]['rfilename']}"])
            info["gated"] = "manual"
            with self.assertRaises(ValueError):
                plan()
            info["gated"] = False
            parts[1]["lfs"].pop("sha256")
            with self.assertRaises(ValueError):
                plan()
            parts.pop()
            with self.assertRaises(ValueError):
                plan()
            with self.assertRaises(ValueError):
                hf_discovery.resolve_gguf(repo, revision, "../M-Q2_K.gguf")


GOOD = {
    "id": "acme/Good-GGUF",
    "cardData": {"model_name": "Good Model"},
    "gguf": {"architecture": "qwen35moe"},
    "downloads": 12,
    "siblings": [
        {"rfilename": "Good-Q4_K_M.gguf", "lfs": {"size": 1000}},
        {"rfilename": "Good-Q4_K_M-00002-of-00002.gguf", "size": 500},
        {"rfilename": "mmproj-F16.gguf", "size": 10},
        {"rfilename": "README.md"},
    ],
}


def fake_hub(search, details, fail=()):
    """A stand-in Hub: the search list, then one info answer per repository."""
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        if "/api/models?" in url:
            return search
        repo = url.split("/api/models/", 1)[1].split("?", 1)[0]
        if repo in fail or repo not in details:
            raise hf_discovery.HubError("The Hugging Face Hub returned HTTP 404.", status=404)
        return details[repo]

    return fetch, calls


class HfDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.environ = {"STRATA_HOME": self.temp.name}

    def test_supported_architectures_listed_and_unsupported_skipped(self):
        fetch, calls = fake_hub(
            [{"id": "acme/Good-GGUF", "downloads": 3}, {"id": "acme/Bad-GGUF"}, {"id": "acme/Private-GGUF", "private": True}],
            {"acme/Good-GGUF": GOOD,
             "acme/Bad-GGUF": {"id": "acme/Bad-GGUF", "gguf": {"architecture": "unknown-arch"},
                               "siblings": [{"rfilename": "Bad-Q4_K_M.gguf", "size": 5}]}})
        payload = hf_discovery.discover(search="good", limit=10, fetch=fetch, environ=self.environ)
        self.assertEqual([row["repo"] for row in payload["models"]], ["acme/Good-GGUF"])
        entry = payload["models"][0]
        self.assertEqual(entry["family"], "qwen36")
        self.assertEqual([row["quant"] for row in entry["quants"]], ["Q4_K_M"])
        self.assertEqual(entry["quants"][0]["bytes"], 1500)      # both shards added up
        self.assertIn("filter=gguf", calls[0])
        self.assertFalse(any("Private-GGUF" in url for url in calls))

    def test_architecture_metadata(self):
        self.assertEqual(hf_discovery.architecture({"gguf": {"architecture": "hy_v4_flash"}}), "hy_v4_flash")
        self.assertEqual(hf_discovery.architecture({"config": {"model_type": "deepseek_v2"}}), "deepseek2")
        self.assertEqual(hf_discovery.architecture({"config": {"architectures": ["Qwen35MoeForCausalLM"]}}), "qwen35moe")
        self.assertEqual(hf_discovery.architecture({"config": {"model_type": "qwen3_moe"}}), "qwen3moe")
        self.assertEqual(hf_discovery.SUPPORTED_ARCHITECTURES["llama"], "universal")
        self.assertIsNone(hf_discovery.architecture({"gguf": {"architecture": "unknown-arch"}}))
        self.assertEqual(hf_discovery.quant_from_file("M-UD-Q4_K_XL-00001-of-00002.gguf"), "UD-Q4_K_XL")

    def test_cache_is_written_and_reused(self):
        fetch, calls = fake_hub([{"id": "acme/Good-GGUF"}], {"acme/Good-GGUF": GOOD})
        first = hf_discovery.discover(fetch=fetch, environ=self.environ)
        self.assertFalse(first["cached"])
        saved = json.loads(hf_discovery.cache_path(self.environ).read_text(encoding="utf-8"))
        self.assertEqual(saved["models"][0]["repo"], "acme/Good-GGUF")
        self.assertEqual(saved["schema"], hf_discovery.CACHE_SCHEMA)
        before = len(calls)

        def offline(url, timeout):
            raise AssertionError("the saved answer must be used")

        again = hf_discovery.discover(fetch=offline, environ=self.environ)
        self.assertTrue(again["cached"])
        self.assertEqual(len(calls), before)
        asked = []

        def other_search(url, timeout):
            asked.append(url)
            raise hf_discovery.HubError("no network")

        with self.assertRaises(hf_discovery.HubError):
            hf_discovery.discover(search="other", fetch=other_search, environ=self.environ)
        self.assertEqual(len(asked), 1)                      # another search is not another search's saved answer

    def test_offline_keeps_the_saved_answer(self):
        fetch, _calls = fake_hub([{"id": "acme/Good-GGUF"}], {"acme/Good-GGUF": GOOD})
        hf_discovery.discover(fetch=fetch, environ=self.environ)
        raw = hf_discovery.cache_path(self.environ).read_bytes()

        def offline(url, timeout):
            raise OSError("no network")

        with self.assertRaises(hf_discovery.HubError) as caught:
            hf_discovery.discover(refresh=True, fetch=offline, environ=self.environ)
        self.assertIn("Could not reach", str(caught.exception))
        self.assertEqual(hf_discovery.cache_path(self.environ).read_bytes(), raw)

    def test_unreadable_and_private_repositories_are_skipped(self):
        fetch, _calls = fake_hub(
            [{"id": "acme/Good-GGUF"}, {"id": "acme/Gone-GGUF"}, {"id": "acme/Hidden-GGUF"}],
            {"acme/Good-GGUF": GOOD,
             "acme/Hidden-GGUF": {**GOOD, "id": "acme/Hidden-GGUF", "private": True}},
            fail={"acme/Gone-GGUF"})
        payload = hf_discovery.discover(fetch=fetch, environ=self.environ)
        self.assertEqual([row["repo"] for row in payload["models"]], ["acme/Good-GGUF"])

    def test_cli_remote_prints_the_list(self):
        from unittest import mock
        from strata_cli import hf_models_cmd

        args = SimpleNamespace(search="", limit=10, timeout=5.0, refresh=False, max_age=24.0, output="human")
        answer = {"schema": 1, "fetchedAt": "2026-12-19T00:00:00Z", "query": {"search": "", "limit": 10},
                  "models": [{"repo": "acme/Good-GGUF", "family": "qwen36",
                              "quants": [{"quant": "Q4_K_M", "bytes": 1500}]}], "cached": False}
        out = io.StringIO()
        with mock.patch.object(hf_discovery, "discover", return_value=answer), redirect_stdout(out):
            self.assertEqual(hf_models_cmd.run(args), 0)
        self.assertIn("acme/Good-GGUF", out.getvalue())
        self.assertIn("Q4_K_M", out.getvalue())


if __name__ == "__main__":
    unittest.main()
