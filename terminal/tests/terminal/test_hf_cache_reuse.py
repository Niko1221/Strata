"""Unit tests for #10926: read-only Hugging Face Hub cache recognition and HF_TOKEN support."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import discovery, transfer  # noqa: E402


class ParseHfResolveUrlTests(unittest.TestCase):
    def test_parses_standard_and_mirror_urls(self):
        rev = "a" * 40
        self.assertEqual(
            discovery.parse_hf_resolve_url(f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{rev}/UD-Q4_K_XL/model-00001.gguf"),
            ("unsloth/Qwen4-35B-A3B-GGUF", rev, "UD-Q4_K_XL/model-00001.gguf"),
        )
        self.assertEqual(
            discovery.parse_hf_resolve_url("https://hf.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Balanced.strata"),
            ("strata-engine/Qwen4-35B-A3B-Strata", "main", "Balanced.strata"),
        )
        self.assertEqual(
            discovery.parse_hf_resolve_url(
                "https://mirror.example.org/org/repo/resolve/main/file%20name.gguf",
                environ={"HF_ENDPOINT": "https://mirror.example.org"},
            ),
            ("org/repo", "main", "file name.gguf"),
        )

    def test_rejects_non_hf_and_traversal(self):
        self.assertIsNone(discovery.parse_hf_resolve_url("https://example.com/org/repo/resolve/main/a.gguf"))
        self.assertIsNone(discovery.parse_hf_resolve_url("https://huggingface.co/org/repo/blob/main/a.gguf"))
        self.assertIsNone(discovery.parse_hf_resolve_url("https://huggingface.co/org/repo/resolve/main/../secret"))
        self.assertIsNone(discovery.parse_hf_resolve_url("file:///tmp/model.gguf"))


class FindInHfCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _put(self, root: Path, repo: str, rev: str, rel: str, payload: bytes) -> tuple[Path, int, str]:
        target = root / ("models--" + repo.replace("/", "--")) / "snapshots" / rev / Path(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return target, len(payload), hashlib.sha256(payload).hexdigest()

    def test_finds_verified_file_via_hf_hub_cache_and_hf_home(self):
        hub = self.base / "hf_home" / "hub"
        rev = "0123456789abcdef" * 2 + "01234567"
        payload = b"strata-hf-cache-test-weights-v1"
        cached, size, sha = self._put(hub, "unsloth/Test-GGUF", rev, "UD-Q4_K_XL/part1.gguf", payload)
        url = f"https://huggingface.co/unsloth/Test-GGUF/resolve/main/UD-Q4_K_XL/part1.gguf"

        # Discovered via HF_HOME/hub across snapshots when size + SHA-256 match
        found = discovery.find_in_hf_cache(url, expected_size=size, expected_sha256=sha,
                                           environ={"HF_HOME": str(self.base / "hf_home")})
        self.assertEqual(found, cached)

        # Wrong SHA-256 is rejected
        self.assertIsNone(discovery.find_in_hf_cache(url, expected_size=size, expected_sha256="0" * 64,
                                                     environ={"HF_HUB_CACHE": str(hub)}))
        # Wrong size is rejected
        self.assertIsNone(discovery.find_in_hf_cache(url, expected_size=size + 1, expected_sha256=sha,
                                                     environ={"HF_HUB_CACHE": str(hub)}))
        # Unpinned floating 'main' without SHA-256 is not blindly trusted
        self.assertIsNone(discovery.find_in_hf_cache(url, expected_size=size, expected_sha256=None,
                                                     environ={"HF_HUB_CACHE": str(hub)}))
        # Exact 40-char commit revision matches by size even without SHA-256
        pinned_url = f"https://huggingface.co/unsloth/Test-GGUF/resolve/{rev}/UD-Q4_K_XL/part1.gguf"
        self.assertEqual(
            discovery.find_in_hf_cache(pinned_url, expected_size=size, expected_sha256=None,
                                       environ={"HF_HUB_CACHE": str(hub)}),
            cached,
        )

    def test_transfer_download_reuses_hf_cache_without_network(self):
        hub = self.base / "hub"
        rev = "f" * 40
        payload = b"verified-transfer-payload-bytes" * 16
        cached, size, sha = self._put(hub, "strata-engine/TestRepo", rev, "vision.strata", payload)
        url = f"https://huggingface.co/strata-engine/TestRepo/resolve/{rev}/vision.strata"
        dst = self.base / "out" / "vision.strata.part"
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}, clear=False), \
             mock.patch.object(transfer, "_transfer", side_effect=AssertionError("network must not be touched")), \
             mock.patch.object(transfer, "_parallel", side_effect=AssertionError("parallel network must not be touched")):
            out = transfer.download(url, dst, size=size, sha256=sha)
        self.assertEqual(out, dst)
        self.assertEqual(dst.read_bytes(), payload)
        self.assertTrue(cached.is_file())  # HF cache untouched

    def test_setup_download_reuses_hf_cache_offline_and_never_modifies_cache(self):
        import setup as setup_mod
        hub = self.base / "hub"
        rev = "b" * 40
        payload = b"gguf-shard-bytes-from-hf-cache" * 32
        cached, size, sha = self._put(hub, "unsloth/Demo-GGUF", rev, "Demo-Q4.gguf", payload)
        url = f"https://huggingface.co/unsloth/Demo-GGUF/resolve/{rev}/Demo-Q4.gguf"
        dst = self.base / "strata_data" / "models" / "Demo-Q4.gguf"
        before_entries = sorted(p.name for p in cached.parent.iterdir())
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}, clear=False), \
             mock.patch.object(setup_mod, "_urlopen", side_effect=AssertionError("network must not be called")), \
             mock.patch.object(setup_mod, "say"), mock.patch.object(setup_mod, "ok"):
            setup_mod.download(url, dst, what="Demo-Q4.gguf", expect=(size, sha))
        self.assertEqual(dst.read_bytes(), payload)
        self.assertTrue(setup_mod.done(dst))
        self.assertEqual(sorted(p.name for p in cached.parent.iterdir()), before_entries)


if __name__ == "__main__":
    unittest.main()
