"""strata_control/retired.py after 0.2.39 un-retirement of DeepSeek-V4.1-Flash-1214:
DeepSeek configs, names, folders and files are accepted as active (never refused as retired);
gguf_arch and read_config helpers remain safe and bounded."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import retired  # noqa: E402


def gguf(path: Path, arch: str, extra_kv_first: bool = False) -> Path:
    def kv_str(k: str, v: str) -> bytes:
        kb, vb = k.encode(), v.encode()
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
    kvs = []
    if extra_kv_first:
        kb = b"general.quantization_version"
        kvs.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 4) + struct.pack("<I", 2))
    kvs.append(kv_str("general.architecture", arch))
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs)) + b"".join(kvs))
    return path


DS = {"exe": "component:strata-dsv41", "args": ["--model", "/m/1.25.gguf"], "arch": "deepseek41", "model_name": "deepseek-v4.1-flash-gsq-rco-1.25"}


class UnretiredDeepSeek(unittest.TestCase):
    def test_deepseek_is_no_longer_retired(self):
        self.assertIsNone(retired.config_reason(DS))
        self.assertIsNone(retired.config_file_reason("/no/such/strata-deepseek-v4.1-flash-gsq-rco-1.25.json"))
        for w in ("deepseek41", "DeepSeek", "DeepSeek-V4.1-Flash-1214", "GSQ-RCO-1.25", "UD-Q8_K_XL"):
            self.assertFalse(retired.is_name(w), w)
        for n in ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.25.gguf", "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", "dspark.gguf"):
            self.assertFalse(retired.is_file_name(n), n)

    def test_gguf_arch_helper_and_bad_input_safety(self):
        for bad in (None, 3, "x", [], {"exe": 5, "arch": 7}):
            self.assertIsNone(retired.config_reason(bad))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.assertEqual(retired.gguf_arch(gguf(p / "a.gguf", "deepseek4")), "deepseek4")
            self.assertEqual(retired.gguf_arch(gguf(p / "b.gguf", "qwen3next", extra_kv_first=True)), "qwen3next")
            self.assertIsNone(retired.folder_reason(p))
            cfg_p = p / "strata-deepseek-v4.1-flash-gsq-rco-1.25.json"
            cfg_p.write_text(json.dumps(DS), encoding="utf-8")
            self.assertIsNone(retired.config_file_reason(cfg_p))
            self.assertEqual(retired.read_config(cfg_p)["arch"], "deepseek41")


if __name__ == "__main__":
    unittest.main()
