"""Unit tests for WebBrain-LingLoop-8B-A1.3B (`bailingmoe3_loop`) support across Control, Serve, Tools, and Setup."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

import ling32_tokenizer
import strata_tokenizer
from serve import ling32_kind
from serve import server as serve_server
from strata_control import custom_models, lingloop_family, model_scan, models


def _write_mini_lingloop_gguf(path: Path, *, arch: str = "bailingmoe3_loop", pre: str = "bailingmoe2", nfc: bool = True) -> None:
    """Write a minimal valid GGUF v3 file with bailingmoe3_loop metadata, byte-level BPE tokenizer, and one F32 tensor."""
    b2u = strata_tokenizer.bytes_to_unicode()
    tokens = [b2u[b] for b in range(256)] + ["he", "llo", "<|endoftext|>", "<|role_end|>", "<role>", "</role>", "<think>", "</think>"]
    types = [1] * 258 + [3, 3, 3, 3, 4, 4]
    merges = ["h e", "l l"]
    chat_tpl = "{% for m in messages %}<role>{{ m.role }}</role>{{ m.content }}<|role_end|>{% endfor %}<role>ASSISTANT</role>"

    kv = bytearray()
    n_kv = 0

    def put_str_raw(buf: bytearray, s: str) -> None:
        raw = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)) + raw)

    def add_str(k: str, v: str) -> None:
        nonlocal n_kv
        put_str_raw(kv, k)
        kv.extend(struct.pack("<I", 8))
        put_str_raw(kv, v)
        n_kv += 1

    def add_u32(k: str, v: int) -> None:
        nonlocal n_kv
        put_str_raw(kv, k)
        kv.extend(struct.pack("<II", 4, v))
        n_kv += 1

    def add_bool(k: str, v: bool) -> None:
        nonlocal n_kv
        put_str_raw(kv, k)
        kv.extend(struct.pack("<IB", 7, 1 if v else 0))
        n_kv += 1

    def add_str_array(k: str, vals: list[str]) -> None:
        nonlocal n_kv
        put_str_raw(kv, k)
        kv.extend(struct.pack("<IIQ", 9, 8, len(vals)))
        for s in vals:
            put_str_raw(kv, s)
        n_kv += 1

    def add_i32_array(k: str, vals: list[int]) -> None:
        nonlocal n_kv
        put_str_raw(kv, k)
        kv.extend(struct.pack("<IIQ", 9, 5, len(vals)))
        for x in vals:
            kv.extend(struct.pack("<i", x))
        n_kv += 1

    add_str("general.architecture", arch)
    add_str("general.name", "WebBrain-LingLoop-8B-A1.3B-Test")
    add_str("tokenizer.ggml.model", "gpt2")
    add_str("tokenizer.ggml.pre", pre)
    add_bool("tokenizer.ggml.normalizer.nfc", nfc)
    add_str_array("tokenizer.ggml.tokens", tokens)
    add_str_array("tokenizer.ggml.merges", merges)
    add_i32_array("tokenizer.ggml.token_type", types)
    add_u32("tokenizer.ggml.bos_token_id", 258)
    add_u32("tokenizer.ggml.eos_token_id", 259)
    add_u32("tokenizer.ggml.padding_token_id", 258)
    add_str("tokenizer.chat_template", chat_tpl)

    # One small F32 expert tensor (shape [4, 4, 2] = 32 floats = 128 bytes)
    tinfo = bytearray()
    put_str_raw(tinfo, "blk.1.ffn_gate_exps.weight")
    tinfo += struct.pack("<IQQQ", 3, 4, 4, 2)
    tinfo += struct.pack("<IQ", 0, 0)  # F32, offset 0

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, 1, n_kv)
    hdr += kv
    hdr += tinfo
    while len(hdr) % 32:
        hdr.append(0)
    payload = bytes(32 * 4)
    path.write_bytes(bytes(hdr) + payload)


class LingLoopFamilyTests(unittest.TestCase):
    def test_pins_and_helpers(self):
        self.assertEqual(lingloop_family.ARCH, "ling32")
        self.assertEqual(lingloop_family.SHAPE, "ling32")
        self.assertEqual(lingloop_family.COMPONENT, "strata-ling32")
        for build in lingloop_family.BUILDS:
            fn = lingloop_family.build_file(build)
            self.assertIsNotNone(lingloop_family.size_of(fn))
            sha = lingloop_family.sha256_of(fn)
            self.assertEqual(len(sha), 64)
            self.assertTrue(lingloop_family.is_lingloop_model_path(fn))
            self.assertIn(lingloop_family.GGUF_REV, lingloop_family.hf_rel_path(fn))
            self.assertEqual(lingloop_family.build_of_model_name(lingloop_family.model_key(build)), build)
        self.assertEqual(lingloop_family.build_of_file("WebBrain-LingLoop-8B-A1.3B-IQ3_M-Mixed-BF16Out.gguf"), "IQ3_M-Mixed-BF16Out")
        self.assertEqual(lingloop_family.build_of_file("WebBrain-LingLoop-8B-A1.3B-IQ4_XS-Mixed-BF16Out.gguf"), "IQ4_XS-Mixed-BF16Out")
        self.assertEqual(lingloop_family.build_of_file("custom-lingloop.gguf", 5_100_000_000), "Q4_K_M-BF16Out")
        self.assertEqual(lingloop_family.build_of_file("custom-lingloop.gguf", 4_947_496_256), "IQ4_XS-Mixed-BF16Out")
        self.assertEqual(lingloop_family.build_of_file("lingloop-iq3.gguf"), "IQ3_M-Mixed-BF16Out")
        self.assertEqual(len({lingloop_family.size_of(f) for f in lingloop_family.FILES}), len(lingloop_family.FILES))
        self.assertIn("lingloop", custom_models.FAMILY_TAGS)
        self.assertIn("lingloop", custom_models.DISPLAY_FAMILY)

    def test_ling32_kind_recognizes_lingloop_gguf(self):
        self.assertTrue(ling32_kind.is_ling32_model_path("/models/WebBrain-LingLoop-8B-A1.3B-Q4_K_M-BF16Out.gguf"))
        self.assertTrue(ling32_kind.is_ling32_model_path("C:\\models\\bailingmoe3_loop-q4.gguf"))
        self.assertTrue(ling32_kind.is_ling32_model_path("Ling-3.2-Air-SQ-96.strata"))
        self.assertFalse(ling32_kind.is_ling32_model_path("Hy4-Flash-SQ-64.strata"))
        self.assertEqual(serve_server.arch_from_tokenizer(None, "bailingmoe2"), "ling32")
        self.assertEqual(serve_server.arch_from_tokenizer(None, "bailingmoe3"), "ling32")

    def test_tokenizer_bailingmoe2_nfc_and_gguf_extract(self):
        for pre in ("bailingmoe", "bailingmoe2", "bailingmoe3", "ling32"):
            self.assertEqual(strata_tokenizer.pre_tokenizer_kind(pre), "ling32")
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "WebBrain-LingLoop-8B-A1.3B-Q4_K_M-BF16Out.gguf"
            _write_mini_lingloop_gguf(gp)
            tok = strata_tokenizer.Tokenizer.from_gguf(gp)
            self.assertTrue(tok.nfc)
            # NFD 'e\u0301' should normalize to NFC '\u00e9'
            self.assertEqual(tok.encode("cafe\u0301"), tok.encode("caf\u00e9"))

            out = Path(td) / "tok"
            cfg = ling32_tokenizer.convert_gguf(gp, out)
            self.assertEqual(cfg["pre"], "bailingmoe2")
            self.assertEqual(cfg["normalizer"], "nfc")
            self.assertEqual(cfg["special_ids"]["eos"], 259)
            for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
                self.assertTrue((out / name).is_file(), name)

            # _ensure_shape_tokenizer auto-generates missing tokenizer from a LingLoop GGUF
            auto_tok = Path(td) / "auto_tok"
            run_cfg = {"arch": "ling32", "args": ["--model", str(gp), "--ctx", "4096"]}
            self.assertTrue(serve_server._ensure_shape_tokenizer(run_cfg, auto_tok))
            self.assertTrue((auto_tok / "vocab.json").is_file())
            self.assertEqual(json.loads((auto_tok / "tokenizer.json").read_text(encoding="utf-8"))["normalizer"], "nfc")

    def test_model_scan_and_plan_import(self):
        self.assertIn("bailingmoe3_loop", model_scan.KNOWN_ARCHS)
        self.assertIn("bailingmoe3", model_scan.KNOWN_ARCHS)
        sets = model_scan.build_sets()
        lingloop_sets = [s for s in sets if s["family"] == "lingloop"]
        self.assertEqual({s["model"] for s in lingloop_sets}, set(lingloop_family.BUILDS))

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "WebBrain-LingLoop-8B-A1.3B-Custom.gguf"
            _write_mini_lingloop_gguf(gp)
            plan = models.plan_import(str(gp))
            self.assertEqual(plan["issues"], [])
            cand = plan["candidate_selection"]
            self.assertIsNotNone(cand)
            self.assertEqual(cand["family"], "lingloop")
            self.assertEqual(cand["basis"], "lingloop_gguf")
            self.assertTrue(cand["custom"])
            self.assertEqual(cand["setup_args_hint"][:2], ["--family", "lingloop"])

    def test_setup_cli_accepts_lingloop_family(self):
        r = subprocess.run([sys.executable, str(TERMINAL / "setup.py"), "--family", "lingloop", "--help"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("lingloop", r.stdout)
        self.assertIn("Q4_K_M-BF16Out", r.stdout)


if __name__ == "__main__":
    unittest.main()
