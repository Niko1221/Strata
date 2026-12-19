"""Unit tests for opt-in STRATA_BGENB binary batch prompt framing in serve/server.py."""
from __future__ import annotations

import io
import os
import struct
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import server


def _make_engine(info=None, closing=False):
    eng = server.StrataEngine.__new__(server.StrataEngine)
    eng.wlock = threading.Lock()
    eng.info = dict(info) if info is not None else {}
    eng.closing = closing
    eng._engine_died = lambda: server.EngineDied("engine died")
    raw = io.BytesIO()
    stdin = io.TextIOWrapper(raw, encoding="utf-8", newline="\n")
    eng.proc = SimpleNamespace(stdin=stdin)
    return eng, raw


class BgenbFramingTests(unittest.TestCase):
    def test_default_off_sends_ascii(self):
        eng, raw = _make_engine(info={"bgenb": 1})
        prompt = list(range(1024))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_BGENB", None)
            used = eng._send_bgen_prompt("BGEN 0 64 temp=0.0", prompt)
        self.assertFalse(used)
        expected = f"BGEN 0 64 temp=0.0 {','.join(str(t) for t in prompt)}\n".encode("utf-8")
        self.assertEqual(raw.getvalue(), expected)

    def test_explicit_zero_sends_ascii(self):
        eng, raw = _make_engine(info={"bgenb": 1})
        prompt = list(range(1024))
        with mock.patch.dict(os.environ, {"STRATA_BGENB": "0"}):
            used = eng._send_bgen_prompt("BGEN 1 32", prompt)
        self.assertFalse(used)
        self.assertTrue(raw.getvalue().startswith(b"BGEN 1 32 0,1,2,"))

    def test_opt_in_without_engine_capability_falls_back_to_ascii(self):
        eng, raw = _make_engine(info={"logit_bias": 1})
        prompt = list(range(1024))
        with mock.patch.dict(os.environ, {"STRATA_BGENB": "1"}):
            used = eng._send_bgen_prompt("BGEN 2 16", prompt)
        self.assertFalse(used)
        self.assertTrue(raw.getvalue().startswith(b"BGEN 2 16 0,1,2,"))

    def test_opt_in_short_prompt_or_embeddings_falls_back_to_ascii(self):
        eng, raw = _make_engine(info={"bgenb": 1})
        with mock.patch.dict(os.environ, {"STRATA_BGENB": "1"}):
            used_short = eng._send_bgen_prompt("BGEN 0 16", list(range(1023)))
            self.assertFalse(used_short)
            used_img = eng._send_bgen_prompt("BGENI 0 16 /tmp/emb.bin", list(range(1024)), embeddings="/tmp/emb.bin")
            self.assertFalse(used_img)
        lines = raw.getvalue().decode("utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("BGEN 0 16 0,1,2,"))
        self.assertTrue(lines[1].startswith("BGENI 0 16 /tmp/emb.bin 0,1,2,"))

    def test_opt_in_binary_framing_exact_le_int32_including_newline_bytes(self):
        eng, raw = _make_engine(info={"bgenb": 1})
        # Include 0x0A (newline) bytes inside token IDs to verify framing stays binary-clean.
        prompt = [10, 0x0A0A0A0A, 0x00000A0D, 151643] + list(range(1020))
        with mock.patch.dict(os.environ, {"STRATA_BGENB": "1"}):
            used = eng._send_bgen_prompt("BGEN 3 128 temp=0.6 cvec=1 slot_read=1", prompt)
            eng._send("BSTOP 3")
        self.assertTrue(used)
        wire = raw.getvalue()
        nl = wire.index(b"\n")
        header = wire[:nl].decode("utf-8")
        self.assertEqual(header, f"BGENB 3 128 temp=0.6 cvec=1 slot_read=1 n={len(prompt)}")
        payload_end = nl + 1 + len(prompt) * 4
        payload = wire[nl + 1 : payload_end]
        unpacked = list(struct.unpack(f"<{len(prompt)}i", payload))
        self.assertEqual(unpacked, prompt)
        # Trailing text command must follow immediately after exact payload bytes.
        self.assertEqual(wire[payload_end:], b"BSTOP 3\n")

    def test_int32_overflow_falls_back_to_ascii_without_corrupting_stream(self):
        eng, raw = _make_engine(info={"bgenb": 1})
        prompt = [1 << 35] + list(range(1023))
        with mock.patch.dict(os.environ, {"STRATA_BGENB": "1"}):
            used = eng._send_bgen_prompt("BGEN 0 8", prompt)
        self.assertFalse(used)
        self.assertTrue(raw.getvalue().startswith(f"BGEN 0 8 {1 << 35},0,1,".encode("utf-8")))

    def test_broken_pipe_raises_closing_or_died(self):
        class BrokenStdin:
            buffer = object()

            def write(self, _s):
                raise BrokenPipeError("gone")

            def flush(self):
                pass

        for closing, exc_cls in ((True, server.EngineClosing), (False, server.EngineDied)):
            eng, _ = _make_engine(info={"bgenb": 1}, closing=closing)
            eng.proc = SimpleNamespace(stdin=BrokenStdin())
            with mock.patch.dict(os.environ, {"STRATA_BGENB": "1"}):
                with self.assertRaises(exc_cls):
                    eng._send_bgen_prompt("BGEN 0 16", list(range(1024)))

    def test_update_info_parses_bgenb_capability(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng.info = {}
        eng._update_info("INFO logit_bias=1 bgenb=1 context=32768 kv=fp16")
        self.assertEqual(eng.info.get("bgenb"), 1)
        self.assertEqual(eng.info.get("logit_bias"), 1)


if __name__ == "__main__":
    unittest.main()
