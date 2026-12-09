"""The hidden-state line and the row the server will accept. No engine."""
from __future__ import annotations

import base64
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.hidden_state import decode_vector, parse_hs_line  # noqa: E402
from serve.server_parts.http_api import check_request_sampling


def _line(rows, row, values):
    raw = struct.pack("<" + "f" * len(values), *values)
    return ("HS status=ok asked=last_prompt_token rep=r39 point=residual_streams_after_last_layer "
            f"layer=39 hc=1 dim={len(values)} dtype=f32 order=stream_major format=f32le_b64 "
            f"model=Qwen4-35B-A3B-Compact.strata rows={rows} row={row} {base64.b64encode(raw).decode('ascii')}")


class HiddenLine(unittest.TestCase):
    def test_the_last_row_decodes(self):
        got = parse_hs_line(_line(3, 2, [9.0, 10.0, 11.0, 12.0]))
        self.assertEqual(got["status"], "ok")
        self.assertEqual(got["representation"], "r39")
        self.assertEqual(got["shape"], [1, 4])
        self.assertEqual(got["row"], 2)
        self.assertEqual(decode_vector(got), [9.0, 10.0, 11.0, 12.0])

    def test_the_first_row_of_a_multi_row_chunk_is_not_a_success(self):
        # last_streams(out, 1) copies row 0. A chunk of 3 must not be reported as the last prompt token.
        got = parse_hs_line(_line(3, 0, [1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(got["status"], "unavailable")
        self.assertEqual(got["code"], "not_produced")
        self.assertNotIn("data", got)

    def test_one_row_is_the_last_row(self):
        got = parse_hs_line(_line(1, 0, [4.0]))
        self.assertEqual(got["status"], "ok")
        self.assertEqual(decode_vector(got), [4.0])

    def test_unavailable_is_distinct_from_a_vector(self):
        got = parse_hs_line("HS status=unavailable code=not_supported asked=last_prompt_token")
        self.assertEqual(got["status"], "unavailable")
        self.assertEqual(got["code"], "not_supported")
        self.assertIsNone(decode_vector(got))

    def test_a_short_vector_is_not_a_success(self):
        raw = base64.b64encode(struct.pack("<f", 1.0)).decode("ascii")
        got = parse_hs_line("HS status=ok asked=last_prompt_token rep=r39 point=residual_streams_after_last_layer "
                            f"layer=39 hc=4 dim=2048 dtype=f32 order=stream_major format=f32le_b64 model=m rows=1 row=0 {raw}")
        self.assertEqual(got["status"], "unavailable")

    def test_only_the_one_value_is_accepted(self):
        check_request_sampling({"return_hidden_states": "last_prompt_token"})
        check_request_sampling({})
        with self.assertRaises(ValueError):
            check_request_sampling({"return_hidden_states": "logits"})
        with self.assertRaises(ValueError):
            check_request_sampling({"return_hidden_states": ""})
