"""NemoChonk pictures on the ncx engine (serve/nemochonk_images.py): the template writes one [IMG] per picture, the engine wants one per merged-grid cell in mistral_common's layout
(ERR image_token_count 1 placeholders vs 9 image tokens on 0.2.35).  The grid follows the engine's size rule (ncx_vision_img.cpp): longer side <= 1540, each side rounded up to 28.
The end-to-end part drives serve/server.py with tools/nemochonk_mock_engine.py in its ncx-pictures mode (it refuses a prompt whose [IMG] count is not the pictures' cells, as ncx does)."""
from __future__ import annotations

import base64
import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import nemochonk_images as NI  # noqa: E402

IMG, BRK, END = 10, 12, 13


def png(w: int, h: int, full: bool = True) -> bytes:
    """A w x h grey PNG (full=False: the signature and IHDR only, enough for a size)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    head = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    if not full:
        return head
    rows = b"".join(b"\x00" + bytes([(x * 7 + y * 3) & 0xFF for x in range(w)]) for y in range(h))
    return head + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def jpeg_head(w: int, h: int, sof: int = 0xC0, app_len: int = 16) -> bytes:
    """A JPEG's start: SOI, an APPn block of app_len bytes, DQT-less SOF with the size (the size reader stops there)."""
    app = b"\xff\xe1" + struct.pack(">H", app_len) + b"\x00" * (app_len - 2)
    sofseg = bytes([0xFF, sof]) + struct.pack(">HBHHB", 11, 8, h, w, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app + sofseg


def bmp_head(w: int, h: int) -> bytes:
    return b"BM" + struct.pack("<IHHI", 0, 0, 0, 54) + struct.pack("<Iii", 40, w, h) + b"\x00" * 28


def gif_head(w: int, h: int) -> bytes:
    return b"GIF89a" + struct.pack("<HH", w, h) + b"\x00\x00\x00"


class Grid(unittest.TestCase):
    def test_the_engines_size_rule(self):
        self.assertEqual(NI.grid(64, 64), (3, 3))                 # the live failure: 1 placeholder vs 9
        self.assertEqual(NI.grid(448, 448), (16, 16))             # 1 vs 256
        self.assertEqual(NI.grid(1000, 300), (11, 36))            # (gh, gw): 300 -> 308 px, 1000 -> 1008 px
        self.assertEqual(NI.grid(28, 28), (1, 1))
        self.assertEqual(NI.grid(29, 1), (1, 2))
        self.assertEqual(NI.grid(1540, 1540), (55, 55))           # at the cap: not shrunk
        self.assertEqual(NI.grid(1541, 1541), (55, 55))           # just over: back to 1540

    def test_a_huge_picture_is_brought_down_to_1540_on_its_longer_side(self):
        self.assertEqual(NI.grid(4000, 3000), (42, 55))           # 1540 x 1155 -> 1540 x 1176
        self.assertEqual(NI.grid(3000, 4000), (55, 42))
        self.assertEqual(NI.grid(8000, 8000), (55, 55))
        self.assertEqual(NI.grid(20000, 1), (1, 55))              # a 1 px side rounds to 0 px: one cell, as the engine's C division gives

    def test_rounding_is_half_away_from_zero_like_std_round(self):
        self.assertEqual(NI._round(2.5), 3)
        self.assertEqual(NI._round(3.5), 4)
        self.assertEqual(NI._round(2.4999), 2)
        self.assertEqual(NI._round(0.0), 0)

    @unittest.skipUnless(__import__("importlib").util.find_spec("mistral_common"), "mistral_common is not installed")
    def test_the_same_grid_as_mistral_commons_image_encoder(self):
        from PIL import Image
        from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder
        enc = ImageEncoder(ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2), None)
        for w, h in ((64, 64), (448, 448), (1000, 300), (4000, 3000), (1920, 1080), (1080, 1920), (333, 777), (5000, 17), (2048, 1536), (1541, 900)):
            gw, gh = enc._image_to_num_tokens(Image.new("RGB", (w, h)))
            self.assertEqual(NI.grid(w, h), (gh, gw), (w, h))


class Layout(unittest.TestCase):
    def test_rows_of_img_then_break_and_img_end_last(self):
        self.assertEqual(NI.tokens(1, 1), [IMG, END])
        self.assertEqual(NI.tokens(2, 3), [IMG, IMG, IMG, BRK, IMG, IMG, IMG, END])
        t = NI.tokens(16, 16)
        self.assertEqual((len(t), t.count(IMG), t.count(BRK), t.count(END), t[-1]), (16 * 17, 256, 15, 1, END))

    def test_only_the_ncx_engine_expands_in_serve(self):
        self.assertTrue(NI.expands_in_serve({"engine": "ncx-serve-0", "images": 1}))
        self.assertTrue(NI.expands_in_serve({"engine": "ncsy-serve-0", "images": 1}))
        self.assertTrue(NI.expands_in_serve({"engine": "strata-nemochonk-serve-0", "backend": "metal", "images": 1}))   # Metal engine expands in serve (#12287)
        self.assertFalse(NI.expands_in_serve({"engine": "strata-nemochonk-serve-0", "images": 1}))   # the community engine expands one [IMG] itself
        self.assertFalse(NI.expands_in_serve({}))
        self.assertFalse(NI.expands_in_serve(None))


class Sizes(unittest.TestCase):
    def test_the_headers_stb_reads(self):
        self.assertEqual(NI.image_size(png(64, 48)), (64, 48))
        self.assertEqual(NI.image_size(png(5000, 300, full=False)), (5000, 300))
        self.assertEqual(NI.image_size(jpeg_head(1000, 300)), (1000, 300))
        self.assertEqual(NI.image_size(jpeg_head(640, 480, sof=0xC2)), (640, 480))     # progressive
        self.assertEqual(NI.image_size(bmp_head(100, -50)), (100, 50))                   # top-down BMP
        self.assertEqual(NI.image_size(gif_head(30, 20)), (30, 20))
        with self.assertRaises(ValueError):
            NI.image_size(b"\xff\xd8\xff\xe0")                                             # cut short

    def test_a_file_with_a_long_exif_block_and_one_over_64_mp(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.jpg"
            p.write_bytes(jpeg_head(1000, 300, app_len=65000) + jpeg_head(1, 1)[2:])      # the frame header past the first 64 KiB read
            self.assertEqual(NI.file_grid(p), (11, 36))
            big = Path(td) / "big.png"
            big.write_bytes(png(9000, 8000, full=False))
            with self.assertRaises(ValueError) as cm:
                NI.file_grid(big)
            self.assertIn("64 MP", str(cm.exception))


class Expand(unittest.TestCase):
    def files(self, td, *sizes):
        out = []
        for i, (w, h) in enumerate(sizes):
            p = Path(td) / f"{i}.png"
            p.write_bytes(png(w, h, full=False))
            out.append(str(p))
        return out

    def test_each_img_becomes_its_pictures_grid_in_order(self):
        with tempfile.TemporaryDirectory() as td:
            files = self.files(td, (64, 64), (1000, 300), (4000, 3000))
            ids = [1, 3, 500, IMG, 501, IMG, IMG, 4]
            out = NI.expand(ids, files)
            self.assertEqual(out, [1, 3, 500] + NI.tokens(3, 3) + [501] + NI.tokens(11, 36) + NI.tokens(42, 55) + [4])
            self.assertEqual(out.count(IMG), 9 + 11 * 36 + 42 * 55)

    def test_a_count_that_does_not_match_is_a_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            files = self.files(td, (64, 64), (64, 64))
            with self.assertRaises(ValueError):
                NI.expand([1, IMG, 4], files)
            with self.assertRaises(ValueError):
                NI.expand([1, IMG, IMG, IMG, 4], files)

    def test_no_picture_no_change(self):
        self.assertEqual(NI.expand([1, 3, 500, 4], []), [1, 3, 500, 4])


def data_url(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


class ServeWithTheNcxEngine(unittest.TestCase):
    """serve/server.py + the mock in its ncx-pictures mode: 200s, and the GEN line holds the full layout."""

    def harness(self, td, scripts, ncx=True, env_extra=None):
        from serve.test_nemochonk_serve_e2e import Harness
        env = {"NEMOCHONK_MOCK_NCX_IMAGES": "1" if ncx else "0"}
        if env_extra:
            env.update(env_extra)
        return Harness(Path(td), scripts, env=env)

    @staticmethod
    def blocks(ids):
        """The picture blocks of a prompt: (gh, gw) of each run of [IMG]/[IMG_BREAK] ending at [IMG_END]."""
        out, row, rows = [], 0, []
        for t in ids:
            if t == IMG:
                row += 1
            elif t in (BRK, END):
                rows.append(row)
                row = 0
                if t == END:
                    assert len(set(rows)) == 1, rows
                    out.append((len(rows), rows[0]))
                    rows = []
        return out

    def assert_no_image_leak(self, text: str, *urls: str):
        self.assertNotIn("data:image/png;base64,", text)
        for u in urls:
            token = u.split(",", 1)[1][:24] if "," in u else u
            self.assertNotIn(token, text)

    def test_openai_chat_one_two_and_earlier_turn_pictures(self):
        from serve.test_nemochonk_serve_e2e import post_json
        small, mid, wide = data_url(png(64, 64)), data_url(png(448, 448)), data_url(png(1000, 300))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["It is grey.</s>"] * 6) as h:
            r = post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": small}}]}],
                                                             "temperature": 0})
            self.assertEqual(r["choices"][0]["message"]["content"], "It is grey.")
            head, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3)])
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 1)
            self.assertIn("what?" + "[IMG]" * 3 + "[IMG_BREAK]" + "[IMG]" * 3 + "[IMG_BREAK]" + "[IMG]" * 3 + "[IMG_END][/INST]", text)
            self.assertEqual(r["usage"]["prompt_tokens"], len(ids))

            post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image_url", "image_url": {"url": mid}},
                                                                                                  {"type": "image_url", "image_url": {"url": wide}}]}], "temperature": 0})
            head, _, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(16, 16), (11, 36)])
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 2)

            conv = [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": small}}]},
                    {"role": "assistant", "content": "It is grey."},
                    {"role": "user", "content": [{"type": "text", "text": "and this?"}, {"type": "image_url", "image_url": {"url": mid}}]},
                    {"role": "assistant", "content": "Also grey."},
                    {"role": "user", "content": "which one is bigger?"}]
            post_json(f"{h.base}/v1/chat/completions", {"messages": conv, "temperature": 0})
            _, _, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3), (16, 16)])

    def test_anthropic_messages_with_a_base64_picture(self):
        from serve.test_nemochonk_serve_e2e import post_json
        b64 = base64.b64encode(png(448, 448)).decode("ascii")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["Grey.</s>"]) as h:
            r = post_json(f"{h.base}/v1/messages", {"model": "nemochonk", "max_tokens": 64, "temperature": 0,
                                                    "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                                                                                              {"type": "text", "text": "describe"}]}]})
            self.assertEqual(r["content"][-1]["text"], "Grey.")
            self.assertEqual(self.blocks(h.gens()[-1][2]), [(16, 16)])

    def test_text_only_prompts_are_the_same_ids_as_before(self):
        from serve.test_nemochonk_serve_e2e import post_json
        body = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi, and spell [IMG] literally."}], "temperature": 0}
        got = []
        for ncx in (True, False):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["hi</s>"], ncx=ncx) as h:
                post_json(f"{h.base}/v1/chat/completions", body)
                got.append(h.gens()[-1][2])
        self.assertEqual(got[0], got[1])
        self.assertNotIn(IMG, got[0])                                             # the typed [IMG] is text

    def test_tool_and_assistant_images_across_chat_responses_and_anthropic(self):
        from serve.test_nemochonk_serve_e2e import post_json
        small, mid, wide = data_url(png(64, 64)), data_url(png(448, 448)), data_url(png(1000, 300))
        b64_mid = base64.b64encode(png(448, 448)).decode("ascii")
        call_msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_image", "arguments": "{}"}}]}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["Done.</s>"] * 16) as h:
            # E01 + E04: Chat tool image + user image order & prompt_tokens
            r = post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": [{"type": "text", "text": "u"}, {"type": "image_url", "image_url": {"url": small}}]},
                call_msg,
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "t"}, {"type": "image_url", "image_url": {"url": mid}}]},
            ], "temperature": 0})
            head, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3), (16, 16)])
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 2)
            self.assertEqual(r["usage"]["prompt_tokens"], len(ids))
            self.assertIn("[TOOL_RESULTS][IMG]", text)
            self.assert_no_image_leak(text, small, mid)

            # E02 + E07 + E08: Responses function_call_output, 2-turn & 3-turn replay + new image B
            inp1 = [
                {"role": "user", "content": [{"type": "input_text", "text": "inspect"}]},
                {"type": "function_call", "call_id": "rc1", "name": "read_image", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "rc1", "output": [
                    {"type": "input_text", "text": "loaded"}, {"type": "input_image", "image_url": small}]},
            ]
            r1 = post_json(f"{h.base}/v1/responses", {"model": "nemochonk", "input": inp1, "temperature": 0})
            self.assertEqual(r1["status"], "completed")
            self.assertEqual(self.blocks(h.gens()[-1][2]), [(3, 3)])
            inp2 = inp1 + [{"role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
                           {"role": "user", "content": [{"type": "input_text", "text": "again"}]}]
            r2 = post_json(f"{h.base}/v1/responses", {"model": "nemochonk", "input": inp2, "temperature": 0})
            self.assertEqual(r2["status"], "completed")
            self.assertEqual(self.blocks(h.gens()[-1][2]), [(3, 3)])
            inp3 = inp2 + [{"role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
                           {"type": "function_call", "call_id": "rc2", "name": "read_image", "arguments": "{}"},
                           {"type": "function_call_output", "call_id": "rc2", "output": [{"type": "input_image", "image_url": mid}]}]
            r3 = post_json(f"{h.base}/v1/responses", {"model": "nemochonk", "input": inp3, "temperature": 0})
            self.assertEqual(r3["status"], "completed")
            head, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3), (16, 16)])
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 2)
            self.assert_no_image_leak(text, small, mid)

            # E03: Anthropic tool_result base64 image
            ra = post_json(f"{h.base}/v1/messages", {"model": "nemochonk", "max_tokens": 64, "temperature": 0, "messages": [
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "read_image", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": [
                    {"type": "text", "text": "img"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_mid}}]}]},
            ]})
            self.assertEqual(ra["content"][-1]["text"], "Done.")
            _, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(16, 16)])
            self.assertNotIn(b64_mid[:24], text)

            # E09: out-of-order parallel tool results reordered to call order (small, mid, wide -> 661 IMG tokens)
            post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": "three"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "p1", "type": "function", "function": {"name": "read_image", "arguments": "{}"}},
                    {"id": "p2", "type": "function", "function": {"name": "read_image", "arguments": "{}"}},
                    {"id": "p3", "type": "function", "function": {"name": "read_image", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "p3", "content": [{"type": "image_url", "image_url": {"url": wide}}]},
                {"role": "tool", "tool_call_id": "p1", "content": [{"type": "image_url", "image_url": {"url": small}}]},
                {"role": "tool", "tool_call_id": "p2", "content": [{"type": "image_url", "image_url": {"url": mid}}]},
            ], "temperature": 0})
            _, _, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3), (16, 16), (11, 36)])
            self.assertEqual(ids.count(IMG), 9 + 256 + 396)

            # E05 + E06: single and consecutive assistant images
            post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": "show"},
                {"role": "assistant", "content": "A"},
                {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": small}}]},
                {"role": "assistant", "content": "B"},
                {"role": "user", "content": "ok"},
            ], "temperature": 0})
            _, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3)])
            self.assertIn("A[IMG]", text)
            self.assertIn("[IMG_END]B</s>", text)

            # E10 + E18: reasoning levels low/high/max/none + strata_prefix ignored cleanly with image
            for effort in ("low", "high", "max", "none"):
                post_json(f"{h.base}/v1/chat/completions", {"messages": [
                    {"role": "user", "content": "q"}, call_msg,
                    {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": small}}]},
                ], "reasoning_effort": effort, "strata_prefix": {"messages": 2}, "temperature": 0})
                head, _, ids = h.gens()[-1]
                self.assertEqual(self.blocks(ids), [(3, 3)], effort)
                self.assertFalse(any(w.startswith("pin=") for w in head), head)

    def test_literals_split_parts_corrupted_tool_image_no_vision_and_community_mode(self):
        from serve.test_nemochonk_serve_e2e import post_error, post_json
        small = data_url(png(64, 64))
        bad = "data:image/png;base64,NOT_A_VALID_PNG"
        call_msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_image", "arguments": "{}"}}]}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["ok</s>"] * 8) as h:
            # E11 + E19: literal [IMG]/[IMG_BREAK]/[IMG_END] and split "[IM"+"G]" alongside one real 64x64 image -> exact 9/2/1 control ids
            post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": "check"}, call_msg,
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "Literal [IMG] [IMG_BREAK] [IMG_END] and "},
                    {"type": "text", "text": "[IM"}, {"type": "text", "text": "G]"},
                    {"type": "image_url", "image_url": {"url": small}},
                ]},
            ], "temperature": 0})
            _, _, ids = h.gens()[-1]
            self.assertEqual((ids.count(IMG), ids.count(BRK), ids.count(END)), (9, 2, 1))

            # E12: image-free tool result containing literals -> 0 control tokens
            post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": "check"}, call_msg,
                {"role": "tool", "tool_call_id": "c1", "content": "Only text [IMG] [IMG_BREAK] [IMG_END]."},
            ], "temperature": 0})
            _, _, ids = h.gens()[-1]
            self.assertEqual((ids.count(IMG), ids.count(BRK), ids.count(END)), (0, 0, 0))

            # E14: corrupted + valid tool image -> one omitted note + one valid 3x3 grid
            post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": "mix"}, call_msg,
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "image_url", "image_url": {"url": bad}},
                    {"type": "image_url", "image_url": {"url": small}},
                ]},
            ], "temperature": 0})
            head, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3)])
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 1)
            self.assertIn("[image omitted:", text)

        # E13 + E15: no-vision engine omits tool image (200, no image=) and keeps 400 on user image
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["ok</s>"] * 2, ncx=False) as h:
            r = post_json(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": "no vis"}, call_msg,
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": small}}]},
            ], "temperature": 0})
            self.assertEqual(r["choices"][0]["message"]["content"], "ok")
            head, text, ids = h.gens()[-1]
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 0)
            self.assertEqual(ids.count(IMG), 0)
            self.assertIn("[image omitted:", text)
            code, _ = post_error(f"{h.base}/v1/chat/completions", {"messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": small}}]}], "temperature": 0})
            self.assertEqual(code, 400)

        # E17: community vision engine (expands_in_serve=False) receives exactly one [IMG] per tool image, unexpanded
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            h = self.harness(td, ["ok</s>"], ncx=False)
            comm_mock = Path(td) / "community_mock_engine.py"
            comm_mock.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "def opt(k, d=None):\n"
                "    return args[args.index(k) + 1] if k in args else d\n"
                "scripts = json.loads(Path(opt('--script')).read_text(encoding='utf-8'))\n"
                "rec = Path(opt('--record'))\n"
                "def say(s): sys.stdout.write(s + '\\n'); sys.stdout.flush()\n"
                "say('INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=512 vram_experts=6468/14336 mtp=0 images=1')\n"
                "say('READY 32768 stop')\n"
                "turn = 0\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if line in ('', 'QUIT'):\n"
                "        if line == 'QUIT': break\n"
                "        continue\n"
                "    parts = line.split()\n"
                "    if parts[0] != 'GEN':\n"
                "        say('ERR unknown'); continue\n"
                "    imgs = [p[6:] for p in parts[1:-1] if p.startswith('image=')]\n"
                "    ids = [int(x) for x in parts[-1].split(',') if x]\n"
                "    with rec.open('a', encoding='utf-8') as f: f.write(line + '\\n')\n"
                "    if imgs and ids.count(10) != len(imgs):\n"
                "        say(f'ERR image_token_count {ids.count(10)} placeholders vs {len(imgs)} image tokens'); continue\n"
                "    out = scripts[turn % len(scripts)]; turn += 1\n"
                "    say(f'PP {len(ids)} {len(ids)} 0.10 1000.00')\n"
                "    for tid in out: say(f'T {tid}')\n"
                "    say(f'DONE {len(out)} {len(ids)} 0.10 0.10 stop 0 0 0')\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                h.exe.write_text(f'@echo off\r\n"{sys.executable}" "{comm_mock}" %*\r\n', encoding="utf-8")
            else:
                h.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{comm_mock}" "$@"\n', encoding="utf-8")
                h.exe.chmod(0o755)
            with h:
                r = post_json(f"{h.base}/v1/chat/completions", {"messages": [
                    {"role": "user", "content": "comm"}, call_msg,
                    {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": small}}]},
                ], "temperature": 0})
                self.assertEqual(r["choices"][0]["message"]["content"], "ok")
                head, _, ids = h.gens()[-1]
                self.assertEqual(sum(1 for w in head if w.startswith("image=")), 1)
                self.assertEqual((ids.count(IMG), ids.count(BRK), ids.count(END)), (1, 0, 0))

        # E16: custom (unpinned) template omitting tool [IMG] still fails with 400 mismatch
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            h = self.harness(td, ["ok</s>"], ncx=True)
            tmpl = h.tok_dir / "chat_template.jinja"
            tmpl.write_text(tmpl.read_text(encoding="utf-8").replace("[SYSTEM_PROMPT]", "[SYSTEM_PROMPT] "), encoding="utf-8")
            with h:
                code, err = post_error(f"{h.base}/v1/chat/completions", {"messages": [
                    {"role": "user", "content": "custom"}, call_msg,
                    {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": small}}]},
                ], "temperature": 0})
                self.assertEqual(code, 400)
                self.assertIn("do not match", str(err))

    def test_expands_in_serve_covers_ncx_ncsy_and_metal(self):
        self.assertTrue(NI.expands_in_serve({"engine": "ncx-serve-0"}))
        self.assertTrue(NI.expands_in_serve({"engine": "ncsy-serve-0"}))
        self.assertTrue(NI.expands_in_serve({"engine": "strata-nemochonk-serve-0", "backend": "metal"}))
        self.assertFalse(NI.expands_in_serve({"engine": "strata-nemochonk-serve-0"}))
        self.assertFalse(NI.expands_in_serve({"engine": "strata-nemochonk-serve-0", "backend": "cuda"}))
        self.assertFalse(NI.expands_in_serve(None))

    def test_responses_function_call_output_images_emit_img_placeholders(self):
        """#10650: Codex CLI view_image sends input_image inside function_call_output on /v1/responses; must emit matching [IMG] placeholders."""
        from serve.test_nemochonk_serve_e2e import post_json
        small, mid = data_url(png(64, 64)), data_url(png(448, 448))
        body = {
            "model": "nemochonk",
            "temperature": 0,
            "tools": [{"type": "function", "name": "view_image", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}],
            "input": [
                {"type": "message", "role": "user", "content": "Inspect the screenshot."},
                {"type": "function_call", "call_id": "call_1", "name": "view_image", "arguments": '{"path": "frame1.png"}'},
                {"type": "function_call_output", "call_id": "call_1", "output": [
                    {"type": "input_text", "text": "frame1:"},
                    {"type": "input_image", "image_url": small},
                    {"type": "input_text", "text": "frame2:"},
                    {"type": "input_image", "image_url": mid},
                ]},
            ],
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, self.harness(td, ["Two grey frames.</s>"]) as h:
            r = post_json(f"{h.base}/v1/responses", body)
            self.assertEqual(r["status"], "completed")
            head, text, ids = h.gens()[-1]
            self.assertEqual(self.blocks(ids), [(3, 3), (16, 16)])
            self.assertEqual(sum(1 for w in head if w.startswith("image=")), 2)
            self.assertIn("[TOOL_RESULTS]frame1:[IMG]", text)
            self.assertIn("[IMG_END]frame2:[IMG]", text)


if __name__ == "__main__":
    unittest.main()
