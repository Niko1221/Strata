"""NemoChonk pictures on the ncx engine (serve/nemochonk_images.py): the template writes one [IMG] per picture, the engine wants one per merged-grid cell in mistral_common's layout
(ERR image_token_count 1 placeholders vs 9 image tokens on 0.2.35).  The grid follows the engine's size rule (ncx_vision_img.cpp): longer side <= 1540, each side rounded up to 28.
The end-to-end part drives serve/server.py with tools/nemochonk_mock_engine.py in its ncx-pictures mode (it refuses a prompt whose [IMG] count is not the pictures' cells, as ncx does)."""
from __future__ import annotations

import base64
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

    def harness(self, td, scripts, ncx=True):
        from serve.test_nemochonk_serve_e2e import Harness
        return Harness(Path(td), scripts, env={"NEMOCHONK_MOCK_NCX_IMAGES": "1"} if ncx else {"NEMOCHONK_MOCK_NCX_IMAGES": "0"})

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


class CapSide(unittest.TestCase):
    def test_only_a_longer_side_over_the_cap_is_shrunk(self):
        try:
            import PIL  # noqa: F401 - without Pillow the picture goes on at its own size
        except ImportError:
            self.skipTest("Pillow is not installed")
        small = png(640, 360)
        self.assertIs(NI.cap_side(small, 1024), small)
        big = png(1920, 1080)
        self.assertIs(NI.cap_side(big, 0), big)
        self.assertIs(NI.cap_side(big, -1), big)
        for size, want in (((1920, 1080), (1024, 576)), ((1920, 361), (1024, 193)), ((361, 1920), (193, 1024)), ((10000, 15), (1024, 2))):
            self.assertEqual(NI.image_size(NI.cap_side(png(*size), 1024)), want)


if __name__ == "__main__":
    unittest.main()
