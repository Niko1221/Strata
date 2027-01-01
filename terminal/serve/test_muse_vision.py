"""Muse image parsing and template expansion without a GPU or a model."""
import io
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import muse_vision as vision


class MuseImages(unittest.TestCase):
    def test_inline_only(self):
        self.assertEqual(vision.inline("data:image/png;base64,YQ=="), b"a")
        for source in ("http://example.com", "file:///tmp/img", "/tmp/img",
                       "data:image/svg+xml;base64,YQ==", "data:image/jpeg;base64,!", ""):
            with self.subTest(source=source), self.assertRaises(ValueError):
                vision.validate([source])

    def test_tool_history_cannot_block_user_images(self):
        good = "data:image/png;base64,YQ=="
        sources = ["strata-tool-media:" + "a" * 64 + ".png", "https://example.org/x", "/tmp/x",
                   "data:image/png;base64,!", good, good]
        parts = [{"type": "image", "source": source} for source in sources]
        messages = [{"role": "tool", "content": parts}]
        vision.prepare_tool_images(messages, [good] * 3)
        self.assertEqual(parts[4], {"type": "image", "source": good})
        for part in parts[:4] + parts[5:]:
            self.assertTrue(part["text"].startswith("[image omitted:"))
        with self.assertRaises(ValueError):
            vision.prepare_tool_images(messages, ["/tmp/x"])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            vision.validate(["data:image/png;base64,YQ=="] * 5)
        with self.assertRaises(ValueError):
            vision.inline("data:image/png;base64," + "a" * (12 * 1024 * 1024))

    def test_interleaved(self):
        wrapped = [200080, 200092, 200081]
        self.assertEqual(vision.markers([1, 200092, 2, 200092, 3], 2),
                         [1] + wrapped + [2] + wrapped + [3])
        with self.assertRaises(ValueError):
            vision.markers([200092], 2)

    def test_rgb(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = io.BytesIO()
        Image.new("RGB", (2, 1), "red").save(buf, "PNG")
        self.assertEqual(vision.rgb(buf.getvalue()), struct.pack("<II", 2, 1) + b"\xff\0\0" * 2)
        with self.assertRaises(ValueError):
            vision.rgb(b"not a picture")
        buf = io.BytesIO()
        Image.new("RGB", (8193, 1)).save(buf, "PNG")
        with self.assertRaises(ValueError):
            vision.rgb(buf.getvalue())


class MuseGlimmerServingVision(unittest.TestCase):
    def _png_bytes(self, w=16, h=16):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = io.BytesIO()
        Image.new("RGB", (w, h), "blue").save(buf, "PNG")
        return buf.getvalue()

    def test_cpu_picture_cap_follows_effective_glimmer_mode(self):
        from serve import muse_kind
        cfg = {"exe": "component:strata-glimmer", "args": ["--mmproj", "vision.gguf", "--vision-mode", "cpu"]}
        limit = muse_kind.cpu_image_max_side
        self.assertEqual(limit(cfg), 0)
        cfg["glimmer_image_max_side"] = 672
        self.assertEqual(limit(cfg), 672)
        self.assertEqual(limit(dict(cfg, glimmer_image_max_side=0)), 0)
        self.assertEqual(limit(dict(cfg, exe="component:strata-muse")), 0)
        self.assertEqual(limit(dict(cfg, ui_vision_enabled=False)), 0)
        self.assertEqual(limit(dict(cfg, args=["--mmproj", "vision.gguf"])), 0)
        for mode in ("gpu", "auto"):
            self.assertEqual(limit(dict(cfg, user_args=["--vision-mode", mode])), 0)
        for bad in (True, -1, 0.5, "672", None, 8193):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "glimmer_image_max_side"):
                limit(dict(cfg, glimmer_image_max_side=bad))

    def test_cpu_picture_cap_preserves_shape_and_checks_the_original(self):
        from serve import muse_kind
        large = self._png_bytes(700, 1200)
        small = self._png_bytes(672, 392)
        self.assertEqual(muse_kind.normalize_image(large), large)
        self.assertEqual(muse_kind.normalize_image(small, max_side=672), small)
        limited = muse_kind.normalize_image(large, max_side=672)
        self.assertEqual(muse_kind._header_dims(limited), (392, 672))
        for invalid in (large[:-12], self._png_bytes(8193, 1)):
            with self.assertRaises(ValueError):
                muse_kind.normalize_image(invalid, max_side=672)

    def test_normalize_image_rejects_gif_and_truncated_png(self):
        from serve import muse_kind
        gif = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
        with self.assertRaises(ValueError):
            muse_kind.normalize_image(gif)
        with self.assertRaises(ValueError):
            muse_kind.normalize_image(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        good = self._png_bytes()
        self.assertEqual(muse_kind.normalize_image(good), good)

    def test_11880_mpo_phone_jpeg_accepted_in_normalize_and_rgb(self):
        """#11880: Phone JPEGs with embedded secondary gain-map/depth image (MPO, is_animated=True) must be accepted."""
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        from serve import muse_kind, muse_vision
        buf1, buf2 = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (24, 16), (200, 40, 20)).save(buf1, "JPEG")
        Image.new("RGB", (12, 8), (10, 20, 30)).save(buf2, "JPEG")
        j1, j2 = buf1.getvalue(), buf2.getvalue()
        # Construct a valid 2-frame MPO with APP2 MPF header right after SOI (FF D8) so Pillow detects format == "MPO"
        mpf_body = (
            b"II\x2a\x00" + struct.pack("<I", 8)
            + struct.pack("<H", 3)
            + struct.pack("<HHII", 0xB000, 7, 4, int.from_bytes(b"0100", "little"))
            + struct.pack("<HHII", 0xB001, 4, 1, 2)
            + struct.pack("<HHII", 0xB002, 7, 32, 50)
            + struct.pack("<I", 0)
            + struct.pack("<IIII", 0x00030000, len(j1), 0, 0)
            + struct.pack("<IIII", 0x00000000, len(j2), 0, 0)
        )
        # Recompute offsets relative to MPF TIFF header start (index 10 after SOI+FF E2+len+MPF\0)
        app2_hdr_len = 2 + 2 + 4 + len(mpf_body)
        img1_size = len(j1) + app2_hdr_len
        img2_offset = img1_size - (2 + 2 + 2 + 4)  # relative to II* header inside APP2
        mpf_body = (
            b"II\x2a\x00" + struct.pack("<I", 8)
            + struct.pack("<H", 3)
            + struct.pack("<HHII", 0xB000, 7, 4, int.from_bytes(b"0100", "little"))
            + struct.pack("<HHII", 0xB001, 4, 1, 2)
            + struct.pack("<HHII", 0xB002, 7, 32, 50)
            + struct.pack("<I", 0)
            + struct.pack("<IIII", 0x00030000, img1_size, 0, 0)
            + struct.pack("<IIII", 0x00000000, len(j2), img2_offset, 0)
        )
        app2 = b"\xff\xe2" + struct.pack(">H", 2 + 4 + len(mpf_body)) + b"MPF\x00" + mpf_body
        mpo = j1[:2] + app2 + j1[2:] + j2
        with Image.open(io.BytesIO(mpo)) as check_im:
            self.assertEqual(check_im.format, "MPO")
            self.assertTrue(getattr(check_im, "is_animated", False))
        out_png = muse_kind.normalize_image(mpo)
        self.assertTrue(out_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(muse_kind._header_dims(out_png), (24, 16))
        rgb = muse_vision.rgb(mpo)
        w, h = struct.unpack_from("<II", rgb, 0)
        self.assertEqual((w, h), (24, 16))
        self.assertEqual(len(rgb), 8 + 24 * 16 * 3)

    def test_tool_image_validation_replaces_gif_and_truncated_png_with_omission(self):
        import base64
        from serve import server
        gif = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
        trunc = b"\x89PNG\r\n\x1a\ntruncated"
        good = self._png_bytes()
        b64 = lambda b, mime: f"data:{mime};base64,{base64.b64encode(b).decode()}"
        parts = [
            {"type": "image", "source": b64(gif, "image/gif")},
            {"type": "image", "source": b64(trunc, "image/png")},
            {"type": "image", "source": b64(good, "image/png")},
        ]
        messages = [{"role": "tool", "content": parts}]
        eng = type("E", (), {"muse_engine": True, "info": {"images": 1}})()
        tok = type("T", (), {"encode": lambda self, s, parse_special=False: []})()
        tpl = type("P", (), {"source": ""})()
        svc = server.Service(eng, tok, tpl, model_name="muse-glimmer")
        svc._note_unreadable_tool_images(messages)
        self.assertEqual(parts[0]["type"], "text")
        self.assertTrue(parts[0]["text"].startswith("[image omitted:"))
        self.assertEqual(parts[1]["type"], "text")
        self.assertTrue(parts[1]["text"].startswith("[image omitted:"))
        self.assertEqual(parts[2]["type"], "image")

    def test_muse_vision_sidecar_path_reachable_in_prepare(self):
        import base64
        import tempfile
        from serve import server
        png = self._png_bytes()
        src = f"data:image/png;base64,{base64.b64encode(png).decode()}"
        class _Sidecar(server.MuseVision):
            def __init__(self, tmp_dir):
                self.dir = tmp_dir
                self.seen = []
            def encode(self, s, keep=False):
                self.seen.append(s)
                return (str(Path(self.dir) / "img.sve"), 64)
            def batch(self):
                import contextlib
                return contextlib.nullcontext()
            def all_cached(self, imgs):
                return True
        class _Eng:
            muse_engine = True
            max_context = 4096
            info = {}
        class _Tok:
            def encode(self, text, parse_special=False):
                return [1, vision.PATCH, 2] if parse_special else [99]
        class _Tpl:
            source = ""
            def render(self, messages, tools, **kwargs):
                return "stub"
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = _Sidecar(tmp)
            (Path(tmp) / "img.sve").write_bytes(b"\x00" * 16)
            svc = server.Service(_Eng(), _Tok(), _Tpl(), model_name="muse-glimmer", vision=sidecar)
            svc._encode_prompt = lambda messages, tools, kwargs: ([1, vision.PATCH, 2], False)
            ids, _, max_new = svc.prepare(
                [{"role": "user", "content": [{"type": "image", "source": src}]}],
                None, {}, max_new=64,
            )
            self.assertEqual(ids.count(vision.PATCH), 64)
            self.assertIn(vision.START, ids)
            self.assertIn(vision.END, ids)
            self.assertEqual(max_new, 64)
            svc.drop_embeddings()

    def test_image_budget_accounts_for_the_picture_sent_to_glimmer(self):
        import base64
        from serve import muse_kind, server
        class _Eng:
            muse_engine = True
            max_context = 4096
            info = {"images": 1}
        class _Tok:
            def encode(self, text, parse_special=False):
                return [1, vision.PATCH, 2] if parse_special else [99]
        class _Tpl:
            source = ""
        svc = server.Service(_Eng(), _Tok(), _Tpl(), model_name="muse-glimmer")
        svc._encode_prompt = lambda messages, tools, kwargs: ([1, vision.PATCH, 2], False)
        for size, cap, expected, rows in (
            ((16, 16), 0, (16, 16), 64),
            ((1200, 700), 672, (672, 392), 336),
        ):
            with self.subTest(size=size, cap=cap):
                src = "data:image/png;base64," + base64.b64encode(self._png_bytes(*size)).decode()
                svc.glimmer_image_max_side = cap
                try:
                    ids, _, max_new = svc.prepare(
                        [{"role": "user", "content": [{"type": "image", "source": src}]}],
                        None, {}, max_new=None,
                    )
                    self.assertEqual(muse_kind._image_dims(svc.embeddings.hy4[0]), expected)
                    self.assertEqual(len(ids), 3)
                    # The server budgets a square upper bound plus two boundaries in place of one placeholder.
                    self.assertEqual(max_new, 4096 - server.CTX_SLACK - (3 + rows + 1))
                finally:
                    svc.drop_embeddings()

    def test_muse_image_request_runs_exclusive_solo_gen_in_batch_mode(self):
        import queue
        import threading
        from serve import server
        eng = object.__new__(server.StrataEngine)
        eng.muse_engine = True
        eng.hy4_engine = False
        eng.inkling_engine = False
        eng.ling32_engine = False
        eng.nemochonk_engine = False
        eng.split_engine = False
        eng.batch = 2
        eng.gen = 1
        eng.ctl = threading.Lock()
        eng.ctl_epoch = 0
        eng.slot_cv = threading.Condition()
        eng.slot_busy = [False, False]
        eng.slot_claims = set()
        eng.slot_releasing = set()
        eng.slot_held = [[], []]
        eng.slot_prompt = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_live = [None, None]
        eng.waiting = 0
        eng.admitting = 0
        eng.wait_lens = []
        eng.arrivals = []
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.info = {"images": 1}
        eng.alive = lambda: True
        sent = []
        eng._send = sent.append
        eng._send_for = lambda born, line: sent.append(line)
        eng._last_done = None
        eng._ctl_mode = None
        eng._ctl_result = None
        eng._yielded = None
        eng._ctl_erred = False
        eng.last = {}
        def fake_control(cancel, arrived, stop_when=None, on_quiet=None, want_lp=False, lines_q=None, on_progress=None):
            # Must NOT allow stop_when interruption / promotion to BGEN
            assert stop_when is None
            assert on_quiet is None
            arrived(42)
            eng._last_done = "DONE 1 68 1.0 1.0 stop 0 0 0"
            eng.last = {"finish": "stop", "generated": 1, "prompt_tokens": 68}
            yield True
        eng._control = fake_control
        toks = list(eng.generate_batched([1, vision.PATCH, 2], 1, {"strata_hy4_images": ["sample.png"]}, threading.Event()))
        self.assertEqual(toks, [42])
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("GEN 1 image=sample.png "))

    def test_image_drain_flag_blocks_may_go_solo(self):
        import queue
        import threading
        import time
        from serve import server
        eng = object.__new__(server.StrataEngine)
        eng.muse_engine = True
        eng.hy4_engine = False
        eng.inkling_engine = False
        eng.ling32_engine = False
        eng.nemochonk_engine = False
        eng.split_engine = False
        eng.batch = 2
        eng.gen = 1
        eng.ctl = threading.Lock()
        eng.ctl_epoch = 0
        eng.slot_cv = threading.Condition()
        eng.slot_busy = [True, False]
        eng.slot_claims = {0}
        eng.slot_releasing = set()
        eng.slot_held = [[], []]
        eng.slot_prompt = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_live = [None, None]
        eng.waiting = 0
        eng.admitting = 0
        eng.wait_lens = []
        eng.arrivals = []
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.info = {"images": 1, "slot_cache": 1}
        eng.alive = lambda: True
        eng._send = lambda line: None
        eng._send_for = lambda born, line: None
        eng._last_done = None
        eng._ctl_mode = None
        eng._ctl_result = None
        eng._yielded = None
        eng._ctl_erred = False
        eng.last = {}
        observed = {}
        def fake_control(cancel, arrived, stop_when=None, on_quiet=None, want_lp=False, lines_q=None, on_progress=None):
            arrived(7)
            eng._last_done = "DONE 1 68 1.0 1.0 stop 0 0 0"
            eng.last = {"finish": "stop", "generated": 1, "prompt_tokens": 68}
            yield True
        eng._control = fake_control
        def release_slot():
            time.sleep(0.05)
            with eng.slot_cv:
                observed["may_go_solo_while_draining"] = eng._may_go_solo(64, 0, None)
                eng.slot_busy[0] = False
                eng.slot_claims.discard(0)
                eng.slot_cv.notify_all()
        t = threading.Thread(target=release_slot)
        t.start()
        toks = list(eng.generate_batched([1, vision.PATCH, 2], 1, {"strata_hy4_images": ["sample.png"]}, threading.Event()))
        t.join()
        self.assertEqual([t for t in toks if t is not None], [7])
        self.assertFalse(observed["may_go_solo_while_draining"])
        self.assertEqual(getattr(eng, "_image_draining", 0), 0)

    def test_normalize_image_rejects_truncated_iend_converts_rle_bmp_and_checks_no_pillow_limits(self):
        import builtins
        import struct
        from serve import muse_kind
        # 1. PNG missing its 12-byte IEND chunk must be rejected even with Pillow present.
        good_png = self._png_bytes(16, 16)
        self.assertGreater(len(good_png), 12)
        with self.assertRaises(ValueError):
            muse_kind.normalize_image(good_png[:-12])
        # 2. Synthetic 2x1 RLE8 BMP must be converted to PNG (not returned raw).
        rle_payload = b"\x02\x00\x00\x01"
        bf_off = 14 + 40 + 4
        bmp = (
            struct.pack("<2sIHHI", b"BM", bf_off + len(rle_payload), 0, 0, bf_off)
            + struct.pack("<IIIHHIIIIII", 40, 2, 1, 1, 8, 1, len(rle_payload), 2835, 2835, 1, 1)
            + b"\xff\x00\x00\x00"
            + rle_payload
        )
        converted = muse_kind.normalize_image(bmp)
        self.assertTrue(converted.startswith(b"\x89PNG\r\n\x1a\n"))
        # 3. With Pillow import disabled, 8193x1 PNG/JPEG/BMP are all rejected.
        oversized = []
        for fmt in ("PNG", "JPEG", "BMP"):
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGB", (8193, 1), "red").save(buf, fmt)
            oversized.append((fmt, buf.getvalue()))
        real_import = builtins.__import__
        def no_pil(name, *args, **kwargs):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("no pillow")
            return real_import(name, *args, **kwargs)
        builtins.__import__ = no_pil
        try:
            for fmt, blob in oversized:
                with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                    muse_kind.normalize_image(blob)
            with self.assertRaises(ValueError):
                muse_kind.normalize_image(good_png[:-12])
            self.assertEqual(muse_kind.normalize_image(good_png), good_png)
            self.assertEqual(muse_kind.normalize_image(good_png, max_side=16), good_png)
            with self.assertRaisesRegex(ValueError, "Pillow"):
                muse_kind.normalize_image(good_png, max_side=8)
        finally:
            builtins.__import__ = real_import

    def test_projected_rows_matches_glimmer_aspect_ratio_grid(self):
        from serve import muse_kind
        cases = [
            (482, 1048, 629), (479, 915, 544), (600, 1150, 924), (1392, 132, 250),
            (1085, 170, 228), (1085, 236, 304), (1085, 341, 456), (1086, 220, 312),
            (1086, 420, 585), (1086, 450, 624), (590, 465, 374), (599, 658, 483),
            (655, 658, 576), (831, 873, 960), (966, 765, 918), (1005, 849, 986),
            (1082, 1016, 1023), (1180, 930, 1008), (1211, 908, 972), (1468, 810, 989),
            (16, 16, 64), (None, None, 1024),
        ]
        for w, h, expected in cases:
            with self.subTest(w=w, h=h):
                self.assertEqual(muse_kind.projected_rows(w, h), expected)

    def test_projected_rows_matches_engine_grid_at_rounding_edges(self):
        from serve import muse_kind

        cases = [
            (216, 256, 72),      # Relative ratio error selects 80 rows.
            (256, 216, 72),      # The native score is symmetric on transpose.
            (225, 226, 81),      # Log-score tie prefers the larger grid.
            (1, 8192, 725),      # The minimum one-cell clamp still fits.
            (1, 65536, 1024),    # All four corners exceed the cap.
        ]
        for width, height, rows in cases:
            with self.subTest(width=width, height=height):
                self.assertEqual(muse_kind.projected_rows(width, height), rows)

    def test_rectangular_images_do_not_overcount_budget_in_prepare(self):
        import base64
        from serve import server
        png = self._png_bytes(482, 1048)
        src = f"data:image/png;base64,{base64.b64encode(png).decode()}"
        class _Eng:
            muse_engine = True
            max_context = 4096
            info = {"images": 1}
        class _Tok:
            def encode(self, text, parse_special=False):
                return [1, vision.PATCH, 2, vision.PATCH, 3] if parse_special else [99]
        class _Tpl:
            source = ""
        svc = server.Service(_Eng(), _Tok(), _Tpl(), model_name="muse-glimmer")
        svc._encode_prompt = lambda messages, tools, kwargs: ([1, vision.PATCH, 2, vision.PATCH, 3], False)
        _, _, max_new = svc.prepare(
            [{"role": "user", "content": [{"type": "image", "source": src}, {"type": "image", "source": src}]}],
            None, {}, max_new=None,
        )
        self.assertEqual(max_new, 4096 - server.CTX_SLACK - (5 + 2 * (629 + 1)))
        svc.drop_embeddings()
