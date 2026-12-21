"""#1229: a phone JPEG stored turned (EXIF Orientation 6 or 8) is turned upright before the vision encoder reads it."""
from __future__ import annotations

import builtins
import io
import struct
import unittest
from unittest import mock

from serve.server import Vision

try:
    from PIL import Image
except ImportError:                 # Pillow is optional: the image then goes through as it was
    Image = None


def jpeg(size, orientation=None) -> bytes:
    im = Image.new("RGB", size, (200, 30, 30))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif)
    return out.getvalue()


@unittest.skipIf(Image is None, "Pillow is not installed")
class ExifOrientation(unittest.TestCase):
    def test_a_turned_jpeg_comes_out_upright_as_a_png(self):
        for tag in (6, 8):
            out = Vision.normalize(jpeg((40, 20), tag))
            self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(Image.open(io.BytesIO(out)).size, (20, 40))

    def test_a_jpeg_without_the_tag_or_with_tag_1_passes_through_unchanged(self):
        for tag in (None, 1):
            data = jpeg((40, 20), tag)
            self.assertIs(Vision.normalize(data), data)

    def test_png_passes_through(self):
        out = io.BytesIO()
        Image.new("RGB", (4, 4)).save(out, format="PNG")
        self.assertEqual(Vision.normalize(out.getvalue()), out.getvalue())

    def test_a_broken_jpeg_is_left_as_it_was_sent(self):
        data = b"\xff\xd8\xff" + b"not a jpeg"
        self.assertEqual(Vision.normalize(data), data)


@unittest.skipIf(Image is None, "Pillow is not installed")
class DecoderAllowlist(unittest.TestCase):
    """GHSA-78g4-xqwv-q3g8 (#4220): a crafted JPEG 2000 reached OpenJPEG's heap overflow through Image.open().load(), because
    Pillow picks the decoder by the file's first bytes.  Only the formats the picture reader documents are opened."""

    @staticmethod
    def sample(fmt, **kw) -> bytes:
        out = io.BytesIO()
        Image.new("RGB", (16, 8), (10, 120, 200)).save(out, format=fmt, **kw)
        return out.getvalue()

    def test_a_jpeg_2000_picture_is_refused_before_any_decoder_runs(self):
        try:
            data = self.sample("JPEG2000")
        except (KeyError, OSError, ValueError):
            self.skipTest("this Pillow cannot write JPEG 2000")
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("the JPEG 2000 decoder ran")):
            with self.assertRaises(ValueError) as caught:
                Vision.normalize(data)
        self.assertIn("could not be read", str(caught.exception))

    def test_other_formats_outside_the_list_are_refused_too(self):
        for fmt in ("PPM", "ICO", "TGA"):
            with self.subTest(fmt):
                with self.assertRaises(ValueError):
                    Vision.normalize(self.sample(fmt))

    def test_the_documented_formats_still_become_a_png(self):
        for fmt, kw in (("WEBP", {}), ("TIFF", {}), ("GIF", {}), ("PNG", {})):
            with self.subTest(fmt):
                data = self.sample(fmt, **kw)
                out = Vision.normalize(data)
                self.assertEqual(Image.open(io.BytesIO(out)).size, (16, 8))

    def test_a_phone_mpo_file_is_still_read_and_turned(self):
        a, b = Image.new("RGB", (40, 20), (200, 30, 30)), Image.new("RGB", (40, 20), (30, 200, 30))
        exif = Image.Exif()
        exif[0x0112] = 6
        out = io.BytesIO()
        a.save(out, format="MPO", save_all=True, append_images=[b], exif=exif)
        self.assertEqual(Image.open(io.BytesIO(out.getvalue())).format, "MPO")
        self.assertEqual(Image.open(io.BytesIO(Vision.normalize(out.getvalue()))).size, (20, 40))

    def test_the_exif_probe_and_both_decoders_pass_the_list(self):
        seen = []
        real = Image.open

        def spy(*a, **kw):
            seen.append(kw.get("formats"))
            return real(*a, **kw)

        data = self.sample("WEBP")
        with mock.patch.object(Image, "open", spy):
            Vision.normalize(data)
            Vision._exif_rotated(jpeg((8, 8), 6))
            from serve.ds_pictures import DsPictures
            DsPictures.decode(data)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(f and "JPEG2000" not in f and "JPEG" in f for f in seen), seen)


def _exif_app1(endian: str, orientation: int | None, *, typ: int = 3, cnt: int = 1) -> bytes:
    """Build a valid JPEG APP1 Exif segment in little-endian ('<') or big-endian ('>') TIFF order."""
    mark = b"II" if endian == "<" else b"MM"
    entries = []
    # Include a non-orientation tag (0x010F Make) ahead of Orientation to exercise IFD0 scanning.
    entries.append(struct.pack(endian + "HHII", 0x010F, 2, 2, 0x00410000))
    if orientation is not None:
        val_field = struct.pack(endian + "H", orientation) + b"\x00\x00"
        entries.append(struct.pack(endian + "HHI", 0x0112, typ, cnt) + val_field)
    tiff = mark + struct.pack(endian + "HIH", 42, 8, len(entries)) + b"".join(entries) + struct.pack(endian + "I", 0)
    payload = b"Exif\x00\x00" + tiff
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def _xmp_app1(orientation: int) -> bytes:
    """Build a valid JPEG APP1 XMP segment carrying tiff:Orientation."""
    xml = (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="{orientation}"/>'
        '</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xml
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def _inject_segments(base_jpeg: bytes, segments: bytes) -> bytes:
    assert base_jpeg[:2] == b"\xff\xd8"
    return b"\xff\xd8" + segments + base_jpeg[2:]


class FastExifOrientation(unittest.TestCase):
    """Pure-byte JPEG EXIF Orientation probe: parity with Pillow, zero-Pillow fast path, and safe fallback."""

    def test_little_and_big_endian_orientation_values_match_pillow_or_spec(self):
        base = jpeg((40, 20), None) if Image is not None else b"\xff\xd8\xff\xda\x00\x02\xff\xd9"
        for endian in ("<", ">"):
            for tag, want in ((None, False), (0, False), (1, False), (3, True), (6, True), (8, True)):
                with self.subTest(endian=endian, tag=tag):
                    data = _inject_segments(base, _exif_app1(endian, tag))
                    got = Vision._jpeg_exif_rotated_fast(data)
                    self.assertIs(got, want)
                    if Image is not None:
                        self.assertEqual(got, Vision._exif_rotated(data))

    def test_non_exif_app_segments_before_exif_app1_are_skipped(self):
        base = jpeg((40, 20), None) if Image is not None else b"\xff\xd8\xff\xda\x00\x02\xff\xd9"
        app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        app2_icc = b"\xff\xe2" + struct.pack(">H", 14) + b"ICC_PROFILE\x00"
        app1_xmp = b"\xff\xe1" + struct.pack(">H", 35) + b"http://ns.adobe.com/xap/1.0/\x00<x/>"
        prefix = app0 + app2_icc + app1_xmp
        for endian in ("<", ">"):
            self.assertIs(Vision._jpeg_exif_rotated_fast(_inject_segments(base, prefix + _exif_app1(endian, 1))), False)
            self.assertIs(Vision._jpeg_exif_rotated_fast(_inject_segments(base, prefix + _exif_app1(endian, 6))), True)

    def test_malformed_or_truncated_app1_returns_none_for_pillow_fallback(self):
        base = jpeg((40, 20), None) if Image is not None else b"\xff\xd8\xff\xda\x00\x02\xff\xd9"
        bad_cases = [
            b"\xff\xd8\xffnot a jpeg",
            _inject_segments(base, b"\xff\xe1" + struct.pack(">H", 10) + b"Exif\x00\x00II"),        # truncated TIFF
            _inject_segments(base, b"\xff\xe1" + struct.pack(">H", 16) + b"Exif\x00\x00XX\x00\x2a\x00\x00\x00\x08"),
            _inject_segments(base, b"\xff\xe1" + struct.pack(">H", 16) + b"Exif\x00\x00II\x99\x00\x08\x00\x00\x00"),
            _inject_segments(base, b"\xff\xe1" + struct.pack(">H", 16) + b"Exif\x00\x00II\x2a\x00\xff\x00\x00\x00"),
            _inject_segments(base, _exif_app1("<", 6, typ=4, cnt=1)),                                # LONG, not SHORT
            b"\xff\xd8\xff\xe1\x00\x01",                                                             # invalid seg_len < 2
        ]
        for data in bad_cases:
            with self.subTest(prefix=data[:20]):
                self.assertIsNone(Vision._jpeg_exif_rotated_fast(data))

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_passthrough_jpegs_skip_pillow_open_entirely(self):
        base = jpeg((40, 20), None)
        samples = [
            base,
            jpeg((40, 20), 1),
            _inject_segments(base, _exif_app1("<", 1)),
            _inject_segments(base, _exif_app1(">", 1)),
            _inject_segments(base, _exif_app1(">", None)),
        ]
        with mock.patch.object(Image, "open", side_effect=AssertionError("Image.open should not be called")):
            for data in samples:
                self.assertIs(Vision.normalize(data), data)

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_malformed_app1_falls_back_safely_in_normalize(self):
        base = jpeg((40, 20), None)
        bad = _inject_segments(base, b"\xff\xe1" + struct.pack(">H", 10) + b"Exif\x00\x00II")
        with mock.patch.object(Vision, "_exif_rotated", wraps=Vision._exif_rotated) as spy:
            self.assertIs(Vision.normalize(bad), bad)
            self.assertEqual(spy.call_count, 1)

    def test_rotated_jpeg_passes_through_without_pillow_matching_baseline(self):
        base = jpeg((40, 20), None) if Image is not None else b"\xff\xd8\xff\xda\x00\x02\xff\xd9"
        rotated = _inject_segments(base, _exif_app1("<", 6))
        self.assertIs(Vision._jpeg_exif_rotated_fast(rotated), True)
        real_import = builtins.__import__

        def no_pil(name, *args, **kwargs):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("simulated missing Pillow")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", side_effect=no_pil):
            self.assertIs(Vision.normalize(rotated), rotated)
            with self.assertRaises(ValueError):
                Vision.normalize(rotated, force=True)

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_xmp_orientation_and_multiple_exif_segments_match_pillow(self):
        base = jpeg((40, 20), None)
        xmp6 = _xmp_app1(6)

        # (a) XMP-only tiff:Orientation="6": fast probe falls back (None), normalize rotates upright to (20, 40) PNG.
        xmp_only = _inject_segments(base, xmp6)
        self.assertIsNone(Vision._jpeg_exif_rotated_fast(xmp_only))
        self.assertIs(Vision._exif_rotated(xmp_only), True)
        out = Vision.normalize(xmp_only)
        self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(Image.open(io.BytesIO(out)).size, (20, 40))

        # (b) EXIF without Orientation + XMP tiff:Orientation="6" in both segment orders: falls back & rotates upright.
        for label, segs in (("xmp_then_exif", xmp6 + _exif_app1("<", None)),
                            ("exif_then_xmp", _exif_app1("<", None) + xmp6)):
            with self.subTest(label=label):
                data = _inject_segments(base, segs)
                self.assertIsNone(Vision._jpeg_exif_rotated_fast(data))
                self.assertIs(Vision._exif_rotated(data), True)
                out = Vision.normalize(data)
                self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(Image.open(io.BytesIO(out)).size, (20, 40))

        # (c) EXIF Orientation=1 + XMP tiff:Orientation="6": EXIF takes precedence over XMP (matches Pillow).
        for label, segs in (("xmp_then_exif1", xmp6 + _exif_app1("<", 1)),
                            ("exif1_then_xmp", _exif_app1("<", 1) + xmp6)):
            with self.subTest(label=label):
                data = _inject_segments(base, segs)
                self.assertIs(Vision._jpeg_exif_rotated_fast(data), False)
                self.assertIs(Vision._exif_rotated(data), False)
                self.assertIs(Vision.normalize(data), data)

        # (d) Two Exif APP1 segments: Pillow keeps only the first, so a second segment's Orientation=6 is ignored.
        for label, segs in (("first_none_second_6", _exif_app1("<", None) + _exif_app1("<", 6)),
                            ("first_1_second_6", _exif_app1("<", 1) + _exif_app1("<", 6))):
            with self.subTest(label=label):
                data = _inject_segments(base, segs)
                self.assertIs(Vision._jpeg_exif_rotated_fast(data), False)
                self.assertIs(Vision._exif_rotated(data), False)
                self.assertIs(Vision.normalize(data), data)


if __name__ == "__main__":
    unittest.main()
