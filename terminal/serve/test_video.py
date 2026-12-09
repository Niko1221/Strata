"""Regression tests for native video temporal-pair support (frontend, video sampling, Vision ENCV, Service.prepare)."""
from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import frontend, server, video


def _make_sve(n: int = 4, nx: int = 2, ny: int = 2, dim: int = 8, fill: float = 1.0) -> bytes:
    hdr = struct.pack("<IIIII", 0x31455653, n, nx, ny, dim)
    return hdr + struct.pack(f"<{n * dim}f", *([fill] * (n * dim)))


class TestVideoFrontend(unittest.TestCase):
    def test_openai_video_url_dict_and_mixed_media(self):
        msgs, _, _ = frontend.openai_to_messages({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "video_url", "video_url": {"url": "/tmp/clip.mp4", "fps": 1.5}},
                    {"type": "text", "text": "compare both"},
                ],
            }]
        })
        self.assertEqual(len(msgs), 1)
        media = frontend.media_of(msgs)
        self.assertEqual([m["type"] for m in media], ["image", "video"])
        self.assertEqual(media[1]["source"], "/tmp/clip.mp4")
        self.assertAlmostEqual(media[1]["fps"], 1.5)
        self.assertEqual(len(frontend.images_of(msgs)), 1)
        self.assertEqual(len(frontend.videos_of(msgs)), 1)

    def test_openai_video_url_string_and_video_part(self):
        msgs, _, _ = frontend.openai_to_messages({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": "/tmp/a.mp4"},
                    {"type": "video", "video": "/tmp/b.mp4", "fps": 3},
                ],
            }]
        })
        vids = frontend.videos_of(msgs)
        self.assertEqual([v["source"] for v in vids], ["/tmp/a.mp4", "/tmp/b.mp4"])
        self.assertNotIn("fps", vids[0])
        self.assertAlmostEqual(vids[1]["fps"], 3.0)

    def test_anthropic_video_block_reaches_the_prompt(self):
        # it was left out of the prompt like an unknown block: a 200 answered as if no video had been sent
        for blocks in ([{"type": "video", "source": {"type": "base64", "media_type": "video/webm", "data": "AAAA"}},
                        {"type": "text", "text": "what happens?"}],
                       [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                        {"type": "video", "source": {"type": "url", "url": "https://example.com/v.mp4"}}]):
            msgs, _, _ = frontend.anthropic_to_messages({"max_tokens": 8, "messages": [{"role": "user", "content": blocks}]})
            vids = frontend.videos_of(msgs)
            self.assertEqual(len(vids), 1)
        self.assertEqual(vids[0]["source"], "https://example.com/v.mp4")
        msgs, _, _ = frontend.anthropic_to_messages({"max_tokens": 8, "messages": [{"role": "user", "content": [
            {"type": "video", "source": {"type": "base64", "media_type": "video/webm", "data": "AAAA"}}]}]})
        self.assertEqual(frontend.videos_of(msgs)[0]["source"], "data:video/webm;base64,AAAA")

    def test_a_bad_fps_is_a_400_naming_the_field(self):
        for fps in ("abc", float("nan"), -1, 0, float("inf"), [2]):
            with self.assertRaisesRegex(ValueError, "fps"):
                frontend.openai_to_messages({"messages": [{"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": "/tmp/a.mp4", "fps": fps}}]}]})


class TestVideoSampling(unittest.TestCase):
    def test_rejects_network_path_and_missing_file(self):
        with self.assertRaises(ValueError):
            video.sample_video_pairs("//server/share/clip.mp4")
        with self.assertRaises(ValueError):
            video.sample_video_pairs("/nonexistent/path/video.mp4")

    def test_offline_rejects_http_url(self):
        with self.assertRaises(ValueError):
            video.sample_video_pairs("https://example.com/a.mp4", offline=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_sample_synthetic_mp4_even_pairs_and_cap(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-vid-") as td:
            mp4 = Path(td) / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=red:s=64x64:d=2:r=5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
                ],
                check=True,
            )
            pairs = video.sample_video_pairs(str(mp4), fps=2.0, max_frames=4)
            self.assertEqual(len(pairs), 2)
            for p in pairs:
                self.assertGreater(len(p.frame0), 0)
                self.assertGreater(len(p.frame1), 0)
            self.assertLess(pairs[0].timestamp_s, pairs[1].timestamp_s)

    def test_pair_times_are_the_frames_own_times(self):
        # Qwen3-VL (transformers _calculate_timestamps): a pair's time is the mean of its frames' times, an odd
        # count repeats the last frame.  Frames at 2 fps: 0.0 0.5 | 1.0 1.5 | 2.0 (2.0)
        pairs = video.pairs_of([b"a", b"b", b"c", b"d", b"e"], [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertEqual([p.timestamp_s for p in pairs], [0.25, 1.25, 2.0])
        self.assertEqual((pairs[2].frame0, pairs[2].frame1), (b"e", b"e"))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_times_follow_the_sampling_rate_not_the_duration(self):
        # 8 s at 2 fps: 16 frames at 0.0 .. 7.5 s.  The pair of 5.0 s and 5.5 s is at 5.25 s (it was spread over
        # the duration as 5.6 s, and a model then dated a change at 5.0 s to the 6th second).
        with tempfile.TemporaryDirectory(prefix="strata-test-vid-") as td:
            mp4 = Path(td) / "clip.mp4"
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=gray:s=64x64:d=8:r=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
                           check=True)
            pairs = video.sample_video_pairs(str(mp4), fps=2.0, max_frames=32)
            self.assertEqual(len(pairs), 8)
            self.assertAlmostEqual(pairs[5].timestamp_s, 5.25)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_ffmpeg_and_ffprobe_open_local_files_only(self):
        # a playlist in a data: "video" (HLS, ffconcat) must not make ffmpeg open a URL, offline mode included
        seen = []
        real_run, real_out = subprocess.run, subprocess.check_output
        def run(cmd, *a, **k):
            seen.append(cmd)
            return real_run(cmd, *a, **k)
        def out(cmd, *a, **k):
            seen.append(cmd)
            return real_out(cmd, *a, **k)
        hls = "#EXTM3U\n#EXT-X-TARGETDURATION:6\n#EXTINF:6.0,\nhttp://127.0.0.1:9/x.ts\n#EXT-X-ENDLIST\n"
        import base64
        with mock.patch.object(video.subprocess, "run", run), mock.patch.object(video.subprocess, "check_output", out):
            with self.assertRaises(ValueError):
                video.sample_video_pairs("data:video/mp4;base64," + base64.b64encode(hls.encode()).decode(), offline=True)
        self.assertTrue(seen)
        for cmd in seen:
            i = cmd.index("-protocol_whitelist")
            self.assertEqual(cmd[i + 1], "file")
            self.assertLess(i, cmd.index("-i") if "-i" in cmd else len(cmd) - 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_file_url_with_a_drive_letter(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-vid-") as td:
            mp4 = Path(td) / "clip.mp4"
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=red:s=64x64:d=1:r=5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
                           check=True)
            url = "file:///" + str(mp4).replace("\\", "/").lstrip("/")
            self.assertEqual(len(video.sample_video_pairs(url, fps=2.0)), 1)


class _StubTok:
    SPECIAL = {
        server.VISION_START: 248053,
        server.VISION_END: 248054,
        server.IMAGE_PAD: 248056,
        server.VIDEO_PAD: 248057,
    }

    def encode(self, text: str, parse_special: bool = True, plain=()):
        if parse_special and text in self.SPECIAL:
            return [self.SPECIAL[text]]
        # Tokenize special markers when parse_special=True, otherwise encode bytes as small ints.
        if parse_special:
            out = []
            i = 0
            while i < len(text):
                matched = None
                for k, v in self.SPECIAL.items():
                    if text.startswith(k, i):
                        out.append(v)
                        i += len(k)
                        matched = k
                        break
                if matched is None:
                    out.append(100 + (ord(text[i]) % 50))
                    i += 1
            return out
        return [200 + (b % 50) for b in text.encode("utf-8")]


class _StubVision:
    def __init__(self, tmpdir: Path):
        self.dir = tmpdir
        self.supports_video_pair = True
        self.video = True                   # the config's vision section has "video": true
        self.max_tokens = 1024
        self.calls = []

    def encode(self, src, keep=()):
        idx = len(self.calls)
        p = self.dir / f"img_{idx:016x}.sve"
        p.write_bytes(_make_sve(n=4, nx=2, ny=2, dim=8, fill=1.0))
        self.calls.append(("image", src))
        return p, 4

    def encode_pair(self, f0: bytes, f1: bytes, keep=()):
        idx = len(self.calls)
        p = self.dir / f"vid_{idx:016x}.sve"
        p.write_bytes(_make_sve(n=6, nx=3, ny=2, dim=8, fill=2.0))
        self.calls.append(("video_pair", len(f0), len(f1)))
        return p, 6


def _stub_service(tmpdir: Path, max_context: int = 4096):
    svc = object.__new__(server.Service)
    svc.tok = _StubTok()
    svc.vision = _StubVision(tmpdir)
    svc.engine = types.SimpleNamespace(max_context=max_context, info={}, starting=False)
    svc.embeddings = types.SimpleNamespace(path=None, keys=None, hy4=None, inkling=None)
    svc.fifo = server.threading.Lock()
    svc.prompts = None
    svc.mcp = None
    svc.offline = False
    svc.hy4 = False
    svc.inkling = False
    svc.ling32 = False
    svc.fit_max_tokens = True
    svc.last_image_at = 0.0
    svc._vision_up = lambda: None
    svc._drop_hy4_images = lambda x: None
    svc._note_unreadable_tool_images = lambda messages, cancel=None: {}
    svc.encode_prompt = lambda messages, tools, kwargs: svc.tok.encode(
        f"{server.VISION_START}{server.IMAGE_PAD}{server.VISION_END}"
        f"{server.VISION_START}{server.VIDEO_PAD}{server.VISION_END}hi",
        parse_special=True,
    )
    return svc


_MSGS = [{
    "role": "user",
    "content": [
        {"type": "image", "source": "data:image/png;base64,AAAA"},
        {"type": "video", "source": "/tmp/fake.mp4"},
        {"type": "text", "text": "hi"},
    ],
}]


def _opened(duration=1.0, size=(64, 64)):
    """A stand-in for video.opened_video: probed, nothing on disk."""
    import contextlib

    @contextlib.contextmanager
    def opened(source, *, fps=None, max_frames=None, offline=False):
        yield video.OpenedVideo(Path("fake.mp4"), duration, size, 2.0, 32)
    return opened


class TestVideoPromptExpansion(unittest.TestCase):
    def test_mixed_image_and_video_expansion_preserves_video_pad(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-prep-") as td:
            svc = _stub_service(Path(td))
            fake_pairs = [
                video.VideoPair(b"f0", b"f1", 0.5),
                video.VideoPair(b"f2", b"f3", 1.5),
            ]
            with mock.patch("serve.video.opened_video", _opened()), \
                    mock.patch("serve.video.sample_opened", return_value=fake_pairs):
                ids, _, _ = svc.prepare(_MSGS, None, {}, max_new=16)

            self.assertEqual(ids.count(248056), 4)
            self.assertEqual(ids.count(248057), 12)  # 2 pairs * 6 tokens
            self.assertEqual(len(svc.vision.calls), 3)
            self.assertIsNotNone(svc.embeddings.path)
            self.assertEqual(len(svc.embeddings.keys), 3)
            Path(svc.embeddings.path).unlink(missing_ok=True)

    def test_video_is_off_unless_the_config_turns_it_on(self):
        # opt-in: a reader that can read videos (VIDEO_PAIR1) without "video": true in the vision section reads none,
        # and /props, /v1/status say nothing of video (their bodies are the release's)
        with tempfile.TemporaryDirectory(prefix="strata-test-prep-") as td:
            svc = _stub_service(Path(td))
            svc.vision.video = False
            self.assertFalse(svc.has_video())
            with mock.patch("serve.video.opened_video") as opened:
                with self.assertRaisesRegex(ValueError, "video input is off on this server.*--video on"):
                    svc.prepare(_MSGS, None, {}, max_new=16)
            opened.assert_not_called()
            self.assertEqual(svc.vision.calls, [])
            svc.vision.video = True
            self.assertTrue(svc.has_video())
            svc.vision.supports_video_pair = False
            self.assertFalse(svc.has_video())
            with self.assertRaisesRegex(ValueError, "cannot read videos.*VIDEO_PAIR1"):
                svc.prepare(_MSGS, None, {}, max_new=16)

    def test_an_on_demand_reader_not_started_yet_counts_as_video_ready(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-prep-") as td:
            svc = _stub_service(Path(td))
            svc.vision.supports_video_pair, svc.vision.ready_seen = False, False
            self.assertTrue(svc.has_video())
            svc.vision.ready_seen = True
            self.assertFalse(svc.has_video())

    def test_a_video_that_cannot_fit_is_refused_before_decoding(self):
        # 180 s of 1080p at 2 fps, 32 frames: at least 16 pairs of 966 tokens; a 4K context cannot hold it, and
        # neither ffmpeg's decode nor the reader runs
        with tempfile.TemporaryDirectory(prefix="strata-test-prep-") as td:
            svc = _stub_service(Path(td), max_context=4096)
            forgotten = []
            svc.forget_prompt = forgotten.append
            with mock.patch("serve.video.opened_video", _opened(180.0, (1920, 1080))), \
                    mock.patch("serve.video.sample_opened") as sample:
                with self.assertRaises(server.ContextOverflow) as cm:
                    svc.prepare(_MSGS, None, {}, max_new=16)
            sample.assert_not_called()
            self.assertEqual(svc.vision.calls, [])
            self.assertIn("before decoding", str(cm.exception))
            self.assertIn("requests are never truncated", str(cm.exception))
            self.assertEqual(len(forgotten), 1)

    def test_a_video_that_fits_is_not_refused_early(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-prep-") as td:
            svc = _stub_service(Path(td), max_context=65536)
            with mock.patch("serve.video.opened_video", _opened(180.0, (1920, 1080))), \
                    mock.patch("serve.video.sample_opened", return_value=[video.VideoPair(b"a", b"b", 0.25)]):
                ids, _, _ = svc.prepare(_MSGS, None, {}, max_new=16)
            self.assertEqual(ids.count(248057), 6)
            Path(svc.embeddings.path).unlink(missing_ok=True)


class TestVideoTokenFloor(unittest.TestCase):
    def test_pair_tokens_follow_the_readers_smart_resize(self):
        # measured with strata-vision (Qwen3.8-Flash-Next mmproj, --max-tokens 1024): 640x360 -> 220 tokens,
        # 1280x720 -> 920, 1920x1080 -> 1008; the floor never counts more than the reader makes
        self.assertEqual(video.pair_tokens_at_least(640, 360, 1024), 220)
        self.assertLessEqual(video.pair_tokens_at_least(1280, 720, 1024), 920)
        self.assertLessEqual(video.pair_tokens_at_least(1920, 1080, 1024), 1008)
        self.assertGreater(video.pair_tokens_at_least(1920, 1080, 1024), 900)
        self.assertLessEqual(video.pair_tokens_at_least(1920, 1080, 300), 300)
        self.assertEqual(video.pair_tokens_at_least(1920, 1080, 0), 1)       # no known limit: no floor

    def test_pairs_at_least_never_exceeds_what_sampling_gives(self):
        for duration in (0.3, 1.0, 2.6, 8.0, 9.0, 33.3, 180.0):
            v = video.OpenedVideo(Path("x"), duration, (64, 64), 2.0, 32)
            frames = min(32, max(2, round(duration * 2.0)))
            self.assertLessEqual(v.pairs_at_least(), (frames + 1) // 2, duration)
        self.assertEqual(video.OpenedVideo(Path("x"), None, None, 2.0, 32).pairs_at_least(), 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg not installed")
    def test_opened_video_is_probed_and_its_floor_holds(self):
        with tempfile.TemporaryDirectory(prefix="strata-test-vid-") as td:
            mp4 = Path(td) / "clip.mp4"
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=gray:s=640x360:d=9:r=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
                           check=True)
            with video.opened_video(str(mp4), fps=2.0) as v:
                self.assertEqual(v.size, (640, 360))
                pairs = video.sample_opened(v)
                self.assertLessEqual(v.pairs_at_least(), len(pairs))
                self.assertEqual(len(pairs), 9)


if __name__ == "__main__":
    unittest.main()
