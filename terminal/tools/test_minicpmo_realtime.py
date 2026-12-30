"""Duplex framing and interruption tests. No device or model files required."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
from pathlib import Path
import sys
from threading import Event
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    from PIL import Image  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("MiniCPM-o preprocessing needs NumPy and Pillow") from exc

from minicpmo_realtime import (  # noqa: E402
    MAX_RECEIPTS, MAX_WAITING, Realtime, Receipt, Session, SpeechUnavailable, frame,
    decode, system_tokens, unit_samples,
)
from minicpmo_actions import END, TOOL, Calls, parse_call  # noqa: E402
from minicpmo_stream import Decision, Engine, LISTEN, SLOT_END, SPEAK, StreamingMel, TURN_END, WIDTH  # noqa: E402


def packet(index, loud=False):
    samples = np.full(320, 3000 if loud else 0, dtype="<i2")
    return {"input": {"packet_index": index, "audio_base64": base64.b64encode(samples).decode()}}


def whole():
    return {"input": {"audio_base64": base64.b64encode(bytes(64000)).decode()}}


class InputTests(unittest.TestCase):
    def test_raw_wav_and_packet_validation(self):
        data = np.arange(16000, dtype="<i2").tobytes()
        audio = np.arange(16000, dtype="<f4") / 32768
        np.testing.assert_array_equal(unit_samples(audio.tobytes()), audio)
        out = io.BytesIO()
        with wave.open(out, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes(data)
        np.testing.assert_array_equal(unit_samples(out.getvalue()), audio)
        for bad in (bytes(31999), out.getvalue()[:-1], np.full(16000, np.nan, "<f4").tobytes(),
                    np.full(16000, 1.01, "<f4").tobytes()):
            with self.assertRaises(ValueError):
                unit_samples(bad)

    def test_packet_retry_cannot_duplicate_audio(self):
        s = Session(SimpleNamespace(filters=None), None)
        for i in range(49):
            s.append(packet(i), True)
        for n in (48, 50, True, "49"):
            with self.assertRaisesRegex(ValueError, "packet_index"):
                s.append(packet(n), True)
        with self.assertRaisesRegex(ValueError, "partial"):
            s.append(whole(), False)
        self.assertEqual(len(s.partial), 49 * 640)
        s.append(packet(49), True)
        self.assertEqual(len(s.partial), 0)
        np.testing.assert_array_equal(s.pending[0][1], np.zeros(16000))
        for _ in range(MAX_WAITING - 1):
            s.append(whole(), False)
        with self.assertRaisesRegex(ValueError, "queue full"):
            s.append(packet(50), True)
        self.assertEqual(s.packet, 50)
        s.pending.popleft()
        s.append(packet(50), True)
        self.assertEqual(s.packet, 51)

    def test_streaming_overlap_matches_full_spectrum(self):
        rng = np.random.default_rng(711)
        bank = np.eye(80, 201, dtype=np.float32)
        stream = StreamingMel(bank)
        pcm = np.zeros(560, "f")
        for i in range(31):
            # Exercise the first overlap, the floor threshold and deletion
            # of an early high-energy frame at the first 30 s rollover.
            x = (rng.uniform(-1, 1, 16000) * (1 if i == 2 else 1.e-5)).astype("f")
            result = stream.append(x)
            pcm = np.concatenate((pcm, x))
            if len(pcm) >= 480000:
                pcm = pcm[160000:]
            if i not in (0, 1, 4, 5, 28, 29, 30):
                continue
            trim = pcm[:len(pcm) // 160 * 160]
            windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(trim, 200, mode="reflect"), 400)[::160][:-1]
            freq = np.fft.rfft(windows * np.hanning(401)[:-1].astype("f"))
            raw = np.log10(np.maximum(np.square(np.abs(freq[:, :80])).astype("f"), 1.e-10))
            if len(trim) >= 80000:
                raw = np.maximum(raw, raw.max() - 8)
            ref = (raw[max(0, len(raw) - 105):-1] + 4) / 4
            np.testing.assert_allclose(result, ref, atol=2.e-6)
            self.assertEqual(result.shape, (104 if i else 102, 80))

    def test_control_ids_only_in_template(self):
        tok = Mock()
        tok.encode.return_value = [7]
        self.assertEqual(system_tokens(tok, {"instructions": "<|speak|>"}), [248045, 7, 7, 248046])
        tok.encode.assert_called_with("<|speak|>", parse_special=False, plain=[(0, 9)])
        for request in ({"fc_duplex": False},
                        {"ref_audio_path": "x.wav"}, {"decode_mode": "sample"}, {"tts_pad_protocol": "legacy"},
                        {"system": {"segments": [{"kind": "audio"}]}}, {"instructions": "x" * 8193}):
            with self.assertRaises(ValueError):
                system_tokens(tok, request)

    def test_camera_clock_and_packet_retry(self):
        b = io.BytesIO()
        Image.new("RGB", (448, 448), "red").save(b, format="PNG")
        picture = {"frame_index": 0, "timestamp_ms": 500, "data": base64.b64encode(b.getvalue()).decode()}
        data = {"video_frames": [picture]}
        self.assertEqual(frame(data, 0).tokens, 64)
        for untagged in (picture["data"], {"data": picture["data"]}):
            self.assertEqual(frame({"video_frames": [untagged]}, 3).tokens, 64)
        for ms in (1000, 1999):
            self.assertEqual(frame({"video_frames": [dict(picture, timestamp_ms=ms, frame_index=1)]}, 1).tokens, 64)
        for bad in ({}, {"video_frames": ["", ""]}, {"video_frames": ["eA=="]},
                    {"video_frames": [{**picture, "timestamp_ms": 1000}]},
                    {"video_frames": [{**picture, "timestamp_ms": -1}]}):
            with self.assertRaises(ValueError):
                frame(bad, 0)
        s = Session(SimpleNamespace(filters=None), None)
        s.mode, s.capacity = "omni", 68
        for i in range(49):
            s.append(packet(i), True)
        with self.assertRaises(ValueError):
            s.append(packet(49), True)
        self.assertEqual((s.packet, s.received, len(s.partial)), (49, 0, 49 * 640))
        last = packet(49)
        last["input"].update(data)
        s.append(last, True)
        self.assertEqual(s.pending[0][2].tokens, 64)
        with self.assertRaisesRegex(ValueError, "frame_index"):
            s.append({"input": {**whole()["input"], **data}}, False)
        self.assertEqual(s.received, 1)

    def test_system_audio_placeholder(self):
        tok = Mock()
        tok.encode.return_value = [7]
        wav = io.BytesIO()
        with wave.open(wav, "wb") as reader:
            reader.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            reader.writeframes(bytes(32000))
        parts = [{"kind": "text", "text": "test"},
                 {"kind": "audio", "audio": base64.b64encode(wav.getvalue()).decode()}]
        clips = []
        ids = system_tokens(tok, {"system": {"segments": parts}}, clips, np.eye(80, 201, dtype="f"))
        self.assertEqual((clips[0].start, clips[0].tokens), (4, 10))
        self.assertEqual(ids, [248045, 7, 7, 248070] + [248077] * 10 + [248071, 248046])

    def test_bad_messages(self):
        for raw in ('"', "[]", "null", "true", b"\x80"):
            with self.assertRaises(ValueError):
                decode(raw)
        s = Session(SimpleNamespace(filters=None), None)
        for raw in (None, "$", "A", "AAAA"):
            with self.assertRaises(ValueError):
                s.append({"input": {"audio_base64": raw}}, False)
        self.assertEqual(s.received, 0)

    def test_audio_only_rejects_unhandled_inputs_before_queueing(self):
        session = Session(SimpleNamespace(filters=None), None)
        for field in ("text", "video_frames", "tool_events", "standalone_events"):
            incoming = whole()
            incoming["input"][field] = "test" if field == "text" else [{}]
            with self.assertRaisesRegex(ValueError, "audio only"):
                session.append(incoming, False)
        self.assertEqual(session.received, 0)
        self.assertFalse(session.pending)

    def test_no_guessing_words_from_elapsed_time(self):
        r = Receipt(7, tokens=4, samples=12000)
        r.update({"played_samples": 6000})
        self.assertEqual(r.played_tokens, 0)
        r.update({"played_samples": 6500, "played_tokens": 1})
        for msg in ({"played_samples": 0}, {"played_samples": 13000},
                    {"played_samples": 6700, "played_tokens": 5}, {"played_samples": 7000, "played_tokens": 0}):
            with self.assertRaises(ValueError):
                r.update(msg)
        self.assertEqual((r.played_samples, r.played_tokens), (6500, 1))
        r.update({"played_samples": 12000})
        self.assertEqual(r.played_tokens, 4)


class ToolTests(unittest.TestCase):
    def setUp(self):
        arg = {"type": "object", "properties": {"code": {"type": "string"}, "count": {"type": "integer"}},
               "required": ["code"]}
        self.tools = [{"type": "function", "function": {"name": "check", "parameters": arg}}]
        tok = Mock()
        tok.encode.side_effect = lambda s, **kwargs: list(s.encode())
        self.calls = Calls(tok, self.tools)
        self.wire = '<function name="check"><param name="code">001</param><param name="count">2</param></function>'

    def test_allow_only_declared_calls(self):
        self.assertEqual(parse_call(self.wire, self.calls.specs)["arguments"], {"code": "001", "count": 2})
        for bad in (self.wire[:-1], self.wire.replace("check", "invented"),
                    self.wire.replace("count", "code"), self.wire.replace(">2<", ">false<"),
                    '<function name="check"/>', "<!DOCTYPE x>" + self.wire):
            with self.assertRaises(ValueError):
                parse_call(bad, self.calls.specs)
        for tools in ([{}], [*self.tools, *self.tools], {"type": "function"}):
            with self.assertRaises(ValueError):
                Calls(None, tools)

    def test_result_is_atomic_and_single_use(self):
        key = self.calls.next_id()
        self.calls.register(key, self.wire, 5)
        with self.assertRaises(ValueError):
            self.calls.register(self.calls.next_id(), self.wire, 6)
        with self.assertRaises(ValueError):
            self.calls.result(key, "input.tool_result.done", "")
        self.assertTrue(self.calls.result(key, "input.tool_result.delta", "fri"))
        self.assertEqual(self.calls.consume(64), ([], [], []))
        self.assertTrue(self.calls.result(key, "input.tool_result.delta", "day"))
        self.assertTrue(self.calls.result(key, "input.tool_result.done", ""))
        self.assertFalse(self.calls.result(key, "input.tool_result", "duplicate"))
        ids, events, spans = self.calls.consume(64)
        self.assertEqual(spans, [(5, len(ids) - 1)])
        self.assertEqual(events, [{"type": "tool_result", "tool_call_id": key}])
        self.assertEqual(ids, [248148, 248150, 248152, *key.encode(), 248153, 248066, *b"friday",
                               248067, 248151, 248149])
        self.assertEqual(self.calls.consume(64), ([], [], []))
        self.assertFalse(self.calls.result(key, "input.tool_result", "duplicate"))

    def test_out_of_order_results_keep_their_own_source_and_span(self):
        a, b = self.calls.next_id(), self.calls.next_id()
        self.calls.register(a, self.wire, 0)
        self.calls.register(b, self.wire.replace("001", "002"), 5)
        for key, value in ((b, "hello"), (a, "7")):
            self.assertTrue(self.calls.result(key, "input.tool_result", value))
        ids, events, spans = self.calls.consume(64)
        self.assertEqual([i["tool_call_id"] for i in events], [a, b])
        self.assertEqual([unit for unit, _ in spans], [0, 5])
        begin = 1
        for (_, end), key, result in zip(spans, [a, b], [b"7", b"hello"]):
            self.assertEqual(ids[begin:end], [248150, 248152, *key.encode(), 248153, 248066,
                                             *result, 248067, 248151])
            begin = end
        self.assertEqual(ids[begin:], [248149])

    def test_shorter_retry_keeps_call_and_original_deadline(self):
        for split in (False, True):
            key = self.calls.next_id()
            self.calls.register(key, self.wire, 1)
            deadline = self.calls.pending[key].deadline
            # 8 outer and inner markers, 9 ID tokens, 7 value tokens.
            if split:
                for fragment in ("1234", "5678"):
                    self.assertTrue(self.calls.result(key, "input.tool_result.delta", fragment))
                self.assertTrue(self.calls.result(key, "input.tool_result.done", ""))
            else:
                self.assertTrue(self.calls.result(key, "input.tool_result", "12345678"))
            ids, events, spans = self.calls.consume(24)
            self.assertEqual((ids, spans), ([], []))
            self.assertEqual(events, [{"type": "too_large", "tool_call_id": key,
                                       "result_tokens": 8, "max_result_tokens": 7}])
            self.assertEqual(self.calls.pending[key].deadline, deadline)
            self.assertTrue(self.calls.result(key, "input.tool_result", "1234567"))
            ids, events, spans = self.calls.consume(24)
            self.assertEqual((len(ids), spans, events[0]["type"]), (24, [(1, 23)], "tool_result"))
            self.assertFalse(self.calls.result(key, "input.tool_result", "duplicate"))

    def test_rejected_stream_discards_queued_tail_through_done(self):
        key = self.calls.next_id()
        self.calls.register(key, self.wire, 2)
        deadline = self.calls.pending[key].deadline
        self.calls.result(key, "input.tool_result.delta", "a" * 8192)
        with self.assertRaisesRegex(ValueError, "8192"):
            self.calls.result(key, "input.tool_result.delta", "!")
        self.assertFalse(self.calls.result(key, "input.tool_result.delta", "7"))
        self.assertEqual(self.calls.consume(64), ([], [], []))
        self.assertFalse(self.calls.result(key, "input.tool_result.done", ""))
        self.assertEqual(self.calls.consume(64), ([], [], []))
        self.assertEqual(self.calls.pending[key].deadline, deadline)
        for part in ("1", "2"):
            self.assertTrue(self.calls.result(key, "input.tool_result.delta", part))
        self.assertTrue(self.calls.result(key, "input.tool_result.done", ""))
        ids, events, spans = self.calls.consume(64)
        self.assertEqual(ids[-5:-3], list(b"12"))
        self.assertEqual(events, [{"type": "tool_result", "tool_call_id": key}])
        self.assertEqual(spans, [(2, len(ids) - 1)])
        self.assertEqual(self.calls.consume(64), ([], [], []))

    def test_whole_replacement_does_not_wait_for_rejected_done(self):
        key = self.calls.next_id()
        self.calls.register(key, self.wire, 1)
        with self.assertRaisesRegex(ValueError, "8192"):
            self.calls.result(key, "input.tool_result.delta", "a" * 8193)
        self.assertTrue(self.calls.result(key, "input.tool_result", "12"))
        self.assertFalse(self.calls.result(key, "input.tool_result.delta", "7"))
        self.assertFalse(self.calls.result(key, "input.tool_result.done", ""))
        self.assertEqual(self.calls.consume(64)[0][-5:-3], list(b"12"))
        self.assertFalse(self.calls.result(key, "input.tool_result", "duplicate"))

    def test_rejected_stream_expires_independently(self):
        a, b = self.calls.next_id(), self.calls.next_id()
        self.calls.register(a, self.wire, 1)
        self.calls.register(b, self.wire.replace("001", "002"), 2)
        with self.assertRaisesRegex(ValueError, "8192"):
            self.calls.result(a, "input.tool_result.delta", "a" * 8193)
        self.assertTrue(self.calls.result(b, "input.tool_result.delta", "3"))
        self.assertTrue(self.calls.result(b, "input.tool_result.done", ""))
        self.assertEqual(self.calls.consume(64)[1], [{"type": "tool_result", "tool_call_id": b}])
        self.calls.pending[a].deadline = 0
        self.assertFalse(self.calls.result(a, "input.tool_result", "late"))
        self.assertEqual(self.calls.consume(64)[1], [{"type": "timeout", "tool_call_id": a}])
        self.assertFalse(self.calls.pending)

    def test_retry_after_bad_fragment_and_timeout_with_no_space(self):
        key = self.calls.next_id()
        self.calls.register(key, self.wire, 4)
        self.calls.result(key, "input.tool_result.delta", "a" * 8192)
        with self.assertRaisesRegex(ValueError, "8192"):
            self.calls.result(key, "input.tool_result.delta", "!")
        self.assertTrue(self.calls.result(key, "input.tool_result", "ok"))
        self.assertEqual(self.calls.consume(8)[1][0]["type"], "too_large")
        self.calls.pending[key].deadline = 0
        self.assertEqual(self.calls.consume(8), ([], [{"type": "timeout", "tool_call_id": key,
                                                        "delivered": False}], []))
        self.assertNotIn(key, self.calls.pending)

    def test_result_that_fits_an_empty_unit_is_deferred_intact(self):
        for i in (1, 2):
            key = self.calls.next_id()
            self.calls.register(key, self.wire.replace("001", str(i)), i)
            self.calls.result(key, "input.tool_result", "ok")
        for i in (1, 2):
            ids, events, spans = self.calls.consume(20)
            self.assertEqual((len(ids), spans, events[0]["type"]), (19, [(i, 18)], "tool_result"))
        self.assertFalse(self.calls.pending)

    def test_timeout_does_not_reuse_a_call_id(self):
        key = self.calls.next_id()
        self.calls.register(key, self.wire, 5)
        self.calls.pending[key].deadline = 0
        self.assertFalse(self.calls.result(key, "input.tool_result", "late"))
        self.assertEqual(self.calls.consume(64)[1][0]["type"], "timeout")
        self.assertNotIn(key, self.calls.pending)
        self.assertNotEqual(key, self.calls.next_id())


class Pipe:
    oldest = 1
    tail = TURN_END

    def __init__(self):
        self.index = 0
        self.steps = []
        self.cuts = []

    async def audio(self, mel):
        self.index += 1
        return Decision(self.index, 0, 50, self.oldest, SPEAK)

    async def window(self, token, condition, room):
        self.steps.append(token)
        hidden = [bytes(8192)] if condition and token != SPEAK else []
        return [token], (2 if token == SPEAK else self.tail), hidden, (0, 0, 0)

    async def close(self):
        return self.index, self.index * 20, self.tail == SLOT_END

    async def interrupt(self, index, keep):
        self.cuts.append((index, keep))
        return self.index, self.index * 20, "expired" if index < self.oldest else "restore"

    async def shutdown(self):
        pass


class Socket:
    def __init__(self):
        self.events = []

    async def send(self, msg):
        self.events.append(json.loads(msg))


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ws = Socket()
        tok = Mock()
        tok.decode.return_value = "Hello"
        self.engine = Pipe()
        self.app = Realtime(self.engine, tok, np.eye(80, 201, dtype="f"), Mock())
        self.s = Session(self.app, self.ws)
        self.s.limit = 24
        self.s.audio = False
        self.quiet = np.zeros(16000, dtype="f")

    async def asyncTearDown(self):
        await self.app.shutdown()

    def cut(self, i, **fields):
        return {"type": "response.cancel", "session_id": self.s.sid, "generation_id": 0,
                "unit_index": i, "played_samples": 0, **fields}

    async def test_correction_across_packet_boundary(self):
        # The page sends the fourth loud packet before it sends cancel.
        for count in (49, 50, 51):
            for consume in (False, True):
                with self.subTest(count=count, consume=consume):
                    self.app.engine = Pipe()
                    self.s = s = Session(self.app, Socket())
                    s.audio, s.limit = False, 24
                    s.append(whole(), False)
                    await s.unit(*s.pending.popleft())
                    for i in range(count):
                        s.append(packet(i, loud=i >= count - 4), True)
                    if consume and s.pending:
                        await s.unit(*s.pending.popleft())
                    await s.control(self.cut(0))
                    await s.recover()
                    for i in range(count, 100):
                        s.append(packet(i), True)
                    while s.pending:
                        await s.unit(*s.pending.popleft())
                    decisions = [e for e in s.ws.events if e["type"] == "response.decision"]
                    self.assertEqual(decisions[-1]["action"], "speak")
                    self.assertEqual(s.voice_frames, 4)

    async def test_single_loud_frame_is_not_counted_twice(self):
        self.s.append(whole(), False)
        await self.s.unit(*self.s.pending.popleft())
        self.s.append(packet(0, loud=True), True)
        await self.s.control(self.cut(0))
        await self.s.recover()
        for i in range(1, 50):
            self.s.append(packet(i), True)
        await self.s.unit(*self.s.pending.popleft())
        self.assertEqual(self.s.voice_frames, 1)
        self.assertEqual(self.engine.steps, [SPEAK, 2, TURN_END])

    def buffered_voice(self):
        self.s.audio = True
        self.engine.tail = SLOT_END
        self.app.voice.generate.side_effect = [np.empty(0, "f"), np.ones(30, "f"), np.ones(30, "f")]

    async def test_cancel_before_first_audio_discards_buffered_text(self):
        self.buffered_voice()
        await self.s.unit("A", self.quiet)
        self.assertTrue(any(e.get("token_count") for e in self.ws.events))
        self.assertFalse(any("audio" in e for e in self.ws.events))
        # The second decision moves the UI cursor to B before its first step.
        async def cut_on_step(*args):
            await self.s.control(self.cut(1))
            return [SPEAK], TURN_END, [], (0, 0, 0)

        self.engine.window = cut_on_step
        await self.s.unit("B", self.quiet)
        await self.s.recover()
        self.assertEqual(self.engine.cuts, [(1, 0)])
        self.assertEqual(self.s.processed, 2)

    async def test_partial_playout_cannot_confirm_buffered_text(self):
        self.buffered_voice()
        await self.s.unit("A", self.quiet)
        await self.s.unit("B", self.quiet)
        packet = next(e for e in self.ws.events if "audio" in e)
        self.assertEqual((packet["first_unit_index"], packet["unit_index"]), (0, 1))
        await self.s.control(self.cut(1, type="playback.ack", played_samples=10))
        await self.s.control(self.cut(1, played_samples=15, played_tokens=0))
        await self.s.recover()
        self.assertEqual(self.engine.cuts, [(1, 0)])

    async def test_full_playout_keeps_buffered_text(self):
        self.buffered_voice()
        await self.s.unit("A", self.quiet)
        await self.s.unit("B", self.quiet)
        await self.s.control(self.cut(1, type="playback.ack", played_samples=30))
        with self.assertRaises(ValueError):
            await self.s.control(self.cut(0))
        await self.s.control(self.cut(1, played_samples=30))
        await self.s.recover()
        self.assertEqual(self.engine.cuts, [(2, 1)])

    async def test_late_receipt_after_context_roll(self):
        self.s.audio = True
        self.app.voice.generate.return_value = np.ones(30, "f")
        await self.s.unit("A", self.quiet)
        self.engine.oldest = 2
        await self.s.unit("B", self.quiet)
        await self.s.control(self.cut(0, type="playback.ack", played_samples=10))
        await self.s.control(self.cut(0, played_samples=15))
        await self.s.recover()
        self.assertEqual(self.ws.events[-1]["recovery"], "expired")
        self.assertEqual(self.engine.cuts, [(1, 0)])
        with self.assertRaises(ValueError):
            await self.s.control(self.cut(0))
        self.assertFalse(self.s.stopping)

    async def test_unacknowledged_receipts_are_bounded(self):
        for i in range(MAX_RECEIPTS + 2):
            await self.s.unit(str(i), self.quiet)
        self.assertEqual(len(self.s.ledger), MAX_RECEIPTS)
        with self.assertRaises(ValueError):
            await self.s.control(self.cut(1))
        await self.s.control(self.cut(2, type="playback.ack"))
        await self.s.control(self.cut(MAX_RECEIPTS + 1, type="playback.ack"))
        self.assertEqual(list(self.s.ledger), [MAX_RECEIPTS + 1])

    async def test_speech_pipe_failure_stays_a_speech_error(self):
        self.s.audio = True
        self.app.voice.generate.side_effect = BrokenPipeError()
        self.app.voice.close.side_effect = [BrokenPipeError(), None]
        with self.assertRaises(SpeechUnavailable):
            await self.s.unit("A", self.quiet)
        self.app.voice.close.assert_called_once()

    async def test_cancelled_synthesis_cleans_up_before_reconnect(self):
        ready, release = asyncio.Event(), Event()
        loop = asyncio.get_running_loop()

        def fail(*args):
            loop.call_soon_threadsafe(ready.set)
            release.wait(3)
            raise BrokenPipeError()

        self.s.audio = True
        voice = self.app.voice
        voice.generate.side_effect = fail
        job = asyncio.create_task(self.s.unit("A", self.quiet))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            await self.s.control(self.cut(0))
            await asyncio.wait_for(job, 2)
        finally:
            release.set()
        await self.app.speech_job(voice.prepare)
        self.assertEqual([call[0] for call in voice.method_calls], ["generate", "close", "prepare"])

    async def test_interrupt_while_synthesis_is_running(self):
        ready = asyncio.Event()
        loop = asyncio.get_running_loop()

        def synthesize(turn, ids, features, final, cancel):
            loop.call_soon_threadsafe(ready.set)
            cancel.wait(3)
            return np.ones(3, dtype="f")  # Even a late, valid result must be suppressed.

        self.app.voice.generate = synthesize
        self.s.audio = True
        job = asyncio.create_task(self.s.unit("u0", self.quiet))
        await asyncio.wait_for(ready.wait(), 2)
        self.s.append(whole(), False)
        await self.s.control(self.cut(0, played_tokens=1))
        await asyncio.wait_for(job, 2)
        await self.s.recover()
        self.assertEqual(len(self.s.pending), 1)
        self.assertFalse(any("audio" in e for e in self.ws.events))
        self.assertEqual(self.engine.cuts, [(1, 1)])
        self.assertEqual([e["type"] for e in self.ws.events[-2:]], ["response.discard", "response.interrupted"])
        self.assertEqual([e["generation_id"] for e in self.ws.events[-2:]], [1, 1])
        with self.assertRaises(ValueError):
            await self.s.control(self.cut(0))
        await self.s.send("response.spoken.delta", 0)
        self.assertEqual(self.ws.events[-1]["type"], "response.interrupted")

    async def test_cancel_then_wait_through_correction(self):
        self.s.capacity = 128
        self.s.interruption = [248148, 248157, 123, 248158, 248149]
        original = self.engine.audio
        received = []

        async def observe(mel, image=None, events=(), budget=0, results=()):
            received.append(list(events))
            return await original(mel)

        self.engine.audio = observe
        await self.s.unit("u0", self.quiet)
        await self.s.control(self.cut(0))
        await self.s.recover()
        await self.s.unit("u1", self.quiet)
        await self.s.unit("u2", np.ones(16000, dtype="f") * .1)
        await self.s.unit("u3", self.quiet)
        actions = [e["action"] for e in self.ws.events if e["type"] == "response.decision"]
        self.assertEqual(actions, ["speak", "listen", "listen", "speak"])
        self.assertEqual(self.engine.steps, [SPEAK, 2, TURN_END] * 2)
        await self.s.unit("u4", self.quiet)
        self.assertEqual(received, [[], [], [], self.s.interruption, []])

    async def test_silent_tool_call_can_be_interrupted(self):
        definition = {"type": "function", "function": {"name": "check"}}
        self.app.tok.decode.return_value = '<function name="check"/>'
        self.app.tok.encode.side_effect = lambda s, **kwargs: list(s.encode())
        self.s.calls = Calls(self.app.tok, [definition])
        self.s.budget = 45
        self.engine.audio = AsyncMock(return_value=Decision(1, 0, 50, 1, LISTEN))
        self.engine.close = AsyncMock(return_value=(1, 20, False))
        self.engine.action = AsyncMock(side_effect=[
            ([TOOL], (0, 0, 2)), ([12], (0, 0, 2)), ([13], (0, 0, 2)), ([END], (0, 0, 2)),
        ])
        await self.s.unit("A", self.quiet)
        sent = [e for e in self.ws.events if e["type"] == "response.tool_call.done"]
        self.assertEqual([e["call"] for e in sent], [{"name": "check", "arguments": {}}])
        key = sent[0]["tool_call_id"]
        self.assertIn(key, self.s.calls.pending)
        await self.s.control(self.cut(0))
        await self.s.recover()
        self.assertFalse(self.s.calls.result(key, "input.tool_result", "obsolete"))
        self.assertEqual(self.engine.cuts, [(1, 0)])
        self.assertFalse(self.engine.steps)

    def queue_result(self):
        self.s.capacity = 128
        self.s.serial = self.engine.index = 1
        self.s.track(Receipt(0))
        self.app.tok.encode.side_effect = lambda s, **kwargs: list(s.encode())
        self.s.calls = Calls(self.app.tok, [{"type": "function", "function": {"name": "check"}}])
        key = self.s.calls.next_id()
        self.s.calls.register(key, '<function name="check"/>', 0)
        self.s.calls.result(key, "input.tool_result", "12")
        return key

    def result_events(self):
        return [(e["type"], e["generation_id"], e["unit_index"], item["type"], item["tool_call_id"])
                for e in self.ws.events for item in e.get("tool_events", [])]

    async def test_delivery_waits_for_matching_engine_unit(self):
        key = self.queue_result()
        waiting = asyncio.Event()
        response = asyncio.get_running_loop().create_future()

        async def delayed(*args):
            waiting.set()
            return await response

        self.engine.audio = delayed
        self.engine.close = AsyncMock(return_value=(2, 40, False))
        job = asyncio.create_task(self.s.unit("B", self.quiet))
        await asyncio.wait_for(waiting.wait(), 5)
        pending = ("response.unit.started", 0, 1, "tool_result.pending", key)
        self.assertEqual(self.result_events(), [pending])
        response.set_result(Decision(2, 0, 50, 1, LISTEN))
        await job
        self.assertEqual(self.result_events(), [pending, ("response.decision", 0, 1, "tool_result", key)])
        self.assertFalse(self.s.calls.result(key, "input.tool_result", "duplicate"))

    async def test_audio_error_or_wrong_unit_cannot_confirm_a_result(self):
        for error in (BrokenPipeError(), None):
            with self.subTest(error=error):
                self.ws.events.clear()
                key = self.queue_result()
                self.engine.audio = AsyncMock(side_effect=error, return_value=Decision(3, 0, 50, 1, LISTEN))
                with self.assertRaises(BrokenPipeError if error else RuntimeError):
                    await self.s.unit("B", self.quiet)
                self.assertEqual(self.result_events(), [("response.unit.started", 0, 1, "tool_result.pending", key)])

    async def test_discard_while_waiting_for_unit_cannot_confirm_a_result(self):
        key = self.queue_result()

        async def interrupted(*args):
            await self.s.control(self.cut(0))
            return Decision(2, 0, 50, 1, LISTEN)

        self.engine.audio = interrupted
        await self.s.unit("B", self.quiet)
        self.assertEqual(self.s.epoch, 1)
        self.assertEqual(self.result_events(), [("response.unit.started", 0, 1, "tool_result.pending", key)])

    async def test_audio_pipe_tags_tool_results_and_returns_the_decision_only(self):
        worker = SimpleNamespace(_send=AsyncMock(), _line=AsyncMock(return_value=["8", "77", "50", "1", str(LISTEN)]))
        mel = np.zeros((104, 80), dtype="<f4")
        first = [248150, 248152, 1, 248153, 248066, 7, 248067, 248151]
        events = [248148, *first, *first, 248149]
        state = await Engine.audio(worker, mel, None, events, 45, [(0, 9), (5, 17)])
        self.assertEqual(state, Decision(8, 77, 50, 1, LISTEN))
        worker._send.assert_awaited_once_with("AUDIO 104 0 0 18 45 2", mel.tobytes()
                                              + np.asarray(events, dtype="<i4").tobytes()
                                              + struct.pack("<iiii", 1, 9, 6, 17))

    async def test_speak_marker_has_no_proposal_or_feature(self):
        worker = SimpleNamespace(_send=AsyncMock(), _line=AsyncMock(), process=Mock())
        worker._line.return_value = [0, 0, 100, 42, SPEAK]
        worker.process.stdout.readexactly = AsyncMock()
        result = await Engine.window(worker, SPEAK, True, 8)
        self.assertEqual(result, ([SPEAK], 42, [], (0, 0, 100)))
        worker._line.return_value = [4, 1, 100, 43, SPEAK, 42]
        with self.assertRaises(RuntimeError):
            await Engine.window(worker, SPEAK, True, 8)
        worker.process.stdout.readexactly.assert_not_awaited()

    async def test_only_confirmed_speech_rows_reach_the_voice(self):
        worker = SimpleNamespace(_send=AsyncMock(), _line=AsyncMock(), process=Mock())
        worker._line.return_value = [4, 1, 100, 44, 42, 43]
        first, accepted = bytes(4 * WIDTH), b"x" * (4 * WIDTH)
        worker.process.stdout.readexactly = AsyncMock(return_value=first + accepted)
        result = await Engine.window(worker, 42, True, 8)
        self.assertEqual(result, ([42, 43], 44, [first, accepted], (4, 1, 100)))
        worker.process.stdout.readexactly.assert_awaited_once_with(len(first + accepted))
        with self.assertRaises(RuntimeError):
            await Engine.window(worker, 42, True, 4)

    async def test_rejected_rows_never_reach_the_synthesizer(self):
        worker = SimpleNamespace(_send=AsyncMock(), _line=AsyncMock(), process=Mock())
        worker._line.side_effect = [[0, 0, 10, 42, SPEAK], [4, 1, 20, TURN_END, 42, 43],
                                    [0, 0, 10, SLOT_END, TURN_END]]
        rows = [bytes([i]) * (4 * WIDTH) for i in (1, 2, 3)]
        worker.process.stdout.readexactly = AsyncMock(side_effect=[rows[0] + rows[1], rows[2]])
        self.engine.window = lambda *args: Engine.window(worker, *args)
        self.s.synthesize = AsyncMock(return_value=None)
        self.s.audio = self.s.stats = self.s.suffix = True
        await self.s.unit("u0", self.quiet)
        self.s.synthesize.assert_awaited_once_with([42, 43, TURN_END], rows, True)
        counts = self.ws.events[-1]["decode"]["spoken"]
        self.assertEqual((counts["proposed"], counts["accepted"], counts["rejected_windows"]), (4, 1, 1))

    async def test_old_ack_cannot_rewind_a_newer_unit(self):
        await self.s.unit("u0", self.quiet)
        await self.s.unit("u1", self.quiet)
        await self.s.control(self.cut(1, type="playback.ack", played_tokens=1))
        for msg in (self.cut(0), self.cut(1, generation_id=1), self.cut(1, session_id="stale"),
                    self.cut(1, played_tokens=0)):
            with self.assertRaises(ValueError):
                await self.s.control(msg)
        self.assertEqual(self.s.epoch, 0)
        await self.s.control(self.cut(1, played_tokens=1))
        await self.s.recover()
        self.assertEqual(self.engine.cuts, [(2, 1)])


if __name__ == "__main__":
    unittest.main()
