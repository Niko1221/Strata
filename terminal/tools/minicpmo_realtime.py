"""Local, interruptible MiniCPM-o 5.5 sessions over the map.realtime WebSocket."""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import secrets
import sys
import time
from threading import Event
from urllib.parse import parse_qs, urlsplit
import wave

import numpy as np

from minicpmo import Tokenizer, check_file
from minicpmo_actions import ABORT, END, MAX_EVENTS, MAX_RESULT_CHARS, NONE, TOOL, Calls, plain, signatures
from minicpmo_media import SAMPLE_RATE, image_blocks, mel_filters, read_pcm, speech
from minicpmo_stream import Engine, LISTEN, PACKET, PAD, SLOT_END, SPEAK, StreamingMel, TURN_END

MODEL = "minicpm-o5-5-realtime"
DEFAULT = ("You are a helpful voice assistant. Listen while the user is speaking. "
           "When they finish, answer their question briefly in their language. "
           "Listen for corrections even while replying. Do not repeat the question.")
MAX_WAITING = 2
# The page can queue four audio packets. Allow a second queue's worth of
# receipts for messages in transit, independent of target context eviction.
MAX_RECEIPTS = 8
LOOKBACK_FRAMES = 5


class SpeechUnavailable(RuntimeError):
    """The speech pipe failed independently of the language worker."""


def speech_frames(samples):
    frames = samples.reshape(-1, PACKET)
    return np.mean(frames * frames, axis=1) > .006 ** 2


def integer(data, key, low, high):
    n = data.get(key)
    if type(n) is not int or not low <= n <= high:
        raise ValueError(f"{key} must be an integer from {low} to {high}")
    return n


def object_of(data, key):
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return value


def audio_bytes(data):
    value = data.get("audio_base64")
    if not isinstance(value, str):
        raise ValueError("audio_base64 must be a base64 string")
    try:
        return base64.b64decode(value, validate=True)
    except ValueError:
        raise ValueError("invalid base64 audio") from None


def unit_samples(raw):
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw)) as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
                        SAMPLE_RATE, 1, 2, SAMPLE_RATE):
                    raise ValueError("expected a one-second 16 kHz mono PCM16 WAV")
                raw = wav.readframes(SAMPLE_RATE)
        except (wave.Error, EOFError):
            raise ValueError("invalid WAV") from None
        if len(raw) != 2 * SAMPLE_RATE:
            raise ValueError("incomplete WAV")
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    if len(raw) != 4 * SAMPLE_RATE:
        raise ValueError("expected 16,000 little-endian float32 samples")
    out = np.frombuffer(raw, "<f4")
    if not np.isfinite(out).all() or np.abs(out).max() > 1:
        raise ValueError("audio samples must be finite and in [-1, 1]")
    return out


def frame(data, index):
    pictures = data.get("video_frames")
    if not isinstance(pictures, list) or len(pictures) != 1:
        raise ValueError("omni input requires exactly one video frame for this second")
    value = pictures[0]
    if isinstance(value, dict):
        if "frame_index" in value:
            integer(value, "frame_index", index, index)
        if "timestamp_ms" in value:
            integer(value, "timestamp_ms", 1000 * index, 1000 * index + 999)
        value = next((value[k] for k in ("frame", "image", "data", "base64") if k in value), None)
    if not isinstance(value, str) or len(value) > 2 * 1024 * 1024:
        raise ValueError("expected one base64 camera image of at most 2 MiB encoded")
    try:
        raw = base64.b64decode(value, validate=True)
        blocks, _ = image_blocks(io.BytesIO(raw), 1)
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError("invalid video frame") from exc
    return blocks[0]


def reference_pcm(data):
    if isinstance(data, dict):
        data = next((data[k] for k in ("audio_base64", "data", "base64", "audio") if k in data), None)
    if not isinstance(data, str) or len(data) > 2 * 1024 * 1024:
        raise ValueError("expected a base64 reference WAV")
    return read_pcm(io.BytesIO(base64.b64decode(data, validate=True)))


def system_tokens(tok, payload, references=None, filters=None):
    if payload.get("fc_duplex", True) is not True or payload.get("decode_mode", "greedy") != "greedy":
        raise ValueError("expected fc_duplex with greedy decoding")
    if payload.get("tts_pad_protocol", "revised") != "revised":
        raise ValueError("tts_pad_protocol must be revised")
    if payload.get("decoding_policy", "raise_protocol_error") != "raise_protocol_error":
        raise ValueError("unsupported decoding_policy")
    for key in ("tts_prompt_audio_path", "ref_audio_path"):
        if key in payload:
            raise ValueError("server file paths are not supported")
    if "system" in payload:
        parts = object_of(payload, "system").get("segments")
        if not isinstance(parts, list) or not parts:
            raise ValueError("expected system.segments")
    else:
        parts = [{"kind": "text", "text": payload.get("system_prompt", payload.get("instructions", DEFAULT))}]
        if "ref_audio_base64" in payload:
            parts.append({"kind": "audio", "audio": payload["ref_audio_base64"]})
    ids = [248045] + tok.encode("system\n")
    remaining = 8192
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("expected a system segment")
        if part.get("kind") == "audio" and references is not None:
            clip = reference_pcm(part.get("audio", part.get("audio_base64")))
            block = speech(clip, filters)
            block.start = len(ids) + 1
            references.append(block)
            if len(references) > 8 or sum(r.tokens for r in references) > 300:
                raise ValueError("expected at most 8 system clips totalling at most 300 audio rows")
            ids.extend([248070, *([248077] * block.tokens), 248071])
        else:
            text = part.get("text")
            if part.get("kind") != "text" or not isinstance(text, str) or len(text) > remaining:
                raise ValueError("invalid system text")
            remaining -= len(text)
            ids.extend(plain(tok, text))
    if payload.get("tools"):
        ids.extend(plain(tok, signatures(payload["tools"])))
    return ids + [248046]


@dataclass
class Receipt:
    index: int
    tokens: int = 0
    samples: int = 0
    played_tokens: int = 0
    played_samples: int = 0
    # The first text unit still waiting for its first PCM packet, if any.
    buffered: Receipt | None = None

    def update(self, message):
        # TTS does not expose word alignments. Never turn elapsed time into
        # guessed token counts. A client can acknowledge a known text prefix.
        samples = integer(message, "played_samples", self.played_samples, self.samples)
        keep = self.played_tokens
        if "played_tokens" in message:
            keep = integer(message, "played_tokens", keep, self.tokens)
        elif samples and samples == self.samples:
            keep = self.tokens
        self.played_samples, self.played_tokens = samples, keep
        if keep or (samples and samples == self.samples):
            self.buffered = None


def counters():
    return dict(windows=0, proposed=0, accepted=0, rejected_windows=0, single_steps=0, target_us=0)


def add_stats(data, step):
    proposed, accepted, us = step
    data["windows"] += 1
    data["proposed"] += proposed
    data["accepted"] += accepted
    data["rejected_windows"] += int(proposed > accepted)
    data["single_steps"] += int(proposed == 0)
    data["target_us"] += us


class Session:
    def __init__(self, app, ws):
        self.app, self.ws = app, ws
        self.sid = secrets.token_hex(12)
        self.epoch = 0
        self.pending = deque()
        self.mode = "audio"
        self.seen = set()
        self.capacity = 0
        self.calls = Calls(getattr(app, "tok", None), [])
        self.budget = 0
        self.interruption = []
        self.suffix = False
        self.stats = False
        self.wake = asyncio.Event()
        self.change = asyncio.Event()
        self.write = asyncio.Lock()
        self.ledger = {}
        self.buffered = None
        self.processed = self.serial = self.packet = self.received = self.queued = 0
        self.partial = bytearray()
        self.recent = np.empty(0, dtype=bool)
        self.stopping = False
        self.cancelled = None
        self.listen_from = None
        self.voice_frames = self.quiet_frames = 0
        self.cancel_voice = Event()
        self.mel = StreamingMel(app.filters)
        self.turn = []
        self.text = ""

    async def send(self, kind, epoch=None, **event):
        async with self.write:
            if epoch is not None and (self.epoch != epoch or self.stopping):
                return
            data = dict(type=kind, session_id=self.sid, generation_id=self.epoch, **event)
            await asyncio.wait_for(self.ws.send(json.dumps(data, ensure_ascii=False, allow_nan=False)), 3)

    def append(self, message, packet):
        data = object_of(message, "input")
        if self.mode == "audio" and data.get("video_frames"):
            raise ValueError("expected audio only")
        if any(data.get(k) for k in ("text", "tool_events", "standalone_events")):
            raise ValueError("expected audio only or synchronized camera frames")
        key = data.get("input_id", f"u{self.received}")
        if not isinstance(key, str) or not 0 < len(key) <= 128:
            raise ValueError("invalid input_id")
        if key in self.seen:
            raise ValueError("duplicate input_id")
        if len(self.pending) >= MAX_WAITING:
            raise ValueError("input queue full, retry the same input")
        raw = audio_bytes(data)
        image = None
        if self.mode == "omni":
            if packet and len(self.partial) != 2 * (SAMPLE_RATE - PACKET):
                if data.get("video_frames"):
                    raise ValueError("attach video only to the last packet of the second")
            else:
                image = frame(data, self.received)
                if self.capacity < image.tokens + 4:
                    raise ValueError("context too small for the video frame")
        if packet:
            integer(data, "packet_index", self.packet, self.packet)
            if len(raw) != 2 * PACKET:
                raise ValueError("expected 320 mono PCM16 samples per packet")
            self.packet += 1
            self.partial.extend(raw)
            if len(self.partial) < 2 * SAMPLE_RATE:
                return
            samples = np.frombuffer(bytes(self.partial), "<i2").astype(np.float32) / 32768
            self.partial.clear()
        else:
            if self.partial:
                raise ValueError("finish the partial audio unit first")
            samples = unit_samples(raw)
        # This tail must survive both queue removal and processing by the
        # engine. A cancellation may arrive just after the 50th packet.
        self.recent = speech_frames(samples[-LOOKBACK_FRAMES * PACKET:])
        self.seen.add(key)
        self.pending.append((key, samples, image) if image is not None else (key, samples))
        self.received += 1
        self.queued = max(self.queued, len(self.pending))
        self.wake.set()

    async def control(self, message):
        if message.get("session_id") != self.sid:
            raise ValueError("stale session_id")
        integer(message, "generation_id", self.epoch, self.epoch)
        index = integer(message, "unit_index", 0, self.serial - 1)
        if index not in self.ledger or self.cancelled:
            raise ValueError("no pending output for this unit")
        receipt = self.ledger[index]
        receipt.update(message)
        if message["type"] == "playback.ack":
            for i in list(self.ledger):
                if i < index:
                    del self.ledger[i]
            return
        # A partial packet cannot confirm words in a preceding unit which
        # produced no PCM. Keep any explicitly acknowledged prefix of it.
        receipt = receipt.buffered or receipt
        old = self.epoch
        self.epoch += 1
        self.cancelled = receipt
        self.buffered = None
        # Seed from the last five accepted frames across unit boundaries,
        # then count only samples received after this absolute cursor.
        self.listen_from = self.received * SAMPLE_RATE + len(self.partial) // 2
        self.voice_frames = self.quiet_frames = 0
        tail = np.frombuffer(self.partial, "<i2")[-LOOKBACK_FRAMES * PACKET:].astype("f") / 32768
        self.observe_speech(np.concatenate((self.recent, speech_frames(tail)))[-LOOKBACK_FRAMES:])
        self.ledger.clear()
        # A result belonging to discarded output cannot enter a newer turn.
        self.calls.pending.clear()
        self.cancel_voice.set()
        self.change.set()
        self.wake.set()
        await self.send("response.discard", unit_index=receipt.index, discarded_generation_id=old,
                        played_samples=receipt.played_samples, played_tokens=receipt.played_tokens)

    async def receive(self):
        import websockets.exceptions
        try:
            async for raw in self.ws:
                try:
                    msg = decode(raw)
                    op = msg.get("type")
                    if msg.get("session_id", self.sid) != self.sid:
                        raise ValueError("stale session_id")
                    if op == "session.close":
                        break
                    if op in ("input.append", "input.packet"):
                        self.append(msg, op == "input.packet")
                    elif op in ("input.tool_result", "input.tool_result.delta", "input.tool_result.done"):
                        data = msg.get("input", msg)
                        if not isinstance(data, dict) or not isinstance(data.get("tool_call_id"), str):
                            raise ValueError("expected tool_call_id")
                        key = data["tool_call_id"]
                        current = msg.get("generation_id", self.epoch) == self.epoch
                        try:
                            accepted = current and self.calls.result(key, op, data.get("content", data.get("contents", "")))
                        except ValueError as exc:
                            await self.send("response.tool_result.rejected", tool_call_id=key, reason=str(exc))
                            continue
                        if not accepted:
                            await self.send("response.tool_result.ignored", tool_call_id=key,
                                            reason="unknown, expired, already completed or rejected stream")
                    elif op in ("response.cancel", "playback.ack"):
                        await self.control(msg)
                    else:
                        raise ValueError("unsupported message type")
                except ValueError as exc:
                    await self.send("error", error={"code": "invalid_request", "message": str(exc)})
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.stopping = True
            self.cancel_voice.set()
            self.wake.set()
            self.change.set()

    async def recover(self):
        r = self.cancelled
        last, pos, path = await self.app.engine.interrupt(r.index + 1, r.played_tokens)
        self.processed = last
        self.turn.clear()
        self.text = ""
        await self.send("response.interrupted", unit_index=r.index, through_unit=last - 1,
                        played_tokens=r.played_tokens, played_samples=r.played_samples,
                        position=pos, recovery=path)
        self.cancelled = None
        self.cancel_voice = Event()
        self.change.clear()

    def observe_speech(self, frames):
        for voiced in frames:
            if voiced:
                self.voice_frames += 1
                self.quiet_frames = 0
            else:
                self.quiet_frames += 1

    def wait_for_speech(self, index, samples):
        if self.listen_from is None:
            return False
        # Keep ingesting microphone input while the correction is in
        # progress. Resume decisions after speech and a 240 ms pause.
        # This energy test runs only after a cut. It doesn't classify intent.
        offset = max(0, self.listen_from - index * SAMPLE_RATE)
        audio = samples[offset:]
        if len(audio) >= PACKET:
            self.observe_speech(speech_frames(audio))
            self.listen_from = (index + 1) * SAMPLE_RATE
            if self.voice_frames >= 2 and self.quiet_frames >= 12:
                self.listen_from = None
        return self.listen_from is not None

    async def synthesize(self, ids, features, final):
        work = self.app.speech_job(self.app.voice.generate, (self.sid, self.epoch),
                                   ids, features, final, self.cancel_voice)
        changed = asyncio.create_task(self.change.wait())
        try:
            await asyncio.wait((work, changed), return_when=asyncio.FIRST_COMPLETED)
            if self.change.is_set():
                if not work.cancel():
                    work.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
                return None
            return work.result()
        finally:
            changed.cancel()
            await asyncio.gather(changed, return_exceptions=True)

    def track(self, receipt):
        if len(self.ledger) >= MAX_RECEIPTS and receipt.index not in self.ledger:
            del self.ledger[next(iter(self.ledger))]
        self.ledger[receipt.index] = receipt

    async def non_spoken(self, receipt, epoch, counts, capacity):
        # An incomplete stream is never executable. Issue done once, only
        # after the closing marker, validation and call registration.
        engine = self.app.engine
        key = None
        ids = []
        text = ""
        while True:
            group, stats = await engine.action()
            if self.stopping or epoch != self.epoch:
                return "cancelled"
            add_stats(counts, stats)
            if group == [NONE]:
                return "no_action"
            if group == [TOOL]:
                self.track(receipt)
                key = self.calls.next_id()
                await self.send("response.tool_call.begin", epoch, unit_index=receipt.index, tool_call_id=key)
            else:
                if key is None:
                    raise RuntimeError("missing tool call opener")
                done = group[-1] in (END, ABORT)
                ids.extend(group[:-1] if done else group)
                stable = self.app.tok.decode(ids).rstrip("\ufffd")
                if stable != text:
                    await self.send("response.tool_call.delta", epoch, unit_index=receipt.index, tool_call_id=key,
                                    steps=[{"kind": "text", "text": stable[len(text):]}])
                    text = stable
                if done and epoch == self.epoch and not self.stopping:
                    try:
                        if group[-1] == ABORT:
                            raise ValueError("tool argument budget exhausted")
                        payload = {"call": self.calls.register(key, text, receipt.index),
                                   "max_result_chars": MAX_RESULT_CHARS,
                                   "max_result_tokens": max(0, self.calls.pending[key].limit(capacity))}
                    except ValueError as exc:
                        payload = {"error": str(exc)}
                    await self.send("response.tool_call.done", epoch, unit_index=receipt.index, tool_call_id=key,
                                    full_text=text, **payload)
                    return "eos" if "call" in payload else "abort"
            if epoch != self.epoch or self.stopping:
                return "cancelled"

    async def unit(self, key, samples, image=None):
        index, epoch = self.serial, self.epoch
        engine = self.app.engine
        self.serial += 1
        extra = 0 if image is None else 4 + image.tokens
        capacity = min(MAX_EVENTS, self.capacity - extra)
        events, info, results = self.calls.consume(capacity)
        interrupted = self.listen_from is not None
        hold = self.wait_for_speech(index, samples)
        # Cutting the cache removes unheard words. Tell the model why the
        # previous answer stopped when the user finishes the correction.
        notice = interrupted and not hold and self.interruption and not events
        if notice and len(self.interruption) <= self.capacity - extra:
            events = self.interruption
        # A queued result is not delivered until the engine returns the matching UNIT.
        delivery = [event for event in info if event["type"] == "tool_result"]
        started = [dict(event, type="tool_result.pending") if event["type"] == "tool_result" else event
                   for event in info]
        await self.send("response.unit.started", epoch, input_id=key, unit_index=index,
                        tool_events=started, standalone_events=[{"type": "interruption"}]
                        if events is self.interruption else [], video_tokens=extra - 4 if image else 0,
                        frame_index=index if image else None, audio_start_sample=index * SAMPLE_RATE)
        mel = self.mel.append(samples)
        if image is not None or events or self.budget:
            state = await engine.audio(mel, image, events, self.budget, results)
        else:
            state = await engine.audio(mel)
        if state.unit != index + 1:
            raise RuntimeError("unit cursor mismatch")
        if self.stopping or epoch != self.epoch:
            return
        choice = LISTEN if hold else state.choice
        receipt = Receipt(index, buffered=self.buffered)
        if choice == SPEAK:
            self.track(receipt)
        await self.send("response.decision", epoch, unit_index=index, action="listen" if choice == LISTEN else "speak",
                        encoder_rows=state.encoder_rows, position=state.position, oldest_unit=state.oldest - 1,
                        awaiting_speech=hold, tool_events=delivery)
        reason = "listen"
        ids, features = [], []
        spoken, actions = counters(), counters()
        if choice == SPEAK:
            reason = "slot_eos"
            room = self.limit
            while room:
                if self.stopping or epoch != self.epoch:
                    return
                group, choice, hidden, stats = await engine.window(choice, self.audio, room)
                add_stats(spoken, stats)
                features.extend(hidden)
                room -= len(group)
                for tid in group:
                    if self.stopping or epoch != self.epoch:
                        return
                    if tid == SPEAK:
                        continue
                    if self.audio:
                        ids.append(tid)
                    if tid in (TURN_END, PAD):
                        reason = "turn_eos" if tid == TURN_END else "tts_pad"
                        break
                    receipt.tokens += 1
                    self.turn.append(tid)
                    stable = self.app.tok.decode(self.turn).rstrip("\ufffd")
                    delta = stable[len(self.text):]
                    self.text = stable
                    steps = [{"kind": "text", "text": delta}] if delta else [{"kind": "pending"}]
                    await self.send("response.spoken.delta", epoch, unit_index=index,
                                    steps=steps, token_count=receipt.tokens)
                if choice == SLOT_END or reason != "slot_eos":
                    break
        action = "no_action"
        if self.budget and not hold and epoch == self.epoch and not self.stopping:
            action = await self.non_spoken(receipt, epoch, actions, capacity)
        if self.stopping or epoch != self.epoch:
            return
        number, pos, continuing = await engine.close()
        if number != index + 1:
            raise RuntimeError("unit commit cursor mismatch")
        self.processed = number
        if self.stopping or epoch != self.epoch:
            return
        speech_us = 0
        if self.audio and ids:
            started = time.perf_counter_ns()
            pcm = await self.synthesize(ids, features, reason == "turn_eos")
            speech_us = (time.perf_counter_ns() - started) // 1000
            if self.stopping or epoch != self.epoch:
                return
            if pcm is not None and len(pcm):
                receipt.samples = len(pcm)
                self.buffered = None
                await self.send("response.spoken.delta", epoch, unit_index=index, steps=[],
                                first_unit_index=(receipt.buffered or receipt).index,
                                audio=base64.b64encode(pcm.astype("<f4", copy=False).tobytes()).decode("ascii"),
                                sample_rate=24000, sample_count=len(pcm), token_count=receipt.tokens,
                                final=reason == "turn_eos")
            elif continuing and receipt.tokens and self.buffered is None:
                self.buffered = receipt
        await self.send("response.spoken.end", epoch, unit_index=index, reason=reason, full_text=self.text)
        await self.send("response.non_spoken.end", epoch, unit_index=index, reason=action)
        extra = {"decode": {"spoken": spoken, "tool": actions, "speech_us": speech_us}} if self.stats else {}
        await self.send("response.unit.committed", epoch, unit_index=index, position=pos, **extra)
        if not continuing:
            self.buffered = None
            self.turn.clear()
            self.text = ""

    async def run(self, init):
        if init.get("type") != "session.init":
            raise ValueError("expected session.init")
        payload = object_of(init, "payload")
        self.audio = payload.get("generate_audio", self.app.voice is not None)
        if type(self.audio) is not bool or self.audio and not self.app.voice:
            raise ValueError("generate_audio requires a server started with --voice-dir")
        self.limit = integer({"max_spoken_tokens": 24, **payload}, "max_spoken_tokens", 2, 24)
        if payload.get("input_mode", self.mode) != self.mode:
            raise ValueError("input_mode must match the session mode")
        if self.mode == "omni" and not self.app.engine.vision:
            raise ValueError("omni requires a server started with --vision-model")
        self.suffix = payload.get("suffix_draft", False)
        self.stats = payload.get("decode_stats", self.suffix)
        if type(self.suffix) is not bool or type(self.stats) is not bool:
            raise ValueError("suffix_draft and decode_stats must be booleans")
        self.calls = Calls(self.app.tok, payload.get("tools", []))
        if self.calls.specs:
            self.budget = integer({"max_non_spoken_tokens": 45, **payload}, "max_non_spoken_tokens", 3, 128)
        clips = []
        prefix = system_tokens(self.app.tok, payload, clips, self.app.filters)
        notice = "The user interrupted the assistant. Stop the previous task and respond only to the latest request."
        self.interruption = [248148, 248157, *plain(self.app.tok, notice), 248158, 248149]
        self.capacity = self.app.engine.context - len(prefix) - 48 - self.budget
        if self.capacity < 0:
            raise ValueError("context too small for the selected tool budget")
        if self.audio:
            reference = payload.get("tts_prompt_audio", payload.get("tts_ref_audio_base64"))
            if reference is None and clips:
                if "ref_audio_base64" in payload:
                    reference = payload["ref_audio_base64"]
                else:
                    first = next(s for s in payload["system"]["segments"] if s["kind"] == "audio")
                    reference = first.get("audio", first.get("audio_base64"))
            if reference is None:
                await self.app.speech_job(self.app.voice.prepare)
            else:
                clip = reference_pcm(reference)
                features = await asyncio.get_running_loop().run_in_executor(
                    self.app.executor, self.app.voice.features, clip)
                await self.app.speech_job(self.app.voice.prepare, features)
        if self.suffix or clips:
            await self.app.engine.start(prefix, clips, self.suffix)
        else:
            await self.app.engine.start(prefix)
        await self.send("session.created", mode=self.mode, model=MODEL,
                        session_config={"generate_audio": self.audio, "fc_duplex": True,
                                        "decode_mode": "greedy", "max_spoken_tokens": self.limit,
                                        "suffix_draft": self.suffix, "max_non_spoken_tokens": self.budget},
                        system_prefill={"tokens": len(prefix)})
        reader = asyncio.create_task(self.receive())
        try:
            while not self.stopping:
                await self.wake.wait()
                self.wake.clear()
                while not self.stopping and (self.cancelled or self.pending):
                    if self.cancelled:
                        await self.recover()
                    else:
                        await self.unit(*self.pending.popleft())
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        await self.send("session.closed", reason="client_closed", received_units=self.received,
                        processed_units=self.processed, max_queued=self.queued, packets=self.packet,
                        partial_samples=len(self.partial) // 2)


def decode(raw):
    try:
        event = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("expected a JSON event") from None
    if not isinstance(event, dict):
        raise ValueError("expected a JSON object")
    return event


class Realtime:
    """One live session per loaded model. Synthesis has its own serialized state."""
    def __init__(self, engine, tok, filters, voice=None):
        self.engine, self.tok, self.filters = engine, tok, filters
        self.busy = False
        self.voice = voice
        self.executor = ThreadPoolExecutor(1) if voice else None

    def speech_job(self, fn, *args):
        # Run cleanup on the same thread as synthesis, even if the caller
        # cancelled its future. The next session waits behind this job.
        def run():
            try:
                return fn(*args)
            except Exception as exc:
                # The failed child may already have closed its pipes.
                with suppress(OSError, ValueError):
                    self.voice.close()
                raise SpeechUnavailable from exc

        return asyncio.get_running_loop().run_in_executor(self.executor, run)

    async def connect(self, ws):
        from websockets.exceptions import ConnectionClosed
        if self.busy:
            await ws.send(json.dumps({"type": "error", "error": {"code": "worker_busy"}}))
            await ws.close(1013, "one session at a time")
            return
        session = Session(self, ws)
        self.busy = True
        try:
            req = urlsplit(ws.request.path)
            query = parse_qs(req.query)
            if req.path != "/v1/realtime" or query.get("model") != [MODEL] or query.get("mode", ["audio"]) not in (["audio"], ["omni"]):
                raise ValueError(f"expected /v1/realtime?model={MODEL}&mode=audio or omni")
            session.mode = query.get("mode", ["audio"])[0]
            await session.send("session.queue_done")
            try:
                raw = await asyncio.wait_for(ws.recv(), 15)
            except asyncio.TimeoutError:
                await session.send("error", error={"code": "init_timeout"})
                await ws.close(1008)
                return
            await session.run(decode(raw))
        except ConnectionClosed:
            pass
        except SpeechUnavailable:
            try:
                await session.send("error", error={"code": "speech_unavailable",
                                                   "message": "Speech synthesis failed. Reconnect to retry."})
            finally:
                await ws.close(1011, "speech unavailable")
        except ValueError as exc:
            await session.send("error", error={"code": "invalid_request", "message": str(exc)})
            await ws.close(1008)
        except Exception:
            # An interrupted pipe read leaves the next reply unframed. Discard
            # the worker instead of returning another session's data.
            await self.engine.shutdown()
            try:
                await ws.close(1011, "session failed")
            finally:
                await self.engine.open()
            raise
        finally:
            self.busy = False

    async def shutdown(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.voice.close()
        await self.engine.shutdown()


async def serve(args):
    from websockets.asyncio.server import serve as websocket_server

    check_file(args.model)
    audio = args.audio_model or args.model.parent / "audio/MiniCPM-o-5_5-audio-F16.gguf"
    engine = Engine(args.engine, args.model, audio, args.ctx, args.chunk, args.vision_model)
    tok, filters = Tokenizer.from_gguf(args.model), mel_filters(audio)
    voice = None
    if args.voice_dir is not None:
        from minicpmo_voice import Voice
        voice = Voice(args.voice_dir, args.engine)
    app = Realtime(engine, tok, filters, voice)

    async def index(ws, request):
        files = {"/": ("minicpmo_realtime.html", "text/html"), "/audio.js": ("minicpmo_audio.js", "text/javascript")}
        if request.path in files:
            file, mime = files[request.path]
            response = ws.respond(200, Path(__file__).with_name(file).read_text(encoding="utf-8"))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = f"{mime}; charset=utf-8"
            response.headers["Cache-Control"] = "no-store"
            response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
            return response
        return None

    try:
        await engine.open()
        async with websocket_server(
            app.connect, "127.0.0.1", args.port, origins=[None, re.compile(r"http://(localhost|127\.0\.0\.1)(:\d+)?")],
            process_request=index, subprotocols=["map.realtime"], max_size=4 * 1024 * 1024, max_queue=64, compression=None,
        ):
            print(f"MiniCPM-o realtime ready at http://127.0.0.1:{args.port}/", flush=True)
            await asyncio.Future()
    finally:
        await app.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="strata-minicpmo")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio-model", type=Path)
    parser.add_argument("--vision-model", type=Path, help="Enable one camera frame per second in omni mode")
    parser.add_argument("--voice-dir", type=Path, help="Enable speech using the tts and token2wav-gguf subdirectories")
    parser.add_argument("--ctx", type=int, default=33792)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--port", type=int, default=8086)
    args = parser.parse_args()
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, ImportError, ValueError) as exc:
        sys.exit(f"MiniCPM-o realtime: {exc}")


if __name__ == "__main__":
    main()
