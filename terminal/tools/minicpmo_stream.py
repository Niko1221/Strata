"""Streaming MiniCPM-o audio and the local, single-owner engine pipe."""
from __future__ import annotations

import asyncio
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minicpmo_media import Block, HOP, SAMPLE_RATE, _mel_power

LISTEN, SPEAK, SLOT_END, PAD, TURN_END = 248102, 248103, 248114, 248117, 248143
WIDTH, VOCAB = 2048, 248168
PACKET = SAMPLE_RATE // 50


class StreamingMel:
    """One second in, 100 central frames plus the convolution overlap out.

    A 1035 ms first input is aligned down to a whole 10 ms hop. Carry its
    trailing 80 samples. Only the edge windows of an existing spectrum can
    change when audio arrives or the 30 second buffer slides by 10 seconds.
    """
    def __init__(self, filters: np.ndarray):
        self.filters = filters
        self.pcm = np.zeros(560, dtype=np.float32)
        self.window = np.hanning(401)[:-1].astype(np.float32)
        self.peaks = np.empty(0, dtype=np.float32)

    def _log(self, windows: np.ndarray) -> np.ndarray:
        power = np.square(np.abs(np.fft.rfft(windows * self.window))).astype(np.float32)
        return np.log10(np.maximum(_mel_power(power, self.filters), 1.e-10))

    def append(self, samples: np.ndarray) -> np.ndarray:
        if samples.shape != (SAMPLE_RATE,) or not np.isfinite(samples).all():
            raise ValueError("Expected one second of finite mono audio")
        self.pcm = np.concatenate((self.pcm, samples.astype(np.float32, copy=False)))
        slide = len(self.pcm) >= 30 * SAMPLE_RATE
        if slide:
            self.pcm = self.pcm[10 * SAMPLE_RATE:]
            self.peaks = self.peaks[1000:]
        n = len(self.pcm) // HOP
        pcm = self.pcm[:n * HOP]
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(pcm, (200, 200), mode="reflect"), 400)
        windows = windows[::HOP][:-1]
        start = max(0, n - 105)
        panel = self._log(windows[start:])
        if slide:
            self.peaks[:2] = self._log(windows[:2]).max(axis=1)
        self.peaks = np.concatenate((self.peaks[:start], panel.max(axis=1)))
        floor = self.peaks.max() - 8 if n >= 500 else -10
        return np.ascontiguousarray((np.maximum(panel[:-1], floor) + 4) / 4, dtype="<f4")


@dataclass(frozen=True)
class Decision:
    unit: int
    position: int
    encoder_rows: int
    oldest: int
    choice: int


class Engine:
    """Only the session worker may issue commands. Clients never see this pipe."""
    def __init__(self, exe: str, model: Path, audio: Path, ctx: int, chunk: int, vision: Path | None = None):
        self.context = ctx
        self.vision = vision is not None
        self.command = [exe, "--model", str(model), "--audio", str(audio), "--ctx", str(ctx),
                        "--chunk", str(chunk), "--realtime"]
        if vision:
            self.command.extend(["--vision", str(vision)])
        self.process = None

    async def open(self):
        self.process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        if await self._line("REALTIME") != [str(self.context)]:
            raise RuntimeError("Unexpected realtime engine geometry")

    async def shutdown(self):
        proc, self.process = self.process, None
        if proc is not None and proc.returncode is None:
            try:
                await asyncio.wait_for(proc.communicate(b"QUIT\n"), timeout=10)
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()

    async def _line(self, kind: str):
        line = await self.process.stdout.readline()
        fields = line.decode("ascii").split()
        if not fields or fields[0] != kind:
            raise RuntimeError(f"Expected {kind} from realtime engine, got {fields[:2]}")
        return fields[1:]

    async def _send(self, header: str, data=b""):
        pipe = self.process.stdin
        pipe.write((header + "\n").encode("ascii"))
        if data:
            pipe.write(data)
        await pipe.drain()

    async def start(self, ids: list[int], references=(), suffix=False):
        if not 0 < len(ids) <= self.context - 96 or not all(0 <= i < VOCAB for i in ids):
            raise ValueError("System prompt must leave room for two audio units")
        prefix = bytearray(np.asarray(ids, dtype="<i4").tobytes())
        for part in references:
            prefix.extend(struct.pack("<ii", part.start, part.height))
            prefix.extend(part.values.astype("<f4", copy=False).tobytes())
        await self._send(f"START {len(ids)} {len(references)} {int(suffix)}", prefix)
        if await self._line("STARTED") != [str(len(ids))]:
            raise RuntimeError("Incomplete system prefix")

    async def audio(self, mel: np.ndarray, image: Block | None = None, events=(), budget=0, results=()) -> Decision:
        if mel.shape not in ((102, 80), (104, 80)):
            raise ValueError("Invalid streaming mel panel")
        data = bytearray(mel.astype("<f4", copy=False).tobytes())
        h = w = 0
        if image is not None:
            h, w = image.height, image.width
            data.extend(image.values.astype("<f4", copy=False).tobytes())
        data.extend(np.asarray(events, dtype="<i4").tobytes())
        for unit, end in results:
            data.extend(struct.pack("<ii", unit + 1, end))
        await self._send(f"AUDIO {len(mel)} {h} {w} {len(events)} {budget} {len(results)}", data)
        return Decision(*map(int, await self._line("UNIT")))

    async def window(self, token: int, condition: bool, room: int):
        await self._send(f"WINDOW {token} {int(condition)} {room}")
        proposed, accepted, us, next_id, *ids = map(int, await self._line("WINDOW"))
        if (not 0 <= accepted <= proposed < min(room, 8) or len(ids) != accepted + 1 or ids[0] != token
                or (token in (SPEAK, TURN_END, PAD) and proposed)):
            raise RuntimeError("Invalid verification window")
        features = []
        if condition and token != SPEAK:
            n = len(ids)
            block = await self.process.stdout.readexactly(n * WIDTH * 4)
            features = [block[i:i + WIDTH * 4] for i in range(0, len(block), WIDTH * 4)]
        return ids, next_id, features, (proposed, accepted, us)

    async def action(self):
        await self._send("ACTION")
        proposed, accepted, us, *ids = map(int, await self._line("ACTION"))
        if not 0 <= accepted <= proposed < 8 or len(ids) != accepted + 1:
            raise RuntimeError("Invalid tool slot")
        return ids, (proposed, accepted, us)

    async def close(self):
        await self._send("CLOSE")
        number, pos, continuing = map(int, await self._line("CLOSED"))
        return number, pos, bool(continuing)

    async def interrupt(self, unit: int, keep: int):
        await self._send(f"CUT {unit} {keep}")
        number, pos, path = await self._line("CUT")
        return int(number), int(pos), path
