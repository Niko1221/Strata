"""Framing for the cancellable native MiniCPM-o speech worker."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np

from minicpmo_stream import WIDTH


class Voice:
    """One ordered pipe per worker. All neural synthesis runs in Strata."""
    def __init__(self, directory: Path, exe: str):
        self.directory, self.exe = directory, exe
        self.pipe = self.reference = self.frontend = None
        self.prepare()

    def features(self, pcm):
        if self.frontend is None:
            from minicpmo_reference import Reference
            self.frontend = Reference(self.directory / "assets/token2wav_causal_vocoder")
        return self.frontend.features(pcm)

    def exchange(self, message, expected):
        self.pipe.stdin.write(message)
        self.pipe.stdin.flush()
        line = self.pipe.stdout.readline().split()
        if not line or line[0] != expected:
            raise RuntimeError(f"missing {expected.decode()} from the SYCL speech worker")
        return [int(word) for word in line[1:]]

    def prepare(self, reference=None):
        if self.pipe is not None and self.pipe.poll() is None:
            if reference is self.reference:
                return
            if reference is None:
                # The next default session must start with the bundled
                # cache, independent of the previous reference.
                self.close()
        else:
            self.close()
        try:
            if self.pipe is None:
                path = self.directory / "tts/MiniCPM-o-5_5-tts-F16.gguf"
                self.pipe = subprocess.Popen([self.exe, "--speech-worker", str(path)],
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                if self.pipe.stdout.readline() != b"SPEECH 6562\n":
                    raise RuntimeError("The SYCL speech worker did not start")
            if reference is not None:
                spk, ids, mel = reference
                if spk.shape != (1, 192) or mel.shape != (2 * len(ids), 80):
                    raise ValueError("invalid voice reference shape")
                codes = np.concatenate((ids, ids[:3])).astype("<i4")
                self.exchange(f"VOICE {len(ids)}\n".encode() + codes.tobytes() +
                              spk.astype("<f4").tobytes() + mel.astype("<f4").tobytes(), b"VOICE_READY")
            self.reference = reference
            self.turn = None
        except BaseException:
            self.close()
            raise

    def close(self):
        pipe, self.pipe = self.pipe, None
        self.turn = None
        self.pending = []
        if pipe is not None:
            try:
                pipe.communicate(b"QUIT\n", timeout=5)
            except subprocess.TimeoutExpired:
                pipe.kill()
                pipe.wait()

    def codes(self, ids, features, first, final):
        n = len(ids)
        if not 1 <= n <= 24 or n != len(features) or any(len(row) != WIDTH * 4 for row in features):
            raise ValueError("missing verified speech features")
        data = np.asarray(ids, dtype="<i4").tobytes() + b"".join(features)
        return self.exchange(f"CODES {n} {int(first)} {int(final)}\n".encode() + data, b"CODES")

    def generate(self, turn, ids, features, final, cancel):
        if cancel.is_set():
            return None
        if self.pipe is None:
            self.prepare(self.reference)
        first = self.turn != turn
        if first:
            self.turn = turn
            self.pending = [4218] * 3
            self.new = True
        self.pending.extend(self.codes(ids, features, first, final))
        if cancel.is_set():
            return None
        if not final and len(self.pending) < 8:
            return np.empty(0, dtype=np.float32)
        codes = np.asarray(self.pending, dtype="<i4")
        header = f"SOUND {len(codes)} {int(self.new)} {int(final)}\n".encode()
        length, = self.exchange(header + codes.tobytes(), b"PCM")
        if not 0 <= length <= 72 * 480:
            raise RuntimeError("invalid waveform length")
        pcm = self.pipe.stdout.read(length * 4)
        if len(pcm) != length * 4:
            raise RuntimeError("incomplete waveform")
        self.new = False
        self.pending = self.pending[-3:]
        if final:
            self.turn = None
        return None if cancel.is_set() else np.frombuffer(pcm, "<f4")
