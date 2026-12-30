"""Optional local reference speech preprocessing for the MiniCPM-o voice worker."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def mel_bank(rate, fft, count):
    """Area-normalized Slaney triangular filters through 8 kHz."""
    scale = np.log(6.4) / 27
    points = np.linspace(0, 15 + np.log(8) / scale, count + 2)
    hz = np.where(points < 15, points * (1000 / 15), 1000 * np.exp(scale * (points - 15)))
    bins = np.arange(fft // 2 + 1) * rate / fft
    left, middle, right = (hz[i:i + count, None] for i in range(3))
    triangles = np.minimum((bins - left) / (middle - left), (right - bins) / (right - middle))
    return (np.maximum(0, triangles) * (2 / (right - left))).astype("f")


def stft(pcm, size, hop, pad):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(pcm, pad, mode="reflect"), size)[::hop]
    return np.fft.rfft(frames * np.hanning(size + 1)[:-1].astype("f")).T


class Reference:
    """The two published audio front ends run only at session creation."""

    def __init__(self, directory: Path):
        try:
            import kaldi_native_fbank as knf
            import onnxruntime as ort
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise ValueError("reference voice requires onnxruntime, kaldi-native-fbank and scipy") from exc
        self.knf, self.resample = knf, resample_poly
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def network(name):
            file = directory / (name + ".onnx")
            if not file.is_file():
                raise ValueError(f"missing {file.name} in assets/token2wav_causal_vocoder")
            return ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])

        self.speaker = network("campplus")
        self.tokenizer = network("speech_tokenizer_v2_25hz")
        self.acoustic = mel_bank(16000, 400, 128)
        self.spectrum = mel_bank(24000, 1920, 80)

    def vector(self, pcm):
        config = self.knf.FbankOptions()
        config.frame_opts.samp_freq = 16000
        config.frame_opts.dither = 0
        config.mel_opts.num_bins = 80
        config.mel_opts.high_freq = 0
        bank = self.knf.OnlineFbank(config)
        bank.accept_waveform(16000, pcm.tolist())
        bank.input_finished()
        frames = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
        frames -= frames.mean(axis=0, keepdims=True)
        return self.speaker.run(None, {"input": frames[None]})[0]

    def features(self, pcm):
        # Fit one reference in the bundled 151-code (302-frame) prefix.
        samples = pcm[:96000]
        if len(samples) < 8000 or not np.isfinite(samples).all() or np.abs(samples).max() < .001:
            raise ValueError("reference needs at least half a second of audible speech")
        power = self.acoustic @ np.square(np.abs(stft(samples, 400, 160, 200)[:, :-1]))
        log = np.log10(np.maximum(power, 1.e-10))
        features = (np.maximum(log, log.max() - 8) + 4) * .25
        codes = self.tokenizer.run(None, {"feats": features[None].astype("f"),
                                         "feats_length": np.array([features.shape[1]], np.int32)})[0].ravel()
        if not 3 <= len(codes) <= 151 or codes.min() < 0 or codes.max() >= 6561:
            raise ValueError("invalid speech codes from the reference encoder")

        raw = stft(self.resample(samples, 3, 2), 1920, 480, 720)
        mel = np.log(np.maximum(1.e-5, self.spectrum @ np.sqrt(np.square(np.abs(raw)) + 1.e-9)))
        count = 2 * len(codes)
        mel = np.pad(mel[:, :count], ((0, 0), (0, max(0, count - mel.shape[1]))), mode="edge")
        return self.vector(samples), codes, mel.T
