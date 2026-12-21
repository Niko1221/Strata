"""Offline tests for the Irodori TTS Windows worker. No installed engine or weights needed."""
import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from strata_cli import tts
from tests.terminal.launch_support import run_cli


def messages(**end):
    rows = [
        {"type": "ready", "protocol": 4, "model": {"name": "Irodori-PDD", "sample_rate": 48000}},
        {"type": "chunk", "id": "1", "seq": 0, "pcm": base64.b64encode(b"\1\0\2\0").decode()},
        {"type": "end", "id": "1", "samples": 2, "stop": "complete", **end},
    ]
    return ("\n".join(map(json.dumps, rows)) + "\n").encode()


class IrodoriTts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "日本語.gguf"
        self.model.write_bytes(b"not a real model")
        self.output = self.root / "読み上げ.wav"

    def test_cli_sends_japanese_to_the_local_worker_only_on_stdin(self):
        text = "こんにちは。\n日本語のテストです。"

        def worker(command, **options):
            self.assertNotIn(text, " ".join(command))
            self.assertEqual(command[1:], ["worker", str(self.model.resolve()), "--threads", "2",
                                           "--precision", "int8", "--low-memory"])
            self.assertEqual(json.loads(options["input"]),
                             {"type": "synthesize", "id": "1", "voice": "none", "steps": 4, "text": text})
            options["stdout"].write(messages())

        with mock.patch.dict(os.environ, {tts.IRODORI_MODEL_ENV: str(self.model)}), \
                mock.patch.object(tts, "_binary", return_value=self.root / "fake.exe") as binary, \
                mock.patch.object(tts.subprocess, "run", side_effect=worker):
            code, _, err = run_cli(["tts", "--engine", "irodori", "--text", text, "--language", "ja",
                                    "-o", str(self.output)])
        self.assertEqual((code, err), (0, ""))
        binary.assert_called_once_with(True)
        with wave.open(str(self.output), "rb") as audio:
            self.assertEqual((audio.getnchannels(), audio.getframerate(), audio.getsampwidth()), (1, 48000, 2))
            self.assertEqual(audio.readframes(2), b"\1\0\2\0")

    def test_status_never_starts_a_worker_and_never_prints_the_model_path(self):
        with mock.patch.dict(os.environ, {tts.IRODORI_MODEL_ENV: str(self.model)}), \
                mock.patch.object(tts, "_binary", side_effect=ValueError("missing")), \
                mock.patch.object(tts.subprocess, "run") as launch:
            code, out, err = run_cli(["tts", "--engine", "pdd", "--status"])
        launch.assert_not_called()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), {"engine": "irodori", "version": "0.2.0",
                                           "available": False, "modelConfigured": True})

    def test_env_requires_local_absolute_model_and_explicit_choice_wins(self):
        for value in ("relative.gguf", "https://example.org/v.gguf", "//server/voice.gguf"):
            with mock.patch.dict(os.environ, {tts.IRODORI_MODEL_ENV: value}):
                with self.assertRaises(ValueError):
                    tts._model(None, True)
                self.assertEqual(tts._model(self.model, True), str(self.model.resolve()))
                with self.assertRaises(ValueError):
                    tts._model(None, False)

    def test_known_v4_mf_is_not_a_pdd_model_even_with_a_configured_alternative(self):
        legacy = self.root / "Irodori-TTS-866M-MF-v4.1-Q8_0.gguf"
        legacy.write_bytes(b"GGUF")
        with mock.patch.dict(os.environ, {tts.IRODORI_MODEL_ENV: str(self.model)}), \
                mock.patch.object(tts, "_binary", return_value="worker"), \
                mock.patch.object(tts.subprocess, "run") as launch:
            args = ["tts", "--engine", "irodori", "--model", str(legacy)]
            self.assertFalse(json.loads(run_cli(args + ["--status"])[1])["modelConfigured"])
            code, _, err = run_cli(args + ["--text", "test", "-o", str(self.output)])
            self.assertEqual(code, 1)
            self.assertIn("v5 Small PDD", err)
            self.assertEqual(tts._model(legacy, False), str(legacy.resolve()))
        launch.assert_not_called()

    def test_worker_must_match_the_reviewed_pin(self):
        pin = Path(__file__).resolve().parents[3] / "app/desktop/scripts/irodori-source.json"
        self.assertEqual(json.loads(pin.read_bytes())["sha256"]["bin/irodori-cpu-worker.exe"],
                         tts.IRODORI_WORKER_SHA256)
        exe = self.root / "harness/irodori-cpu/bin/irodori-cpu-worker.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"worker")
        with mock.patch.object(tts, "__file__", str(self.root / "terminal/strata_cli/tts.py")), \
                mock.patch.object(tts.sys, "platform", "win32"), \
                mock.patch.object(tts, "IRODORI_WORKER_SHA256", hashlib.sha256(b"worker").hexdigest()):
            self.assertEqual(tts._binary(True), exe)
            exe.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "worker has changed"):
                tts._binary(True)

    def test_reject_bad_protocol_audio_and_incomplete_delivery(self):
        for data in (messages(samples=3), messages(stop="failed"), messages().replace(b'"protocol": 4', b'"protocol": 3'),
                     messages().replace(b'"seq": 0', b'"seq": 2'), messages().replace(b'AQACAA==', b'AA=='),
                     messages() + b"{}\n", messages().replace(b"Irodori-PDD", b"unrelated")):
            with self.assertRaises(ValueError):
                tts._pdd_wave(io.BytesIO(data), self.output)

    def test_no_implicit_clone_or_overwrite(self):
        with mock.patch.object(tts.subprocess, "run") as launch:
            args = ["tts", "--engine", "irodori", "--text", "test", "--model", str(self.model), "-o", str(self.output)]
            for override in (["--voice", "alice"], ["--voice-file", "voice.wav"], ["--language", "en"]):
                self.assertEqual(run_cli(args + override)[0], 1)
            self.output.write_bytes(b"keep")
            self.assertEqual(run_cli(args)[0], 1)
            self.assertEqual(self.output.read_bytes(), b"keep")
        launch.assert_not_called()
