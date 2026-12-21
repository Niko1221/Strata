"""`strata asr` (strata_cli/asr.py): one WAVE file through the offline speech.cpp CLI.

speech.exe is faked (subprocess.run is the seam) and the bundle check is pointed at a
temporary tree, so these tests need neither the staged Windows bundle nor a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from strata_cli import asr, tts
from tests.terminal.launch_support import run_cli


class Asr(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-asr-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.exe = self.base / "app/desktop/src-tauri/resources/harness/speech/speech.exe"
        self.exe.parent.mkdir(parents=True)
        self.exe.write_bytes(b"fake speech.cpp")
        self.backend = self.exe.with_name("speech.dll")
        self.backend.write_bytes(b"fake speech backend")
        self.manifest = self.exe.with_name("SOURCE.json")
        self.sha = hashlib.sha256(self.exe.read_bytes()).hexdigest()
        self.manifest.write_bytes(json.dumps({
            "sha256": self.sha,
            "libraries": {self.backend.name: hashlib.sha256(self.backend.read_bytes()).hexdigest()},
        }).encode())
        self.source_sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.tts_file = self.base / "terminal/strata_cli/tts.py"
        self.wav = self.base / "hello.wav"
        self.wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    def bundle(self, sha=None):
        """Use both test pins so the same manifest and backend checks run."""
        return (mock.patch.object(tts, "__file__", str(self.tts_file)),
                mock.patch.multiple(tts, SHA256=sha or self.sha, SOURCE_SHA256=self.source_sha))

    def test_one_wav_becomes_its_text(self):
        done = subprocess.CompletedProcess([], 0, "hello world\n", "")
        with self.bundle()[0], self.bundle()[1], mock.patch.object(asr.subprocess, "run", return_value=done) as run:
            self.assertEqual(asr.transcribe(self.wav), "hello world")
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], str(self.exe))
        self.assertEqual(argv[1], "asr")
        self.assertEqual(argv[2], "haas-ja-v1.0")
        self.assertEqual(argv[-1], str(self.wav))
        self.assertIn("--format", argv)
        self.assertEqual(run.call_args.kwargs["timeout"], 600)
        self.assertEqual(run.call_args.kwargs["env"]["SPEECH_NO_UPDATE_CHECK"], "1")

    def test_uses_pinned_libraries_and_ignores_external_backends(self):
        with self.bundle()[0], self.bundle()[1], mock.patch.dict(os.environ, {"GGML_BACKEND_PATH": "elsewhere"}):
            self.assertEqual(tts._binary(), self.exe)
            self.assertNotIn("GGML_BACKEND_PATH", tts.speech_env())
            self.assertEqual(os.environ["GGML_BACKEND_PATH"], "elsewhere")
            extra = self.exe.with_name("ggml-cpu-extra.DLL")
            extra.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "binary has changed"):
                tts._binary()
            extra.unlink()
            self.backend.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "binary has changed"):
                tts._binary()
            self.backend.unlink()
            with self.assertRaisesRegex(ValueError, "binary has changed"):
                tts._binary()
            self.manifest.write_text(json.dumps({"sha256": self.sha, "libraries": {}}))
            with self.assertRaisesRegex(ValueError, "binary has changed"):
                tts._binary()

    def test_tts_keeps_cpu_voice_and_language_flags(self):
        model = self.base / "local.gguf"
        model.write_bytes(b"test only")
        args = SimpleNamespace(model=model, voice="speaker", language="ja", voice_file=self.wav)
        self.assertEqual(tts.arguments(args), [
            "tts", str(model.resolve()), "--device", "cpu", "--threads", "4", "--voice", "speaker",
            "--add-voice", "speaker=" + str(self.wav.resolve()), "--language", "ja",
        ])

    def test_cli_and_windows_stage_use_the_same_release(self):
        path = Path(__file__).resolve().parents[3] / "app/desktop/scripts/speech-source.json"
        source = json.loads(path.read_bytes())
        self.assertEqual(source["sha256"], tts.SHA256)
        canonical = (json.dumps(source, indent=2) + "\n").encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), tts.SOURCE_SHA256)
        self.assertIn("speech.dll", source["libraries"])
        self.assertIn("ggml-cpu-x64.dll", source["libraries"])
        self.assertNotEqual(source["licenses"]["ggml/LICENSE"], hashlib.sha256(b"404: Not Found").hexdigest())

    def test_a_truncated_recognition_keeps_its_text(self):
        done = subprocess.CompletedProcess([], 3, "hello\n", "")      # 3: the most the model writes, text written
        with self.bundle()[0], self.bundle()[1], mock.patch.object(asr.subprocess, "run", return_value=done):
            self.assertEqual(asr.transcribe(self.wav), "hello")

    def test_a_failing_recognition_is_raised(self):
        done = subprocess.CompletedProcess([], 2, "", "boom")
        with self.bundle()[0], self.bundle()[1], mock.patch.object(asr.subprocess, "run", return_value=done):
            with self.assertRaises(subprocess.CalledProcessError):
                asr.transcribe(self.wav)

    def test_a_language_reaches_the_model(self):
        done = subprocess.CompletedProcess([], 0, "hello\n", "")
        with self.bundle()[0], self.bundle()[1], mock.patch.object(asr.subprocess, "run", return_value=done) as run:
            asr.transcribe(self.wav, language="ja")
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("--language"):argv.index("--language") + 2], ["--language", "ja"])
        self.assertEqual(argv[-1], str(self.wav))
        with self.assertRaisesRegex(ValueError, "Invalid language"):
            asr.transcribe(self.wav, language="ja --evil")

    def test_a_missing_wav_is_refused(self):
        with self.assertRaisesRegex(ValueError, "local .wav"):
            asr.transcribe(self.base / "missing.wav")
        with self.assertRaisesRegex(ValueError, "local .wav"):
            asr.transcribe(self.base / "hello.txt")

    def test_a_changed_speech_exe_is_refused(self):
        with mock.patch.object(tts, "__file__", str(self.tts_file)):   # the real pin, a different binary
            with self.assertRaisesRegex(ValueError, "binary has changed"):
                asr.transcribe(self.wav)

    def test_the_model_comes_from_the_flag_then_the_environment_then_the_catalog(self):
        gguf = self.base / "models" / "haas.gguf"
        gguf.parent.mkdir()
        gguf.write_bytes(b"gguf")
        self.assertEqual(asr.model_name(gguf), str(gguf))
        with mock.patch.dict(os.environ, {asr.MODEL_ENV: str(gguf)}):
            self.assertEqual(asr.model_name(), str(gguf))
        with mock.patch.dict(os.environ):
            os.environ.pop(asr.MODEL_ENV, None)
            self.assertEqual(asr.model_name(), "haas-ja-v1.0")
        with mock.patch.dict(os.environ, {asr.MODEL_ENV: str(gguf.parent)}):
            self.assertEqual(asr.model_name(), str(gguf))
            (gguf.parent / "second.gguf").write_bytes(b"gguf")
            with self.assertRaisesRegex(ValueError, "Choose one"):
                asr.model_name()

    def test_the_cli_prints_the_text(self):
        done = subprocess.CompletedProcess([], 0, "hello world\n", "")
        with self.bundle()[0], self.bundle()[1], mock.patch.object(asr.subprocess, "run", return_value=done):
            code, out, err = run_cli(["asr", str(self.wav)])
        self.assertEqual((code, out.strip(), err), (0, "hello world", ""))

    def test_the_cli_reports_a_failure_in_one_sentence(self):
        code, out, err = run_cli(["asr", str(self.base / "missing.wav")])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("Speech recognition failed", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
