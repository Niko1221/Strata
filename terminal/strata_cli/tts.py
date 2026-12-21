"""Local speech.cpp or Irodori PDD synthesis. Neither path fetches a model."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

SHA256 = "2c8a1399d440f9d442f7177f0d5c8f7617f84362de9bcd2f684d16215706a7c9"
SOURCE_SHA256 = "7c2121887b9fcad5269fdf3e6f0578278915565c2ddabaec49195fc4009c5bad"
IRODORI_WORKER_SHA256 = "e256d1a39b6b6d70771ed74c9164e6be6a5549473f1d817ece89a0cc9e861096"
IRODORI_MODEL_ENV = "STRATA_IRODORI_MODEL"


def add_parser(sub):
    p = sub.add_parser("tts", help="Speak text locally with speech.cpp or Irodori TTS Windows (CPU)")
    p.add_argument("--engine", choices=("speech", "irodori", "pdd"), default="speech",
                   help="speech.cpp (default) or the Japanese Irodori PDD four-step worker on Windows x64")
    p.add_argument("--status", action="store_true", help="check the local engine and model path without loading weights")
    p.add_argument("--model", type=Path, help=f"local TTS GGUF (Irodori may also use {IRODORI_MODEL_ENV})")
    p.add_argument("--text", help="UTF-8 text, or read standard input")
    p.add_argument("--voice", help="speech.cpp speaker (default: ono_anna) or none for Irodori PDD")
    p.add_argument("--language", help="language tag, e.g. ja for Qwen3-TTS")
    p.add_argument("--voice-file", type=Path, help="local .voice.gguf or .wav for Irodori or Drama 3")
    p.add_argument("-o", "--output", type=Path, help="new .wav file (required for synthesis)")


def _matches(path, expected):
    if path.is_symlink() or not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def _verified(exe):
    # The release discovers CPU libraries at runtime. Authenticate the
    # manifest before using its paths and reject extra executable backends.
    manifest = exe.parent / "SOURCE.json"
    if not _matches(exe, SHA256) or manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 65536:
        return False
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        return False
    source = json.loads(raw)
    libraries = source["libraries"]
    if source["sha256"] != SHA256:
        return False
    for entry in exe.parent.iterdir():
        if entry.suffix.lower() in (".exe", ".dll") and entry.name != exe.name and entry.name not in libraries:
            return False
    return all(_matches(exe.parent / name, sha) for name, sha in libraries.items())


def speech_env():
    env = {key: value for key, value in os.environ.items() if key.upper() not in {"GGML_BACKEND_PATH", "GGML_BACKEND_DIR"}}
    env["SPEECH_NO_UPDATE_CHECK"] = "1"
    return env


def _binary(irodori=False):
    root = Path(__file__).resolve().parents[1]
    for base in (root.parent, root.parent / "app/desktop/src-tauri/resources"):
        if irodori:
            exe = base / "harness/irodori-cpu/bin/irodori-cpu-worker.exe"
            if sys.platform != "win32" or not exe.is_file():
                continue
            if not _matches(exe, IRODORI_WORKER_SHA256):
                raise ValueError("The bundled Irodori TTS Windows worker has changed")
            return exe
        exe = base / "harness/speech/speech.exe"
        if exe.is_file():
            if not _verified(exe):
                raise ValueError("The bundled speech.cpp binary has changed")
            return exe
    if irodori:
        raise ValueError("Irodori TTS Windows needs the local Windows x64 worker")
    raise ValueError("Install the Windows speech.cpp bundle first")


def _local(path, suffixes):
    if str(path).startswith(("\\\\", "//")) or not str(path).lower().endswith(suffixes):
        raise ValueError("Choose a local " + " or ".join(suffixes) + " file")
    path = path.resolve(strict=True)
    if not path.is_file() or str(path).startswith("\\\\"):
        raise ValueError("Expected a local file")
    return str(path)


def _model(path, irodori):
    if path is None and irodori:
        value = os.environ.get(IRODORI_MODEL_ENV, "")
        if not value or not Path(value).is_absolute():
            raise ValueError(f"Choose --model or set {IRODORI_MODEL_ENV} to an absolute local PDD GGUF")
        path = Path(value)
    if path is None:
        raise ValueError("Choose a local TTS GGUF with --model")
    model = _local(path, (".gguf",))
    # Match the known legacy filename without reading weights during --status.
    if irodori and re.fullmatch(r"irodori-tts-866m-mf-v4\.1(?:-[\w.-]+)?\.gguf", Path(model).name, re.I):
        raise ValueError("Choose an Irodori-TTS v5 Small PDD 4step GGUF. The 866M MF v4.1 model is incompatible.")
    return model


def arguments(a):
    voice = "ono_anna" if a.voice is None else a.voice
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", voice):
        raise ValueError("Invalid speaker name")
    args = ["tts", _model(a.model, False), "--device", "cpu", "--threads", "4", "--voice", voice]
    if a.voice_file:
        args += ["--add-voice", voice + "=" + _local(a.voice_file, (".voice.gguf", ".wav"))]
    if a.language:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9-]{0,15}", a.language):
            raise ValueError("Invalid language tag")
        args += ["--language", a.language]
    return args


def _pdd_wave(stream, wav):
    """Consume the local worker's JSONL v4 records in order, one PCM chunk at a time."""
    stream.seek(0)
    limit = 2 << 20
    ready = json.loads(stream.readline(limit))
    model = ready.get("model") if isinstance(ready, dict) else None
    rate = model.get("sample_rate") if isinstance(model, dict) else None
    if (type(rate) is not int or not 8000 <= rate <= 192000 or ready.get("type") != "ready"
            or ready.get("protocol") != 4 or "PDD" not in str(model.get("name", "")).upper()):
        raise ValueError("Expected an Irodori PDD GGUF and JSONL protocol 4")
    size = seq = 0
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        while line := stream.readline(limit):
            msg = json.loads(line)
            if not isinstance(msg, dict) or msg.get("id") != "1":
                break
            if msg.get("type") == "end":
                if size and msg.get("stop") == "complete" and msg.get("samples") == size // 2 and not stream.read(1):
                    return
                break
            if msg.get("type") != "chunk" or msg.get("seq") != seq or not isinstance(msg.get("pcm"), str):
                break
            samples = base64.b64decode(msg["pcm"], validate=True)
            size += len(samples)
            if not samples or len(samples) % 2 or size > 64 * 1024 * 1024 - 44:
                break
            audio.writeframesraw(samples)
            seq += 1
    raise ValueError("Invalid or incomplete Irodori PDD audio")


def _status(a, irodori):
    try:
        _binary(irodori)
        available = True
    except (ValueError, OSError):
        available = False
    try:
        _model(a.model, irodori)
        configured = True
    except (ValueError, OSError):
        configured = False
    print(json.dumps({"engine": "irodori" if irodori else "speech", "version": "0.2.0" if irodori else "0.20.0",
                      "available": available, "modelConfigured": configured}))
    return 0


def run(a):
    try:
        irodori = a.engine in ("irodori", "pdd")
        if a.status:
            return _status(a, irodori)
        if a.output is None or a.output.suffix.lower() != ".wav" or a.output.exists():
            raise ValueError("Choose a new .wav output file with -o")
        if irodori:
            if a.voice not in (None, "none") or a.voice_file or (a.language or "").lower() not in ("", "ja", "ja-jp"):
                raise ValueError("Irodori PDD uses the default Japanese voice without a reference file")
            args = ["worker", _model(a.model, True), "--threads", "2", "--precision", "int8", "--low-memory"]
        else:
            args = arguments(a)
        exe = _binary(irodori)
        text = (a.text if a.text is not None else sys.stdin.buffer.read(8001).decode("utf-8")).strip()
        if not text or "\x00" in text or len(text) > 2000:
            raise ValueError("Enter 1 to 2000 characters")
        with tempfile.TemporaryDirectory(prefix="strata-tts-") as tmp:
            wav = Path(tmp) / "speech.wav"
            if irodori:
                text = json.dumps({"type": "synthesize", "id": "1", "voice": "none", "text": text, "steps": 4},
                                  ensure_ascii=False)
            else:
                args.extend(["-o", str(wav)])
            with tempfile.TemporaryFile(dir=tmp) as reply:
                subprocess.run([str(exe), *args], input=(text + "\n").encode("utf-8"),
                               stdout=reply if irodori else None, cwd=tmp, env=speech_env(), check=True, timeout=600)
                if irodori:
                    _pdd_wave(reply, wav)
            with wav.open("rb") as src:
                header = src.read(12)
                if wav.stat().st_size <= 44 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
                    raise ValueError("No WAVE audio was generated")
                src.seek(0)
                with a.output.open("xb") as dest:
                    shutil.copyfileobj(src, dest)
        print(a.output)
        return 0
    except (OSError, ValueError, wave.Error, subprocess.SubprocessError) as exc:
        print(f"Speech synthesis failed: {exc}", file=sys.stderr)
        return 1
