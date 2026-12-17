"""Local speech.cpp inference. Only explicit files are passed to the offline CLI."""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SHA256 = "ee706dccb4173dc5fb9f09cc8a52dde87f2f0a1b680aaf12bf82a4caaa6df620"


def add_parser(sub):
    p = sub.add_parser("tts", help="Speak text using a local speech.cpp TTS GGUF (CPU)")
    p.add_argument("--model", required=True, type=Path, help="local TTS GGUF")
    p.add_argument("--text", help="UTF-8 text, or read standard input")
    p.add_argument("--voice", default="ono_anna", help="named speaker or name for --voice-file")
    p.add_argument("--language", help="language tag, e.g. ja for Qwen3-TTS")
    p.add_argument("--voice-file", type=Path, help="local .voice.gguf or .wav for Irodori or Drama 3")
    p.add_argument("-o", "--output", required=True, type=Path, help="new .wav file")


def _binary():
    root = Path(__file__).resolve().parents[1]
    for base in (root.parent, root.parent / "app/desktop/src-tauri/resources"):
        exe = base / "harness/speech/speech.exe"
        if exe.is_file():
            if hashlib.sha256(exe.read_bytes()).hexdigest() != SHA256:
                raise ValueError("The bundled speech.cpp binary has changed")
            return exe
    raise ValueError("Install the Windows speech.cpp bundle first")


def _local(path, suffixes):
    if str(path).startswith(("\\\\", "//")) or not str(path).lower().endswith(suffixes):
        raise ValueError("Choose a local " + " or ".join(suffixes) + " file")
    path = path.resolve(strict=True)
    if not path.is_file() or str(path).startswith("\\\\"):
        raise ValueError("Expected a local file")
    return str(path)


def arguments(a):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", a.voice):
        raise ValueError("Invalid speaker name")
    args = ["tts", _local(a.model, (".gguf",)), "--device", "cpu", "--threads", "4", "--voice", a.voice]
    if a.voice_file:
        args += ["--add-voice", a.voice + "=" + _local(a.voice_file, (".voice.gguf", ".wav"))]
    if a.language:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9-]{0,15}", a.language):
            raise ValueError("Invalid language tag")
        args += ["--language", a.language]
    return args


def run(a):
    try:
        text = (a.text if a.text is not None else sys.stdin.buffer.read(8001).decode("utf-8")).strip()
        if not text or "\x00" in text or len(text) > 2000:
            raise ValueError("Enter 1 to 2000 characters")
        if a.output.suffix.lower() != ".wav" or a.output.exists():
            raise ValueError("Choose a new .wav output file")
        exe, args = _binary(), arguments(a)
        with tempfile.TemporaryDirectory(prefix="strata-tts-") as tmp:
            wav = Path(tmp) / "speech.wav"
            subprocess.run([str(exe), *args, "-o", str(wav)], input=(text + "\n").encode("utf-8"),
                           cwd=tmp, check=True, timeout=600)
            with wav.open("rb") as src:
                if wav.stat().st_size <= 44 or src.read(4) != b"RIFF":
                    raise ValueError("No WAVE audio was generated")
                src.seek(0)
                with a.output.open("xb") as dest:
                    shutil.copyfileobj(src, dest)
        print(a.output)
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Speech synthesis failed: {exc}", file=sys.stderr)
        return 1
