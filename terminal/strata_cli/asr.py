"""Local speech.cpp recognition. Only explicit files are passed to the offline CLI."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from strata_cli.tts import _binary                    # the one speech.cpp pin: tts.SHA256 checks speech.exe

MODEL_ENV = "STRATA_ASR_MODEL"
DEFAULT_MODEL = "haas-ja-v1.0"                        # a name of `speech models`, fetched on first use


def add_parser(sub):
    p = sub.add_parser("asr", help="Transcribe a local WAVE file with a speech.cpp ASR model (CPU)")
    p.add_argument("wav", type=Path, help="local .wav file")
    p.add_argument("--model", help=f"local recognition .gguf (default: ${MODEL_ENV}, else the catalog name {DEFAULT_MODEL})")
    p.add_argument("--language", help="language tag, e.g. ja")


def _local(path, suffixes):
    if str(path).startswith(("\\\\", "//")) or not str(path).lower().endswith(suffixes):
        raise ValueError("Choose a local " + " or ".join(suffixes) + " file")
    try:
        path = Path(path).resolve(strict=True)
    except OSError:
        raise ValueError("Choose a local " + " or ".join(suffixes) + " file") from None
    if not path.is_file() or str(path).startswith("\\\\"):
        raise ValueError("Expected a local file")
    return path


def model_name(model=None):
    """The MODEL argument: an explicit file, $STRATA_ASR_MODEL, else the catalog name."""
    value = model if model is not None else os.environ.get(MODEL_ENV)
    if not value:
        return DEFAULT_MODEL
    path = Path(value)
    if path.is_dir():                                # a models folder: the one .gguf in it
        found = sorted(path.glob("*.gguf"))
        if len(found) != 1:
            raise ValueError(f"Choose one .gguf in {path}; found {len(found)}")
        path = found[0]
    return str(_local(path, (".gguf",)))


def transcribe(wav_path, model=None, language=None) -> str:
    """The recognized text of one local WAVE file (speech.cpp `asr`, CPU)."""
    wav = _local(wav_path, (".wav",))
    args = ["asr", model_name(model), "--device", "cpu", "--threads", "4", "--format", "text"]
    if language:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9-]{0,15}", language):
            raise ValueError("Invalid language tag")
        args += ["--language", language]
    args.append(str(wav))
    exe = _binary()
    done = subprocess.run([str(exe), *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=600, check=False)
    if done.returncode not in (0, 3):                 # 3: the most the model writes, with every file's text written
        raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    return done.stdout.strip()


def run(a):
    try:
        print(transcribe(a.wav, a.model, a.language))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Speech recognition failed: {exc}", file=sys.stderr)
        return 1
