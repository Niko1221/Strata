"""Run the OpenBMB MiniCPM-o 5.5 GGUF on the Strata SYCL engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))
sys.path.insert(0, str(TOOLS))
from gguf_reader import GGUFFile
from strata_tokenizer import Tokenizer, extract_dir
from serve.frontend import ChatTemplate, literal_tags, mark_think_literals, unmark_think_literals


def check_file(model: Path) -> str:
    meta = GGUFFile(model).metadata
    if (meta.get("general.architecture"), meta.get("general.name")) != ("qwen35moe", "MiniCPM-o-5_5"):
        raise ValueError("Expected the OpenBMB MiniCPM-o 5.5 language GGUF")
    return meta["tokenizer.chat_template"]


def write_config(directory: Path, args: list[str]) -> None:
    """Generate a local server config. Never change the active Control model."""
    directory = directory.resolve()
    target = directory / "minicpmo.json"
    tokens = directory / "tokenizer"
    if target.exists() or tokens.exists():
        raise ValueError("Choose a new directory for the config and tokenizer")
    subprocess.run([*args, "--check"], check=True)
    directory.mkdir(parents=True, exist_ok=True)
    extract_dir(Path(args[args.index("--model") + 1]), tokens)
    config = {"exe": args[0], "args": args[1:], "tokenizer": str(tokens),
              "arch": "minicpmo55", "backend": "sycl", "model_name": "MiniCPM-o-5_5", "env": {}}
    target.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(target)


def render(template: ChatTemplate, tokenizer: Tokenizer, question: str, system: str,
           prefix: list[str] | None = None) -> list[int]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    # Protect caller text before inserting the controls that describe real media.
    tags = literal_tags(tokenizer.control_tokens)
    messages, _, changed = mark_think_literals(messages, None, tags)
    if prefix:
        messages[-1]["content"] = "\n".join([*prefix, messages[-1]["content"]])
    text = template.render(messages, enable_thinking=False)
    if changed:
        text, plain = unmark_think_literals(text, tags)
        return tokenizer.encode(text, parse_special=True, plain=plain)
    return tokenizer.encode(text, parse_special=True)


def reply(engine: subprocess.Popen, ids: list[int], count: int, media: Path | None = None) -> list[int]:
    command = f"GENI {count} {media}" if media is not None else f"GEN {count}"
    line = command + " " + ",".join(map(str, ids)) + "\n"
    engine.stdin.write(line)
    engine.stdin.flush()
    result = []
    for row in engine.stdout:
        if row.startswith("T "):
            result.append(int(row.split()[1]))
        elif row.startswith("ERR "):
            raise RuntimeError(row.strip())
        elif row.startswith("DONE "):
            if len(result) != int(row.split()[1]):
                raise RuntimeError("Incomplete reply")
            return result
    raise RuntimeError("The engine exited before DONE")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="MiniCPM-o-5_5-Q4_K_M.gguf")
    parser.add_argument("--engine", default="strata-minicpmo")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--n", type=int, default=128, help="Maximum new tokens")
    parser.add_argument("--dspark", type=Path, help="Official VL-only DSpark safetensors for text and images")
    parser.add_argument("--spec", type=int, choices=range(2, 9), help="Maximum verification rows with DSpark")
    parser.add_argument("--system", default="")
    parser.add_argument("--image", dest="media", metavar="FILE", type=lambda s: ("image", Path(s)),
                        action="append", help="Image to prepend to each prompt")
    parser.add_argument("--audio", dest="media", metavar="FILE", type=lambda s: ("audio", Path(s)),
                        action="append", help="PCM WAV, up to 30 seconds per clip")
    parser.add_argument("--vision-model", type=Path, help="Default: vision/MiniCPM-o-5_5-vision-F16.gguf next to model")
    parser.add_argument("--audio-model", type=Path, help="Default: audio/MiniCPM-o-5_5-audio-F16.gguf next to model")
    parser.add_argument("--max-slices", type=int, default=9, choices=range(1, 10),
                        help="Maximum number of detail crops. 1 uses just the overview.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prompt", action="append", help="Repeat for independent requests on the same engine")
    action.add_argument("--write-config", type=Path, help="New directory for a Strata server config")
    opt = parser.parse_args()
    exe = shutil.which(opt.engine)
    if not exe:
        parser.error(f"Cannot find {opt.engine}. Pass --engine with the path to the SYCL build.")
    args = [str(Path(exe).resolve()), "--model", str(opt.model.resolve()), "--ctx", str(opt.ctx), "--chunk", str(opt.chunk)]
    if opt.spec is not None and opt.dspark is None:
        parser.error("--spec requires --dspark")
    if opt.dspark is not None:
        args.extend(["--dspark", str(opt.dspark.resolve(strict=True))])
        if opt.spec is not None:
            args.extend(["--spec", str(opt.spec)])
    source = check_file(opt.model)
    if opt.write_config:
        if opt.media:
            parser.error("Pass media to --prompt or the HTTP service. Use encoder paths with --write-config.")
        for flag, path in (("--vision", opt.vision_model), ("--audio", opt.audio_model)):
            if path:
                args.extend([flag, str(path.resolve(strict=True))])
        write_config(opt.write_config, args)
        return 0
    tok = Tokenizer.from_gguf(opt.model)
    prefix = []
    pictures = []
    sounds = []
    order = []
    if opt.media:
        import minicpmo_media as mm
        filters = None
        for kind, path in opt.media:
            if kind == "image":
                if not pictures:
                    vision = opt.vision_model or opt.model.parent / "vision/MiniCPM-o-5_5-vision-F16.gguf"
                    args.extend(["--vision", str(vision)])
                parts = mm.image_blocks(path, opt.max_slices)
                prefix.append(mm.image_text(len(pictures), *parts))
                pictures.append(parts)
                order.extend(parts[0])
            else:
                if filters is None:
                    audio = opt.audio_model or opt.model.parent / "audio/MiniCPM-o-5_5-audio-F16.gguf"
                    args.extend(["--audio", str(audio)])
                    filters = mm.mel_filters(audio)
                block = mm.speech(mm.read_pcm(path), filters)
                sounds.append(block)
                order.append(block)
                prefix.append(block.placeholder())
    with tempfile.TemporaryDirectory(prefix="minicpmo-") as folder:
        path = Path(folder) / "chat_template.jinja"
        path.write_text(source, encoding="utf-8")
        template = ChatTemplate(path)
        with subprocess.Popen([*args, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8", bufsize=1) as engine:
            if not engine.stdout.readline().startswith("READY "):
                raise RuntimeError("Engine did not become ready")
            try:
                for prompt in opt.prompt:
                    ids = render(template, tok, prompt, opt.system, prefix)
                    media = None
                    if prefix:
                        media = Path(folder) / "input.mco"
                        mm.save(media, ids, pictures, sounds, order)
                    tokens = reply(engine, ids, opt.n, media)
                    if tokens and tokens[-1] in (248044, 248046, 248101):
                        tokens.pop()
                    print(tok.decode(tokens), flush=True)
            finally:
                if engine.poll() is None:
                    engine.stdin.write("QUIT\n")
                    engine.stdin.flush()
        if engine.returncode:
            raise RuntimeError(f"Engine exited with status {engine.returncode}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"MiniCPM-o: {exc}")
