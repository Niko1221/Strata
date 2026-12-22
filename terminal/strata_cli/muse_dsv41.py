"""Local DeepSeek-V4.1 Flash packs selected through Muse MoE. No downloads or weight conversion."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from threading import Timer

if __package__:
    from . import muse_io_guard
    from strata_control.childenv import quiet_crash_env
else:
    # Installed GUI workers run under -I, with neither local directory on sys.path.
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    try:
        import muse_io_guard
        from strata_control.childenv import quiet_crash_env
    finally:
        del sys.path[:2]


def worker_environment(env=None):
    return quiet_crash_env(dict(os.environ if env is None else env))


PRESET = "dsv41-1214"
CONTEXT = 8224
BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
_SHARD = re.compile(r"^(?:deepseek[-_. ]?v?4[._]?1[-_. ]?flash[-_. ]?1214|dsv41[-_. ]?(?:1214|trunk|engram(?:[-_. ]?main)?|mtp))(?:[-_. ].*)?\.gguf$", re.I)
_GEOMETRY = {"vocab_size": "129280", "hidden_size": "5120", "num_hidden_layers": "40",
             "n_routed_experts": "384", "num_experts_per_tok": "6", "eos_token_id": "1",
             "format": "gguf"}


def pack_files(pack):
    """Mirror ds4_model.cu. It opens even files not referenced by a tensor."""
    descriptor = pack / "ds4.txt"
    if descriptor.stat().st_size > 131072:
        raise ValueError("Invalid DeepSeek pack descriptor")
    data = dict(line.split(" ", 1) for line in descriptor.read_text(encoding="utf-8").splitlines() if " " in line)
    if any(data.get(k) != v for k, v in _GEOMETRY.items()) or not data.get("model_dir"):
        raise ValueError("Expected DeepSeek-V4.1 Flash GGUF geometry in ds4.txt")
    root = Path(data["model_dir"])
    files = []
    with (pack / "tensors.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("t "):
                break
            if not line.strip():
                continue
            parts = line.split()
            if (len(parts) != 3 or parts[:2] != ["file", str(len(files))]
                    or Path(parts[2]).is_absolute() or len(files) >= 4096):
                raise ValueError("Invalid DeepSeek file table in tensors.txt")
            files.append(root / parts[2])
    if not files:
        raise ValueError("DeepSeek tensors.txt has no file table")
    return files


def resolve_pack(path, *, required=False):
    """Never substitute another quantization for a selected shard, even if both packs sit beside it."""
    shard = bool(_SHARD.fullmatch(path.name))
    if path.name.lower() == "ds4.txt":
        return path.resolve(strict=True).parent
    if not shard and not path.is_dir() and not required:
        return None
    path = path.expanduser().resolve(strict=True)
    if path.is_dir() and (path / "ds4.txt").is_file():
        return path
    if not shard and not path.is_dir():
        raise ValueError("Select a DeepSeek-V4.1 Flash pack directory, ds4.txt or 1214 GGUF shard")
    roots = [path.parent, path.parent.parent] if shard else [path, path.parent]
    found = []
    seen_dirs = set()
    for root in roots:
        if not root.is_dir() or root in seen_dirs:
            continue
        seen_dirs.add(root)
        for candidate in root.iterdir():
            if not candidate.name.lower().startswith(("hakua-ds4", "maya-ds4", "strata-ds4")):
                continue
            if not (candidate / "ds4.txt").is_file():
                continue
            if shard:
                try:
                    if not any(f.resolve() == path or (f.exists() and os.path.samefile(f, path))
                               for f in pack_files(candidate)):
                        continue
                except (OSError, ValueError):
                    continue
            if candidate not in found:
                found.append(candidate)
        if found:
            break
    if len(found) > 1:
        raise ValueError("Multiple DeepSeek packs found. Select the intended ds4.txt or pack directory.")
    if not found:
        raise ValueError("No matching DeepSeek-V4.1 pack. Select an existing pack or index the complete "
                         "GGUF set explicitly with tools/dsv41/pack_gguf.py --model DIRECTORY.")
    return found[0]


def validate_options(args):
    incompatible = [name for name in ("julietta_draft", "julietta_layer0", "julietta_engram", "expert_overlay",
                                      "vram_budget_mib", "ram_budget_mib", "nvme_dir")
                    if getattr(args, name, None) is not None]
    if args.vram_only:
        incompatible.append("vram_only")
    if args.qsa_index not in (None, "off", "auto"):
        incompatible.append("qsa_index")
    if incompatible:
        flags = ", ".join("--" + key.replace("_", "-") for key in incompatible)
        raise ValueError(f"DeepSeek-V4.1 uses its own expert placement and Engram. Remove Muse options {flags}.")


def _tokenizer_config(pack):
    cfg = json.loads((pack / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
    ids = cfg.get("special_ids") if isinstance(cfg, dict) else None
    if (not isinstance(ids, dict) or cfg.get("pre") != "deepseek3"
            or ids.get("bos") != 0 or ids.get("eos") != 1):
        raise ValueError("Invalid DeepSeek tokenizer configuration")
    return cfg


def _engram_ok(file):
    with file.open("rb") as stream:
        head = stream.read(28)
    if len(head) != 28:
        return False
    tag, vocab, layers, order, heads, dim, _ = struct.unpack("<4s6i", head)
    return (tag == b"DSE1" and vocab == 129280 and layers == 2 and min(order - 1, heads, dim) > 0
            and file.stat().st_size >= 28 + 4 * vocab + 8 * layers * (order + 2 * heads * (order - 1)))


def probe(engine, pack):
    """The native host check validates expert entries and tensor ends without reading any weights."""
    weights = pack_files(pack)
    assets = [pack / "engram.bin"] + [pack / "tokenizer" / name for name in
              ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")]
    missing_assets = sum(not p.is_file() for p in assets)
    invalid = False
    if not missing_assets:
        try:
            _tokenizer_config(pack)
            invalid = not _engram_ok(assets[0]) or any(not p.stat().st_size for p in assets[1:])
        except (OSError, ValueError):
            invalid = True
    result = subprocess.run([str(engine), "--dsv41", "--pack", str(pack), "--pack-info"],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                            timeout=90, env=worker_environment(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    lines = [line.strip() for line in result.stdout.splitlines()]
    missing = max(sum(not p.is_file() for p in weights), sum(s.startswith("MISSING ") for s in lines))
    short = sum(s.startswith("SHORT ") for s in lines)
    checked = any(re.fullmatch(r"files: \d+, all present and long enough", line) for line in lines)
    if not checked and not any(s.startswith(("pack-info ", "pack-info:", "MISSING ", "SHORT ")) for s in lines):
        raise ValueError("The selected engine needs integrated DeepSeek-V4.1 --dsv41 --pack-info support")
    return dict(type="info", family="deepseek41", files=len(weights), missing=missing + missing_assets,
                short=short, invalid=invalid or (not checked and not missing and not short),
                loadable=bool(checked and result.returncode == 0 and not (missing or missing_assets or short or invalid)))


def checked_run(args, callback):
    """The DS worker does not take Muse's model mutex. Hold it in the launcher through teardown."""
    def start(args):
        engine = Path(args.engine).expanduser().resolve(strict=True)
        report = probe(engine, args.dsv41_pack)
        if not report["loadable"]:
            raise ValueError("DeepSeek pack check failed "
                             f"(missing {report['missing']}, short {report['short']}). Check model_dir, "
                             "tensors.txt, engram.bin and the pack tokenizer.")
        return callback(args, engine)
    return muse_io_guard.guarded_run(start, args, model_io=True)


def environment():
    # Match the ordinal space of the integrated --list-devices probe and the DS child.
    # DS otherwise changes the default CUDA order to PCI_BUS_ID on Windows.
    env = worker_environment()
    env.setdefault("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    return env


def command(engine, pack, selected, ctx=CONTEXT):
    ordinals = ",".join(str(card["cuda"]) for card in selected)
    return [str(engine), "--dsv41", "--pack", str(pack), "--serve", "--max-context", str(ctx),
            "--gpus", ordinals, "--vision", "off", "--dspark", "none", "--eos", "1", "--profile-readonly"]


@contextmanager
def session(engine, pack, selected, *, timeout=None, ctx=CONTEXT):
    """Keep stdin open until DONE. The DeepSeek line reader treats early EOF as cancellation."""
    proc = subprocess.Popen(command(engine, pack, selected, ctx=ctx), env=environment(), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    timer = Timer(timeout, proc.kill) if timeout else None
    if timer:
        timer.start()
    try:
        for line in proc.stdout:
            if line.startswith(("INFO ", "NOTE ")):
                continue
            if line.split() != ["READY", str(ctx), "stop"]:
                raise RuntimeError(f"Expected a single DeepSeek-V4.1 worker with {ctx} tokens of context")
            break
        else:
            raise RuntimeError("DeepSeek-V4.1 did not become ready")
        yield proc, line
    finally:
        if timer:
            timer.cancel()
        try:
            proc.stdin.close()
            proc.wait(timeout=10)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=10)
        finally:
            proc.stdout.close()


def tokenizer(pack):
    # Same pack format and BPE implementation as serve/server.py. The installed worker uses python -I.
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tools")]
    try:
        from strata_tokenizer import Tokenizer
        from serve.frontend import ChatTemplate
        directory = pack / "tokenizer"
        cfg = _tokenizer_config(pack)
        vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        types = json.loads((directory / "token_type.json").read_text(encoding="utf-8"))
        if (not isinstance(vocab, dict) or not isinstance(types, list) or len(vocab) != 129280
                or len(types) != len(vocab) or vocab.get(BOS) != 0 or vocab.get(EOS) != 1):
            raise ValueError("Invalid DeepSeek vocabulary or token types")
        tokens = [None] * len(vocab)
        for token, index in vocab.items():
            if type(index) is not int or not 0 <= index < len(tokens) or tokens[index] is not None:
                raise ValueError("Invalid DeepSeek token index")
            tokens[index] = token
        merges = (directory / "merges.txt").read_text(encoding="utf-8").split("\n")
        tok = Tokenizer(tokens, [m for m in merges if m], types, cfg["pre"], cfg["special_ids"],
                        normalizer=cfg.get("normalizer"))
        if tok.special_tokens.get(BOS) != 0 or tok.special_tokens.get(EOS) != 1:
            raise ValueError("Unexpected DeepSeek BOS/EOS mapping")
        return tok, ChatTemplate(directory / "chat_template.jinja")
    finally:
        del sys.path[:2]
