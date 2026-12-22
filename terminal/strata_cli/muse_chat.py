"""Resident Muse text chat. The GUI uses the same JSON Lines service as the CLI."""
import argparse
import codecs
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

if __package__:
    from . import muse_bench as muse
else:
    # The installed Host starts the chat worker in isolated Python (-I).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import muse_bench as muse
    finally:
        sys.path.pop(0)


DEFAULT_CTX = 8224
MIN_CTX = 1024
MAX_CTX = 1048576


def resolve_ctx(args):
    raw = getattr(args, "ctx", None)
    if raw is None:
        env_raw = os.getenv("STRATA_MUSE_CTX")
        if env_raw:
            try:
                raw = int(env_raw)
            except ValueError as exc:
                raise ValueError("STRATA_MUSE_CTX must be an integer") from exc
        else:
            raw = DEFAULT_CTX
    if not MIN_CTX <= raw <= MAX_CTX:
        raise ValueError(f"--ctx must be between {MIN_CTX} and {MAX_CTX}")
    return raw


def configure(parser):
    parser.add_argument("mode", choices=["chat", "serve", "info"],
                        help="interactive chat, JSON Lines, or a local DeepSeek pack check without loading weights")
    muse.configure_target(parser, required=False)
    parser.add_argument("--nvme-dir")
    for flag in ("engine", "gpus"):
        key = flag.replace("-", "_").upper()
        parser.add_argument("--" + flag, default=os.getenv("STRATA_MUSE_" + key))
    muse.configure_julietta(parser)
    parser.add_argument("--ctx", type=int, default=None, help=f"context length in tokens ({MIN_CTX}-{MAX_CTX}, default {DEFAULT_CTX})")
    parser.add_argument("--ram-budget-mib", type=int)
    parser.add_argument("--vram-budget-mib", type=int)
    parser.add_argument("--vram-only", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=128)
    return parser


cards = muse.cards


def prompt_ids(tokenizer, template, messages, limit, ctx=DEFAULT_CTX):
    deepseek = getattr(tokenizer, "pre", None) == "deepseek3"
    if not isinstance(messages, list) or not messages or len(messages) > 512:
        raise ValueError("Invalid history")
    normalized = []
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant", "system"):
            raise ValueError("Text turns only")
        text = item.get("content")
        if not isinstance(text, str) or len(text) > max(65536, ctx * 4):
            raise ValueError("Text turns only")
        if deepseek:
            text = re.sub(r"<(?=｜|/?think>)", "<\u200b", text)
        else:
            text = text.replace("<|", "<\u200b|")
        normalized.append(dict(role=item["role"], content=text))
    if normalized[-1]["role"] != "user" or sum(len(m["content"]) for m in normalized) > max(100000, ctx * 8):
        raise ValueError("Invalid last turn or history too long")
    if deepseek:
        text = template.render(normalized, thinking_mode="chat", enable_thinking=False, add_generation_prompt=True)
        if not text.startswith(muse.deepseek.BOS) or not text.endswith("<｜Assistant｜></think>"):
            raise ValueError("Expected the DeepSeek-V4.1 chat template")
        ids = tokenizer.encode(text, parse_special=True)
        if not ids or ids[0] != 0 or ids.count(0) != 1:
            raise ValueError("Invalid DeepSeek beginning of text")
        if len(ids) + limit > ctx:
            raise ValueError(f"History exceeds the {ctx}-token context. Start a new conversation.")
        return ids
    bos = "<|begin_of_text|>"
    text = template.render(bos_token=bos, messages=normalized, reasoning_effort="low", add_generation_prompt=True)
    if not text.endswith("<|start|>assistant"):
        raise ValueError("Expected the Muse chat template")
    ids = tokenizer.encode(text + " to=user<|message|>", parse_special=True)
    bos_id = tokenizer.special_tokens[bos]
    if not ids or ids[0] != bos_id or ids.count(bos_id) != 1:
        raise ValueError("Invalid Muse beginning of text")
    if len(ids) + limit > ctx:
        raise ValueError(f"History exceeds the {ctx}-token context. Start a new conversation.")
    return ids


def output(frame):
    print(json.dumps(frame, ensure_ascii=False), flush=True)


def sensors(selected):
    try:
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu,temperature.gpu",
                                       "--format=csv,noheader,nounits"], text=True, timeout=5)
        rows = {}
        for line in raw.splitlines():
            index, bus, memory, load, temp = (part.strip() for part in line.split(","))
            rows[bus.lower()[-12:]] = dict(index=index, memoryMiB=memory, utilizationPct=load, temperatureC=temp)
        return [{**card, **rows.get(card["bus"], {})} for card in selected]
    except (OSError, subprocess.SubprocessError, ValueError):
        return selected


def generate(proc, tokenizer, ids, limit, stops, send):
    started = time.monotonic()
    proc.stdin.write(f"GEN {limit} temperature=0 " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    count = 0
    ended = False
    deepseek = getattr(tokenizer, "pre", None) == "deepseek3"
    prefix = "<｜" if deepseek else "<|"
    controls = {value for key, value in tokenizer.special_tokens.items() if key.startswith(prefix)}
    for line in proc.stdout:
        parts = line.split()
        if not parts or parts[0] == "PP" or (deepseek and parts[0] in ("STAT", "NOTE", "INFO")):
            continue
        if parts[0] == "T":
            if len(parts) != 2 or not parts[1].isdecimal() or count >= limit:
                raise RuntimeError("Invalid Muse token frame")
            token = int(parts[1])
            if token >= len(tokenizer.tokens):
                raise RuntimeError("Muse token outside vocabulary")
            count += 1
            if not ended and token in controls and token not in stops and count < limit:
                proc.stdin.write("STOP\n")
                proc.stdin.flush()
            ended = ended or token in stops or token in controls
            if not ended:
                text = decoder.decode(tokenizer.token_bytes(token))
                if text:
                    send(dict(type="delta", text=text))
        elif parts[0] == "DONE":
            if (len(parts) < 6 or int(parts[1]) != count or int(parts[2]) != len(ids)
                    or parts[5] not in ("length", "stop", "cancel")
                    or (parts[5] == "length" and count != limit)
                    or (parts[5] == "stop" and count == 0)):
                raise RuntimeError("Incomplete Muse response")
            if deepseek and parts[5] == "cancel" and not ended:
                raise RuntimeError("DeepSeek generation cancelled before completion")
            reused = int(parts[8]) if deepseek and len(parts) >= 9 else 0
            if not 0 <= reused <= len(ids):
                raise RuntimeError("Invalid reused prompt count")
            pp, tg = map(float, parts[3:5])
            if not all(math.isfinite(t) and t >= 0 for t in (pp, tg)):
                raise RuntimeError("Invalid Muse timing")
            tail = decoder.decode(b"", final=True)
            if tail:
                send(dict(type="delta", text=tail))
            timed = count if deepseek else count - 1
            return dict(type="done", tokensIn=len(ids), tokensOut=count, reason="stop" if ended else parts[5],
                        durationMs=round((time.monotonic() - started)*1000),
                        prefillTps=round(1000*(len(ids)-reused)/pp, 3) if pp else 0,
                        tps=round(1000*timed/tg, 3) if tg and timed > 0 else 0)
        elif parts[0] == "ERR":
            raise RuntimeError("Muse generation failed")
        else:
            raise RuntimeError("Unexpected Muse response")
    raise RuntimeError("Muse engine exited")


def engine_command(args, engine, model, selected):
    ctx = resolve_ctx(args)
    cmd = [str(engine), "--model", str(model), "--serve", "--ctx", str(ctx), "--gpus",
           ",".join(c["bus"] for c in selected)]
    if args.vram_only or os.getenv("STRATA_MUSE_VRAM_ONLY") == "1":
        cmd.append("--vram-only")
    else:
        cmd.extend(["--ram-budget-mib", str(12288 if args.ram_budget_mib is None else args.ram_budget_mib)])
        nvme = args.nvme_dir or os.getenv("STRATA_MUSE_NVME_DIR")
        if nvme:
            cmd.extend(["--nvme-dir", nvme])
    index = muse.qsa_value(args, model)
    if index is not None:
        cmd.extend(["--qsa-index", index])
    for flag in ("vram_budget_mib", "julietta_layer0", "julietta_draft", "julietta_engram", "engram_corr", "dsv41_shard3", "expert_overlay"):
        value = getattr(args, flag, None)
        if value is not None:
            cmd.extend(["--" + flag.replace("_", "-"), str(value)])
    return cmd


def run(args):
    if __package__:
        from .muse_io_guard import guarded_run
    else:
        # The installed GUI invokes this script with isolated Python (-I).
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from muse_io_guard import guarded_run
        finally:
            sys.path.pop(0)
    return guarded_run(_run, args)


def _run(args):
    muse.prepare_target(args, chat=True)
    if not args.engine or not 1 <= args.max_tokens <= 1024:
        raise ValueError("Provide --engine and 1–1024 output tokens")
    if args.julietta_draft is not None:
        args.julietta_draft = muse.validate_julietta_draft(args)
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.mode == "info":
        if not args.dsv41_pack:
            raise ValueError("Muse info needs a DeepSeek-V4.1 Flash pack or indexed 1214 shard")
        output(muse.deepseek.probe(Path(args.engine).expanduser().resolve(strict=True), args.dsv41_pack))
        return 0
    if args.dsv41_pack:
        return muse.deepseek.checked_run(args, _deepseek_chat)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    model = Path(args.model_path).resolve(strict=True)
    engine = Path(args.engine).resolve(strict=True)
    header = GGUFFile(model)
    muse.check_experts(args, model, header)
    meta = header.metadata
    selected = cards(engine, args.gpus)
    template = ImmutableSandboxedEnvironment().from_string(
        re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", meta["tokenizer.chat_template"]))
    tokenizer = Tokenizer.from_gguf(model)
    if tokenizer.special_tokens.get("<|begin_of_text|>") != meta["tokenizer.ggml.bos_token_id"]:
        raise ValueError("Unexpected Muse BOS mapping")
    stops = {meta.get("tokenizer.ggml." + name + "_token_id") for name in ("eos", "eot")}
    cmd = engine_command(args, engine, model, selected)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=muse.deepseek.worker_environment(),
                            encoding="utf-8", bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not proc.stdout.readline().startswith("READY "):
            raise RuntimeError("Muse did not become ready")
        return _interact(args, proc, selected, tokenizer, template, stops)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)


def _deepseek_chat(args, engine):
    ctx = resolve_ctx(args)
    tokenizer, template = muse.deepseek.tokenizer(args.dsv41_pack)
    # Validate the template before starting a model or asking CUDA for the device list.
    prompt_ids(tokenizer, template, [dict(role="user", content="Hi")], args.max_tokens, ctx=ctx)
    selected = cards(engine, args.gpus, env=muse.deepseek.environment())
    with muse.deepseek.session(engine, args.dsv41_pack, selected, ctx=ctx) as (proc, _):
        return _interact(args, proc, selected, tokenizer, template, {1})


def _interact(args, proc, selected, tokenizer, template, stops):
    ctx = resolve_ctx(args)
    machine = args.mode == "serve"
    turns = 0
    history = []
    last = None

    def status(kind):
        return dict(type=kind, pid=proc.pid, cards=sensors(selected), turns=turns, last=last, ctx=ctx)

    output(status("ready"))
    if not machine:
        name = "DeepSeek-V4.1 Flash" if args.dsv41_pack else "Muse-Glimmer"
        print(name + "  /status  /new  /quit", flush=True)
    for line in sys.stdin:
        if proc.poll() is not None:
            raise RuntimeError("Muse engine exited")
        try:
            request = json.loads(line) if machine else {"message": line.strip()}
            if not isinstance(request, dict):
                raise ValueError("Expected an object")
            action = request.get("action", "chat") if machine else line.strip()
            if action == ("quit" if machine else "/quit"):
                break
            if action == ("status" if machine else "/status"):
                output(status("status"))
                continue
            if not machine and action == "/new":
                history.clear()
                continue
            if machine and action != "chat":
                raise ValueError("Unknown action")
            messages = request.get("messages") if machine else history + [dict(role="user", content=line.strip())]
            ids = prompt_ids(tokenizer, template, messages, args.max_tokens, ctx=ctx)
        except (TypeError, ValueError) as exc:
            output(dict(type="error", message=str(exc)))
            continue
        chunks = []

        def send(frame):
            chunks.append(frame["text"])
            if machine:
                output(frame)
            else:
                print(frame["text"], end="", flush=True)

        last = generate(proc, tokenizer, ids, args.max_tokens, stops, send)
        turns += 1
        if machine:
            output({**last, "turns": turns, "pid": proc.pid})
        else:
            print(flush=True)
            history = messages + [dict(role="assistant", content="".join(chunks))]
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run(configure(argparse.ArgumentParser()).parse_args()))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Muse: {exc}", file=sys.stderr)
        raise SystemExit(1)
