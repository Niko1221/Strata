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


def configure(parser):
    parser.add_argument("mode", choices=["chat", "serve"], help="interactive chat or JSON Lines on stdin/stdout")
    muse.configure_target(parser, required=False)
    for flag in ("engine", "gpus", "nvme-dir"):
        key = flag.replace("-", "_").upper()
        parser.add_argument("--" + flag, default=os.getenv("STRATA_MUSE_" + key))
    muse.configure_julietta(parser)
    parser.add_argument("--ram-budget-mib", type=int)
    parser.add_argument("--vram-budget-mib", type=int)
    parser.add_argument("--vram-only", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=128)
    return parser


def cards(engine, selector):
    result = subprocess.run([str(engine), "--list-devices"], capture_output=True, text=True,
                            check=True, timeout=45, errors="replace")
    visible = {}
    for line in (result.stdout + result.stderr).splitlines():
        match = re.fullmatch(r"device (\d+): (.+) \(sm_\d+\) PCI ([\da-fA-F:.]+)", line.strip())
        if match:
            ordinal, name, bus = match.groups()
            visible[ordinal] = dict(cuda=int(ordinal), name=name, bus=bus.lower())
    if not visible:
        raise ValueError("PCI-aware CUDA engine required")
    selected = []
    for token in (selector or ",".join(list(visible)[:2])).lower().split(","):
        key = re.sub(r"^0000(?=[\da-f]{4}:)", "", token.strip())
        matches = [v for k, v in visible.items() if k == key or v["bus"] == key]
        if len(matches) != 1 or matches[0] in selected:
            raise ValueError("Invalid or duplicate GPU")
        selected.append(matches[0])
    if not 1 <= len(selected) <= 2:
        raise ValueError("Select one or two GPUs")
    return selected


def prompt_ids(tokenizer, template, messages, limit):
    if not isinstance(messages, list) or not messages or len(messages) > 512:
        raise ValueError("Invalid history")
    normalized = []
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant", "system"):
            raise ValueError("Text turns only")
        text = item.get("content")
        if not isinstance(text, str) or len(text) > 65536:
            raise ValueError("Text turns only")
        normalized.append(dict(role=item["role"], content=text.replace("<|", "<\u200b|")))
    if normalized[-1]["role"] != "user" or sum(len(m["content"]) for m in normalized) > 100000:
        raise ValueError("Invalid last turn or history too long")
    bos = "<|begin_of_text|>"
    text = template.render(bos_token=bos, messages=normalized, reasoning_effort="low", add_generation_prompt=True)
    if not text.endswith("<|start|>assistant"):
        raise ValueError("Expected the Muse chat template")
    ids = tokenizer.encode(text + " to=user<|message|>", parse_special=True)
    bos_id = tokenizer.special_tokens[bos]
    if not ids or ids[0] != bos_id or ids.count(bos_id) != 1:
        raise ValueError("Invalid Muse beginning of text")
    if len(ids) + limit > 8224:
        raise ValueError("History exceeds the 8224-token context. Start a new conversation.")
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
    controls = {value for key, value in tokenizer.special_tokens.items() if key.startswith("<|")}
    for line in proc.stdout:
        parts = line.split()
        if not parts or parts[0] == "PP":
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
            pp, tg = map(float, parts[3:5])
            if not all(math.isfinite(t) and t >= 0 for t in (pp, tg)):
                raise RuntimeError("Invalid Muse timing")
            tail = decoder.decode(b"", final=True)
            if tail:
                send(dict(type="delta", text=tail))
            return dict(type="done", tokensIn=len(ids), tokensOut=count, reason="stop" if ended else parts[5],
                        durationMs=round((time.monotonic() - started)*1000),
                        prefillTps=round(1000*len(ids)/pp, 3) if pp else 0,
                        tps=round(1000*(count-1)/tg, 3) if tg and count > 1 else 0)
        elif parts[0] == "ERR":
            raise RuntimeError("Muse generation failed")
        else:
            raise RuntimeError("Unexpected Muse response")
    raise RuntimeError("Muse engine exited")


def engine_command(args, engine, model, selected):
    cmd = [str(engine), "--model", str(model), "--serve", "--ctx", "8224", "--gpus",
           ",".join(c["bus"] for c in selected)]
    if args.vram_only or os.getenv("STRATA_MUSE_VRAM_ONLY") == "1":
        cmd.append("--vram-only")
    else:
        cmd.extend(["--ram-budget-mib", str(12288 if args.ram_budget_mib is None else args.ram_budget_mib)])
        if args.nvme_dir:
            cmd.extend(["--nvme-dir", args.nvme_dir])
    index = muse.qsa_value(args, model)
    if index is not None:
        cmd.extend(["--qsa-index", index])
    for flag in ("vram_budget_mib", "julietta_layer0", "julietta_draft", "julietta_engram"):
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
    machine = args.mode == "serve"
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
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
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            encoding="utf-8", bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not proc.stdout.readline().startswith("READY "):
            raise RuntimeError("Muse did not become ready")
        turns = 0
        history = []
        last = None

        def status(kind):
            return dict(type=kind, pid=proc.pid, cards=sensors(selected), turns=turns, last=last)

        output(status("ready"))
        if not machine:
            print("Muse-Glimmer  /status  /new  /quit", flush=True)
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
                ids = prompt_ids(tokenizer, template, messages, args.max_tokens)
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
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(run(configure(argparse.ArgumentParser()).parse_args()))
