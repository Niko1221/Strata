"""Normal-engine GPU regression for Muse-Glimmer IQ4_XS via strata-muse --serve.

Run with MUSE_MODEL and MUSE_BIN as for muse_parity.sh, using the terminal Python.
No HTTP server or tool execution. --max-context 8192 --chunk 256 makes the normal
engine's direct sliding-window ring hold sw_win + chunk - 1 = 2303 cells, exercising
safe and evicted prefix rewinds at the adjacent 4097/4096 cached-prefix boundary.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "terminal"), str(ROOT / "terminal/tools")]
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer
from gguf_reader import GGUFFile


def tool_prompt(model, tok):
    messages = [
        {"role": "system", "content": "You are a coding assistant with tools. You cannot run commands yourself; always use the provided tools."},
        {"role": "user", "content": "List the files in /tmp using the tool."},
    ]
    tool = {"name": "list_directory", "description": "List the entries of a directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                           "required": ["path"], "additionalProperties": False}}
    with tempfile.TemporaryDirectory() as tmp:
        template = Path(tmp) / "chat_template.jinja"
        template.write_text(GGUFFile(model).metadata["tokenizer.chat_template"], encoding="utf-8")
        text = ChatTemplate(template).render(messages, [{"type": "function", "function": tool}],
                                             reasoning_effort="low")
    return tok.encode(text, parse_special=True)


def generate(proc, ids, n, ignore_eos=False, cache_prompt=True):
    flags = "temperature=0"
    if ignore_eos:
        flags += " ignore_eos=1"
    if not cache_prompt:
        flags += " cache_prompt=0"
    proc.stdin.write(f"GEN {n} {flags} " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    progress, output = [], []
    resumed = 0
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "RESUME" and len(fields) >= 2:
            resumed = int(fields[1])
        elif fields[0] == "PP" and len(fields) >= 3:
            progress.append(int(fields[1]))
        elif fields[0] == "T" and len(fields) >= 2:
            output.append(int(fields[1]))
        elif fields[0] == "DONE" and len(fields) >= 9:
            made = int(fields[1])
            prompt_tokens = int(fields[2])
            finish = fields[5]
            cached = int(fields[8])
            if prompt_tokens != len(ids):
                raise RuntimeError(f"prompt_tokens mismatch: {prompt_tokens} != {len(ids)}: {line}")
            if made != len(output):
                raise RuntimeError(f"made mismatch: {made} != {len(output)}: {line}")
            if finish == "length" and len(output) > n:
                raise RuntimeError(f"length finish exceeded requested max_new ({len(output)} > {n}): {line}")
            if finish == "length" and not ignore_eos and len(output) != n:
                raise RuntimeError(f"length finish with {len(output)} != {n}: {line}")
            if finish not in ("stop", "length"):
                raise RuntimeError(f"unexpected finish reason: {line}")
            if not progress or progress[-1] != len(ids):
                raise RuntimeError(f"incomplete PP progress ({progress}) for {len(ids)} tokens")
            return progress[0], output, (cached or resumed), finish
        else:
            raise RuntimeError(line)
    raise RuntimeError("engine exited before DONE")


def main():
    model = Path(os.environ["MUSE_MODEL"])
    exe = Path(os.environ.get("MUSE_BIN", ROOT / "build-muse-cuda")) / "strata-muse"
    tok = Tokenizer.from_gguf(model)
    prompt = tool_prompt(model, tok)
    assert len(prompt) == 639 and prompt[0] == 200000, f"unexpected template/pack ({len(prompt)} tokens)"
    cmd = [str(exe), "--serve", "--model", str(model), "--max-context", "8192", "--kv", "q8_0", "--chunk", "256"]
    env = dict(os.environ)
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        ready = proc.stdout.readline()
        while ready.startswith("INFO "):
            ready = proc.stdout.readline()
        if not ready.startswith("READY "):
            raise RuntimeError(f"engine did not become ready: {ready!r}")
        _, reply, _, finish = generate(proc, prompt, 128, ignore_eos=False)
        text = tok.decode(reply).split("<|eot|>", 1)[0]
        assert text.endswith(' to=list_directory<|message|><atem:function_calls>\n'
                             '<atem:invoke name="list_directory">\n'
                             '<atem:parameter name="path">/tmp</atem:parameter>\n'
                             '</atem:invoke>\n</atem:function_calls>'), (
            f"missing or incorrect list_directory call (finish={finish}): {text!r}"
        )
        print(f"ok: llama.cpp tool name, argument and channel (finish={finish})", flush=True)

        # Normal muse keeps sw_win + chunk - 1 = 2048 + 256 - 1 = 2303 cells.
        # After 4352 prompt tokens and one output, oldest surviving row is 2050.
        # Earliest required row is max(0, cached + 1 - 2048):
        #   cached=4097 -> row 2050 (surviving, reuse)
        #   cached=4096 -> row 2049 (evicted, rebuild)
        prefix = (prompt * 7)[:4352]
        generate(proc, prefix, 1)
        alt_safe = prefix[:4097] + [prefix[4097] ^ 1]
        _, safe_rew, safe_cached, _ = generate(proc, alt_safe, 1)
        assert safe_cached == 4097, f"expected exact reuse of 4097 tokens, got cached={safe_cached}"
        alt_evicted = prefix[:4096] + [prefix[4096] ^ 1]
        _, ev_rew, ev_cached, _ = generate(proc, alt_evicted, 1)
        assert ev_cached == 0, f"expected evicted rewind rebuild (cached=0), got cached={ev_cached}"
        # Fresh uncached reference for alt_safe using cache_prompt=0 directly.
        _, safe_fresh, fresh_cached, _ = generate(proc, alt_safe, 1, cache_prompt=False)
        assert fresh_cached == 0, f"expected fresh uncached run (cached=0), got cached={fresh_cached}"
        assert safe_rew == safe_fresh, f"safe rewind tokens diverged: {safe_rew} != {safe_fresh}"
        assert len(ev_rew) >= 1
        print("ok: normal-ring boundary 4097 reused and matched fresh; 4096 rebuilt", flush=True)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("engine did not exit cleanly")


if __name__ == "__main__":
    main()
