"""GPU regression for Muse-Glimmer-1.5-30B-Uncensored IQ4_XS.

Run with MUSE_MODEL and MUSE_BIN as for muse_parity.sh, using the terminal Python.
No HTTP server or tool execution. The expected call is from llama.cpp af0cdb0a1,
not strata-muse-ref: both Strata executables share the position encoding code.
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


def generate(proc, ids, n):
    proc.stdin.write(f"GEN {n} temperature=0 ignore_eos=1 " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    progress, output = [], []
    for line in proc.stdout:
        fields = line.split()
        if fields[0] == "PP":
            progress.append(int(fields[1]))
        elif fields[0] == "T":
            output.append(int(fields[1]))
        elif fields[0] == "DONE" and fields[5] == "length" and len(output) == n and progress[-1] == len(ids):
            return progress[0], output
        else:
            raise RuntimeError(line)
    raise RuntimeError("engine exited before DONE")


def main():
    model = Path(os.environ["MUSE_MODEL"])
    bin_dir = Path(os.environ.get("MUSE_BIN", ROOT / "engine/build"))
    exe = bin_dir / ("strata-glimmer.exe" if os.name == "nt" else "strata-glimmer")
    tok = Tokenizer.from_gguf(model)
    prompt = tool_prompt(model, tok)
    assert len(prompt) == 639 and prompt[0] == 200000, f"unexpected template/pack ({len(prompt)} tokens)"
    cmd = [exe, "--serve", "--model", model, "--max-context", "4096", "--kv", "q8", "--chunk", "256"]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if not proc.stdout.readline().startswith("READY "):
            raise RuntimeError("engine did not become ready")
        _, reply = generate(proc, prompt, 128)
        text = tok.decode(reply).split("<|eot|>", 1)[0]
        assert text.endswith(' to=list_directory<|message|><atem:function_calls>\n'
                             '<atem:invoke name="list_directory">\n'
                             '<atem:parameter name="path">/tmp</atem:parameter>\n'
                             '</atem:invoke>\n</atem:function_calls>'), f"missing or incorrect list_directory call: {text!r}"
        print("ok: llama.cpp tool name, argument and channel", flush=True)

        # 2561 cached rows in a 2048+255 ring: oldest surviving row is 258.
        # A query at 2305 needs row 258, while 2304 needs the evicted 257.
        # A safe rewind must not reset the eviction boundary for the next one.
        prefix = (prompt * 5)[:2560]
        generate(proc, prefix, 1)
        for pos, expected_first in [(2305, 2306), (2304, 256)]:
            first, _ = generate(proc, prefix[:pos] + [prefix[pos] ^ 1], 1)
            assert first == expected_first, f"rewind to {pos}: first PP {first}, expected {expected_first}"
        print("ok: safe rewind reused, stale rewind rebuilt")
        proc.stdin.write("QUIT\n")
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("engine did not exit cleanly")


if __name__ == "__main__":
    main()
