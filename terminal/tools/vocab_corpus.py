"""Assemble a broad English + code + agent-tool-call corpus for the draft vocabulary.

    python terminal/tools/vocab_corpus.py OUTDIR [--repo DIR] [--turns turns.jsonl] [--small]
    python terminal/tools/draft_vocab.py --gguf <model shard 1> --base terminal/data/draft_vocab_en.bin \
        --corpus OUTDIR/corpus/*.txt --coverage 1.0 --out terminal/data/draft_vocab_en_code.bin

LEADS.md Part X X17: the method of KhaledElzarw (strata-qwen3.8-flash b81206d6b9, MIT; the script is a port of their
sm86/lab/vocab_corpus.py with the repository root, the recorded turns and the size caps made arguments).  Their 55,034-id list,
terminal/data/draft_vocab_en_code.bin, was built this way from a 26 MB corpus: the 106,299-id list they shipped was 62% Han,
kana and hangul and 3.0% of the tokens of held-out agent turns were outside it, 0.22% with the new list; on their RTX 3060
(IQ3_XXS) decode 1.052 [1.033-1.071] and draft acceptance 0.72 -> 0.75.  Our own list, terminal/data/draft_vocab_en.bin, is
English-only (40.5K ids).  No number of ours exists for either list on a v0.2.23 MTP run (spec 440).

Sources: the repository's tracked source and docs, Python's standard library, unified diffs from git history, synthetic agent tool
calls (Hermes-style and Anthropic-style JSON) built from real repository paths and lines, and, with --turns, recorded agent turns
(a jsonl of rows with reasoning / content / text / tool_calls; the first half goes into the corpus, the second half is held out
in OUTDIR/turns_heldout.txt to test coverage).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import subprocess
import sys
import sysconfig

GROUPS = {
    "repo_cpp.txt": ([".cpp", ".h", ".hpp", ".cu", ".cuh", ".inl", ".c"], 6_000_000),
    "repo_py.txt": ([".py"], 5_000_000),
    "repo_docs.txt": ([".md", ".txt"], 3_000_000),
    "repo_cfg.txt": ([".json", ".toml", ".yml", ".yaml", ".cmake", ".sh", ".ps1", ".bat", ".nix"], 1_500_000),
    "repo_web.txt": ([".js", ".ts", ".tsx", ".html", ".css", ".mjs"], 2_500_000),
}
CMDS = ["git status", "git diff --stat", "python -m pytest -q", "ls -la", "npm test", "cargo build", "make -j8", "pip install -e .",
        "grep -rn \"TODO\" src", "python -m pytest -q tests/test_{}.py", "cat {}", "sed -n '1,80p' {}", "git log --oneline -5", "node {}",
        "python {}", "rg -n \"def \" {}", "cmake --build build --config Release", "go test ./...", "uv run pytest -x", "npx tsc --noEmit"]
FILLER = ["Let me check the failing test first.", "I'll read the file and then fix the bug.", "The tests pass now.",
          "Now I need to update the function to handle the edge case.", "Let me run the tests again.",
          "Done. All tests pass.", "I'll start by looking at the current implementation.",
          "Wait, that's not right. Let me re-read the specification.", "Hmm, the error says the key is missing."]


def read(p: pathlib.Path, cap: int = 200_000) -> str:
    try:
        return p.read_text(encoding="utf-8")[:cap]
    except (UnicodeDecodeError, OSError):
        return ""


def ascii_mostly(t: str) -> bool:
    return bool(t) and sum(1 for c in t if ord(c) < 128) / len(t) > 0.97


def tool_call_lines(rng: random.Random, paths_pool: list[str], lines_pool: list[str], n: int) -> list[str]:
    """`n` synthetic agent tool calls (Hermes-style <tool_call> JSON and Anthropic-style tool_use inputs), with the odd sentence of prose."""
    buf: list[str] = []
    for _ in range(n):
        p = rng.choice(paths_pool)
        full = rng.choice(["/home/user/project/", "/workspace/", "C:\\\\work\\\\project\\\\", "./", "/tmp/task/"]) + p
        a, b = rng.choice(lines_pool), rng.choice(lines_pool)
        kind = rng.randrange(8)
        if kind == 0:
            o = {"name": "Read", "input": {"file_path": full, "offset": rng.randrange(1, 400), "limit": rng.choice([50, 100, 200, 2000])}}
        elif kind == 1:
            o = {"name": "Edit", "input": {"file_path": full, "old_string": a, "new_string": b, "replace_all": False}}
        elif kind == 2:
            o = {"name": "Bash", "input": {"command": rng.choice(CMDS).format(p), "description": "Run the tests", "timeout": 120000}}
        elif kind == 3:
            o = {"name": "Grep", "input": {"pattern": a.strip().split("(")[0][:30], "path": full, "output_mode": "content", "-n": True}}
        elif kind == 4:
            o = {"name": "Write", "input": {"file_path": full, "content": a + "\n" + b + "\n"}}
        elif kind == 5:
            o = {"name": "terminal", "arguments": {"command": rng.choice(CMDS).format(p), "timeout": 60}}
        elif kind == 6:
            o = {"name": "patch", "arguments": {"path": p, "old_string": a, "new_string": b}}
        else:
            o = {"name": "read_file", "arguments": {"path": p, "offset": 1, "limit": 200}}
        s = json.dumps(o)
        buf.append(f"<tool_call>\n{s}\n</tool_call>" if "arguments" in o else s)
        if rng.random() < 0.3:
            buf.append(rng.choice(FILLER))
    return buf


def turn_text(r: dict) -> str:
    parts = []
    for k in ("reasoning", "content", "text"):
        v = r.get(k)
        if isinstance(v, str):
            parts.append(v)
    for tc in r.get("tool_calls") or []:
        parts.append(json.dumps(tc) if not isinstance(tc, str) else tc)
    return "\n".join(parts)


def build(repo: pathlib.Path, outdir: pathlib.Path, turns: pathlib.Path | None = None, scale: float = 1.0, verbose: bool = True) -> list[str]:
    """Write the corpus files into outdir/corpus and return their names.  `scale` multiplies every size cap (tests use a small one)."""
    out = outdir / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    names: list[str] = []

    def put(name: str, text: str) -> None:
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        names.append(name)
        if verbose:
            print(f"{name}: {len(text) / 1e6:.2f} MB", flush=True)

    files = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True, encoding="utf-8").stdout.split("\n")
    by_ext: dict[str, list[str]] = {}
    for f in files:
        if not f or "third_party/" in f or "/runs/" in f or f.endswith(".min.js"):
            continue
        by_ext.setdefault(pathlib.PurePosixPath(f).suffix.lower(), []).append(f)
    lines_pool: list[str] = []
    paths_pool: list[str] = []
    for name, (exts, cap) in GROUPS.items():
        fs = [f for e in exts for f in by_ext.get(e, [])]
        rng.shuffle(fs)
        buf, n = [], 0
        for f in fs:
            t = read(repo / f)
            if not ascii_mostly(t):
                continue
            buf.append(t)
            n += len(t)
            paths_pool.append(f)
            ls = [ln for ln in t.split("\n") if 12 < len(ln) < 140]
            lines_pool.extend(rng.sample(ls, min(len(ls), 6)))
            if n >= cap * scale:
                break
        put(name, "\n".join(buf))

    std = pathlib.Path(sysconfig.get_paths()["stdlib"])
    fs = sorted(std.glob("*.py")) + sorted(p for p in std.glob("*/*.py") if "test" not in p.parts and "site-packages" not in p.parts)
    rng.shuffle(fs)
    buf, n = [], 0
    for p in fs:
        t = read(p)
        if ascii_mostly(t):
            buf.append(t)
            n += len(t)
        if n >= 5_000_000 * scale:
            break
    put("py_stdlib.txt", "\n".join(buf))

    d = subprocess.run(["git", "-C", str(repo), "log", "-p", "-120", "--no-color"], capture_output=True, text=True,
                       encoding="utf-8", errors="ignore").stdout
    put("git_diffs.txt", "\n".join(ln for ln in d.split("\n") if not ln.startswith(("Author:", "Date:", "commit ")))[:int(3_000_000 * scale)])

    if paths_pool and lines_pool:
        put("tool_calls.txt", "\n".join(tool_call_lines(rng, paths_pool, lines_pool, max(1, int(9000 * scale)))))

    if turns is not None:
        rows = [json.loads(ln) for ln in open(turns, encoding="utf-8") if ln.strip()]
        texts = [turn_text(r) for r in rows]
        half = len(texts) // 2
        put("turns_train.txt", "\n".join(texts[:half]))
        (outdir / "turns_heldout.txt").write_text("\n".join(texts[half:]), encoding="utf-8", newline="\n")
        if verbose:
            print("held-out chars:", sum(len(t) for t in texts[half:]))
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir", type=pathlib.Path)
    ap.add_argument("--repo", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--turns", type=pathlib.Path, default=None, help="recorded agent turns (jsonl); the second half is held out")
    ap.add_argument("--small", action="store_true", help="a 1/50 size corpus (a smoke test)")
    a = ap.parse_args(argv)
    build(a.repo, a.outdir, a.turns, scale=0.02 if a.small else 1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
