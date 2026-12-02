#!/usr/bin/env python3
"""req_host_bench.py - the host-side steps of one chat request, timed on a synthetic agent conversation (no engine,
no GPU): JSON parse of the request body, chat-template render, the GEN line's id join, and the common-prefix scan the
incremental prompt encoder (terminal/tools/strata_tokenizer.PromptEncoder) starts with.  It prints one line per size.
Used for the request-path timeline (TEST_LEDGER.md rows of the pipeline branch); the tokenizer itself needs a model's
vocabulary and is timed by the server's own STRATA_REQ_TIMELINE line on the box.

    python tools/pancake/req_host_bench.py [--reps 5]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from serve.frontend import ChatTemplate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    tpl = ChatTemplate(ROOT / "terminal" / "serve" / "chat_template.jinja")
    rng = random.Random(1)

    def txt(n):
        return " ".join("tok%d" % rng.randint(0, 9999) for _ in range(n))

    tools = [{"type": "function", "function": {"name": "f%d" % i, "description": txt(60), "parameters": {
        "type": "object", "properties": {"a": {"type": "string", "description": txt(20)}}, "required": ["a"]}}}
        for i in range(25)]
    for nmsg, per in ((20, 400), (60, 250), (100, 400)):
        msgs = [{"role": "system", "content": txt(2000)}]
        for i in range(nmsg):
            if i % 3 == 1:
                msgs.append({"role": "assistant", "content": txt(60), "tool_calls": [{
                    "id": "c%d" % i, "type": "function", "function": {"name": "f1", "arguments": {"a": txt(10)}}}]})
            else:
                msgs.append({"role": "user" if i % 3 == 0 else "tool", "content": txt(per)})

        def best(fn):
            out = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                r = fn()
                out.append((time.perf_counter() - t0) * 1e3)
            return min(out), sorted(out)[len(out) // 2], r

        body = json.dumps({"messages": msgs, "tools": tools})
        j_min, j_med, _ = best(lambda: json.loads(body))
        r_min, r_med, text = best(lambda: tpl.render(msgs, tools=tools, add_generation_prompt=True))
        text2 = text[:-100] + "x" * 100
        c_min, c_med, _ = best(lambda: len(os.path.commonprefix([text, text2])))
        ids = list(range(len(text) // 4))      # ~4 characters a token: only the count matters for the join
        g_min, g_med, line = best(lambda: ",".join(str(int(t)) for t in ids))
        print(f"{nmsg:3d} msgs, {len(body) / 1024:7.1f} KiB body, {len(text) / 1024:7.1f} KiB prompt (~{len(ids)} ids): "
              f"json.loads {j_med:6.2f} ms (min {j_min:.2f}), template render {r_med:7.2f} ms (min {r_min:.2f}), "
              f"commonprefix {c_med:5.2f} ms, GEN line join {g_med:5.2f} ms ({len(line) / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
