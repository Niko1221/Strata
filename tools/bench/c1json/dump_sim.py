#!/usr/bin/env python3
"""dump_sim.py RESULT.json PROMPT_DIR TOKENIZER TEMPLATE OUT.txt -> two lines per prompt (a '#id' line, prompt ids, greedy output ids) for q4_draft_sim."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c1json_run import Renderer  # noqa: E402

res, pdir, tok, tmpl, out = sys.argv[1:6]
R = Renderer(tok, tmpl)
seen = set()
with open(out, "w") as f:
    for r in json.load(open(res))["runs"]:
        if "error" in r or r["id"] in seen:
            continue
        seen.add(r["id"])
        p = json.load(open(os.path.join(pdir, r["id"] + ".json"), encoding="utf-8"))
        f.write("#%s\n%s\n%s\n" % (r["id"], ",".join(map(str, R.ids(p))), ",".join(map(str, r["ids"]))))
print("wrote", out, len(seen))
