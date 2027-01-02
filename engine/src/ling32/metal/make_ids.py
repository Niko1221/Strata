#!/usr/bin/env python3
"""make_ids.py TOKENIZER_JSON OUT_DIR N [N ...]: token ids of N tokens of DISTINCT natural text (the project's own markdown docs, in sorted file order, each file once) for the decode-at-context
measurements (serve_decode.py).  Writes OUT_DIR/ids_<N>.txt (comma separated).  Run on the owner PC (tokenizers package); the text is public project documentation."""
import sys
from pathlib import Path

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sizes = [int(x) for x in sys.argv[3:]]
root = Path(r"C:\w-ling32-metal")
files = sorted(p for p in root.rglob("*.md") if ".git" not in p.parts and "node_modules" not in p.parts)
ids = []
need = max(sizes)
used = 0
for p in files:
    try:
        t = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    if not t.strip():
        continue
    ids.extend(tok.encode(t + "\n\n").ids)
    used += 1
    if len(ids) >= need:
        break
print("files used:", used, "tokens:", len(ids))
if len(ids) < need:
    raise SystemExit("not enough text for %d tokens" % need)
for n in sizes:
    (out / ("ids_%d.txt" % n)).write_text(",".join(str(i) for i in ids[:n]))
    print("wrote", n)
