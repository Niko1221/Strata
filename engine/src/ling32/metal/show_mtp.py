#!/usr/bin/env python3
"""show_mtp.py FILE.strata: tensor table of an MTP sidecar (name, format, shape, bytes) and its expert code histogram."""
import sys
from collections import Counter

sys.path.insert(0, "C:/w-ling32-metal/engine/tests/ling32")
from ling32_pyref import StrataV11  # noqa: E402

m = StrataV11(sys.argv[1])
print({k: v for k, v in m.manifest.items() if k not in ("trunk_tensors", "section2_tensors", "chat_template", "tokenizer_json", "config")})
for n, t in m.trunk.items():
    print(f"{n:60s} {t['format']:5s} {t['shape']} {t['bytes']}")
print("sections:", [(s["off"], s["len"]) for s in m.sec])
print("experts:", len(m.experts), Counter((e[1], e[2]) for e in m.experts))
