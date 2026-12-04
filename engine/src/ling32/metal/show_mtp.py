#!/usr/bin/env python3
"""show_mtp.py FILE.strata: tensor table of an MTP sidecar (name, format, shape, bytes) and its expert code histogram."""
import sys
from collections import Counter

sys.path.insert(0, "C:/w-ling32-metal/engine/tests/ling32")
from ling32_pyref import StrataV11  # noqa: E402

m = StrataV11(sys.argv[1])
print({k: v for k, v in m.manifest.items() if k not in ("trunk_tensors", "section2_tensors", "chat_template", "tokenizer_json", "config")})
for n, t in m.trunk.items():
    print(f"{n:60s} {t[chr(102)+chr(111)+chr(114)+chr(109)+chr(97)+chr(116)]:5s} {t[chr(115)+chr(104)+chr(97)+chr(112)+chr(101)]} {t[chr(98)+chr(121)+chr(116)+chr(101)+chr(115)]} off {t[chr(111)+chr(102)+chr(102)+chr(115)+chr(101)+chr(116)]} mod256 {t[chr(111)+chr(102)+chr(102)+chr(115)+chr(101)+chr(116)] % 256}")
print("sections:", [(s["off"], s["len"]) for s in m.sec])
print("experts:", len(m.experts), Counter((e[1], e[2]) for e in m.experts))
