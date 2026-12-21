#!/usr/bin/env python3
"""slice_ids.py IDS_FILE OUT_DIR LEN START [START ...]: writes OUT_DIR/s<LEN>_<START>.txt, LEN ids from each START of the (comma separated) IDS_FILE: prompts that share no prefix.  Owner PC."""
import sys
from pathlib import Path

ids = open(sys.argv[1]).read().strip().split(",")
out = Path(sys.argv[2])
n = int(sys.argv[3])
for st in sys.argv[4:]:
    st = int(st)
    chunk = ids[st:st + n]
    assert len(chunk) == n, (st, len(chunk))
    (out / ("s%d_%d.txt" % (n, st))).write_text(",".join(chunk))
    print("wrote s%d_%d" % (n, st))
