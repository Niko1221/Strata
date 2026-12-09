#!/usr/bin/env python3
"""golden_ids.py GOLDEN_DIR OUT_DIR NAME [NAME ...]: writes OUT_DIR/g_<NAME>.txt (comma separated prompt ids) of the golden prompts NAME (chat_3, code_1, ...).  Owner PC (numpy)."""
import sys
from pathlib import Path

import numpy as np

g, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in sys.argv[3:]:
    z = np.load(g / (name + ".npz"))
    ids = z["prompt_ids"].astype(np.int64).tolist()
    (out / ("g_%s.txt" % name)).write_text(",".join(str(i) for i in ids))
    print(name, len(ids), "prompt tokens")
