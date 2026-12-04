"""qwen4_strata_pack_fix.py PACKDIR - make the engine pack of a converted Qwen4 .strata GGUF (qwen4_strata_to_gguf.py) pass the engine's layout check.

The converted GGUF carries tiny placeholder expert tensors (the routed experts stay in the .strata and are read by the Metal window), so iq_pack writes
native_experts.txt with the placeholders' blob size (432 B).  The engine's layout loader checks each layer's blob against the size its formats make for
the compiled shape (Q4_K gate/up/down, 2048 x 512: 1,769,472 B) and wants the layers contiguous; this rewrites those two columns.  The offsets into
the GGUF stay as written (nothing reads them: check_experts_gguf accepts a GGUF with the key qwen4exp.strata_experts).
"""
import sys

BLOB = 3 * 512 * (2048 // 256) * 144   # gate + up + down, Q4_K, 512 rows of 2048 values (down: 2048 rows of 512 values: the same bytes)
path = sys.argv[1].rstrip("/\\") + "/native_experts.txt"
out = []
n = 0
for line in open(path, encoding="utf-8").read().split("\n"):
    if not line or line.startswith("#"):
        out.append(line)
        continue
    f = line.split()
    layer = int(f[0])
    f[3] = str(layer * 256 * BLOB)
    f[4] = str(BLOB)
    out.append(" ".join(f))
    n += 1
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(out))
print("native_experts.txt: %d layers set to blob %d" % (n, BLOB))
