"""qwen4_neutral_profile.py OUT.bin [LAYERS] - the neutral expert profile (STRP v1) of Qwen4-35B-A3B: 40 layers x 256 experts, ranked expert-major
(LAYERS: 48 for Agnes 3.1 Flash).

The engine's --spec and expert-cache checks want a profile of the compiled shape; with the routed experts read from the .strata by the Metal window the
ranking itself is not used, so a neutral one is enough (tools/make_profile.py is written for the 48 x 512 Flash-Next shape).
"""
import struct
import sys

NL, NE = int(sys.argv[2]) if len(sys.argv) > 2 else 40, 256
ranked = [(l, e) for e in range(NE) for l in range(NL)]
table = [[-1] * NE for _ in range(NL)]
for slot, (l, e) in enumerate(ranked):
    table[l][e] = slot
with open(sys.argv[1], "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, NL, NE, len(ranked), len(ranked)))
    for l, e in ranked:
        f.write(struct.pack("<HH", l, e))
    for l in range(NL):
        f.write(struct.pack("<%di" % NE, *table[l]))
print("wrote %s: %d ranked pairs" % (sys.argv[1], len(ranked)))
