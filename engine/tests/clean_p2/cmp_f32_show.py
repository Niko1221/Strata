"""cmp_f32_show.py A.bin B.bin [count] - prints the first differing (ramp, cos, sin) triples of two float32 files as numbers."""
import struct
import sys

a = open(sys.argv[1], "rb").read()
b = open(sys.argv[2], "rb").read()
cnt = int(sys.argv[3]) if len(sys.argv) > 3 else 10
n = len(a) // 12
fa = struct.unpack("<%df" % (3 * n), a)
fb = struct.unpack("<%df" % (3 * n), b)
shown = 0
nan_a = sum(1 for x in fa if x != x)
nan_b = sum(1 for x in fb if x != x)
print("NaNs: first file %d, second file %d" % (nan_a, nan_b))
for i in range(n):
    if fa[3 * i + 1] != fb[3 * i + 1] or fa[3 * i + 2] != fb[3 * i + 2]:
        print(i, "ramp", fa[3 * i], fb[3 * i], "cos", fa[3 * i + 1], fb[3 * i + 1], "sin", fa[3 * i + 2], fb[3 * i + 2])
        shown += 1
        if shown >= cnt:
            break
