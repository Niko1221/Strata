"""cmp_f32.py A.bin B.bin - compares two files of float32 triples (ramp, cos, sin): counts bit differences per column and the worst ulp distance."""
import struct
import sys

a = open(sys.argv[1], "rb").read()
b = open(sys.argv[2], "rb").read()
assert len(a) == len(b), (len(a), len(b))
n = len(a) // 12
ia = struct.unpack("<%dI" % (3 * n), a)
ib = struct.unpack("<%dI" % (3 * n), b)


def key(u):
    return -(u & 0x7FFFFFFF) if u & 0x80000000 else u


names = ["ramp", "cos", "sin"]
total = 0
for c in range(3):
    diff = 0
    worst = 0
    for i in range(c, 3 * n, 3):
        if ia[i] != ib[i]:
            diff += 1
            worst = max(worst, abs(key(ia[i]) - key(ib[i])))
    print("%s: %d of %d differ, worst %d ulp" % (names[c], diff, n, worst))
    total += diff
print("IDENTICAL" if total == 0 else "DIFFERENT")
sys.exit(0 if total == 0 else 1)
