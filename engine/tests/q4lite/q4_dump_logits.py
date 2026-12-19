#!/usr/bin/env python3
"""Live native Qwen4 regression. Pass the engine executable and pack/placement flags.

The test owns the prompt, generation and output flags. Use one fixed placement
and a deterministic greedy configuration across all four invocations.
"""
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run_cmd(base, args):
    res = subprocess.run(base + args, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"failed ({res.returncode}): {res.stderr or res.stdout}")
    return res.stdout


def parse_output(stdout):
    m = re.search(r"^\s*output\s*:\s*(.*)$", stdout, re.MULTILINE)
    if not m:
        raise SystemExit(f"missing output line:\n{stdout}")
    return [int(x) for x in m.group(1).split()]


def load_logits(path, expected_count, expected_vocab=248320):
    data = path.read_bytes()
    if len(data) < 8:
        raise SystemExit(f"{path}: truncated header")
    vocab, count = struct.unpack_from("<ii", data, 0)
    if vocab != expected_vocab or count != expected_count or len(data) != 8 + count * vocab * 4:
        raise SystemExit(f"{path}: bad header/size vocab={vocab} count={count} bytes={len(data)}")
    rows = [struct.unpack_from(f"<{vocab}f", data, 8 + i * vocab * 4) for i in range(count)]
    if not all(all(map(math.isfinite, row)) for row in rows):
        raise SystemExit(f"{path}: non-finite logits")
    return rows


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: q4_dump_logits.py <exe> [flags...]")
    base = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        tok = d / "tokens.txt"
        tok.write_text("760 3841 13477 37550\n", encoding="utf-8")
        common = ["--tokens-file", str(tok), "--greedy", "--spec", "2"]
        # Compare --dump-logits (--spec 2 --max-new 2) against no-flag output and argmax.
        spec_args = common + ["--max-new", "2"]
        ref = parse_output(run_cmd(base, spec_args))
        spec_bin = d / "spec.bin"
        dump_out = parse_output(run_cmd(base, spec_args + ["--dump-logits", str(spec_bin)]))
        if len(ref) != 2 or dump_out != ref:
            raise SystemExit(f"emitted tokens {dump_out} != no-flag {ref}")
        if [r.index(max(r)) for r in load_logits(spec_bin, 5)[3:5]] != ref:
            raise SystemExit(f"logits argmax mismatch vs output {ref}")
        # Check --logits-stride 2 --max-new 1 maps positions 0, 2, 3 to stride-1 rows.
        by_stride = {}
        for stride, count in ((1, 4), (2, 3)):
            p = d / f"s{stride}.bin"
            run_cmd(base, common + ["--max-new", "1", "--logits-stride", str(stride), "--dump-logits", str(p)])
            by_stride[stride] = load_logits(p, count)
        for dst, src in enumerate((0, 2, 3)):
            a, b = by_stride[2][dst], by_stride[1][src]
            if a != b:
                raise SystemExit(f"stride-2 row {dst} != stride-1 row {src}")
        print(f"PASS: greedy IDs {ref}, five finite rows, stride 2 selects positions 0, 2, 3")


if __name__ == "__main__":
    main()
