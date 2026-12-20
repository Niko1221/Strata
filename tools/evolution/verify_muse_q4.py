"""Check the compact expert layout by reversing the block reordering exactly."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from dense_to_moe_gguf import GgufHeader, uniform_router_bytes, _set_int_kv
from muse_q4_experts import BLOCKS


def verify(dense, packed, expected_sha256):
    src, dst = GgufHeader(dense), GgufHeader(packed)
    target = {t.name: t for t in dst.tensors}
    records = list(src.records)
    for key, value in (("expert_count", 4), ("expert_used_count", 4), ("expert_feed_forward_length", 5120)):
        if dst.values.get("muse-glimmer." + key) != value:
            raise ValueError(key)
        _set_int_kv(records, "muse-glimmer." + key, value)
    if records != dst.records or len(target) != len(dst.tensors):
        raise ValueError("metadata changed or duplicate tensor")
    with dense.open("rb") as a, packed.open("rb") as b:
        def read(f, h, t):
            f.seek(h.data_start + t.offset)
            return f.read(t.nbytes())
        header = a.read(src.data_start)
        recovered = hashlib.sha256(header)
        original = hashlib.sha256(header)
        for t in sorted(src.tensors, key=lambda t: t.offset):
            if a.tell() != src.data_start + t.offset:
                raise ValueError("expected contiguous source tensors")
            name = t.name
            if name.endswith(("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")):
                u = target.pop(name.replace(".weight", "_exps.weight"))
                if t.type_id != 12 or u.type_id != 12:
                    raise ValueError(name)
                down = name.endswith("ffn_down.weight")
                expected = [5120, 6656, 4] if down else [6656, 5120, 4]
                if u.dims != expected:
                    raise ValueError(name)
                x = np.frombuffer(read(a, src, t), dtype=np.uint8)
                y = np.frombuffer(read(b, dst, u), dtype=np.uint8)
                if down:
                    x = x.reshape(6656, 78, 144)
                    y = y.reshape(4, 6656, 20, 144)
                else:
                    x = x.reshape(78, 256, -1)
                    y = y.reshape(4, 20, 256, -1)
                original.update(x.tobytes())
                parts = []
                for i, count in enumerate(BLOCKS):
                    if down:
                        active = y[i, :, :count].copy()
                        active[:, :, :4].view('<f2')[:] *= 0.25
                        parts.append(active)
                        valid = not y[i, :, count:].any()
                    else:
                        parts.append(y[i, :count])
                        valid = not y[i, count:].any()
                    if not valid:
                        raise ValueError((name, i))
                restored = np.concatenate(parts, axis=1 if down else 0)
                recovered.update(restored.tobytes())
                if not np.array_equal(x, restored):
                    print("difference", name, np.count_nonzero(x != restored), flush=True)
            else:
                u = target.pop(name)
                if u.dims != t.dims or u.type_id != t.type_id:
                    raise ValueError(name)
                a.seek(src.data_start + t.offset)
                b.seek(dst.data_start + u.offset)
                for off in range(0, t.nbytes(), 1<<23):
                    n = min(1<<23, t.nbytes()-off)
                    x, y = a.read(n), b.read(n)
                    original.update(x)
                    recovered.update(y)
                    if x != y:
                        print("difference", name, off, flush=True)
        if a.tell() != dense.stat().st_size:
            raise ValueError("unexpected source length")
        for i in range(52):
            router = target.pop(f"blk.{i}.ffn_gate_inp.weight")
            if router.type_id or router.dims != [6656,4] or read(b,dst,router) != uniform_router_bytes(6656,4):
                raise ValueError(router.name)
    if target:
        raise ValueError(list(target))
    print("Dense", original.hexdigest(), "recovered", recovered.hexdigest(), flush=True)
    if original.digest() != recovered.digest():
        raise ValueError("Dense and recovered SHA-256 differ")
    if original.hexdigest() != expected_sha256.lower():
        raise ValueError("source SHA-256 does not match pinned reference")
    print("All source tensor bytes recovered, padding zero, 52 all-active routers verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dense", type=Path)
    ap.add_argument("packed", type=Path)
    ap.add_argument("--expected-sha256", required=True)
    args = ap.parse_args()
    verify(args.dense, args.packed, args.expected_sha256)
