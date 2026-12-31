"""Prepare just Glimmer's adapted attention projections for a single CUDA engine."""
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
from gguf_reader import GGUFFile
from strata_gguf import GGUFWriter
from strata_quants import dequantize


def require(test, reason):
    if not test:
        raise ValueError(reason)


def index(file):
    result = {}
    end = 0
    for t in sorted(file.tensors, key=lambda x: x.offset):
        size = t.expected_bytes()
        require(t.name not in result and size and t.offset >= end and all(t.shape), f"invalid tensor {t.name}")
        result[t.name] = t
        end = t.offset + size
    require(file.data_start + end <= file.path.stat().st_size, "truncated GGUF")
    return result


def factors(data, t):
    require(t.type_name in ("F16", "F32"), f"expected floating factors for {t.name}")
    x = np.ndarray(tuple(reversed(t.shape)), dtype="<f2" if t.type_id == 1 else "<f4",
                   buffer=data, offset=t.offset)
    require(np.isfinite(x).all(), f"non-finite {t.name}")
    return x


def projection_plan(base, adapters):
    changes = {}
    for path, scale in adapters:
        file = GGUFFile(path)
        meta = file.metadata
        require((meta.get("general.type"), meta.get("general.architecture"), meta.get("adapter.type"))
                == ("adapter", "muse-glimmer", "lora"), "expected a Glimmer GGUF LoRA")
        require(meta.get("split.count", 1) == 1, "expected a single-file adapter")
        alpha = meta.get("adapter.lora.alpha")
        require(alpha is None or (type(alpha) is float and 0 < alpha <= 65536), "invalid alpha")
        ts = index(file)
        data = np.memmap(file.path, mode="r", dtype=np.uint8, offset=file.data_start)
        names = [k[:-7] for k in ts if k.endswith(".lora_a")]
        require(names and len(ts) == 2 * len(names), "incomplete LoRA tensor pairs")
        for name in names:
            require(name + ".lora_b" in ts, f"unmatched {name}")
            require(re.fullmatch(r"blk\.\d+\.attn_(q|k|v|output)\.weight", name) and name in base,
                    f"unsupported Glimmer projection {name}")
            shape = base[name].shape
            require(len(shape) >= 2 and all(d == 1 for d in shape[2:]), f"expected a matrix for {name}")
            a, b = ts[name + ".lora_a"], ts[name + ".lora_b"]
            require(len(a.shape) == 2 and 0 < a.shape[1] <= 256, f"invalid rank for {name}")
            rank = a.shape[1]
            require(a.shape == [shape[0], rank] and b.shape == [rank, shape[1]], f"shape mismatch for {name}")
            gain = np.float32(scale * (1 if alpha is None else alpha / rank))
            changes.setdefault(name, []).append((factors(data, a), factors(data, b), gain))
    return changes


def prepare(path, source, adapters):
    model = GGUFFile(source)
    require(model.metadata.get("general.architecture") == "muse-glimmer" and
            model.metadata.get("muse-glimmer.block_count") == 52 and
            model.metadata.get("muse-glimmer.embedding_length") == 6656 and
            model.metadata.get("split.count", 1) == 1, "expected one Glimmer 1.5 30B GGUF")
    base = index(model)
    changes = projection_plan(base, adapters)
    writer = GGUFWriter(path, "muse-glimmer")
    size = 0
    for name in changes:
        width, rows = base[name].shape[:2]
        writer.add_tensor_info(name, (rows, width), np.float16, 2 * rows * width)
        size += 2 * rows * width
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    require(size + (2 << 30) < available, "insufficient RAM for Glimmer projections")
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
    finally:
        writer.close()
    header = GGUFFile(path)
    positions = {t.name: header.data_start + t.offset for t in header.tensors}
    src = np.memmap(source, mode="r", dtype=np.uint8)

    def convert(name):
        t = base[name]
        width, rows = t.shape[:2]
        offset = model.data_start + t.offset
        raw = src[offset:offset + t.expected_bytes()].reshape(rows, -1)
        with path.open("r+b") as out:
            out.seek(positions[name])
            for i in range(0, rows, 128):
                chunk = slice(i, i + 128)
                # F32 dequantization can return a read-only view of the base.
                x = dequantize(raw[chunk], t.type_name).copy()
                for a, b, gain in changes[name]:
                    x += gain * (b[chunk].astype(np.float32, copy=False) @ a.astype(np.float32, copy=False))
                require(np.isfinite(x).all() and np.abs(x).max() <= 65504, f"invalid F16 projection {name}")
                out.write(x.astype("<f2"))
            require(out.tell() == positions[name] + width * rows * 2, "incorrect Glimmer projection length")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(convert, changes))
    print(f"inner LoRA: {len(changes)} Glimmer F16 projections, {size >> 20} MiB", file=sys.stderr)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]))
