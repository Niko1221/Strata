"""Write only the Glimmer attention projections changed by the selected LoRAs."""
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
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


def read_gguf(path):
    file = GGUFFile(path)
    meta = file.metadata
    require(meta.get("general.architecture") == "muse-glimmer" and meta.get("split.count", 1) == 1,
            "expected a single-file Glimmer GGUF")
    tensors, end = {}, 0
    for t in sorted(file.tensors, key=lambda x: x.offset):
        size = t.expected_bytes()
        require(t.name not in tensors and size and t.offset >= end and all(t.shape), f"invalid tensor {t.name}")
        tensors[t.name] = t
        end = t.offset + size
    require(file.data_start + end <= file.path.stat().st_size, "truncated GGUF")
    return meta, tensors, np.memmap(path, mode="r", dtype=np.uint8, offset=file.data_start)


def factors(data, t):
    require(t.type_name in ("F16", "F32"), f"expected floating factors for {t.name}")
    x = np.ndarray(t.shape[::-1], dtype="<f2" if t.type_name == "F16" else "<f4", buffer=data, offset=t.offset)
    require(np.isfinite(x).all(), f"non-finite {t.name}")
    return x


def projection_plan(base, adapters):
    changes = {}
    for path, scale in adapters:
        meta, tensors, data = read_gguf(path)
        require(meta.get("general.type") == "adapter" and meta.get("adapter.type") == "lora", "expected a LoRA")
        alpha = meta.get("adapter.lora.alpha")
        require(alpha is None or (type(alpha) is float and 0 < alpha <= 65536), "invalid alpha")
        names = [k.removesuffix(".lora_a") for k in tensors if k.endswith(".lora_a")]
        require(names and len(tensors) == 2 * len(names), "incomplete LoRA tensor pairs")
        for name in names:
            require(name + ".lora_b" in tensors, f"unmatched {name}")
            require(re.fullmatch(r"blk\.\d+\.attn_(q|k|v|output)\.weight", name) and name in base,
                    f"unsupported Glimmer projection {name}")
            shape = base[name].shape
            require(len(shape) >= 2 and all(d == 1 for d in shape[2:]), f"expected a matrix for {name}")
            a, b = tensors[name + ".lora_a"], tensors[name + ".lora_b"]
            require(len(a.shape) == 2 and 0 < a.shape[1] <= 256, f"invalid rank for {name}")
            rank = a.shape[1]
            require(a.shape == [shape[0], rank] and b.shape == [rank, shape[1]], f"shape mismatch for {name}")
            gain = np.float32(scale * (1 if alpha is None else alpha / rank))
            changes.setdefault(name, []).append((factors(data, a), factors(data, b), gain))
    return changes


def prepare(path, source, adapters):
    meta, base, data = read_gguf(source)
    require(meta.get("muse-glimmer.block_count") == 52 and meta.get("muse-glimmer.embedding_length") == 6656,
            "expected Glimmer 1.5 30B")
    changes = projection_plan(base, adapters)
    size = sum(2 * base[name].elements for name in changes)
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    require(size + (2 << 30) < available, "insufficient RAM for Glimmer projections")

    with closing(GGUFWriter(path, "muse-glimmer")) as writer:
        for name in changes:
            t = base[name]
            writer.add_tensor_info(name, t.shape[:2][::-1], np.float16, 2 * t.elements)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

    header = GGUFFile(path)

    # Each thread writes a disjoint range. Accumulate all adapters before rounding each chunk.
    def convert(dst):
        t = base[dst.name]
        rows = t.shape[1]
        raw = data[t.offset:t.offset + t.expected_bytes()].reshape(rows, -1)
        start = header.data_start + dst.offset
        with path.open("r+b") as out:
            out.seek(start)
            for i in range(0, rows, 128):
                chunk = slice(i, i + 128)
                x = dequantize(raw[chunk], t.type_name).copy()  # F32 can be a read-only view
                for a, b, gain in changes[dst.name]:
                    x += gain * np.matmul(b[chunk], a, dtype=np.float32)
                require(np.isfinite(x).all() and np.abs(x).max() <= 65504, f"invalid F16 projection {dst.name}")
                out.write(x.astype("<f2"))
            require(out.tell() == start + dst.expected_bytes(), "incorrect Glimmer projection length")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(convert, header.tensors))
    print(f"inner LoRA: {len(changes)} Glimmer F16 projections, {size >> 20} MiB", file=sys.stderr)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]))
