"""Write a Q5_1 view of a single-tensor Q4_1 PLE shard for released CUDA engines."""
import os
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np


def expand_blocks(data):
    # Both formats store the same fp16 scale and minimum. Q5_1 adds one
    # high bit per value. Zeroing those bits preserves all 32 values exactly.
    src = np.frombuffer(data, dtype=np.uint8).reshape(-1, 20)
    dst = np.empty((len(src), 24), dtype=np.uint8)
    dst[:, :4] = src[:, :4]
    dst[:, 4:8] = 0
    dst[:, 8:] = src[:, 4:]
    return dst


def convert(source, dest):
    from _paths import gguf_lib
    gguf = gguf_lib()
    reader = gguf.GGUFReader(str(source))
    tensor, = reader.tensors
    if tensor.name != "per_layer_token_embd.weight" or tensor.tensor_type != gguf.GGMLQuantizationType.Q4_1:
        raise ValueError("expected a single Q4_1 per-layer embedding tensor")
    with source.open("rb") as src:
        header = bytearray(src.read(tensor.data_offset))
        # GGUF tensor descriptor: length-prefixed name, dimension count,
        # dimensions (u64), type (u32), relative data offset (u64).
        type_at = tensor.field.offset + 8 + len(tensor.name.encode()) + 4 + 8 * len(tensor.shape)
        if struct.unpack_from("<IQ", header, type_at) != (int(tensor.tensor_type), 0):
            raise ValueError("unexpected GGUF tensor descriptor")
        struct.pack_into("<I", header, type_at, int(gguf.GGMLQuantizationType.Q5_1))
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with tmp.open("wb") as out:
                out.write(header)
                remaining = tensor.n_bytes
                while remaining:
                    data = src.read(min(remaining, 20 * 524288))
                    if not data:
                        raise ValueError("truncated PLE tensor")
                    expand_blocks(data).tofile(out)
                    remaining -= len(data)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
