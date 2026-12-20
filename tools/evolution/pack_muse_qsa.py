"""Prepare the pinned Muse QSA sidecar for either the dense or MoE-4 CUDA runner."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

DIGEST = "03dc3f87b398474b3371bf94ab928e9a4f13957a66c6fb443c1f117979336991"


def pack(source, output):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected tamanekokoro Muse-Glimmer QSA indexer revision fc97aa68")
    start = 8 + struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:start])
    with output.open("xb") as out:
        out.write(b"MGQSA001")
        for layer in range(3, 52, 4):
            prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
            for key, shape in [("index_qk_proj", [640, 6656]), ("q_layernorm", [128]), ("k_layernorm", [128])]:
                t = header[prefix + key + ".weight"]
                if t["dtype"] != "BF16" or t["shape"] != shape:
                    raise ValueError(prefix + key)
                a, b = t["data_offsets"]
                out.write(data[start+a:start+b])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.source, args.output)
