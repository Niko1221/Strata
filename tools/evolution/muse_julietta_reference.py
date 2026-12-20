"""Julietta GPU reference for native top-3 dispatch using the actual layer-zero weights."""
import argparse
import os
import hashlib
from pathlib import Path
from muse_weight_io import model_io
import gguf
import julietta as jt
import numpy as np


def gpu(x):
    return jt.from_numpy(np.ascontiguousarray(x, dtype=np.float32), "cuda")


def project(f, x, n, k, quantized):
    # Only load rows of parameters on the host. Keep tensor math on the selected GPU.
    parts = []
    for i in range(0, n, 32):
        rows = min(32, n-i)
        if quantized:
            raw = np.fromfile(f, "u1", rows*(k//256)*144).reshape(rows, -1)
            weight = gguf.dequantize(raw, gguf.GGMLQuantizationType.Q4_K)
        else:
            weight = np.fromfile(f, "<f4", rows*k).reshape(rows, k)
        parts.append(jt.linear(x, gpu(weight), None))
    return jt.concat(parts, 1)


@model_io()
def run(layer, sidecar, output):
    with layer.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "e74cc6a84754330353863bea483a0dd749fd7789aaa9192f648a3423e5c4da4f":
            raise ValueError("unexpected layer slice")
    output.mkdir(parents=True, exist_ok=False)
    inputs = np.random.default_rng(42).standard_normal((8, 6656), dtype=np.float32)
    inputs.tofile(output / "input.f32")
    with jt.no_grad(), layer.open("rb") as f, sidecar.open("rb") as weights:
        h = gpu(inputs)
        router = gpu(np.fromfile(weights, "<f4", 4*6656).reshape(4, 6656))
        scores = jt.linear(h, router, None)
        if os.getenv("STRATA_MUSE_ROUTER_MIX", "1") != "0":
            matrix = (255 / 256) * np.eye(4) + np.ones((4, 4)) / 1024
            scores = jt.linear(scores, gpu(matrix), None)
        # Reverse ties when dropping the smallest score so lower IDs win.
        reversed_scores = jt.concat([jt.slice(scores, 1, i, 1) for i in range(3, -1, -1)], 1)
        dropped = jt.argmax(-reversed_scores, 1)
        mask = jt.embedding(dropped, gpu((1 - np.eye(4))[::-1]))
        coeff = jt.softmax(scores + (mask - 1.) * 1.e9, 1) * 3.
        f.seek(1574009248-1542379936)
        gate = project(f, h, 19968, 6656, True)
        up = project(f, h, 19968, 6656, True)
        act = jt.silu(gate) * up
        blocks = []
        for e, start, width in [(0, 0, 5120), (1, 5120, 5120), (2, 10240, 4864), (3, 15104, 4864)]:
            blocks.append(jt.slice(act, 1, start, width) * jt.slice(coeff, 1, e, 1))
        result = project(weights, jt.concat(blocks, 1), 6656, 19968, False)
        if weights.read() != b"MGJT0001":
            raise ValueError("invalid sidecar")
        out = result.cpu().numpy().copy()
        gates = coeff.cpu().numpy().copy()
        if not np.isfinite(out).all() or not np.all((gates > 0).sum(axis=1) == 3):
            raise ValueError("invalid output")
        out.tofile(output / "reference.f32")
        gates.tofile(output / "gates.f32")
        print(jt.__version__, jt.cuda_device_name(0), "active counts", (gates > 0).sum(axis=0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("layer", type=Path)
    ap.add_argument("sidecar", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    run(args.layer, args.sidecar, args.output)
