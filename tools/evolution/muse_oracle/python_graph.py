"""Replay Julietta's compiled CUDA kernel from Python with and without a graph.

Requires NVIDIA cuda-bindings 13.5 and a local build of muse_draft_bridge.cu.
This checks proposal parity. Timing measures a batch of independent histories.
There is no language model, KV cache or token generation in this test.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muse_julietta_draft import MAGIC, VOCAB, WINDOW, fingerprint

RECORD = np.dtype([("ids", "<i4", 8), ("margin", "<f4"), ("offered", "<i4")])


def inputs(proposal, cases):
    if proposal.stat().st_size != 134284 or cases.stat().st_size > 34 << 20:
        raise ValueError("unexpected fixture size")
    raw = proposal.read_bytes()
    if raw[:8] != MAGIC or fingerprint(raw[:-4]) != int.from_bytes(raw[-4:], "little"):
        raise ValueError("invalid checkpoint")
    with cases.open("rb") as f:
        magic, n = struct.unpack("<8sI", f.read(12))
        if magic != b"MGDTEST1" or not 1 <= n <= 4096:
            raise ValueError("invalid cases")
        ids = np.zeros((n, WINDOW), "<i4")
        lengths = np.empty(n, "<i4")
        target = np.empty(n, RECORD)
        for j in range(n):
            k, = struct.unpack("<i", f.read(4))
            if not 1 <= k <= WINDOW:
                raise ValueError("invalid history length")
            lengths[j] = k
            ids[j, :k] = np.frombuffer(f.read(k * 4), "<i4", count=k)
            target[j] = np.frombuffer(f.read(40), RECORD, count=1)[0]
        if f.read(1) or np.any(ids < 0) or np.any(ids >= VOCAB):
            raise ValueError("invalid history data")
    return np.frombuffer(raw[8:-4], "u1"), ids, lengths, target


def call(result):
    error, *values = result
    if int(error):
        raise RuntimeError(str(error))
    return values[0] if values else None


def benchmark(rt, kernel, pci, arrays, repeats):
    device = call(rt.cudaDeviceGetByPCIBusId(pci.encode("ascii")))
    call(rt.cudaSetDevice(device))
    props = call(rt.cudaGetDeviceProperties(device))
    resources = []

    def own(deleter, allocated):
        value = call(allocated)
        resources.append((deleter, value))
        return value

    def upload(ptr, a):
        call(rt.cudaMemcpy(ptr, a.ctypes.data, a.nbytes, rt.cudaMemcpyKind.cudaMemcpyHostToDevice))

    try:
        stream = own(rt.cudaStreamDestroy, rt.cudaStreamCreateWithFlags(rt.cudaStreamNonBlocking))
        start = own(rt.cudaEventDestroy, rt.cudaEventCreate())
        end = own(rt.cudaEventDestroy, rt.cudaEventCreate())
        pointers = [own(rt.cudaFree, rt.cudaMalloc(x.nbytes)) for x in arrays]
        for p, a in zip(pointers, arrays[:-1]):
            upload(p, a)
        expected = arrays[-1]
        got = np.empty_like(expected)
        args = [*(int(p) for p in pointers), len(got), int(stream)]

        def launch():
            rc = kernel(*args)
            if rc:
                raise RuntimeError(f"kernel launch failed {rc}")

        def check(want):
            call(rt.cudaStreamSynchronize(stream))
            call(rt.cudaMemcpy(got.ctypes.data, pointers[-1], got.nbytes,
                               rt.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            for field in ("ids", "offered"):
                np.testing.assert_array_equal(want[field], got[field])
            err = float(np.max(abs(want["margin"] - got["margin"])))
            if not math.isfinite(err) or err > 1e-4:
                raise ValueError("different network margins")
            return err

        launch()
        worst = check(expected)
        reference = got.copy()
        mode = rt.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
        call(rt.cudaStreamBeginCapture(stream, mode))
        try:
            launch()
        finally:
            graph = own(rt.cudaGraphDestroy, rt.cudaStreamEndCapture(stream))
        instance = own(rt.cudaGraphExecDestroy, rt.cudaGraphInstantiate(graph, 0))

        def replay():
            call(rt.cudaGraphLaunch(instance, stream))

        # Reuse the same allocations with a different batch. A stale capture
        # or an empty graph cannot pass both byte comparisons.
        for order in (slice(None, None, -1), slice(None)):
            for ptr, a in zip(pointers[1:3], arrays[1:3]):
                upload(ptr, np.ascontiguousarray(a[order]))
            call(rt.cudaMemset(pointers[-1], 0xff, got.nbytes))
            replay()
            worst = max(worst, check(expected[order]))
            if reference[order].tobytes() != got.tobytes():
                raise ValueError("eager and graph results differ")

        samples = {"eager": [], "graph": []}
        modes = [("eager", launch), ("graph", replay)]
        for i in range(8):
            for name, fn in modes[::1 if i % 2 == 0 else -1]:
                call(rt.cudaEventRecord(start, stream))
                for _ in range(repeats):
                    fn()
                call(rt.cudaEventRecord(end, stream))
                call(rt.cudaEventSynchronize(end))
                ms = call(rt.cudaEventElapsedTime(start, end)) / repeats
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError("invalid event timing")
                samples[name].append(ms)
        check(expected)
        return dict(pci=pci, device=device, sm=int(props.major)*10+int(props.minor),
                    cases=len(got), offered=int(got["offered"].sum()), max_margin_error=worst,
                    sha256=hashlib.sha256(got.tobytes()).hexdigest(), ms_per_batch=samples,
                    medians={k: median(v) for k, v in samples.items()}, graph_equal=True)
    finally:
        for release, obj in reversed(resources):
            call(release(obj))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("bridge", "proposal", "cases"):
        p.add_argument(arg, type=Path)
    p.add_argument("--pci", action="append", required=True)
    p.add_argument("--repeats", type=int, default=16)
    args = p.parse_args()
    if not 1 <= args.repeats <= 256:
        p.error("--repeats must be in 1..256")
    paths = []
    if os.name == "nt":
        for folder in ("bin", "bin/x64"):
            directory = Path(os.environ["CUDA_PATH"]) / folder
            if directory.is_dir():
                paths.append(os.add_dll_directory(str(directory)))
    from cuda import bindings
    from cuda.bindings import runtime as rt
    arrays = inputs(args.proposal, args.cases)
    entry = ct.CDLL(str(args.bridge.resolve(strict=True))).muse_proposals
    entry.argtypes = [ct.c_void_p]*4 + [ct.c_uint, ct.c_void_p]
    entry.restype = ct.c_int
    print(json.dumps(dict(bindings=bindings.__version__, runtime=call(rt.cudaRuntimeGetVersion()),
                          driver=call(rt.cudaDriverGetVersion()), repeats=args.repeats,
                          devices=[benchmark(rt, entry, pci, arrays, args.repeats) for pci in args.pci]),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
