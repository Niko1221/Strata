"""Train an ordering-only Julietta sidecar for layer 0 of the pinned Q8_0 Muse MoE-4.

Use the finished GGUF and its conversion sidecars. Each vocabulary sample is
an independent one-token sequence. All four expert contributions remain active.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from muse_digest import direct_blocks
import muse_q8_experts as q
from muse_weight_io import MuseBusyError, model_io

MAGIC = b"MGJQ8001"
EMBD, VOCAB, HEAD_DIM = 6656, 202048, 128
WIDTH, EXPERTS = q.WIDTH, q.EXPERTS
MIB = 1 << 20
# GGUF dimensions, in file order, after muse_q8_experts.plan removes unit axes.
EXPECTED = {
    "token_embd.weight": (8, (EMBD, VOCAB)),
    "blk.0.attn_norm.weight": (0, (EMBD,)),
    "blk.0.attn_v.weight": (8, (EMBD, 256)),
    "blk.0.attn_gate.weight": (8, (EMBD, 4096)),
    "blk.0.attn_output.weight": (8, (4096, EMBD)),
    "blk.0.post_attention_norm.weight": (0, (EMBD,)),
    "blk.0.ffn_norm.weight": (0, (EMBD,)),
    "blk.0.ffn_gate_inp.weight": (0, (EMBD, EXPERTS)),
    "blk.0.ffn_gate_exps.weight": (8, (EMBD, WIDTH, EXPERTS)),
    "blk.0.ffn_up_exps.weight": (8, (EMBD, WIDTH, EXPERTS)),
    "blk.0.ffn_down_exps.weight": (8, (WIDTH, EMBD, EXPERTS)),
}


class ForwardReader:
    """Copy requested bytes before the next direct read reuses its aligned buffer."""

    def __init__(self, blocks, rate):
        if not 1 <= rate <= 512:
            raise ValueError("expected 1..512 MiB/s")
        self.blocks, self.rate = blocks, rate * MIB
        self.end = self.physical = 0
        self.buf = memoryview(b"")

    def read_at(self, start, count):
        b = self.blocks
        if start < self.end or count <= 0 or start + count > b.length:
            raise ValueError("invalid or nonsequential range")
        aligned = start // MIB * MIB
        if aligned > b.pos:
            b.skip_to(aligned)
            self.buf = memoryview(b"")
        out = bytearray(count)
        cursor = start
        while cursor < start + count:
            if cursor >= b.pos:
                before = time.monotonic()
                self.buf = b.read_block()
                if not self.buf:
                    raise EOFError("short direct read")
                self.physical += len(self.buf)
                delay = len(self.buf) / self.rate - (time.monotonic() - before)
                if delay > 0:
                    time.sleep(delay)
            local = cursor - (b.pos - len(self.buf))
            if not 0 <= local < len(self.buf):
                raise OSError("invalid direct buffer position")
            take = min(len(self.buf) - local, start + count - cursor)
            out[cursor - start:cursor - start + take] = self.buf[local:local + take]
            cursor += take
        self.end = cursor
        return out


def layout(path, rate):
    with direct_blocks(path.with_suffix(".dense-header")) as source:
        if source.length != q.HEADER_SIZE:
            raise ValueError("invalid dense header size")
        original = ForwardReader(source, rate).read_at(0, source.length)
    header, tensors, total = q.plan(original)
    with direct_blocks(path.with_suffix(".receipt.json")) as receipt:
        if not 0 < receipt.length <= MIB:
            raise ValueError("invalid receipt size")
        info = json.loads(ForwardReader(receipt, rate).read_at(0, receipt.length))
    sha = info.get("sha256") if isinstance(info, dict) else None
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha) or info != q.details(sha, total):
        raise ValueError("wrong Q8 conversion receipt")
    chosen = [t for t in tensors if t.name in EXPECTED]
    if (len(chosen) != len(EXPECTED)
            or {t.name: (t.type_id, tuple(t.dims)) for t in chosen} != EXPECTED):
        raise ValueError("wrong layer-0 tensor layout")
    return header, chosen, total, sha


def sample_windows(count, seed):
    """Read 16 short, disjoint runs distributed across the vocabulary in file order."""
    if not 16 <= count <= 2048:
        raise ValueError("expected 16..2048 vocabulary samples")
    rng = np.random.default_rng(seed)
    runs = []
    for i in range(16):
        n = count // 16 + int(i < count % 16)
        lo, hi = i * VOCAB // 16, (i + 1) * VOCAB // 16
        runs.append((int(rng.integers(lo, hi - n + 1)), n))
    return runs


def read_layer(reader, header, tensors, windows):
    if reader.read_at(0, len(header)) != header:
        raise ValueError("GGUF differs from the planned Q8 header")
    data = {}
    for t in tensors:
        offset = len(header) + t.offset
        if t.name == "token_embd.weight":
            stride = EMBD // 32 * 34
            data[t.name] = b"".join(reader.read_at(offset + first * stride, n * stride) for first, n in windows)
        else:
            raw = reader.read_at(offset, q.ggml_nbytes(t.type_id, t.dims))
            data[t.name] = raw if t.type_id else np.frombuffer(raw, "<f4")
    if not np.all(data["blk.0.ffn_gate_inp.weight"] == 1 / EXPERTS):
        raise ValueError("expected an unmodified uniform router")
    return data


def q8_matrix(raw, cols):
    """Each Q8_0 block contains one signed fp16 scale and 32 signed int8 values."""
    if cols <= 0 or cols % 32:
        raise ValueError("Q8_0 width must be a multiple of 32")
    blocks = np.frombuffer(raw, "u1").reshape(-1, cols // 32, 34)
    scales = blocks[..., :2].view("<f2").astype(np.float32)
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite Q8_0 scale")
    return (scales * blocks[..., 2:].view("i1")).reshape(-1, cols)


def rms(x, weight=1, eps=1e-5):
    return x * (1 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)) * weight


def sigmoid(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


def ffn_input(data, linear, embd=EMBD, head_dim=HEAD_DIM):
    # At position zero the only causal key has probability one in every head.
    # No query, key or RoPE approximation is needed for this single-token task.
    x = rms(q8_matrix(data["token_embd.weight"], embd))
    h = rms(x, data["blk.0.attn_norm.weight"])
    v = linear(h, q8_matrix(data["blk.0.attn_v.weight"], embd))
    z = linear(h, q8_matrix(data["blk.0.attn_gate.weight"], embd))
    heads = v.reshape(len(x), -1, head_dim)
    o = np.repeat(heads, z.shape[1] // v.shape[1], axis=1).reshape(z.shape) * sigmoid(z)
    attention = linear(o, q8_matrix(data["blk.0.attn_output.weight"], z.shape[1]))
    x += rms(attention, data["blk.0.post_attention_norm.weight"], 1e-8)
    return rms(x, data["blk.0.ffn_norm.weight"])


def teacher(h, data, linear, width=WIDTH):
    """Centered log L2 contribution of each SwiGLU expert after its down projection."""
    experts = [np.frombuffer(data[f"blk.0.ffn_{s}_exps.weight"], "u1").reshape(EXPERTS, -1)
               for s in ("gate", "up", "down")]
    scores = []
    for gate, up, down in zip(*experts):
        g = linear(h, q8_matrix(gate, h.shape[1]))
        u = linear(h, q8_matrix(up, h.shape[1]))
        if g.shape != (len(h), width) or u.shape != g.shape:
            raise ValueError("invalid SwiGLU width")
        f = (g * sigmoid(g)) * u
        # The converter multiplied down's scales by four. Undo that factor here
        # with the unchanged uniform mixture coefficient, never a predicted gate.
        y = linear(f, q8_matrix(down, width)) / EXPERTS
        scores.append(np.linalg.norm(y, axis=1))
    costs = np.log(np.maximum(np.stack(scores, axis=1), 1e-8))
    target = costs - costs.mean(axis=1, keepdims=True)
    if not np.isfinite(target).all():
        raise ValueError("nonfinite router target")
    return target


def gpu(jt, x, grad=False):
    return jt.from_numpy(np.ascontiguousarray(x, np.float32), "cuda", grad)


def learn(jt, h, target, steps):
    """Only training rows contribute to the input scale, optimizer or targets."""
    scale = float(np.sqrt(np.mean(h * h)))
    if not np.isfinite(scale) or scale <= 0 or not np.any(target):
        raise ValueError("degenerate training sample")
    x, y = gpu(jt, h / scale), gpu(jt, target)
    w = gpu(jt, np.zeros((EXPERTS, h.shape[1]), np.float32), True)
    opt = jt.AdamW([w], lr=0.0001, weight_decay=0)
    for _ in range(steps):
        opt.zero_grad()
        diff = jt.linear(x, w, None) - y
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()
        del loss, diff
    # The native reader multiplies the original, unscaled FFN input by W.
    return w.cpu().numpy().copy() / scale


def metrics(target, scores):
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite router scores")
    i, j = np.triu_indices(EXPERTS, 1)
    valid = target[:, i] != target[:, j]
    # A score tie keeps the earlier expert, as with stable descending sort.
    correct = (target[:, i] > target[:, j]) == (scores[:, i] >= scores[:, j])
    return dict(top1=float(np.mean(target.argmax(1) == scores.argmax(1))),
                pairwise=float(correct[valid].mean()) if valid.any() else None,
                mse=float(np.mean((target - scores) ** 2)))


def fit(h, target, seed, train):
    if (len(h) < 4 or target.shape != (len(h), EXPERTS)
            or not np.isfinite(h).all() or not np.isfinite(target).all()):
        raise ValueError("invalid training data")
    permutation = np.random.default_rng(seed).permutation(len(h))
    holdout, train_ids = np.split(permutation, [len(h) // 4])
    weights = train(h[train_ids], target[train_ids])
    baseline = target[train_ids].mean(axis=0)
    scores = h @ weights.T

    def report(ids):
        y = target[ids]
        return dict(n=len(ids), router=metrics(y, scores[ids]),
                    constant=metrics(y, np.broadcast_to(baseline, y.shape)))

    return weights, {"train": report(train_ids), "holdout": report(holdout)}


def encode(weights):
    matrix = np.asarray(weights, dtype="<f4", order="C")
    if matrix.shape != (EXPERTS, EMBD) or not np.isfinite(matrix).all() or not np.any(matrix):
        raise ValueError("invalid order-only router")
    return MAGIC + matrix.tobytes()


@model_io()
def run(model, output, report, samples, steps, seed, rate):
    if os.name != "nt":
        raise RuntimeError("this trainer requires exclusive Windows direct I/O")
    if model.suffix.lower() != ".gguf" or output.resolve() == report.resolve():
        raise ValueError("expected a finished .gguf and distinct output paths")
    if not 1 <= steps <= 512 or not 1 <= rate <= 512:
        raise ValueError("steps and MiB/s must be in 1..512")
    for path in (output, report):
        if os.path.lexists(path):
            raise FileExistsError(path)
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
    windows = sample_windows(samples, seed)
    import julietta as jt
    if jt.__version__ != "0.2.0" or not jt.cuda_available():
        raise RuntimeError("expected Julietta 0.2.0 with CUDA")

    def linear(x, matrix):
        return jt.linear(gpu(jt, x), gpu(jt, matrix), None).cpu().numpy().copy()

    header, tensors, total, sha = layout(model, rate)
    with direct_blocks(model) as blocks:
        if blocks.length != total:
            raise ValueError("wrong Q8 GGUF size")
        reader = ForwardReader(blocks, rate)
        data = read_layer(reader, header, tensors, windows)
        print("Q8 layer 0 ready", reader.physical, "bytes read", file=sys.stderr, flush=True)
        with jt.no_grad():
            h = ffn_input(data, linear)
            target = teacher(h, data, linear)
        del data
        weights, result = fit(h, target, seed, lambda x, y: learn(jt, x, y, steps))
        payload = encode(weights)
        result.update(format=MAGIC.decode(), bytes=len(payload), layer=0, quant="Q8_0",
                      experts=EXPERTS, active=EXPERTS, width=WIDTH, mode="order_only",
                      target="centered log L2 after uniform down projection",
                      domain="individual token IDs at position zero, float32 projections",
                      kl_measured=False, samples=samples, seed=seed, steps=steps,
                      sample_windows=windows, julietta=jt.__version__, gpu=jt.cuda_device_name(0),
                      receipt_sha256=sha, gguf_bytes_read=reader.physical)
        summary = json.dumps(result, allow_nan=False, indent=2)
    with output.open("xb") as stream:
        stream.write(payload)
    with report.open("x", encoding="utf-8") as stream:
        stream.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Q8_0 all-active GGUF with conversion receipt and dense header")
    parser.add_argument("output", type=Path, help="new MGJQ8001 router file")
    parser.add_argument("--metrics", type=Path, help="new JSON file (default OUTPUT.json)")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mib-per-s", type=int, default=128)
    args = parser.parse_args()
    try:
        run(args.model, args.output, args.metrics or Path(str(args.output) + ".json"),
            args.samples, args.steps, args.seed, args.mib_per_s)
    except MuseBusyError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(75)
