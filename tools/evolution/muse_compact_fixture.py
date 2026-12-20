"""Exercise the 78-block Q4_K layout end-to-end on synthetic weights."""
import argparse
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from dense_to_moe_gguf import GgufHeader, _set_int_kv, _encode_string, _align_up, ggml_nbytes
from muse_compare import execute, measure
from muse_q4_experts import _convert


def fixture(template, output, *, byte_vocab=False, layers=8):
    src = GgufHeader(template)
    records = list(src.records)
    if layers not in (4, 8) or src.values["muse-glimmer.block_count"] != 8:
        raise ValueError("expected an eight-layer template and four or eight output layers")
    if layers == 4:
        # Keep one full cycle of three sliding layers and one full-attention layer.
        src.tensors = [t for t in src.tensors if not t.name.startswith("blk.") or int(t.name.split(".")[1]) < layers]
        _set_int_kv(records, "muse-glimmer.block_count", layers)
        key = "muse-glimmer.attention.sliding_window_pattern"
        pat = _encode_string(key) + struct.pack("<IIQ", 9, 7, layers) + bytes([1, 1, 1, 0])
        records = [(k, pat if k == key else data) for k, data in records]
    if byte_vocab:
        # Exercise both fixed benchmark IDs (15, 198) and UTF-8 prompts via
        # the actual Terminal tokenizer without shipping any model data.
        printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        tokens = [chr(i) for i in printable] + [chr(256+i) for i in range(256-len(printable))]
        records = [(k, v) for k, v in records if k != "tokenizer.ggml.tokens"]
        for suffix, data in (
            ("model", struct.pack("<I", 8) + _encode_string("gpt2")),
            ("tokens", struct.pack("<IIQ", 9, 8, 256) + b"".join(map(_encode_string, tokens))),
            ("merges", struct.pack("<IIQ", 9, 8, 0)),
        ):
            key = "tokenizer.ggml." + suffix
            records.append((key, _encode_string(key) + data))
    for key, value in (("embedding_length", 256), ("feed_forward_length", 19968)):
        _set_int_kv(records, "muse-glimmer." + key, value)
    header = bytearray(b"GGUF" + struct.pack("<IQQ", src.version, len(src.tensors), len(records)))
    for _, record in records:
        header.extend(record)
    offset = 0
    for t in src.tensors:
        if byte_vocab and t.name in ("token_embd.weight", "output.weight"):
            t.dims = [256, 256]
        elif ".ffn_" in t.name and len(t.dims) == 2:
            t.type_id = 12
            t.dims = [19968, 256] if "down" in t.name else [256, 19968]
        elif len(t.dims) == 2:
            t.dims[1 if "attn_output" in t.name else 0] = 256
        elif t.dims == [8]:
            t.dims = [256]
        header.extend(_encode_string(t.name))
        header.extend(struct.pack("<I" + "Q"*len(t.dims) + "IQ", len(t.dims), *t.dims, t.type_id, offset))
        offset = _align_up(offset + ggml_nbytes(t.type_id, t.dims), src.alignment)
    rng = np.random.default_rng(9)
    with output.open("xb") as stream:
        stream.write(header)
        for t in src.tensors:
            stream.write(bytes(_align_up(stream.tell(), src.alignment)-stream.tell()))
            if t.type_id == 12:
                for i in range(0, t.nbytes()//144, 1024):
                    n = min(1024, t.nbytes()//144-i)
                    raw = rng.integers(0, 256, (n, 144), dtype=np.uint8)
                    raw[:, :4].view("<f2")[:] = [0.000125, 0.0009375]
                    stream.write(raw.tobytes())
            elif len(t.dims) == 1:
                stream.write(np.ones(t.dims, dtype="<f4").tobytes())
            else:
                stream.write(rng.normal(0, 0.05, t.dims).astype("<f4").tobytes())


def compare_prompt_heads(engine, model, flags, directory):
    # Cross the initial KV allocation boundary, reset to a one-token prompt,
    # then test another nontrivial prefix in the same native process.
    requests = [((1, 2) * 16, 8), ((1,), 8), ((1, 3, 2), 8)]
    key = "STRATA_MUSE_FULL_PROMPT_HEAD"
    original = os.environ.get(key)
    traces = []
    try:
        for mode in ("full", "fast"):
            if mode == "full":
                os.environ[key] = "1"
            else:
                os.environ.pop(key, None)
            base = directory / (model.stem + "-" + mode)
            rows = execute(engine, model, flags, requests, base, 8, dump=True)
            traces.append(([row["tokens"] for row in rows], base.with_suffix(".f32").read_bytes()))
    finally:
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original
    if traces[0] != traces[1]:
        raise ValueError("prefill changed generated tokens or prompt logits")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("test_binary", type=Path)
    ap.add_argument("engine", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--host-fixture", action="store_true",
                    help="emit Dense and MoE with a byte tokenizer for GUI/Terminal checks")
    ap.add_argument("--layers", type=int, choices=(4, 8), default=8)
    ap.add_argument("--devices", nargs="+", type=int, default=[0])
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    template = out / "template.gguf"
    dense = out / "dense.gguf"
    moe = out / "moe.gguf"
    subprocess.run([str(args.test_binary.resolve()), "--emit-model", str(template)], check=True)
    fixture(template, dense, byte_vocab=args.host_fixture, layers=args.layers)
    _convert(dense, moe, False, layers=args.layers, embedding=256)
    if args.host_fixture:
        raise SystemExit(0)
    passed = True
    for device in args.devices:
        directory = out / f"gpu-{device}"
        flags = ["--device", str(device), "--qsa-index", "off", "--vram-only"]
        result = measure(args.engine, dense, moe, flags, directory, vocab=8,
                         prompts=((1, 2), (3, 1, 2), (1, 2, 5, 3)), bench=(1, 2)*16, count=8)
        for name in ("candidate", "candidate-forced"):
            if f"compact Q4_K reduction for {args.layers} layers" not in (directory / (name+".log")).read_text():
                raise RuntimeError("compact kernel did not run on all layers")
            if f"paired gate/up for {args.layers} layers" not in (directory / (name+".log")).read_text():
                raise RuntimeError("paired gate/up did not run on all layers")
        logits = np.fromfile(directory / "dense-forced.f32", dtype="<f4").reshape(-1, 8)
        if len(np.unique(logits, axis=0)) < 2:
            raise ValueError("constant fixture logits")
        for model in (dense, moe):
            compare_prompt_heads(args.engine, model, flags, directory)
        passed &= result["exact"]
    raise SystemExit(0 if passed else 1)
