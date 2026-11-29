"""tools/loop_convert.py - Track B, step 0 (issue #7295 / PR #7308 "loop-transformer-v2"): add the
recurrent-depth loop extension to an existing qwen4exp-family GGUF.

WHAT THIS ADDS, AND WHY IT IS SAFE WITHOUT ANY FINE-TUNING.  The loop reruns the QSA layers in
[--core-start, --core-end) --num-passes times (each pass restarts from the SAME pre-loop state, not
chained - engine/src/core/session.cpp); on pass > 1 each of those layers' output is blended with a
cross-pass message through a GRU-style gate (engine/include/strata/kernels/loop_gate.hpp):

    out = (1 - tanh(forget)) * cur + tanh(gain) * msg

A layer reads one triple of {down, gain, forget} per channel (attn, mlp), which do not exist in the
source checkpoint - there is nothing to tie or carry over from the pretrained weights, unlike RRT's
own layer-averaging recipe (knowledge-base note "RRT - SVD-инициализация..."), because this mechanism
does not merge or replace any existing layer; it only adds new per-pass gating on top of layers that
already have their own, untouched weights. This script zero-initializes `gain` and `forget`, which
forces `tanh(0) = 0` for both regardless of what `down`/`msg`/`cur` are, which forces `out = cur`
exactly - so a converted model, run with --num-passes as given, MUST decode IDENTICALLY to the SAME
model run with the loop off (num_passes=1): every pass recomputes the identical thing from the
identical restart point and only the gate could make a pass differ, and the gate is the identity.
`loop_mechanics_check.py` (next to this file) is the standing regression for that property - run it
on real hardware (it drives an actual strata.exe), not read as a proof.

This is therefore a plumbing/mechanics check this script's output gives for free, before any GPU
fine-tuning time is spent (the user has none allocated yet, as of 2026-11-28): if a converted model's
loop-on and loop-off decodes do not match exactly, the conversion (or the engine's loop wiring) has a
bug, full stop - no training, no real checkpoint, no quality judgement needed to find that out.

SCOPE.  This only ADDS tensors/metadata; every existing tensor is copied through unchanged, by its
own recorded ggml type id (gguf_writer.py's `add_raw`) - never re-quantized, never re-typed. It works
on any qwen4exp-family GGUF, synthetic (tools/q4geo_synth.py) or real, as long as the source has
`<arch>.full_attention_interval`/`block_count`/`embedding_length` metadata. Metadata values are
re-added through GGUFWriter.add()'s own type inference (bool/int/float/str, or array of one of
those) rather than each key's exact original GGUF value type (u32 vs i64, f32 vs f64, ...) - gguf_
reader.py's high-level `.metadata` dict does not keep that distinction. Harmless for every key the
engine reads as "some integer"/"some float" (family_layout.hpp's own comment: its `num()` helper
"rejects non-numeric/negative values via its own is_num() + unsigned-reinterpret convention", i.e. it
does not care about the exact width) - revisit if a real checkpoint's loader ever refuses on a key
needing its precise original type.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


def is_qsa_layer(layer: int, interval: int) -> bool:
    """engine/include/strata/core/geometry.hpp's `is_qsa_layer`: every `interval`-th layer (3, 7, ...
    for interval=4) is QSA (full attention); the rest are GDN. The loop is QSA-only."""
    return layer % interval == interval - 1


def bf16_bytes(a: np.ndarray) -> bytes:
    """float32 -> BF16, round-to-nearest-even (tools/q4geo_synth.py's `bf16_round`, transcribed as
    bytes instead of round-tripped through float32)."""
    u = np.ascontiguousarray(a, dtype="<f4").view("<u4").astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (u >> 16).astype("<u2").tobytes()


BF16_TYPE_ID = 30   # gguf_reader.py's GGML_TYPES[30] == "BF16"
F32_TYPE_ID = 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", required=True, help="source GGUF (any qwen4exp-family model)")
    ap.add_argument("--out", required=True, help="destination GGUF (overwritten if it exists)")
    ap.add_argument("--core-start", type=int, required=True, help="first looped layer (inclusive)")
    ap.add_argument("--core-end", type=int, required=True, help="one past the last looped layer")
    ap.add_argument("--num-passes", type=int, required=True, help="> 1; the engine's has_loop()")
    ap.add_argument("--gate-rank", type=int, default=64, help="the GRU gate's low-rank width (default: Inkling2Loop's own default)")
    ap.add_argument("--seed", type=int, default=0, help="for loop_msg_query and ctrl_down (irrelevant to the no-op property - see module docstring)")
    args = ap.parse_args()

    src = pathlib.Path(args.inp)
    g = GGUFFile(src)
    arch = g.metadata.get("general.architecture")
    if not arch:
        print("source has no general.architecture", file=sys.stderr)
        return 1
    p = arch + "."
    interval = g.metadata.get(p + "full_attention_interval")
    n_layers = g.metadata.get(p + "block_count")
    n_embd = g.metadata.get(p + "embedding_length")
    if interval is None or n_layers is None or n_embd is None:
        print(f"source is missing {p}full_attention_interval/block_count/embedding_length", file=sys.stderr)
        return 1
    if g.metadata.get(p + "loop.num_passes", 1) > 1:
        print("source already has loop.num_passes > 1 - this script does not re-loop an already-looped model", file=sys.stderr)
        return 1
    if not (0 <= args.core_start < args.core_end <= n_layers):
        print(f"--core-start/--core-end {args.core_start}..{args.core_end} is not a valid sub-range of "
              f"the {n_layers} layers", file=sys.stderr)
        return 1
    if args.num_passes <= 1:
        print("--num-passes must be > 1 (1 means the loop is off - ModelGeometry::has_loop())", file=sys.stderr)
        return 1
    bad = [l for l in range(args.core_start, args.core_end) if not is_qsa_layer(l, interval)]
    if bad:
        print(f"--core-start/--core-end includes GDN layer(s) {bad} (full_attention_interval={interval}) "
              "- the loop is QSA-only (engine/include/strata/artifact/gguf_reader.hpp)", file=sys.stderr)
        return 1

    w = GGUFWriter()
    for key, value in g.metadata.items():
        # GGUFWriter.add()'s own type inference defaults an int array to i32 (see the module
        # docstring on why this script does not try to preserve every key's EXACT original GGUF
        # type) - too narrow for some of this architecture's own 64-bit hash constants
        # (qwen4exp.ple.layer_multipliers; gguf_reader.py's `.metadata` does not keep the original
        # width to infer from). Widen to i64 whenever a value would not survive i32, rather than
        # letting struct.pack refuse the whole conversion on a key this script never needed to touch.
        if isinstance(value, list) and value and isinstance(value[0], int) and \
                any(not (-(2**31) <= v <= 2**31 - 1) for v in value):
            w.add(key, value, "array:i64")
        elif isinstance(value, int) and not (-(2**31) <= value <= 2**31 - 1):
            w.add(key, value, "i64")
        else:
            w.add(key, value)
    w.add(p + "loop.core_start", int(args.core_start), "u32")
    w.add(p + "loop.core_end", int(args.core_end), "u32")
    w.add(p + "loop.num_passes", int(args.num_passes), "u32")
    w.add(p + "loop.gate_rank", int(args.gate_rank), "u32")

    with open(src, "rb") as fh:
        for t in g.tensors:
            nb = t.expected_bytes()
            if nb is None:
                print(f"{t.name}: unknown block geometry for {t.type_name} (type id {t.type_id}), "
                      "cannot copy through unchanged", file=sys.stderr)
                return 1
            fh.seek(g.data_start + t.offset)
            raw = fh.read(nb)
            if len(raw) != nb:
                print(f"{t.name}: short read ({len(raw)} of {nb} B)", file=sys.stderr)
                return 1
            w.add_raw(t.name, t.shape, t.type_id, raw)

    rng = np.random.default_rng(args.seed)
    n_added = 0
    for layer in range(args.core_start, args.core_end):
        # [N, 2]: GGUF ne0=N (fastest), ne1=2 -> row-major numpy shape (2, N). Content is irrelevant
        # to the no-op property (see module docstring) - small and finite, as a plausible later-
        # trained scale, same recipe as q4geo_synth.py's generic small-value tensors.
        q = (0.02 * rng.standard_normal((2, n_embd))).astype("<f4")
        w.add_raw(f"blk.{layer}.loop_msg_query.weight", [n_embd, 2], F32_TYPE_ID, q.tobytes())
        n_added += 1
        for ch in ("attn", "mlp"):
            # [2N, rank] -> numpy (rank, 2N). Content is irrelevant too (multiplied by gain/forget,
            # both zero, below) - kept small-random rather than zero so a future fine-tune's gradient
            # through `gain`/`forget` does not start from an all-zero `gate` vector on every input.
            down = (0.02 * rng.standard_normal((args.gate_rank, 2 * n_embd))).astype("<f4")
            w.add_raw(f"blk.{layer}.loop_{ch}_ctrl_down.weight", [2 * n_embd, args.gate_rank],
                      BF16_TYPE_ID, bf16_bytes(down))
            # [rank, N] -> numpy (N, rank). ZERO, not small-random: this is what makes the gate the
            # identity at init (see module docstring) - the one property this script exists to give.
            zero = np.zeros((n_embd, args.gate_rank), dtype="<f4")
            w.add_raw(f"blk.{layer}.loop_{ch}_ctrl_gain.weight", [args.gate_rank, n_embd],
                      BF16_TYPE_ID, bf16_bytes(zero))
            w.add_raw(f"blk.{layer}.loop_{ch}_ctrl_forget.weight", [args.gate_rank, n_embd],
                      BF16_TYPE_ID, bf16_bytes(zero))
            n_added += 3

    out = pathlib.Path(args.out)
    w.write(out)
    print(f"wrote {out}: {len(g.tensors)} tensors copied through, {n_added} new loop tensor(s) "
          f"(layers {args.core_start}..{args.core_end}, {args.num_passes} passes, gate_rank {args.gate_rank}), "
          f"{out.stat().st_size / 1e9:.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
