"""tools/qwen4_split_gguf.py - a trunk-view GGUF for Qwen4-35B-A3B, from the published Unsloth file.

The published file is llama.cpp's layout: `block_count` 41 (40 trunk layers + the in-file MTP block `blk.40`) and
merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).  Strata's qwen4exp layout wants the trunk
alone, with those tensors apart.  This tool writes one GGUF that is exactly that:

  * `qwen4exp.block_count` = trunk (block_count - nextn_predict_layers), and `nextn_predict_layers` is dropped;
    `attention.compress_ratios` and `attention.recurrent_layers` are cut to the trunk, so the engine's geometry
    guard reads 40 and every layer keeps its GDN/QSA kind.
  * the merged tensors are split along the output dimension (GGUF ne1) in llama.cpp's order
    (src/models/qwen4exp.cpp `create_merged`): qkv then gate, beta then alpha, down then inject.  A quantized row
    is self-contained - Q8_0/Q5_K/Q4_K/IQ4_XS all block along ne0 - so the parts are byte-exact slices of the
    source rows, not a re-quantization.
  * `blk.<trunk>.*` (the MTP block) and `per_layer_token_embd.weight` (the 20B n-gram table) are left out: the
    former is a separate drafter, the latter is read from the original file with `--ple-gguf`.
  * with `--iq1s-as-iq1m`, a routed-expert tensor (`blk.N.ffn_{gate,up,down}_exps.weight`) stored as IQ1_S is
    written as IQ1_M, which dequantizes to the same float32 values, bit for bit.  ISTA-DASLab's GSQ-RCO IQ2_S file
    keeps the gate/up experts of layers 1, 4 and 5 in IQ1_S; an engine build without IQ1_S expert kernels refuses
    them at start, and IQ1_M is a type the expert kernels take.  Both types use the same 2048-entry grid and the same
    +-0.125 delta; IQ1_M only stores them more finely: a 3-bit scale per 16 values (IQ1_S: per 32), a delta sign per 8
    values (IQ1_S: per 32) and the fp16 block scale spread over the top nibbles of its four scale words.  So each
    50-byte IQ1_S block maps to one 56-byte IQ1_M block that repeats its scale and sign (iq1s_to_iq1m).  Without the
    flag every tensor is copied as before, and the tool prints a one-line note when it copied routed IQ1_S experts.

  * trailing singleton dims are trimmed on write: some community converters (the Agentic387 fine-tune) store
    every copied tensor as n_dims 4 with trailing 1s; the engine's loaders ask for the official shapes
    (token_embd.weight is checked to be exactly 2-D), and a trailing 1 adds no bytes, so the output is the
    same data with the shapes trimmed.

    python tools/qwen4_split_gguf.py --gguf model-00001-of-00003.gguf --out model-trunk40.gguf

When the input is a numbered first shard, the tool reads every sibling shard needed to complete the model.  The output is a normal
single-shard GGUF.  Use it as `--native` (and `--native-dense-gguf` where that is wanted); `--ple-gguf` continues to point at the
file holding the PLE table (shard 2 for the published split files, shard 1 for a single-file bundle).  It is written as
`<out>.part` and renamed to `<out>` once whole, so a run stopped part way never leaves a short file under the name
setup reuses.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()


def merged_splits(meta: dict) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    n_embd = int(meta[p + "embedding_length"])
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out = {}
    for l in range(trunk):
        b = "blk.%d." % l
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out


IQ1_S_BYTES, IQ1_M_BYTES = 50, 56            # bytes per 256-value block (ggml's block_iq1_s / block_iq1_m)
ROUTED_EXPERTS = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")


def iq1s_to_iq1m(blocks: np.ndarray) -> np.ndarray:
    """IQ1_S blocks (any uint8 array of whole 50-byte blocks) -> the IQ1_M blocks (n, 56) with the same values.

    block_iq1_s: d (fp16) | qs[32] | qh[8] (uint16 per 32 values: index high bits 3 x 4, scale bits 12-14, delta sign 15).
    block_iq1_m: qs[32] | qh[16] (a byte per 16 values: index high bits 0-2 / 4-6, delta signs 3 / 7) | scales[4] (uint16:
    two 3-bit scales per 32 values in bits 0-11, nibble k of d in bits 12-15 of word k).  qs is the same; each IQ1_S
    scale and delta sign is repeated for the two halves / four eighths of its 32 values."""
    src = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, IQ1_S_BYTES)
    n = src.shape[0]
    d = np.ascontiguousarray(src[:, 0:2]).view("<u2").reshape(n)
    qh = np.ascontiguousarray(src[:, 34:50]).view("<u2").reshape(n, 8)
    hi = [((qh >> (3 * l)) & 7).astype(np.uint8) for l in range(4)]
    sign = ((qh >> 15) & 1).astype(np.uint8)
    scale = (qh >> 12) & 7
    out = np.empty((n, IQ1_M_BYTES), dtype=np.uint8)
    out[:, 0:32] = src[:, 2:34]
    qhm = out[:, 32:48].reshape(n, 8, 2)
    qhm[:, :, 0] = hi[0] | (sign << 3) | (hi[1] << 4) | (sign << 7)
    qhm[:, :, 1] = hi[2] | (sign << 3) | (hi[3] << 4) | (sign << 7)
    sc = np.empty((n, 4), dtype="<u2")
    for k in range(4):
        a, b = scale[:, 2 * k], scale[:, 2 * k + 1]
        sc[:, k] = a | (a << 3) | (b << 6) | (b << 9) | (((d >> (4 * k)) & 0xF) << 12)
    out[:, 48:56] = sc.view(np.uint8).reshape(n, 8)
    return out


def iq1s_tensor_to_iq1m(data: np.ndarray, chunk_blocks: int = 1 << 16) -> np.ndarray:
    """A reader tensor's IQ1_S bytes (last axis: whole rows of blocks) -> the IQ1_M bytes, same leading axes."""
    if data.shape[-1] % IQ1_S_BYTES:
        raise ValueError("an IQ1_S row of %d bytes is not whole blocks" % data.shape[-1])
    flat = data.reshape(-1, IQ1_S_BYTES)
    out = np.empty((flat.shape[0], IQ1_M_BYTES), dtype=np.uint8)
    for i in range(0, flat.shape[0], chunk_blocks):
        out[i:i + chunk_blocks] = iq1s_to_iq1m(flat[i:i + chunk_blocks])
    return out.reshape(*data.shape[:-1], data.shape[-1] // IQ1_S_BYTES * IQ1_M_BYTES)


def trimmed(data: np.ndarray, dims, tensor_type) -> np.ndarray:
    """`data` reshaped without the file's trailing singleton dims - the same bytes.

    A community converter (the Agentic387 fine-tune) wrote n_dims 4 with trailing 1s on every copied tensor.
    The engine's loaders ask for the official shapes - native_head.cpp's token_embd check is exactly two dims -
    so the writer is handed the trimmed shape.  Quantized and BF16 tensors reach the writer as byte-shape views
    (strata_gguf's reader), so the trimmed dims map through quant_shape_to_byte_shape first; a trailing 1 adds
    no bytes, and the byte-count check below proves the reshape cannot move one.
    """
    dims = [int(d) for d in dims]
    keep = len(dims)
    while keep > 1 and dims[keep - 1] == 1:
        keep -= 1
    if keep == len(dims):
        return data
    shape = tuple(reversed(dims[:keep]))
    if data.dtype == np.uint8:
        shape = tuple(gguf.quant_shape_to_byte_shape(shape, tensor_type))
    if data.nbytes != int(np.prod(shape)) * data.dtype.itemsize:
        raise ValueError("trimming changed the byte count - is this really a trailing-singleton file?")
    return data.reshape(shape)


def _split_paths(src: Path) -> list[Path]:
    """The sibling paths of a numbered first shard, or just `src` for an ordinary file."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", src.name)
    if not m:
        return [src]
    total = int(m.group(2))
    if total < 2:
        return [src]
    prefix = src.name[:m.start()]
    return [src.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def _field(reader, key: str, default=None):
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def _check_split(readers) -> str | None:
    """Check the split keys before combining tensors from sibling files."""
    if len(readers) < 2:
        return None
    count = len(readers)
    total = _field(readers[0], "split.tensors.count")
    for index, reader in enumerate(readers):
        if (_field(reader, "split.count") != count or _field(reader, "split.no") != index
                or (total is not None and _field(reader, "split.tensors.count") != total)):
            return f"split shard {index + 1} does not declare split.count={count}, split.no={index} and a consistent tensor count"
    if total is not None and sum(len(reader.tensors) for reader in readers) != total:
        return f"the {count} shards do not contain split.tensors.count={total} tensors"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iq1s-as-iq1m", action="store_true",
                    help="write IQ1_S routed-expert tensors as IQ1_M with the same values (for engine builds without IQ1_S expert kernels)")
    a = ap.parse_args()
    src = Path(a.gguf)
    paths = _split_paths(src)
    if len(paths) > 1 and paths[0] != src:
        print("choose shard 1 of the model; its name finds the other shards")
        return 1
    r = gguf.GGUFReader(str(src))
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    if n_mtp <= 0:
        print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)

    split_count = int(meta.get("split.count") or 0)
    declared = meta.get("split.tensors.count")
    first_names = {t.name for t in r.tensors}
    first_layers = {int(m.group(1)) for name in first_names if (m := re.match(r"^blk\.(\d+)\.", name))}
    first_missing = [i for i in range(trunk) if i not in first_layers] if trunk >= 4 else []
    # Deduplicated 2-shard Qwen4 GGUF catalog builds hold all trunk+MTP+core tensors in shard 1 and
    # ONLY the shared per_layer_token_embd.weight in shard 2 (stored under a canonical shard-2 name
    # and skipped by this tool anyway). Only require sibling shards when trunk/core tensors are missing
    # or shard 2+ holds more than that single skipped PLE tensor (#12639 follow-up).
    ple_only_in_shard2 = (
        split_count == 2
        and not first_missing
        and "per_layer_token_embd.weight" not in first_names
        and declared is not None
        and int(declared) == len(r.tensors) + 1
        and (
            trunk < 4
            or (
                {"token_embd.weight", "output.weight"} <= first_names
                and bool({"output_norm.weight", "output_hc_norm.weight"} & first_names)
            )
        )
    )
    need_siblings = split_count > 1 and not ple_only_in_shard2 and bool(
        first_missing or (declared is not None and int(declared) > len(r.tensors)))
    readers = [r]
    if need_siblings:
        missing = [path for path in paths[1:] if not path.is_file()]
        if len(paths) == 1 or missing:
            print("this file has %d parts, join them first (missing %s)"
                  % (split_count or len(paths), ", ".join(path.name for path in (missing or paths[1:])) or "siblings"))
            return 1
        try:
            readers.extend(gguf.GGUFReader(str(path)) for path in paths[1:])
        except (OSError, ValueError) as exc:
            print("could not read model shards: %s" % exc)
            return 1
        tensors = [t for reader in readers for t in reader.tensors]
        problem = _check_split(readers)
        if problem:
            print(problem)
            return 1
        seen = set()
        for tensor in tensors:
            if tensor.name in seen:
                print("%s: duplicate tensor %s" % (src.name, tensor.name))
                return 1
            seen.add(tensor.name)
    else:
        tensors = r.tensors

    # #8110: refuse a partial multi-part split shard whose trunk layers were cut across multiple files
    if trunk >= 4:
        seen_layers = {int(m.group(1)) for t in tensors if (m := re.match(r"^blk\.(\d+)\.", t.name))}
        missing_layers = [i for i in range(trunk) if i not in seen_layers]
        if missing_layers:
            if split_count > 1:
                print("this file has %d parts, join them first (missing trunk layers %s)"
                      % (split_count, ", ".join(str(x) for x in missing_layers[:6])))
            else:
                print("incomplete model file: missing trunk layers %s"
                      % (", ".join(str(x) for x in missing_layers[:6]),))
            return 1
    splits = merged_splits(meta)
    drop_prefix = "blk.%d." % trunk

    staged = a.out + ".part"
    w = gguf.GGUFWriter(staged, arch="qwen4exp")
    w.data_alignment = r.alignment
    written = transcoded = kept_iq1s = 0
    for key, f in r.fields.items():
        # The output is one shard: split.count / split.no / split.tensors.count of the source would make the
        # engine and the packer look for shards beside it.
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + "block_count":
            val = trunk
        elif key == p + "nextn_predict_layers":
            continue
        elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    for t in tensors:
        if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
            continue
        data = t.data
        if t.name in splits:
            rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            if rows <= 0:
                print("%s: no output rows" % t.name)
                return 1
            # row_bytes counts BYTES: a quantized tensor's view is already uint8, an F32/BF16 one is not.
            row_bytes = data.nbytes // rows
            flat = data.reshape(-1).view(np.uint8)
            for name, r0, r1 in splits[t.name]:
                part = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                w.add_tensor(name, part, raw_dtype=t.tensor_type)
                written += 1
        elif t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and ROUTED_EXPERTS.match(t.name) and a.iq1s_as_iq1m:
            w.add_tensor(t.name, iq1s_tensor_to_iq1m(data), raw_dtype=gguf.GGMLQuantizationType.IQ1_M)
            written += 1
            transcoded += 1
            print("%s: IQ1_S -> IQ1_M (the same values; %d -> %d bytes)"
                  % (t.name, data.nbytes, data.nbytes // IQ1_S_BYTES * IQ1_M_BYTES), flush=True)
        else:
            if t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and ROUTED_EXPERTS.match(t.name):
                kept_iq1s += 1
            elif t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and a.iq1s_as_iq1m:
                print("%s: IQ1_S, copied unchanged (not a routed-expert tensor)" % t.name)
            w.add_tensor(t.name, trimmed(data, t.shape, t.tensor_type), raw_dtype=t.tensor_type)
            written += 1
        if written % 64 == 0:
            print("%d tensors" % written, flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    try:
        w.write_tensors_to_file(progress=True)
    except TypeError:
        w.write_tensors_to_file()
    w.close()
    os.replace(staged, a.out)
    print("wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits%s"
          % (a.out, written, trunk, n_mtp, sum(len(v) for v in splits.values()),
             ", %d IQ1_S -> IQ1_M" % transcoded if a.iq1s_as_iq1m else ""))
    if kept_iq1s:
        print("note: %d routed-expert tensors are IQ1_S; an engine build without IQ1_S expert kernels refuses them at start. "
              "--iq1s-as-iq1m writes them as IQ1_M with the same values." % kept_iq1s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
