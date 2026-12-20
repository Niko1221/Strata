"""Split the verified Muse Q4_K MoE into a metadata/trunk GGUF and an expert GGUF."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution"))
from dense_to_moe_gguf import GgufHeader, _align_up, _encode_string
from muse_practical import COMPACT_SHA
from muse_weight_io import model_io
from nemochonk_split_gguf import classify_tensor

CHUNK = 1 << 20


def header(model, tensors, index):
    records = [raw for _, raw in model.records] if index == 0 else []
    records += [_encode_string("split.no") + struct.pack("<IH", 2, index),
                _encode_string("split.count") + struct.pack("<IH", 2, 2),
                _encode_string("split.tensors.count") + struct.pack("<Ii", 5, len(model.tensors))]
    result = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(records)))
    result.extend(b"".join(records))
    offset = 0
    for t in tensors:
        result.extend(_encode_string(t.name))
        result.extend(struct.pack("<I", len(t.dims)))
        result.extend(struct.pack("<" + "Q"*len(t.dims), *t.dims))
        result.extend(struct.pack("<IQ", t.type_id, offset))
        offset += _align_up(t.nbytes(), model.alignment)
    result.extend(bytes(-len(result) % model.alignment))
    return bytes(result), offset


def stream(f, count):
    while count:
        data = f.read(min(count, CHUNK))
        if not data:
            raise EOFError("truncated GGUF")
        count -= len(data)
        yield data


@model_io()
def split(source, output, *, expected=COMPACT_SHA, reserve=4 << 30):
    model = GgufHeader(source)
    if (model.version != 3 or model.alignment != 32 or
            model.values.get("general.architecture") != "muse-glimmer" or
            model.values.get("muse-glimmer.expert_count") != 4 or
            any(k.startswith("split.") for k, _ in model.records)):
        raise ValueError("expected an unsplit Muse MoE-4 GGUF v3")
    ordered = sorted(model.tensors, key=lambda t: t.offset)
    role = {t.name: int(classify_tensor(t.name) == "experts") for t in ordered}
    if len(role) != len(ordered) or set(role.values()) != {0, 1}:
        raise ValueError("missing roles or duplicate tensors")
    groups = [[t for t in ordered if role[t.name] == r] for r in range(2)]
    headers, sizes = zip(*(header(model, group, r) for r, group in enumerate(groups)))
    output.mkdir(parents=True, exist_ok=True)
    names = [output / f"{source.stem}-{i:05d}-of-00002.gguf" for i in (1, 2)]
    temp = [p.with_suffix(".gguf.pending") for p in names]
    receipt = output / (source.stem + ".split.json")
    layout = receipt.with_suffix(".header")
    if any(os.path.lexists(p) for p in names + temp + [receipt, layout]):
        raise FileExistsError("choose a new output folder")
    if shutil.disk_usage(output).free < reserve + sum(sizes) + sum(map(len, headers)) + model.data_start:
        raise OSError("insufficient disk space")
    with source.open("rb") as f:
        original = f.read(model.data_start)
        h = hashlib.sha256(original)
        with ExitStack() as stack:
            files = [stack.enter_context(p.open("xb")) for p in temp]
            for out, data in zip(files, headers):
                out.write(data)
            for i, t in enumerate(ordered):
                if f.tell() != model.data_start + t.offset:
                    raise ValueError("unexpected gap in source")
                out = files[role[t.name]]
                for data in stream(f, _align_up(t.nbytes(), model.alignment)):
                    h.update(data)
                    out.write(data)
                if i % 32 == 0:
                    print("split", i, f.tell(), flush=True)
                    if shutil.disk_usage(output).free < reserve:
                        raise OSError("disk reserve reached")
            if f.read(1) or h.hexdigest() != expected:
                raise ValueError("unexpected source digest")
            for out in files:
                out.flush()
                os.fsync(out.fileno())
    # Reconstruct the original byte stream in memory, one chunk at a time.
    with ExitStack() as stack:
        readers = [stack.enter_context(p.open("rb")) for p in temp]
        checks = [hashlib.sha256(data) for data in headers]
        h = hashlib.sha256(original)
        for f, data in zip(readers, headers):
            if f.read(len(data)) != data:
                raise ValueError("shard header mismatch")
        for i, t in enumerate(ordered):
            r = role[t.name]
            for data in stream(readers[r], _align_up(t.nbytes(), model.alignment)):
                checks[r].update(data)
                h.update(data)
            if i % 64 == 0:
                print("verify", i, flush=True)
        if any(f.read(1) for f in readers) or h.hexdigest() != expected:
            raise ValueError("shard reconstruction mismatch")
    manifest = dict(source_sha256=expected, reconstructed_sha256=h.hexdigest(), shards=[
        dict(file=p.name, role=label, tensors=len(groups[i]), bytes=temp[i].stat().st_size,
             sha256=checks[i].hexdigest())
        for i, (p, label) in enumerate(zip(names, ("trunk", "experts")))])
    with layout.open("xb") as f:
        f.write(original)
        f.flush()
        os.fsync(f.fileno())
    if layout.read_bytes() != original:
        raise ValueError("original header readback mismatch")
    manifest["header_sha256"] = hashlib.sha256(original).hexdigest()
    for i in (1, 0):
        temp[i].rename(names[i])
    with receipt.open("x", encoding="utf8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


@model_io()
def restore(receipt, output, *, expected=COMPACT_SHA, reserve=4 << 30):
    """Reassemble the GGUF without reading the source or trusting manifest paths."""
    receipt = Path(receipt)
    if not receipt.name.endswith(".split.json"):
        raise ValueError("expected a .split.json receipt")
    manifest = json.loads(receipt.read_text(encoding="utf8"))
    layout = receipt.with_suffix(".header")
    original = layout.read_bytes()
    if (manifest["source_sha256"] != expected or
            hashlib.sha256(original).hexdigest() != manifest["header_sha256"]):
        raise ValueError("incorrect header or source identity")
    stem = receipt.name.removesuffix(".split.json")
    parts = [receipt.with_name(f"{stem}-{i+1:05d}-of-00002.gguf") for i in range(2)]
    payload = sum(p.stat().st_size - GgufHeader(p).data_start for p in parts)
    model = GgufHeader(layout, external_payload_bytes=payload)
    if len(original) != model.data_start or model.alignment != 32:
        raise ValueError("invalid original layout")
    ordered = sorted(model.tensors, key=lambda t: t.offset)
    size = len(original) + sum(_align_up(t.nbytes(), 32) for t in ordered)
    if os.path.lexists(output):
        raise FileExistsError(output)
    if shutil.disk_usage(output.parent).free < size + reserve:
        raise OSError("insufficient disk space")
    pending = output.with_suffix(output.suffix + ".pending")
    with ExitStack() as stack:
        readers = []
        for i in range(2):
            p = parts[i]
            group = [t for t in ordered if int(classify_tensor(t.name) == "experts") == i]
            data, length = header(model, group, i)
            f = stack.enter_context(p.open("rb"))
            if p.stat().st_size != len(data) + length or f.read(len(data)) != data:
                raise ValueError("incorrect shard layout")
            readers.append(f)
        h = hashlib.sha256(original)
        with pending.open("xb") as out:
            out.write(original)
            for t in ordered:
                if out.tell() != len(original) + t.offset:
                    raise ValueError("invalid tensor offset")
                f = readers[int(classify_tensor(t.name) == "experts")]
                for data in stream(f, _align_up(t.nbytes(), 32)):
                    out.write(data)
                    h.update(data)
            out.flush()
            os.fsync(out.fileno())
        if h.hexdigest() != expected:
            raise ValueError("reconstruction digest mismatch")
    with pending.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("restored GGUF readback mismatch")
    pending.rename(output)
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--restore", action="store_true", help="read the .split.json receipt and rebuild a GGUF")
    args = parser.parse_args()
    print((restore if args.restore else split)(args.source, args.output))
