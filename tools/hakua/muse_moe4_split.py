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
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution"))
from dense_to_moe_gguf import GgufHeader, _align_up, _encode_string
from muse_practical import COMPACT_SHA
from muse_digest import direct_blocks
from muse_weight_io import MuseBusyError, model_io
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


def space(directory, size, reserve):
    if os.name == "nt":
        reserve = max(reserve, (5 if directory.resolve().drive.lower() == "c:" else 4) << 30)
    if shutil.disk_usage(directory).free < size + reserve:
        raise OSError("insufficient disk space for Muse files and reserve")


class _Stream:
    """Sequential access only. Keep one exclusive handle from creation through readback and rename."""
    def __init__(self, stack, path, rate, *, create=False, reserve=0, resume_staging=False):
        if type(rate) is not int or rate < 1:
            raise ValueError("expected a positive integer MiB/s limit")
        self.path = path
        self.rate = rate * CHUNK
        self.reserve = reserve
        self.pending = bytearray()
        self.rest = b""
        self.pos = 0
        if os.name == "nt":
            options = {"resume_staging": True} if resume_staging else {}
            self.file = stack.enter_context(direct_blocks(path, create_new=create, **options))
            self.size = self.file.length
        else:
            if resume_staging:
                raise ValueError("exclusive resume requires Windows")
            self.file = stack.enter_context(path.open("xb+" if create else "rb"))
            self.size = os.fstat(self.file.fileno()).st_size

    def _pace(self, start, n):
        delay = start + n / self.rate - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def read(self, count):
        if not 0 <= count <= 64 << 20:
            raise ValueError("invalid Muse read size")
        result = bytearray()
        while len(result) < count:
            if not self.rest:
                start = time.monotonic()
                self.rest = self.file.read_block() if os.name == "nt" else self.file.read(CHUNK)
                if not self.rest:
                    break
                self._pace(start, len(self.rest))
            take = min(count - len(result), len(self.rest))
            result.extend(self.rest[:take])
            self.rest = self.rest[take:]
        self.pos += len(result)
        return result

    def _write_pending(self):
        space(self.path.parent, CHUNK, self.reserve)
        start = time.monotonic()
        if os.name == "nt":
            self.file.write_block(self.pending)
        elif self.file.write(self.pending) != len(self.pending):
            raise OSError("short write")
        self._pace(start, len(self.pending))
        self.pending.clear()

    def write(self, data):
        data = memoryview(data)
        self.pos += len(data)
        while data:
            n = min(CHUNK - len(self.pending), len(data))
            self.pending.extend(data[:n])
            data = data[n:]
            if len(self.pending) == CHUNK:
                self._write_pending()

    def rewind(self):
        self.rest = b""
        if os.name == "nt":
            self.file.rewind()
        else:
            self.file.seek(0)
        self.pos = 0

    def finish(self):
        if self.pending:
            self._write_pending()
        if os.name == "nt":
            self.file.finish()
            self.size = self.file.length
        else:
            self.file.flush()
            os.fsync(self.file.fileno())
            self.size = os.fstat(self.file.fileno()).st_size
            self.file.seek(0)
        if self.size != self.pos:
            raise OSError("unexpected output length")
        self.pos = 0

    def rename_to(self, dest):
        if os.name == "nt":
            self.file.rename_new(dest)
        else:
            os.link(self.path, dest)  # fail if another writer took the name
            self.path.unlink()


def _paths(receipt):
    if not receipt.name.endswith(".split.json"):
        raise ValueError("expected a .split.json receipt")
    stem = receipt.name.removesuffix(".split.json")
    return [receipt.with_name(f"{stem}-{i:05d}-of-00002.gguf") for i in (1, 2)]


def _pending(path):
    return path.with_suffix(path.suffix + ".pending")


def _new_outputs(paths, size, reserve):
    if any(os.path.lexists(p) or os.path.lexists(_pending(p)) for p in paths):
        raise FileExistsError("choose a new output folder")
    space(paths[0].parent, size + CHUNK * len(paths), reserve)


def _plan(model):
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
    layout = []
    pos = 0
    for t in ordered:
        if t.offset != pos:
            raise ValueError("unexpected tensor gap")
        count = _align_up(t.nbytes(), model.alignment)
        layout.append((role[t.name], count))
        pos += count
    return layout, groups, headers, sizes


def _check(parts, names, original, plan, expected, out=None):
    layout, groups, headers, sizes = plan
    checks = [hashlib.sha256(data) for data in headers]
    for part, data, size in zip(parts, headers, sizes):
        if part.size != len(data) + size or part.read(len(data)) != data:
            raise ValueError("incorrect shard layout")
    h = hashlib.sha256(original)
    if out is not None:
        out.write(original)
    for i, (r, count) in enumerate(layout):
        for data in stream(parts[r], count):
            checks[r].update(data)
            h.update(data)
            if out is not None:
                out.write(data)
        if i % 64 == 0:
            print("verify", i, flush=True)
    if any(f.read(1) for f in parts) or h.hexdigest() != expected:
        raise ValueError("shard reconstruction mismatch")
    return dict(source_sha256=expected, reconstructed_sha256=h.hexdigest(), shards=[
        dict(file=p.name, role=label, tensors=len(groups[i]), bytes=parts[i].size,
             sha256=checks[i].hexdigest())
        for i, (p, label) in enumerate(zip(names, ("trunk", "experts")))],
        header_sha256=hashlib.sha256(original).hexdigest())


@model_io()
def split(source, output, *, expected=COMPACT_SHA, reserve=4 << 30, mib_per_s=128):
    with ExitStack() as stack:
        f = _Stream(stack, source, mib_per_s)
        model = GgufHeader(source, reader=f)
        plan = _plan(model)
        layout, _, headers, sizes = plan
        if f.size != model.data_start + sum(sizes):
            raise ValueError("unexpected source length")
        output.mkdir(parents=True, exist_ok=True)
        receipt = output / (source.stem + ".split.json")
        names = _paths(receipt)
        targets = names + [receipt.with_suffix(".header"), receipt]
        _new_outputs(targets, f.size + sum(map(len, headers)) + CHUNK, reserve)
        files = [_Stream(stack, _pending(p), mib_per_s, create=True, reserve=reserve) for p in targets]
        f.rewind()
        original = f.read(model.data_start)
        h = hashlib.sha256(original)
        for out, data in zip(files[:2], headers):
            out.write(data)
        for i, (r, count) in enumerate(layout):
            for data in stream(f, count):
                h.update(data)
                files[r].write(data)
            if i % 32 == 0:
                print("split", i, f.pos, flush=True)
        if f.read(1) or h.hexdigest() != expected:
            raise ValueError("unexpected source digest")
        for part in files[:2]:
            part.finish()
        manifest = _check(files[:2], names, original, plan, expected)
        for file, data in zip(files[2:], (original, json.dumps(manifest, indent=2).encode("utf8"))):
            file.write(data)
            file.finish()
            if file.read(len(data)) != data:
                raise ValueError("split sidecar readback mismatch")
        # No completed receipt until every verified dependency is in place.
        for i in (1, 0, 2, 3):
            files[i].rename_to(targets[i])
        return manifest


@model_io()
def verify(receipt, *, expected=COMPACT_SHA, mib_per_s=128, output=None, reserve=4 << 30):
    """Reconstruct the digest without the original source. Only restore() creates a GGUF."""
    receipt = Path(receipt)
    names = _paths(receipt)
    path = receipt.with_suffix(".header")
    with ExitStack() as stack:
        parts = [_Stream(stack, p, mib_per_s) for p in names]
        info = _Stream(stack, receipt, mib_per_s)
        header_file = _Stream(stack, path, mib_per_s)
        if info.size > CHUNK or header_file.size > 64 << 20:
            raise ValueError("unexpected split sidecar length")
        manifest = json.loads(info.read(info.size))
        original = header_file.read(header_file.size)
        if (manifest["source_sha256"] != expected or
                hashlib.sha256(original).hexdigest() != manifest["header_sha256"]):
            raise ValueError("incorrect header or source identity")
        header_file.rewind()
        model = GgufHeader(path, external_payload_bytes=sum(p.size for p in parts), reader=header_file)
        if len(original) != model.data_start:
            raise ValueError("invalid original layout")
        plan = _plan(model)
        size = len(original) + sum(plan[3])
        out = None
        if output is not None:
            _new_outputs([output], size, reserve)
            out = _Stream(stack, _pending(output), mib_per_s, create=True, reserve=reserve)
        checked = _check(parts, names, original, plan, expected, out)
        if manifest != checked:
            raise ValueError("split receipt does not match the verified pair")
        if out is not None:
            out.finish()
            h = hashlib.sha256()
            for data in stream(out, size):
                h.update(data)
            if out.read(1) or h.hexdigest() != expected:
                raise ValueError("restored GGUF readback mismatch")
            out.rename_to(output)
        return checked


def restore(receipt, output, *, expected=COMPACT_SHA, reserve=4 << 30, mib_per_s=128):
    return verify(receipt, expected=expected, output=output, reserve=reserve,
                  mib_per_s=mib_per_s)["reconstructed_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--restore", action="store_true", help="explicitly rebuild a GGUF from a receipt")
    group.add_argument("--verify", action="store_true", help="check a receipt and both shards without writing")
    parser.add_argument("--mib-per-s", type=int, default=128)
    args = parser.parse_args()
    if args.verify != (args.output is None) or args.mib_per_s < 1:
        parser.error("supply a positive rate and an output path only for split or restore")
    try:
        if args.verify:
            result = verify(args.source, mib_per_s=args.mib_per_s)
        else:
            result = (restore if args.restore else split)(args.source, args.output, mib_per_s=args.mib_per_s)
    except MuseBusyError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 75
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
