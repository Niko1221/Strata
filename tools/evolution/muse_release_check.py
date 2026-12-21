"""Read the pinned Dense and compact Q4_K files in separate, bounded passes.

The source directory may list tensors in a different order from the data.
Record the Dense SHA-256 per tensor as well as for the entire file. Remove
the four expert stacks' padding and invert the down scale before hashing the
corresponding Dense-order bytes. Only one down matrix is buffered at a time.
"""
import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
import time

from dense_to_moe_gguf import GgufHeader, uniform_router_bytes, _set_int_kv
from muse_compare import DENSE_SHA
from muse_practical import COMPACT_SHA
from muse_weight_io import model_io
from verify_muse_q4 import unpack_down, unpack_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hakua"))
from muse_moe4_split import CHUNK, _Stream


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_disk_reserve():
    """The direct reader already checks RAM and commit before each block."""
    if os.name == "nt":
        for drive, gib in (("C:/", 5), ("D:/", 4)):
            if (drive == "C:/" or Path(drive).exists()) and shutil.disk_usage(drive).free <= gib << 30:
                raise OSError("disk space below the release reserve")


def identity(path):
    s = path.stat()
    return dict(device=str(s.st_dev), inode=str(s.st_ino), modified_ns=str(s.st_mtime_ns), size=s.st_size)


class Checked:
    """File facade for the reverse transforms. The actual stream only advances."""
    def __init__(self, stream, name):
        self.raw = stream
        self.name = name
        self.digest = hashlib.sha256()
        self.report_at = 512 * CHUNK
        self.reserve_at = 32 * CHUNK
        self.down_buffer = BytesIO()
        self.start = time.monotonic()

    def read(self, n):
        block = self.raw.read(n)
        if len(block) != n:
            raise EOFError("short read")
        self.digest.update(block)
        if self.raw.pos >= self.reserve_at:
            check_disk_reserve()
            self.reserve_at = self.raw.pos + 32 * CHUNK
        if self.raw.pos >= self.report_at:
            print(self.name, self.raw.pos, "of", self.raw.size,
                  "seconds", round(time.monotonic()-self.start, 1), flush=True)
            self.report_at += 512 * CHUNK
        return block

    def seek(self, pos):
        require(pos == self.raw.pos, "unexpected tensor offset")

    def chunks(self, size):
        while size > 0:
            part = self.read(min(CHUNK, size))
            size -= len(part)
            yield part


def unstack(reader, role, size, rows):
    if role == "down":
        require(size == 4 * rows * 20 * 144, "down stack size mismatch")
        # Overwrite one matrix for all 52 layers. Do not truncate and
        # reallocate it on each layer or re-read the file in Dense order.
        buf = reader.down_buffer
        buf.seek(0)
        for piece in reader.chunks(size):
            buf.write(piece)
        require(buf.tell() == size, "incomplete down matrix")
        yield from unpack_down(buf, 0, rows)
    elif role in ("gate", "up"):
        require(size == 4 * 20 * rows * 144, "gate/up stack size mismatch")
        yield from unpack_rows(reader, reader.raw.pos, rows)
    else:
        raise ValueError("unknown expert role")


def manifest(records):
    h = hashlib.sha256()
    for _, raw in records:
        h.update(raw)
    return h.hexdigest()


def check_file(path, kind, mib_per_s, reference=None):
    packed = kind == "moe"
    require(kind in ("dense", "moe") and (reference is not None) == packed, "invalid pass")
    if packed:
        require(reference["sha256"] == DENSE_SHA and reference["kind"] == "dense",
                "not the pinned Dense audit")
    before = identity(path)
    require(before["size"] == (15990857600 if packed else 15686273440), "unexpected file length")
    expected = COMPACT_SHA if packed else DENSE_SHA
    digests = {}
    routers = set()
    check_disk_reserve()
    with model_io(), ExitStack() as stack:
        src = _Stream(stack, path, mib_per_s)
        header = GgufHeader(path, reader=src)
        require(header.version == 3 and header.alignment == 32 and
                header.values["general.architecture"] == "muse-glimmer" and
                header.values["muse-glimmer.block_count"] == 52, "wrong model layout")
        require(len(header.tensors) == (783 if packed else 731), "wrong tensor count")
        records = list(header.records)
        if not packed:
            for key, value in (("expert_count", 4), ("expert_used_count", 4), ("expert_feed_forward_length", 5120)):
                _set_int_kv(records, "muse-glimmer." + key, value)
        elif manifest(records) != reference["moe_metadata_sha256"]:
            raise ValueError("metadata differs beyond the three expected expert fields")
        src.rewind()
        f = Checked(src, kind)
        stack.enter_context(f.down_buffer)
        f.read(header.data_start)
        for t in sorted(header.tensors, key=lambda t: t.offset):
            f.seek(header.data_start + t.offset)
            name = t.name
            n = t.nbytes()
            dt, shape = t.type_id, t.dims
            if packed and name.endswith(".ffn_gate_inp.weight"):
                require(dt == 0 and shape == [6656, 4] and name not in routers, "wrong router")
                require(f.read(n) == uniform_router_bytes(6656, 4), "nonuniform router")
                routers.add(name)
                continue
            digest = hashlib.sha256()
            if packed and name.endswith("_exps.weight"):
                role = name.split(".")[-2].removeprefix("ffn_").removesuffix("_exps")
                down = role == "down"
                require(dt == 12 and shape == ([5120, 6656, 4] if down else [6656, 5120, 4]),
                        "invalid dimensions for " + name)
                for data in unstack(f, role, n, 6656):
                    digest.update(data)
                name = name.removesuffix("_exps.weight") + ".weight"
                shape = [19968, 6656] if down else [6656, 19968]
            else:
                for data in f.chunks(n):
                    digest.update(data)
            require(name not in digests, "duplicate tensor")
            digests[name] = [dt, shape, digest.hexdigest()]
            if packed:
                require(digests[name] == reference["tensors"].get(name), "tensor differs: " + name)
        require(src.pos == src.size, "unexpected trailing bytes")
        actual = f.digest.hexdigest()
        require(actual == expected, f"{kind} SHA-256 mismatch")
        if packed:
            require(routers == {f"blk.{i}.ffn_gate_inp.weight" for i in range(52)}, "wrong router list")
            require(digests == reference["tensors"], "incomplete inverse")
    require(before == identity(path), "file changed")
    return dict(kind=kind, sha256=actual, identity=before, moe_metadata_sha256=manifest(records),
                tensors=digests, routers=len(routers), source_sha256=DENSE_SHA, matched=packed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("dense", "moe"))
    ap.add_argument("model", type=Path)
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--mib-per-s", type=int, default=24)
    a = ap.parse_args()
    if a.receipt.exists() or not 1 <= a.mib_per_s <= 256:
        ap.error("provide an unused receipt and a rate from 1 to 256 MiB/s")
    ref = json.loads(a.reference.read_bytes()) if a.reference else None
    result = check_file(a.model.resolve(strict=True), a.kind, a.mib_per_s, ref)
    with a.receipt.open("x", encoding="utf8") as stream:
        print(json.dumps(result, separators=(",", ":")), file=stream)
    print(result["kind"], result["sha256"], len(result["tensors"]), result["routers"], flush=True)
