"""Stream isichan-ai's pinned Muse Q8_0 directly to a verified, all-active MoE-4.

The dense GGUF is never staged. Only the final model and its small source header
and receipt are retained. A .pending output is deliberately not a usable model.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
from urllib.request import Request, urlopen

import numpy as np

from dense_to_moe_gguf import (GgufHeader, _align_up, _encode_string, _plan,
                               _set_int_kv, ggml_nbytes, uniform_router_bytes)
from muse_weight_io import MuseBusyError, model_io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hakua"))
from muse_moe4_split import _Stream, _new_outputs, _pending, space

REPO = "isichan-ai/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
REVISION = "fe4f449dd3bbea04b5823d2e17442c7d35a8abff"
FILENAME = "Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILENAME}"
SIZE = 29_612_982_624
DIGEST = "63ac209e4249541432047d55e82dac1c681c6f07b1d84cd8b2ae8524d3bea867"
HEADER_SIZE = 13_138_272
HEADER_SHA = "7ff1f9957b98912b14e147fb586e468341eff1bda0dc5ff65c47324ffa6beb63"
MIB = 1 << 20
EXPERTS = 4
WIDTH = 4992


def fetch(start, end):
    """Only public, immutable HTTPS content. Never send a login or log a signed URL."""
    if not 0 <= start < end <= SIZE or end - start > 64 * MIB:
        raise ValueError("invalid range")
    req = Request(URL, headers={"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"})
    for attempt in range(9):
        try:
            with urlopen(req, timeout=60) as response:
                if (not response.geturl().startswith("https://") or response.status != 206
                        or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}"):
                    raise OSError("server did not return the requested range")
                data = response.read(end - start + 1)
                if len(data) != end - start:
                    raise OSError("short range")
                return data
        except (OSError, EOFError, ValueError, HTTPException) as error:
            print("range retry", start, end, type(error).__name__, attempt + 1, flush=True)
            if attempt == 8:
                raise OSError(f"range failure at {start}") from None
            time.sleep(min(15, 1 << attempt))


class Ranges:
    """Bounded network lookahead. One ordered consumer writes to one disk handle."""
    def __init__(self, executor, ahead, start=HEADER_SIZE, end=SIZE, step=32 * MIB):
        self.queue = deque()
        self.buf = memoryview(b"")
        self.pos = start
        self.executor = executor
        self.slices = iter((a, min(a + step, end)) for a in range(start, end, step))
        for _ in range(ahead):
            self.next_range()

    def next_range(self):
        item = next(self.slices, None)
        if item is not None:
            self.queue.append(self.executor.submit(fetch, *item))

    def take(self, count):
        while count:
            if not self.buf:
                if not self.queue:
                    raise EOFError("source ended before last tensor")
                self.buf = memoryview(self.queue.popleft().result())
                self.next_range()
            n = min(count, len(self.buf), 4 * MIB)
            piece, self.buf = self.buf[:n], self.buf[n:]
            self.pos += n
            count -= n
            yield piece


class XetReader:
    """One ordered Xet stream feeds the transform, independent of its network parallelism."""
    def __init__(self, stream, start):
        self.stream = iter(stream)
        self.buf = memoryview(b"")
        self.pos = start

    def take(self, count):
        while count:
            while not self.buf:
                try:
                    self.buf = memoryview(next(self.stream))
                except StopIteration:
                    raise EOFError("Xet stream ended early") from None
            n = min(count, len(self.buf), 4 * MIB)
            piece, self.buf = self.buf[:n], self.buf[n:]
            self.pos += n
            count -= n
            yield piece

    def finish(self):
        if self.buf or any(len(piece) for piece in self.stream):
            raise ValueError("Xet stream contains extra bytes")
        self.stream = iter(())


@contextmanager
def xet_download(concurrency, *, start=0, end=SIZE):
    """Explicit hf-xet 1.8 ordered stream. The buffer bound also applies at high concurrency."""
    import hf_xet
    from huggingface_hub import get_hf_file_metadata
    from huggingface_hub.utils._xet import refresh_xet_connection_info
    if type(concurrency) is not int or not 1 <= concurrency <= 512:
        raise ValueError("Xet concurrency must be in 1..512")
    options = {f"client.ac_{bound}_download_concurrency": concurrency for bound in ("initial", "max", "min")}
    options.update({"reconstruction.download_buffer_size": 512 * MIB,
                    "reconstruction.download_buffer_perfile_size": 512 * MIB,
                    "reconstruction.download_buffer_limit": 768 * MIB})
    config = hf_xet.XetConfig().with_config(options)
    applied = dict(config.items())
    if any(applied.get(k) != v for k, v in options.items()):
        raise RuntimeError("Xet did not apply the requested transfer limits")
    print("Xet", json.dumps(options, sort_keys=True), flush=True)
    meta = get_hf_file_metadata(URL, token=False)
    data = meta.xet_file_data
    if (meta.size != SIZE or meta.etag != DIGEST or meta.commit_hash != REVISION or not data or
            data.file_hash != "915466b37fd6dd00ae03638a5a28987b4bd62ca90057fb5d824fb39356a766f1"):
        raise ValueError("Xet identity mismatch")
    connection = refresh_xet_connection_info(file_data=data, headers={})
    session = hf_xet.XetSession(config)
    with session.new_download_stream_group(
        endpoint=connection.endpoint, token=connection.access_token,
        token_expiry_unix_secs=connection.expiration_unix_epoch,
        token_refresh_url=data.refresh_route, token_refresh_headers={}
    ) as group:
        stream = group.download_stream(hf_xet.XetFileInfo(data.file_hash, SIZE), start=start, end=end)
        reader = XetReader(stream, start)
        try:
            yield reader
            reader.finish()
        except BaseException:
            stream.cancel()
            raise


def plan(original):
    if len(original) != HEADER_SIZE or hashlib.sha256(original).hexdigest() != HEADER_SHA:
        raise ValueError("wrong dense header")
    reader = io.BytesIO(original)
    reader.size = SIZE
    model = GgufHeader(FILENAME, reader=reader)
    if (model.version != 3 or model.alignment != 32 or model.data_start != HEADER_SIZE
            or model.values.get("general.architecture") != "muse-glimmer"):
        raise ValueError("wrong architecture")
    cursor = model.data_start
    for item in model.tensors:
        if cursor != model.data_start + item.offset:
            raise ValueError("unexpected tensor order")
        cursor += item.nbytes()
        while len(item.dims) > 1 and item.dims[-1] == 1:
            item.dims.pop()
    if cursor != SIZE:
        raise ValueError("wrong source size")
    tensors, geometry = _plan(model, EXPERTS, 1)
    if set(geometry) != set(range(52)) or any(g != (6656, 19968, [WIDTH]*4) for g in geometry.values()):
        raise ValueError("unexpected FFN geometry")
    records = list(model.records)
    for key, value in (("expert_count", 4), ("expert_used_count", 4), ("expert_feed_forward_length", WIDTH)):
        _set_int_kv(records, "muse-glimmer." + key, value)
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(records)))
    header.extend(b"".join(raw for _, raw in records))
    offset = 0
    for t in tensors:
        if t.dense:
            if t.dense.type_id != 8:
                raise ValueError("FFN is not Q8_0")
            t.type_id = 8
        t.offset = offset
        header.extend(_encode_string(t.name))
        header.extend(struct.pack("<I", len(t.dims)))
        header.extend(struct.pack("<" + "Q"*len(t.dims), *t.dims))
        header.extend(struct.pack("<IQ", t.type_id, offset))
        count = ggml_nbytes(t.type_id, t.dims)
        if count != _align_up(count, 32):
            raise ValueError("unexpected tensor padding")
        offset += count
    header.extend(bytes(-len(header) % 32))
    return header, tensors, len(header) + offset


def down(data, n_embd=6656, width=WIDTH, inverse=False):
    """[embedding, expert, block, byte] ↔ [expert, embedding, block, byte]."""
    if n_embd <= 0 or width <= 0 or width % 32:
        raise ValueError("each expert must contain whole Q8_0 blocks")
    leading = (4, n_embd) if inverse else (n_embd, 4)
    src = np.frombuffer(data, "u1").reshape(*leading, width // 32, 34)
    out = src.swapaxes(0, 1).copy(order="C")
    scales = out[..., :2].view("<f2")
    with np.errstate(over="raise", invalid="raise", under="raise"):
        scales *= 0.25 if inverse else 4
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite Q8_0 scale")
    return memoryview(out).cast("B")


def read_chunks(stream, count):
    while count:
        n = min(count, 4 * MIB)
        data = stream.read(n)
        if len(data) != n:
            raise EOFError("truncated tensor")
        count -= n
        yield data


def verify(file, original, header, tensors, total, verbose=True):
    if file.size != total or file.read(len(header)) != header:
        raise ValueError("bad MoE header or size")
    sha = hashlib.sha256(header)
    restored = hashlib.sha256(original)
    for i, t in enumerate(tensors):
        if file.pos != len(header) + t.offset:
            raise ValueError("bad tensor offset")
        count = ggml_nbytes(t.type_id, t.dims)
        if t.role == "router":
            router = file.read(count)
            if router != uniform_router_bytes(t.n_embd, EXPERTS):
                raise ValueError("nonuniform expert weights")
            sha.update(router)
        elif t.role == "down":
            buf = b"".join(read_chunks(file, count))
            sha.update(buf)
            restored.update(down(buf, t.n_embd, t.stack_ff, inverse=True))
            del buf
        else:
            for chunk in read_chunks(file, count):
                sha.update(chunk)
                restored.update(chunk)
        if verbose and i % 64 == 0:
            print("verify", i, file.pos, flush=True)
    if file.read(1) or restored.hexdigest() != DIGEST:
        raise ValueError("inverse transform did not reproduce the dense source")
    return sha.hexdigest()


def resume_prefix(file, header, tensors, source_sha):
    """Hash the inverse of complete tensors and restart on the first unfinished one."""
    if file.read(len(header)) != header:
        raise ValueError("partial GGUF belongs to a different conversion")
    offset = HEADER_SIZE
    first = 0
    for t in tensors:
        count = ggml_nbytes(t.type_id, t.dims)
        if file.pos + count > file.size:
            break
        if t.role == "router":
            if file.read(count) != uniform_router_bytes(t.n_embd, EXPERTS):
                raise ValueError("invalid router in partial GGUF")
        elif t.role == "down":
            buf = b"".join(read_chunks(file, count))
            source_sha.update(down(buf, t.n_embd, t.stack_ff, inverse=True))
            del buf
            offset += count
        else:
            for data in read_chunks(file, count):
                source_sha.update(data)
            offset += count
        first += 1
    if first == len(tensors):
        raise ValueError("all tensors are present, refusing to overwrite")
    # An exclusive direct read prefetches a MiB at a time. Preserve the
    # valid prefix of the last sector before replaying the partial tensor.
    carry = file.pos % MIB
    file.pending = bytearray(file.file.append_at(file.pos - carry)[:carry])
    file.rest = b""
    print("resume", first, file.pos, offset, flush=True)
    return first, offset


@model_io()
def convert(path, workers, rate, check_only=False, dry_run=False, xet=0, resume=False):
    if not 1 <= workers <= 6 or not 1 <= rate <= 512:
        raise ValueError("invalid worker count or I/O rate")
    path = path.resolve()
    hdr = path.with_suffix(".dense-header")
    receipt = path.with_suffix(".receipt.json")
    reserve = 4 << 30
    started = time.monotonic()
    with ExitStack() as stack:
        if resume and (check_only or dry_run or not xet or os.name != "nt"):
            raise ValueError("resuming requires an Xet conversion on Windows")
        if check_only or resume:
            source = _Stream(stack, _pending(hdr) if resume else hdr, rate)
            if source.size != HEADER_SIZE:
                raise ValueError("bad sidecar")
            original = source.read(HEADER_SIZE)
        elif xet:
            remote = stack.enter_context(xet_download(xet, end=HEADER_SIZE if dry_run else SIZE))
            original = b''.join(remote.take(HEADER_SIZE))
        else:
            original = fetch(0, HEADER_SIZE)
        header, tensors, total = plan(original)
        print("output", total, "header", len(header), "tensors", len(tensors), flush=True)
        if dry_run:
            return
        if check_only:
            file = _Stream(stack, path, rate)
            out_hash = verify(file, original, header, tensors, total)
            info = _Stream(stack, receipt, rate)
            if info.size > MIB or json.loads(info.read(info.size)) != details(out_hash, total):
                raise ValueError("receipt mismatch")
            print("verified", out_hash)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        first = 0
        source_sha = hashlib.sha256(original)
        if resume:
            import uuid
            if any(os.path.lexists(f) for f in (path, hdr, receipt)):
                raise FileExistsError("refusing to replace an existing output")
            file = _Stream(stack, _pending(path), rate, reserve=reserve, resume_staging=True)
            if not len(header) <= file.size < total:
                raise ValueError("invalid pending file size")
            space(path.parent, total - file.size + HEADER_SIZE + 8*MIB, reserve)
            first, offset = resume_prefix(file, header, tensors, source_sha)
            remote = stack.enter_context(xet_download(xet, start=offset))
            tag = "." + uuid.uuid4().hex + ".pending"
            head, info = [_Stream(stack, p.with_name(p.name + tag), rate, create=True, reserve=reserve)
                          for p in (hdr, receipt)]
        else:
            _new_outputs([path, hdr, receipt], total + HEADER_SIZE, reserve)
            file, head, info = [_Stream(stack, _pending(p), rate, create=True, reserve=reserve)
                                for p in (path, hdr, receipt)]
            file.write(header)
        head.write(original)
        head.finish()
        if head.read(HEADER_SIZE) != original:
            raise ValueError("source header readback failed")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            if not xet:
                remote = Ranges(executor, workers)
            for i, t in enumerate(tensors[first:], first):
                if file.pos != len(header) + t.offset:
                    raise ValueError("bad tensor position")
                count = ggml_nbytes(t.type_id, t.dims)
                if t.role == "router":
                    file.write(uniform_router_bytes(t.n_embd, EXPERTS))
                    continue
                if remote.pos != HEADER_SIZE + (t.dense or t.source).offset:
                    raise ValueError("bad dense offset")
                if t.role == "down":
                    buf = b"".join(remote.take(count))
                    source_sha.update(buf)
                    file.write(down(buf))
                    del buf
                else:
                    for piece in remote.take(count):
                        source_sha.update(piece)
                        file.write(piece)
                if i % 8 == 0 or i < 3:
                    sec = time.monotonic() - started
                    print("convert", i, remote.pos, round(sec, 2),
                          round(remote.pos / MIB / sec, 2), "MiB/s", flush=True)
        if xet:
            remote.finish()
        if remote.pos != SIZE or source_sha.hexdigest() != DIGEST:
            raise ValueError("input does not match the pin")
        print("verified input", source_sha.hexdigest(), flush=True)
        file.finish()
        out_hash = verify(file, original, header, tensors, total)
        manifest = json.dumps(details(out_hash, total), indent=2).encode("utf8")
        info.write(manifest)
        info.finish()
        if info.read(len(manifest)) != manifest:
            raise ValueError("receipt readback failed")
        head.rename_to(hdr)
        file.rename_to(path)
        info.rename_to(receipt)
        print(manifest.decode(), flush=True)


def details(out_hash, size):
    return dict(repo=REPO, revision=REVISION, source=FILENAME, source_sha256=DIGEST,
                inverse_sha256=DIGEST, experts=4, used=4, expert_width=WIDTH, quant="Q8_0",
                bytes=size, sha256=out_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--resume", action="store_true", help="recover a private aligned Windows .gguf.pending with Xet")
    parser.add_argument("--xet", type=int, default=0, metavar="N", help="use hf-xet 1.8.2 ordered streams with fixed concurrency N")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mib-per-s", type=int, default=128)
    args = parser.parse_args()
    try:
        convert(args.output, args.workers, args.mib_per_s, args.verify, args.dry_run, args.xet, args.resume)
    except MuseBusyError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(75)
