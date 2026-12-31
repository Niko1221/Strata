"""Plan a pinned GGUF update from the live URL, with no published manifest.

`delta_manifest.py` needs the release to publish a manifest. Most repos do not, and Strata cannot ask
every one of them to.  This tool plans the same format-2 patch from information the client already has:
the pinned URL, the pinned size and hash, and the GGUF header and tensor table of the live file, read
by byte ranges (a few MB) instead of downloading it.  What it can settle without reading payload bytes:

  * a metadata or chat-template change: the header region differs, every weight tensor keeps its name,
    dtype, shape and length, and the payload below the header is the same bytes moved down the file.  A few
    reads spread over the payload show that (the shift check), and then one sample per tensor is enough to
    keep claiming it — the fetch is the moved header blocks, typically tens of KB (the real gemma
    chat-template pair: 96 KB fetched of 9.92 GB, assembled file hashing to the new pin);
  * a re-layout where some tensors changed dtype or shape: the unchanged ones are copied from the file
    on disk, the changed ones fetched;
  * a pair whose tensor names differ: not the same model — refused, `--force` included.

What it cannot know is where a same-size weight edit lives.  With an identical tensor table and the same
file length there is nothing structural to diff, and a client has no content oracle: Hugging Face's
resolve `ETag` is the Xet file hash, the tree API gives only the whole-file `lfs.oid`, and Xet has no
download-side chunk cache.  Measured on the published Gyro M v1 -> v2 patch (notes/delta-diff/
gyro-m-patch-analysis.md): the edit is 2.89 GB in 48 runs, inside tensor payloads, and a tensor-granular
plan would have fetched 14.33 GB — 4.96x the publisher's block patch.  So an identical layout is
refused, and the plan is emitted at *range* granularity, not tensor granularity, for the same reason.

The proof is unchanged from the published manifest: the assembled file must hash to the pinned SHA-256.
A probe that lies (a tensor changed where none of its samples landed) costs a failed patch and a full
download, never a wrong model.  Setup's call site is `setup.py::_delta_local_plan` (opt-in,
STRATA_DELTA_LOCAL=1, and only when no published manifest exists for the file).

    python tools/local_delta.py --local old.gguf --url https://huggingface.co/<repo>/resolve/<rev>/<name>.gguf \
        --to-sha256 <pin> --out plan.json [--force] [--token-env HF_TOKEN]
"""
from __future__ import annotations

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from delta_manifest import FETCH_CAP, _tensor_spans  # noqa: E402  (one request per fetch run; the span rule it uses)
from gguf_reader import GGUFFile                     # noqa: E402

import argparse
import json
import os
import pathlib
import urllib.request

HEADER_CHUNK = 1 << 16     # the header region is diffed at this granularity: a template edit is bytes, not pages
PROBE = 1 << 14            # one sample read's length: enough to see a whole-tensor change, small enough to pay for
PROBE_SLOTS = 4            # samples per tensor whose bytes are claimed unchanged
MAX_PROBE = 64 << 20       # whole-file probe budget; past it nothing can be claimed unchanged
SAMPLES = 64               # reads the payload-wide shift check spreads over the whole payload
MAX_PLAN_RATIO = 0.75      # a plan that fetches more than this fraction of the target is a download with extra steps


class Refused(Exception):
    """The file pair cannot be patched locally: the caller falls back to the plain download path."""


class RangeFile:
    """`read(n)` over byte ranges of a live URL, so a sequential GGUF header parse becomes a few ranged GETs.

    It keeps what it read (up to MAX_KEEP): the header and its tensor table are read once here and then needed
    again, byte for byte, to diff against the file on disk — a second read of 15 MB that costs nothing but patience."""

    MAX_KEEP = 64 << 20

    def __init__(self, fetch, size: int, chunk: int = HEADER_CHUNK):
        self.fetch, self.size, self.chunk = fetch, int(size), chunk
        self.pos = 0
        self.buf = b""
        self.off = 0
        self.kept = bytearray()

    def read(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n and self.pos < self.size:
            if self.off >= len(self.buf):
                take = min(self.chunk, self.size - self.pos)
                self.buf = self.fetch(self.pos, self.pos + take)
                self.off = 0
                if not self.buf:
                    raise OSError(f"the source gave nothing at byte {self.pos:,}")
                if len(self.kept) < self.MAX_KEEP:
                    self.kept += self.buf[:self.MAX_KEEP - len(self.kept)]
            take = min(n - len(out), len(self.buf) - self.off)
            out += self.buf[self.off:self.off + take]
            self.off += take
            self.pos += take
        return bytes(out)

    def upto(self, n: int) -> bytes:
        """The first `n` bytes of the source, from the kept reads and, only past what was kept, one more GET."""
        n = min(int(n), self.size)
        if len(self.kept) >= n:
            return bytes(self.kept[:n])
        return bytes(self.kept) + self.fetch(len(self.kept), n)


def _human_size(n: int) -> str:
    """A byte count in the unit a person reads, not one that rounds a 26 MB file to 0.0 GB."""
    for unit, div in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n:,} B"


def _local_bytes(local: pathlib.Path, off: int, length: int) -> bytes:
    with open(local, "rb") as f:
        f.seek(off)
        data = f.read(length)
    if len(data) != length:
        raise OSError(f"{local.name} ends at byte {off + len(data):,}, before {off + length:,}")
    return data


def plan(local: pathlib.Path, fetch, url: str, total: int, to_sha256: str,
         *, file_name: str | None = None, force: bool = False) -> dict:
    """The format-2 plan that turns `local` into the file the URL serves now.  Raises `Refused` when the
    two files are not the same model, when a size change needs a different dtype or shape (only `--force`
    may patch that), when the layout is identical and the change is inside the weights, or when the plan
    would fetch too much of the target to be worth patching."""
    total = int(total)
    reads = [0]

    def read_range(s: int, e: int) -> bytes:
        reads[0] += e - s                                     # every byte this planning step took off the wire
        return fetch(s, e)

    try:
        reader = RangeFile(read_range, total)
        rem = GGUFFile(None, reader=reader, size=total, label=url.rsplit("/", 1)[-1])
    except (ValueError, OSError) as e:
        raise Refused(f"the live file is not a GGUF this can read ({e})") from None
    try:
        loc = GGUFFile(local)
    except ValueError as e:
        raise Refused(f"{local.name} is not a GGUF this can read ({e})") from None
    if not loc.tensors or not rem.tensors:
        raise Refused("one of the two files has no tensors: there is nothing to compare weight by weight")
    names_a, names_b = {t.name for t in loc.tensors}, {t.name for t in rem.tensors}
    if names_a != names_b:
        raise Refused(f"not the same model: the tensor names differ ({len(names_a)} on disk, {len(names_b)} pinned)")
    local_size = local.stat().st_size
    if local_size != int(loc._size):
        raise Refused(f"{local.name} is {local_size:,} bytes but its header says {loc._size:,}")
    span_a = _tensor_spans(loc, local_size)
    span_b = _tensor_spans(rem, total)
    # GGUF tensors are laid out by payload offset; a writer may still list them in another order (a sharded
    # or re-quantized file does), and the copy plan needs the file's order, not the table's.
    order_a = sorted(loc.tensors, key=lambda t: t.offset)
    order_b = sorted(rem.tensors, key=lambda t: t.offset)
    same_layout = (local_size == total and loc.data_start == rem.data_start
                   and all(order_a[i].offset == order_b[i].offset
                           and order_a[i].type_id == order_b[i].type_id
                           and order_a[i].shape == order_b[i].shape for i in range(len(order_b))))
    remote_header = reader.upto(rem.data_start)
    if same_layout and remote_header == _local_bytes(local, 0, rem.data_start):
        raise Refused("the pinned file has the same tensor table and the same header as the file on disk: "
                      "whatever changed is inside the weights, and a client has no way to find where without a published manifest")

    runs: list = []
    probe_bytes = 0
    probed: set[str] = set()
    by_name = {t.name: t for t in loc.tensors}

    # A metadata change is a pure shift of the payload: the same weight bytes, moved down the file by however much
    # the header grew.  Proving that costs SAMPLES spread samples over the whole payload; when it holds, each
    # tensor needs one sample of its own instead of PROBE_SLOTS, because the global check has already seen the
    # payload as a whole.  When it does not hold (a re-layout or a requant), each tensor gets the full sampling.
    shift_ok = False
    pl_old, pl_new = local_size - loc.data_start, total - rem.data_start
    if pl_old == pl_new >= PROBE:
        step = max(PROBE, pl_new // SAMPLES)
        try:
            for x in range(0, pl_new - PROBE + 1, step):
                probe_bytes += PROBE
                if read_range(rem.data_start + x, rem.data_start + x + PROBE) != _local_bytes(local, loc.data_start + x, PROBE):
                    break
            else:
                shift_ok = True
        except (OSError, ValueError):
            shift_ok = False

    def fetch_run(lo: int, hi: int) -> None:
        off = lo
        while off < hi:
            length = min(FETCH_CAP, hi - off)
            runs.append({"dst": off, "len": length, "src": None})
            off += length

    def copy_run(dst: int, src: int, length: int) -> None:
        runs.append({"dst": dst, "len": length, "src": src})

    def unchanged(dst_off: int, src_off: int, length: int, name: str) -> bool:
        """Do the pinned tensor's bytes match the file on disk?  Sampled, not read: PROBE_SLOTS reads at spread
        offsets inside the tensor — one, when the payload-wide shift check has already matched — and the
        whole-file pin is what makes a wrong answer cost a download rather than a wrong model."""
        nonlocal probe_bytes
        if length == 0:
            return True
        if name in probed:
            return True
        take = min(PROBE, length)
        if take == length or shift_ok:
            chosen = [0]                      # the whole tensor is one sample, or the payload-wide check already saw it
        else:
            chosen = [i * (length - take) // (PROBE_SLOTS - 1) for i in range(PROBE_SLOTS)]
        if probe_bytes + take * len(chosen) > MAX_PROBE:
            return False                      # out of probe budget: nothing further can be claimed unchanged
        try:
            for s in chosen:
                probe_bytes += take
                if read_range(dst_off + s, dst_off + s + take) != _local_bytes(local, src_off + s, take):
                    return False
        except (OSError, ValueError):
            return False
        probed.add(name)
        return True

    # header and tensor table: diffed at HEADER_CHUNK so a template edit costs only the bytes it moved
    head_len = min(rem.data_start, local_size)
    local_header = _local_bytes(local, 0, head_len) if head_len else b""
    for start in range(0, head_len, HEADER_CHUNK):
        take = min(HEADER_CHUNK, head_len - start)
        if remote_header[start:start + take] == local_header[start:start + take]:
            copy_run(start, start, take)
        else:
            fetch_run(start, start + take)
    if rem.data_start > head_len:
        fetch_run(head_len, rem.data_start)

    # the payloads, in the new file's order: an unchanged tensor is copied from wherever it sits on disk
    cursor = rem.data_start
    loc_off = {t.name: t.offset for t in loc.tensors}
    for t in order_b:
        off = rem.data_start + t.offset
        length = span_b[t.name][1]
        if off > cursor:                           # alignment padding before the tensor
            pad = off - cursor
            same_place = loc.data_start == rem.data_start and span_a.get(t.name) and span_a[t.name][0] == t.offset \
                and span_a[t.name][1] == length
            if same_place and cursor + pad <= local_size:
                copy_run(cursor, cursor, pad)      # the padding of the same tensor at the same address
            else:
                fetch_run(cursor, off)
        lt = by_name[t.name]
        src_off = loc.data_start + lt.offset       # where the same tensor's bytes sit in the file on disk
        if (lt.type_id, lt.shape) != (t.type_id, t.shape):
            if not force:
                raise Refused(f"{t.name} changed type or shape ({lt.type_id}/{lt.shape} on disk, "
                              f"{t.type_id}/{t.shape} pinned): that is a re-quantization, not an update")
            fetch_run(off, off + length)
        elif span_a[t.name][1] == length and unchanged(off, src_off, length, t.name):
            copy_run(off, src_off, length)
        else:
            fetch_run(off, off + length)
        cursor = off + length
    if cursor < total:                             # trailing padding
        fetch_run(cursor, total)

    merged = []
    for r in runs:                                 # merge copy runs that are consecutive in both files
        m = merged[-1] if merged else None
        if m and m["src"] is not None and r["src"] is not None \
                and r["dst"] == m["dst"] + m["len"] and r["src"] == m["src"] + m["len"]:
            m["len"] += r["len"]
            continue
        merged.append(dict(r))
    seen = 0
    for r in merged:                               # the run list must cover the target exactly, in order
        if int(r["dst"]) != seen or int(r["len"]) <= 0:
            raise Refused(f"the plan is not a cover of the target file at byte {seen:,}")
        seen += int(r["len"])
    if seen != total:
        raise Refused(f"the plan covers {seen:,} of {total:,} bytes")
    fetched = sum(r["len"] for r in merged if r["src"] is None)
    header_fetch = sum(r["len"] for r in merged if r["src"] is None and r["dst"] < rem.data_start)
    if not force and fetched > MAX_PLAN_RATIO * total:
        raise Refused(f"the plan would fetch {_human_size(fetched)} of {_human_size(total)} "
                      f"({fetched / total:.1%}): a full download is cheaper than this patch")
    return {"format": 2, "provisional": True, "planner": "local",
            "file": file_name or local.name, "url": url,
            "src_total": local_size, "total": total,
            "from_sha256": "", "to_sha256": to_sha256,
            "fetch_cap": FETCH_CAP, "fetched_bytes": fetched, "header_fetch": header_fetch,
            "probe_bytes": probe_bytes, "plan_bytes": reads[0], "shift_ok": shift_ok, "runs": merged}


def http_range(url: str, token: str | None):
    """A `fetch(start, end)` over plain HTTP, with the token attached when one is given (Hugging Face's CDN
    refuses an unauthenticated ranged GET of a gated file, and Strata passes its own token the same way)."""
    def fetch(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": f"bytes={start}-{end - 1}"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise OSError(f"HTTP {r.status}, not 206, for bytes {start}-{end - 1}")
            data = r.read(end - start)
        if len(data) != end - start:
            raise OSError(f"the server sent {len(data)} bytes of the range {start}-{end - 1}, not {end - start}")
        return data
    return fetch


def live_size(url: str, token: str | None = None) -> int:
    """The length of what the URL serves now, from one 1-byte range GET's Content-Range."""
    req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": "bytes=0-0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    cr = urllib.request.urlopen(req, timeout=60).headers.get("Content-Range", "")
    if "/" in cr:
        return int(cr.rsplit("/", 1)[1])
    raise OSError(f"the server did not report a total length (Content-Range {cr!r})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="plan a pinned GGUF update from the live URL, no manifest needed")
    ap.add_argument("--local", required=True, type=pathlib.Path, help="the GGUF on disk (the FROM file)")
    ap.add_argument("--url", required=True, help="the URL of the pinned version (the TO file)")
    ap.add_argument("--to-sha256", default="", help="the pinned whole-file hash, recorded in the plan for the record")
    ap.add_argument("--size", type=int, default=None, help="the target's length (default: ask the server)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="write the plan here (default: print it)")
    ap.add_argument("--file", default=None, help="the name the plan is filed under")
    ap.add_argument("--force", action="store_true", help="allow a dtype or shape change, and a plan that fetches most of the file")
    ap.add_argument("--token-env", default="HF_TOKEN", help="environment variable holding the access token (empty for none)")
    a = ap.parse_args(argv)
    token = os.environ.get(a.token_env or "")
    fetch = http_range(a.url, token)
    total = a.size or live_size(a.url, token)
    try:
        man = plan(a.local, fetch, a.url, total, a.to_sha256, file_name=a.file, force=a.force)
    except Refused as e:
        print(f"no local delta: {e}", file=sys.stderr)
        return 2
    body = json.dumps(man, indent=1)
    if a.out:
        a.out.write_text(body, encoding="utf-8")
    print(f"plan for {man['file']}: {man['fetched_bytes'] / 1e6:.1f} MB fetched "
          f"({man['fetched_bytes'] / man['total']:.2%} of {man['total'] / 1e9:.1f} GB), "
          f"header {man['header_fetch'] / 1e6:.2f} MB of it, {(man['total'] - man['fetched_bytes']) / 1e9:.1f} GB copied "
          f"from disk; planning itself read {man['plan_bytes'] / 1e6:.1f} MB "
          f"({(man['plan_bytes'] + man['fetched_bytes']) / man['total']:.2%} of the file over the wire in all), "
          f"{len(man['runs'])} runs -> {a.out if a.out else 'stdout'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
