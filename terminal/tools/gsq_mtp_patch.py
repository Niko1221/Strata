"""tools/gsq_mtp_patch.py - bring a GSQ-RCO model file (shard 1) from its December 4 weights of the draft layer to the December 7 ones, downloading only the changed bytes.

ISTA-DASLab replaced the draft layer (the block `blk.40`) inside each GSQ-RCO GGUF on 2026-12-07.  The rest of the file is byte for byte the same, and the block is the LAST
part of the file (one stretch from `--offset` to the end), so a file downloaded before that day becomes the new file by writing the new stretch over the old one: 464 MiB
instead of 13 to 16 GB.

    python tools/gsq_mtp_patch.py --file SHARD1.gguf --offset N --size TOTAL --sha256 NEWSHA --url URL [--url URL ...]

Every byte is checked.  The file is read once up to `--offset`; that part, followed by the stretch fetched from the new revision, must hash to `--sha256` (the SHA-256 Hugging Face
shows for the new file) BEFORE anything is written, so a file that is some other file, a damaged one or a server that sends wrong bytes is never touched.  After the write the
stretch is read back and the whole thing is checked again.  The state of the old stretch does not matter (old, new or half-written by an earlier stop): the part before it decides.

Exit codes: 0 the file is the new one (it was, or now is), 3 it is not a file this can fix (wrong size, or the part before the stretch is not the new file's: nothing was changed,
the normal download rules apply), 5 no connection (nothing changed), 6 the stretch could not be fetched or did not check (nothing changed), 7 the file could not be written (in
use, read-only: nothing is lost, the old stretch may be half-written and the next run completes it), 130 stopped.
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import hashlib
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mtp_fetch  # noqa: E402  (its range reader: a 206 with the range asked for, the network rule, the progress line the app shows)
from strata_control import netpolicy  # noqa: E402

OK, NOT_THIS_FILE, OFFLINE, FAILED, NOT_WRITABLE = 0, 3, 5, 6, 7
BLOCK = 16 << 20


def say(text: str) -> None:
    print(text, flush=True)


def hash_head(path: Path, offset: int, label: str, every: float = 10.0, clock=time.monotonic):
    """The SHA-256 state after the first `offset` bytes of the file (a running line every `every` seconds)."""
    h = hashlib.sha256()
    done, last = 0, clock()
    with open(path, "rb") as f:
        while done < offset:
            block = f.read(min(BLOCK, offset - done))
            if not block:
                raise OSError("the file is shorter than expected")
            h.update(block)
            done += len(block)
            if clock() - last >= every:
                last = clock()
                say("  checking %s: %d%%" % (label, 100 * done // max(offset, 1)))
    return h


def tail_of(path: Path, offset: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read()


def fetch_tail(urls, offset: int, size: int, workers: int) -> bytes:
    """The bytes offset..size-1 of the new file, from the first of `urls` that answers (each range is a 206 with exactly the range asked for)."""
    last = size - 1
    chunk = mtp_fetch.pick_chunk(size - offset, workers)
    problem = None
    for url in urls:
        mtp_fetch._PROGRESS[0] = mtp_fetch.Progress(size - offset, 0)
        try:
            return b"".join(mtp_fetch.ranged(url, offset, last, chunk, workers))
        except netpolicy.NetFailure as e:
            if e.kind == "offline":
                raise
            problem = e
        except (OSError, ValueError) as e:                  # IOError from check_range / a short read: the next address gets its turn
            problem = e
        say("  %s did not deliver the changed part (%s)" % (url.split("/")[2] if "//" in url else url, problem))
    raise problem if problem is not None else OSError("no address to read the changed part from")


def patch(path, offset: int, size: int, sha256: str, urls, workers: int = 4, label: str | None = None, clock=time.monotonic) -> int:
    path = Path(path)
    label = label or path.name
    try:
        have = path.stat().st_size
    except OSError as e:
        say("  %s: %s" % (label, e))
        return NOT_THIS_FILE
    if have != size or not 0 < offset < size:
        say("  %s is %d bytes, not %d: not the file this fixes" % (label, have, size))
        return NOT_THIS_FILE
    say("  checking %s (SHA-256 of the part before the draft layer, %.1f GB) ..." % (label, offset / 1e9))
    try:
        head = hash_head(path, offset, label, clock=clock)
        now = tail_of(path, offset)
    except OSError as e:
        say("  %s could not be read: %s" % (label, e))
        return FAILED
    already = head.copy()
    already.update(now)
    if already.hexdigest() == sha256:
        say("  %s already has the new draft layer" % label)
        return OK
    say("  %s has the earlier draft layer: fetching only the changed part (%.0f MiB of %.1f GB) ..." % (label, (size - offset) / 2 ** 20, size / 1e9))
    try:
        new = fetch_tail(urls, offset, size, workers)
    except netpolicy.NetFailure as e:
        say("  %s" % e)
        return OFFLINE if e.kind == "offline" else FAILED
    except (OSError, ValueError) as e:
        say("  the changed part could not be fetched: %s" % e)
        return FAILED
    finally:
        mtp_fetch._PROGRESS[0] = None
    if len(new) != size - offset:
        say("  the changed part is %d bytes, not %d" % (len(new), size - offset))
        return FAILED
    check = head.copy()
    check.update(new)
    if check.hexdigest() != sha256:
        # either the server sent other bytes than the new file's, or the part of THIS file before the changed stretch is not the new file's: nothing is written either way
        say("  the part of %s before the draft layer plus the fetched part is not the new file (SHA-256 %s...): nothing was changed" % (label, check.hexdigest()[:12]))
        return NOT_THIS_FILE
    try:
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(new)
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        say("  %s could not be written (%s): is a model using it?" % (label, e.strerror or e))
        return NOT_WRITABLE
    back = head.copy()
    back.update(tail_of(path, offset))
    if back.hexdigest() != sha256:
        say("  %s does not check after the write (SHA-256 %s...): it is left for the next run to complete" % (label, back.hexdigest()[:12]))
        return NOT_WRITABLE
    say("  %s now has the new draft layer (%d MiB written, SHA-256 %s... checked)" % (label, len(new) // 2 ** 20, sha256[:12]))
    return OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--offset", type=int, required=True, help="where the draft layer's stretch starts; it runs to the end of the file")
    ap.add_argument("--size", type=int, required=True, help="the size of the new (and the old) file")
    ap.add_argument("--sha256", required=True, help="the new file's SHA-256")
    ap.add_argument("--url", action="append", required=True, help="where the new file is (the whole file's address; only the stretch is read)")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    mtp_fetch.exit_with_parent()
    workers = a.workers or min(4, mtp_fetch.connections())
    try:
        return patch(a.file, a.offset, a.size, a.sha256.lower(), a.url, workers)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
