"""Downloads of a model's missing companion files from its Hugging Face repository: the tokenizer, the MTP draft layer,
the Vision shard, the PLE table.  A download goes to `<file>.part` (resumed when it is there), is checked against the
published size and SHA-256 when they are pinned, and is renamed into place only when it is whole.

The abliterated community packs re-publish the official companion files byte for byte, so the official repository is
the default source; the model's own repository is tried first when its folder says which one it is (a README or a
`source.txt` with a huggingface.co address).
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import urllib.request
from pathlib import Path

OFFICIAL_REPO = "strata-engine/Qwen4-35B-A3B-Strata"
HF = "https://huggingface.co"
CHUNK = 1 << 20

#: file -> (bytes, sha256) of the official Qwen4-35B-A3B companions (strata_control/qwen4_family.FILES / TOKENIZER_FILES)
def pins() -> dict:
    out = {}
    try:
        from strata_control import qwen4_family as F
        out.update(F.FILES)
        out.update({f"tokenizer/{k}": v for k, v in F.TOKENIZER_FILES.items()})
    except Exception:                                    # noqa: BLE001
        pass
    return out


def repo_of_folder(folder: Path) -> str | None:
    """A huggingface.co repository named in the model folder's README.md / source.txt, if any."""
    for name in ("source.txt", "README.md", "readme.md"):
        try:
            text = (Path(folder) / name).read_text(encoding="utf-8", errors="replace")[:200_000]
        except OSError:
            continue
        m = re.search(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:/|\)|\s|$)", text)
        if m and "resolve" not in m.group(1):
            return m.group(1)
    return None


def url_for(repo: str, rel: str) -> str:
    return f"{HF}/{repo}/resolve/main/{rel}"


def download(url: str, dest: Path, *, size: int | None = None, sha256: str | None = None, progress=None, cancel=None, timeout: float = 30.0) -> Path:
    """`url` to `dest`, resumable; progress(done, total) about twice a second.  ValueError on a size or checksum mismatch."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "stradata-fetch"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if have and resp.status != 206:
            have = 0                                      # the server ignored the range: start over
        total = (have + int(resp.headers.get("Content-Length") or 0)) or size
        mode = "ab" if have else "wb"
        last = 0.0
        with open(part, mode) as out:
            done = have
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("download cancelled")
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                now = time.monotonic()
                if progress and now - last > 0.5:
                    last = now
                    progress(done, total)
    got = part.stat().st_size
    if size and got != size:
        raise ValueError(f"{dest.name}: {got:,} bytes, expected {size:,}; the partial file is kept, run the download again")
    if sha256:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        if h.hexdigest() != sha256:
            part.unlink(missing_ok=True)
            raise ValueError(f"{dest.name}: the checksum does not match the published file; it was deleted, try again")
    os.replace(part, dest)
    if progress:
        progress(got, got)
    return dest


def fetch_companion(rel: str, folder: Path, *, repo: str | None = None, progress=None, cancel=None, emit=print) -> Path:
    """One companion (`rel`: "Qwen4-35B-A3B-MTP.strata", "tokenizer/tokenizer.json", ...) into the model folder: from the
    folder's own repository first, then the official one.  Size and checksum are checked for pinned official files."""
    size, sha = pins().get(rel, (None, None))
    dest = Path(folder) / rel
    errors = []
    for source in [r for r in (repo or repo_of_folder(folder), OFFICIAL_REPO) if r]:
        try:
            emit(f"downloading {rel} from {source}")
            return download(url_for(source, rel), dest, size=size, sha256=sha, progress=progress, cancel=cancel)
        except InterruptedError:
            raise
        except Exception as exc:                          # noqa: BLE001 - the next source gets its turn
            errors.append(f"{source}: {exc}")
    raise RuntimeError(f"{rel} could not be downloaded: " + "; ".join(errors))
