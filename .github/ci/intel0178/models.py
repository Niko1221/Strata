"""Model downloads of the Intel Linux check: pinned sizes and SHA-256 from the branch's own terminal/strata_control tables (qwen4_family, drafting), a persistent cache, resume, verify after the download.

usage: models.py <repo> <cache dir> <set>...       sets: compact, ud, gsq, df2
Nothing here is uploaded anywhere; the cache stays on the runner.  Never prints a token (none is used: every file is public).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

HF = "https://huggingface.co"
STRATA_REPO_BASE = HF + "/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dest: Path, size: int, sha: str, log=print) -> Path:
    """Download `url` to `dest` (resumable), then check its size and SHA-256.  A file already there with a `.verified` stamp of the same size is trusted."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    stamp = dest.with_name(dest.name + ".verified")
    if dest.is_file() and dest.stat().st_size == size and stamp.is_file() and stamp.read_text().strip() == sha:
        log(f"have {dest.name} ({size / 1e9:.2f} GB, verified before)")
        return dest
    part = dest.with_name(dest.name + ".part")
    if dest.is_file() and dest.stat().st_size == size:
        part = dest
    else:
        t0 = time.time()
        have = part.stat().st_size if part.is_file() else 0
        log(f"fetch {dest.name} ({size / 1e9:.2f} GB, resume at {have / 1e9:.2f} GB) from {url.split('/resolve/')[0].split('huggingface.co/')[-1]}")
        for attempt in range(1, 6):
            rc = subprocess.call(["curl", "-fL", "-sS", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "120", "-C", "-", "-o", str(part), url])
            if rc == 0 and part.is_file() and part.stat().st_size == size:
                break
            if part.is_file() and part.stat().st_size > size:
                part.unlink()
            log(f"  curl rc={rc}, size {part.stat().st_size if part.is_file() else 0}, attempt {attempt}")
        dt = time.time() - t0
        log(f"  done {dest.name} in {dt:.0f} s ({size / 1e6 / max(dt, 1):.0f} MB/s)")
    got_size = part.stat().st_size if part.is_file() else -1
    if got_size != size:
        raise SystemExit(f"FAIL {dest.name}: size {got_size}, pinned {size}")
    got = sha256_file(part)
    if got != sha:
        raise SystemExit(f"FAIL {dest.name}: sha256 {got}, pinned {sha}")
    if part != dest:
        part.replace(dest)
    stamp.write_text(sha + "\n")
    log(f"verified {dest.name} sha256 {sha[:16]}...")
    return dest


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    cache = Path(sys.argv[2]).resolve()
    sets = sys.argv[3:]
    sys.path.insert(0, str(repo / "terminal"))
    from strata_control import qwen4_family as F

    tok_names = list(F.TOKENIZER_FILES)
    for s in sets:
        if s == "compact":
            d = cache / "data" / "models" / "qwen4-35b-a3b" / "compact"
            for name in ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Vision.strata"):
                size, sha = F.FILES[name]
                remote = F.REMOTE_NAMES.get(name, name)
                fetch(f"{STRATA_REPO_BASE}/{remote}", d / name, size, sha)
            for name, (size, sha) in F.TOKENIZER_FILES.items():
                fetch(f"{STRATA_REPO_BASE}/tokenizer/{name}", d / "tokenizer" / name, size, sha)
        elif s in ("ud", "gsq"):
            build = "UD-Q4_K_XL" if s == "ud" else "GSQ-RCO-IQ3_S"
            d = cache / "data" / "models" / "qwen4-35b-a3b" / build
            files = F.gguf_files(build)
            remote = F.gguf_remote(build)
            for role in ("shard1", "shard2"):
                name, size, sha = files[role]
                name = name.rsplit("/", 1)[-1]
                repo_id, rev = F.gguf_source(build, role)
                fetch(f"{HF}/{repo_id}/resolve/{rev}/{remote[role]}", d / name, size, sha)
            for name, (size, sha) in F.TOKENIZER_FILES.items():
                fetch(f"{STRATA_REPO_BASE}/tokenizer/{name}", d / "tokenizer" / name, size, sha)
        elif s == "df2":
            from strata_control import drafting
            d = cache / "dl" / "df2"
            base = drafting.qwen4_base_url()
            for name, size, sha in drafting.QWEN4_FILES:
                fetch(f"{base.rstrip(chr(47))}/{name}", d / name, size, sha)
        else:
            raise SystemExit(f"unknown set {s}")
    print("MODELS_OK", " ".join(sets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
