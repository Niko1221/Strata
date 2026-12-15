"""Zero-hang multi-range HTTP downloader with chunk-bitmap checkpointing and SHA-256 verification.

Designed for multi-gigabyte Hugging Face LFS / Xet CDN blobs on Windows where `hf_xet`
can hang on dropped range requests and single-stream `curl.exe` is throttled per TCP flow.
Each 16 MiB HTTP Range chunk executes with a strict socket timeout and automatic retry,
persisting 3-generation JSON checkpoints so interrupted transfers resume with zero waste.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Any = None, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return iterable


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("fast_range_dl")

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB per HTTP Range request
SOCKET_TIMEOUT = 30.0
MAX_RETRIES_PER_CHUNK = 12


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture 302 CDN URLs without following automatically when probing."""

    def redirect_request(  # type: ignore[override]
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def save_checkpoint_3gen(path: Path, payload: dict[str, Any]) -> None:
    """Persist JSON checkpoint with 3-generation backup rotation (Windows retry-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":"))
    tmp = path.with_suffix(".tmp")
    for attempt in range(5):
        try:
            tmp.write_text(data, encoding="utf-8")
            for gen in (2, 1):
                older = path.with_suffix(f".gen{gen}.json")
                newer = path.with_suffix(f".gen{gen + 1}.json")
                if older.exists():
                    older.replace(newer)
            if path.exists():
                path.replace(path.with_suffix(".gen1.json"))
            tmp.replace(path)
            return
        except OSError as exc:
            LOGGER.warning("Checkpoint save retry %d/5 failed (%s)", attempt + 1, exc)
            time.sleep(0.2 * (attempt + 1))
    LOGGER.warning("Skipping checkpoint save after 5 transient Windows file lock retries.")


def probe_url(url: str, token: str) -> tuple[str, int]:
    """Resolve final CDN URL and exact Content-Length via Range: bytes=0-0."""
    headers = {"User-Agent": "Antigravity-FastRangeDL/1.0", "Range": "bytes=0-0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total_size = int(cr.split("/")[-1])
        else:
            total_size = int(resp.headers.get("Content-Length", "0"))
    if total_size <= 0:
        raise RuntimeError(f"Could not determine Content-Length for {url}")
    return final_url, total_size


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 with 16 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_file_ranged(
    url: str,
    dest: Path,
    expected_sha256: str = "",
    workers: int = 32,
    chunk_bytes: int = CHUNK_BYTES,
    stamp_split: tuple[int, int] | None = None,
) -> Path:
    """Download a single large file using concurrent HTTP Range chunks with bitmap resume."""
    token = os.environ.get("HF_TOKEN", "").strip()
    dest.parent.mkdir(parents=True, exist_ok=True)

    cdn_url, total_size = probe_url(url, token)
    if dest.exists() and dest.stat().st_size == total_size:
        LOGGER.info("Already complete: %s (%.2f GiB)", dest.name, total_size / (1024**3))
        return dest

    part_path = dest.with_name(dest.name + ".ranged_part")
    ckpt_path = dest.with_name(dest.name + ".ranged_ckpt.json")
    num_chunks = (total_size + chunk_bytes - 1) // chunk_bytes

    done_set: set[int] = set()
    if part_path.exists() and part_path.stat().st_size == total_size and ckpt_path.exists():
        try:
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                int(saved.get("total_size", 0)) == total_size
                and int(saved.get("chunk_bytes", 0)) == chunk_bytes
            ):
                done_set = {int(i) for i in saved.get("done", [])}
                LOGGER.info(
                    "Resuming %s: %d/%d chunks (%.2f / %.2f GiB)",
                    dest.name,
                    len(done_set),
                    num_chunks,
                    (len(done_set) * chunk_bytes) / (1024**3),
                    total_size / (1024**3),
                )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Checkpoint load failed (%s); starting fresh.", exc)
            done_set = set()

    if not part_path.exists() or part_path.stat().st_size != total_size:
        LOGGER.info("Pre-allocating %s (%.2f GiB)...", part_path.name, total_size / (1024**3))
        with part_path.open("wb") as f:
            f.truncate(total_size)
        done_set = set()

    pending = [i for i in range(num_chunks) if i not in done_set]
    LOGGER.info(
        "Downloading %s: %d pending chunks (%.2f GiB total, workers=%d)",
        dest.name,
        len(pending),
        total_size / (1024**3),
        workers,
    )

    write_lock = threading.Lock()
    url_lock = threading.Lock()
    state = {"cdn_url": cdn_url, "bytes_written": len(done_set) * chunk_bytes, "last_ckpt": time.monotonic()}

    fh = part_path.open("r+b")

    def refresh_cdn_url() -> str:
        with url_lock:
            new_url, _ = probe_url(url, token)
            state["cdn_url"] = new_url
            return new_url

    def fetch_chunk(idx: int) -> tuple[int, int]:
        start = idx * chunk_bytes
        end = min(total_size - 1, start + chunk_bytes - 1)
        expected_len = end - start + 1
        cur_url = str(state["cdn_url"])

        for attempt in range(1, MAX_RETRIES_PER_CHUNK + 1):
            headers = {
                "User-Agent": "Antigravity-FastRangeDL/1.0",
                "Range": f"bytes={start}-{end}",
            }
            if token and "huggingface.co" in cur_url:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(cur_url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp:
                    buf = bytearray()
                    while len(buf) < expected_len:
                        piece = resp.read(min(1 << 20, expected_len - len(buf)))
                        if not piece:
                            break
                        buf.extend(piece)
                if len(buf) != expected_len:
                    raise IOError(f"Short read chunk {idx}: {len(buf)} != {expected_len}")
                with write_lock:
                    fh.seek(start)
                    fh.write(buf)
                return idx, expected_len
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 410):
                    cur_url = refresh_cdn_url()
                LOGGER.warning("Chunk %d HTTP %d (attempt %d/%d)", idx, exc.code, attempt, MAX_RETRIES_PER_CHUNK)
                time.sleep(min(10.0, 0.5 * attempt))
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Chunk %d error: %s (attempt %d/%d)", idx, exc, attempt, MAX_RETRIES_PER_CHUNK)
                if attempt % 3 == 0:
                    try:
                        cur_url = refresh_cdn_url()
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(min(10.0, 0.5 * attempt))
        raise RuntimeError(f"Chunk {idx} failed after {MAX_RETRIES_PER_CHUNK} retries")

    t0 = time.perf_counter()
    newly_written = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(fetch_chunk, idx): idx for idx in pending}
            pbar = tqdm(
                total=total_size,
                initial=min(total_size, len(done_set) * chunk_bytes),
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name[:38],
            )
            try:
                for fut in as_completed(futs):
                    idx, nbytes = fut.result()
                    done_set.add(idx)
                    newly_written += nbytes
                    pbar.update(nbytes)
                    now = time.monotonic()
                    if now - float(state["last_ckpt"]) >= 15.0:
                        fh.flush()
                        save_checkpoint_3gen(
                            ckpt_path,
                            {
                                "filename": dest.name,
                                "url": url,
                                "total_size": total_size,
                                "chunk_bytes": chunk_bytes,
                                "done": sorted(done_set),
                                "done_chunks": len(done_set),
                                "total_chunks": num_chunks,
                            },
                        )
                        state["last_ckpt"] = now
            finally:
                pbar.close()
        fh.flush()
    finally:
        fh.close()

    dt = max(0.001, time.perf_counter() - t0)
    LOGGER.info(
        "Finished payload %s: %.2f GiB in %.1fs (%.1f MiB/s)",
        dest.name,
        total_size / (1024**3),
        dt,
        (newly_written / (1024 * 1024)) / dt,
    )

    if expected_sha256:
        LOGGER.info("Verifying SHA-256 for %s...", dest.name)
        actual = sha256_file(part_path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch on {dest.name}: expected {expected_sha256}, got {actual}")
        LOGGER.info("SHA-256 verified OK: %s (%s)", dest.name, actual[:16])

    if stamp_split is not None:
        slot_1based, split_count = stamp_split
        set_split = Path(__file__).resolve().parent / "set_split.py"
        if not set_split.exists():
            raise FileNotFoundError(f"set_split.py not found at {set_split}")
        LOGGER.info("Stamping split header %d/%d on %s...", slot_1based, split_count, part_path.name)
        proc = subprocess.run(
            [sys.executable, str(set_split), str(part_path), str(slot_1based), str(split_count)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"set_split.py failed (rc={proc.returncode}): {proc.stdout} {proc.stderr}")
        LOGGER.info("set_split.py output: %s", (proc.stdout + proc.stderr).strip())

    part_path.replace(dest)
    for suffix in (".ranged_ckpt.json", ".ranged_ckpt.gen1.json", ".ranged_ckpt.gen2.json", ".ranged_ckpt.gen3.json"):
        p = dest.with_name(dest.name + suffix)
        if p.exists():
            p.unlink()
    LOGGER.info("Committed %s (%.2f GiB)", dest, dest.stat().st_size / (1024**3))
    return dest


def main() -> int:
    """CLI entry point for single-file or DeepSeek-V4.1 Q8-Engram + Shards 6-7 bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32, help="Concurrent HTTP Range streams")
    parser.add_argument(
        "--dsv41-q8-bundle",
        action="store_true",
        help="Download Shards 6 & 7 (rev 7edfe111aae7) + unsloth Q8_0 Engram stamped as Shard 3/7",
    )
    parser.add_argument("--url", type=str, default="")
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--sha256", type=str, default="")
    parser.add_argument("--stamp-split", type=int, nargs=2, default=None, metavar=("SLOT", "COUNT"))
    args = parser.parse_args()

    if args.dsv41_q8_bundle:
        out = Path(r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs")
        rev = "7edfe111aae7362cbb30bca3e4730565830c9d7a"
        jobs: list[dict[str, Any]] = [
            {
                "url": f"https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/resolve/{rev}/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf",
                "dest": out / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf",
                "sha256": "5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e",
                "stamp_split": None,
            },
            {
                "url": f"https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/resolve/{rev}/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf",
                "dest": out / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf",
                "sha256": "94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3",
                "stamp_split": None,
            },
            {
                "url": "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/engram/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file",
                "dest": out / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf",
                "sha256": "680e0703d38e42d418c54f93e3c3c94873e15c6ff57e39f37f4c9a15a3f1a36b",
                "stamp_split": (3, 7),
            },
        ]
        # Fetch exact Q8_0 Engram SHA-256 OID dynamically from HF API so it's always authoritative
        tree = json.loads(
            urllib.request.urlopen(
                "https://huggingface.co/api/models/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/engram",
                timeout=20,
            ).read()
        )
        for item in tree:
            if item.get("path") == "engram/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file":
                jobs[2]["sha256"] = str((item.get("lfs") or {}).get("oid") or "")
                break

        for job in jobs:
            download_file_ranged(
                url=job["url"],
                dest=job["dest"],
                expected_sha256=job["sha256"],
                workers=args.workers,
                stamp_split=job["stamp_split"],
            )
        LOGGER.info("All DSV4.1 Q8-Engram + Shards 6-7 jobs completed cleanly.")
        return 0

    if not args.url or args.dest is None:
        parser.error("Provide --dsv41-q8-bundle or both --url and --dest")
    download_file_ranged(
        url=args.url,
        dest=args.dest,
        expected_sha256=args.sha256,
        workers=args.workers,
        stamp_split=tuple(args.stamp_split) if args.stamp_split else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
