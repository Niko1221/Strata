"""Stress a dedicated Strata server with four concurrent conversations.

Use STRATA_PF_ALIAS=1, a full expert cache, speculative verification and
--batch 4. Run on the server with STRATA_API_KEY set if authentication is on.
Pass --pid for the engine process to detect an automatic restart on Linux.

For the Qwen4 UD-Q5_K_XL regression, start a fresh engine using the test
library described in engine/tests/core/verify_staging_oom.cpp. Set the same
STRATA_TEST_STAGING_ARM path here and pass --pid. The engine must log stderr
to a regular file. A run without an expert eviction is inconclusive and fails.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import threading
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--words", type=int, default=8192)
    args = parser.parse_args()
    if min(args.rounds, args.words) < 1:
        parser.error("rounds and words must be positive")
    base = f"http://127.0.0.1:{args.port}"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("STRATA_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data, headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read(512).decode(errors="replace")) from exc

    def health():
        info = request("/health")
        if info.get("status") != "ok" or not info.get("loaded"):
            raise RuntimeError("Engine unavailable")
        if args.pid and not Path(f"/proc/{args.pid}/exe").exists():
            raise RuntimeError("Original engine exited")
        return info["model"]

    model = health()

    def complete(prompt, barrier=None):
        if barrier:
            barrier.wait(timeout=10)
        result = request("/v1/chat/completions", {
            "model": model, "temperature": 0, "max_tokens": 96,
            "messages": [{"role": "user", "content": prompt}],
        })
        choice = result["choices"][0]
        if choice["finish_reason"] not in ("stop", "length") or result["usage"]["completion_tokens"] < 1:
            raise RuntimeError("Incomplete generation")
        return result["usage"]["prompt_tokens"]

    marker = os.environ.get("STRATA_TEST_STAGING_ARM")
    if marker:
        if not args.pid:
            parser.error("fault injection requires --pid")
        proc = Path(f"/proc/{args.pid}")
        if "staging.so" not in (proc / "maps").read_text():
            raise RuntimeError("staging.so is missing from the engine")
        if f"STRATA_TEST_STAGING_ARM={marker}".encode() not in (proc / "environ").read_bytes().split(b"\0"):
            raise RuntimeError("Engine and validator must use the same marker")
        log = proc / "fd/2"
        if not log.is_file():
            raise RuntimeError("Engine stderr must be a regular file")
        offset = log.stat().st_size
        Path(marker).touch(exist_ok=False)
    try:
        exercise(args, health, complete)
        if marker:
            with log.open("rb") as stream:
                stream.seek(offset)
                trace = stream.read()
            if b"have experts out of VRAM" not in trace:
                raise SystemExit("Inconclusive: no expert eviction observed")
            if b"verify staging test: denied" in trace:
                raise SystemExit("Unexpected staging allocation during serving")
            print("Expert eviction observed without a late staging allocation")
    finally:
        if marker:
            Path(marker).unlink()


def exercise(args, health, complete):
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for turn in range(args.rounds):
            barrier = threading.Barrier(4)
            jobs = []
            for slot, word in enumerate(("oak", "pine", "elm", "ash")):
                prompt = f"Audit {turn}-{slot}." + (" " + word) * (args.words + slot * 257)
                jobs.append(pool.submit(complete, prompt + "\nWrite a detailed report on this tree.", barrier))
            errors = [str(job.exception()) for job in jobs if job.exception()]
            if errors:
                raise SystemExit("\n".join(errors))
            health()
            print("Round", turn + 1, "prompt tokens", [job.result() for job in jobs], flush=True)
    complete("Reply with OK.")
    health()
    print("Follow-up passed")


if __name__ == "__main__":
    main()
