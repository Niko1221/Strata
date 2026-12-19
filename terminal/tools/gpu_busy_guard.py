"""Refuse a lazy model load when NVIDIA GPUs are heavily occupied.

Use this as Strata's ``before_load`` command with ``before_load_strict=true``.
Exit 0 allows the load. Exit 1 keeps the model asleep and lets the server answer
503, so a router can fall back to another provider.

    python terminal/tools/gpu_busy_guard.py --min-gpus 4 --min-percent 90

The defaults refuse a load when at least four NVIDIA GPUs are at least 90% full.
Pass ``--min-gpus 1`` for a single-card policy. All cards reported by
``nvidia-smi`` are considered, including cards hidden from CUDA. Missing tools,
failed queries, and malformed output refuse the load rather than risk waking a
model over another workload.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from io import StringIO


QUERY_ARGS = [
    "--query-gpu=index,memory.used,memory.total",
    "--format=csv,noheader,nounits",
]
OUTPUT_LIMIT = 65536


def read_cards(query: str | None) -> list[tuple[int, float, float]]:
    """The visible NVIDIA cards as (index, used MiB, total MiB)."""
    command = query or shutil.which("nvidia-smi")
    if not command:
        raise ValueError("nvidia-smi is not installed or is not on PATH")
    try:
        result = subprocess.run(
            [command, *QUERY_ARGS],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"cannot inspect NVIDIA GPUs: {exc}") from exc
    if result.returncode != 0:
        raise ValueError(f"nvidia-smi exited with code {result.returncode}")
    if len(result.stdout) > OUTPUT_LIMIT:
        raise ValueError("nvidia-smi output exceeded the size limit")
    try:
        rows = list(csv.reader(StringIO(result.stdout)))
    except csv.Error as exc:
        raise ValueError(f"nvidia-smi returned malformed CSV: {exc}") from exc
    cards = []
    for row in rows:
        if len(row) != 3:
            raise ValueError("nvidia-smi returned an unrecognized card list")
        index_raw, used_raw, total_raw = (part.strip() for part in row)
        try:
            index, used, total = int(index_raw), int(used_raw), int(total_raw)
        except ValueError as exc:
            raise ValueError("nvidia-smi returned an unrecognized card list") from exc
        if index < 0 or used < 0 or total <= 0:
            raise ValueError("nvidia-smi returned invalid GPU memory values")
        cards.append((index, used, total))
    if not cards or len({card[0] for card in cards}) != len(cards):
        raise ValueError("nvidia-smi returned no cards or duplicate device indices")
    return cards


def decision(cards: list[tuple[int, float, float]], min_gpus: int, min_percent: float) -> tuple[bool, str]:
    """Whether loading is allowed, and the reason to show in the server log."""
    busy = [(index, used / total * 100) for index, used, total in cards if used / total * 100 >= min_percent]
    detail = ", ".join(f"GPU{index}={used / total * 100:.1f}%" for index, used, total in cards)
    if len(busy) >= min_gpus:
        return False, f"{len(busy)}/{len(cards)} GPUs at >= {min_percent:g}% VRAM ({detail}); keeping the model asleep"
    return True, f"GPU capacity available ({detail}); allowing the model to load"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-gpus", type=int, default=os.environ.get("STRATA_GPU_GUARD_MIN_GPUS", "4"),
                        help="busy cards required to refuse a load (default: 4)")
    parser.add_argument("--min-percent", type=float, default=os.environ.get("STRATA_GPU_GUARD_MIN_PERCENT", "90"),
                        help="VRAM occupancy that counts as busy (default: 90)")
    parser.add_argument("--query", default=os.environ.get("STRATA_GPU_GUARD_QUERY"),
                        help="nvidia-smi executable (default: PATH, then STRATA_GPU_GUARD_QUERY)")
    args = parser.parse_args(argv)
    if args.min_gpus < 1:
        parser.error("--min-gpus must be at least 1")
    if not 0 < args.min_percent <= 100:
        parser.error("--min-percent must be greater than 0 and at most 100")
    try:
        allowed, reason = decision(read_cards(args.query), args.min_gpus, args.min_percent)
    except ValueError as exc:
        print(f"strata-gpu-guard: {exc}; refusing the model load", file=sys.stderr)
        return 1
    print(f"strata-gpu-guard: {reason}", file=sys.stderr if not allowed else sys.stdout)
    return 0 if allowed else 1


if __name__ == "__main__":
    raise SystemExit(main())
