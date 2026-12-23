"""Capture a Qwen4 trunk hidden-state trajectory from one prompt (--dump-layers)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from strata_sc import geometry  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="strata.exe path")
    parser.add_argument("--model", type=Path, required=True, help="Qwen4 trunk GGUF")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="0", help="CUDA device index for --gpu")
    args = parser.parse_args()

    if not args.engine.is_file():
        raise SystemExit(f"engine not found: {args.engine}")
    if not args.model.is_file():
        raise SystemExit(f"model not found: {args.model}")

    layers, width = geometry(args.model)
    layer_floats = (layers + 1) * width

    with tempfile.NamedTemporaryFile(suffix=".layers", delete=False) as tmp:
        dump = Path(tmp.name)

    cmd = [
        str(args.engine.resolve()),
        "--native", str(args.model.resolve()),
        "--prompt", args.prompt,
        "--n", "1",
        "--dump-layers", str(dump),
        "--gpu", str(args.gpu),
    ]
    env = os.environ.copy()
    engine_dir = str(args.engine.resolve().parent)
    env["PATH"] = engine_dir + os.pathsep + env.get("PATH", "")

    try:
        proc = subprocess.run(
            cmd,
            cwd=engine_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            raise SystemExit(f"layer capture failed: {detail}")

        raw = np.fromfile(dump, dtype=np.float32)
        if raw.size == 0 or raw.size % layer_floats != 0:
            raise SystemExit(
                f"unexpected dump size {raw.size} (want a multiple of {layer_floats} for {layers} trunk layers)",
            )
        n_pos = raw.size // layer_floats
        block = raw.reshape(n_pos, layers + 1, width)[-1]
        trajectory = block[1:].astype(np.float64, copy=False)
        if trajectory.shape != (layers, width):
            raise SystemExit(f"trajectory shape {trajectory.shape} != {(layers, width)}")

        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, trajectory)
        print(json.dumps({"layers": layers, "width": width, "positions": int(n_pos), "out": str(args.out)}))
    finally:
        dump.unlink(missing_ok=True)


if __name__ == "__main__":
    main()