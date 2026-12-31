"""Build a Glimmer attention overlay once per launch, outside the server process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

from strata_control.childenv import quiet_crash_env


def parse(args, cwd):
    stripped, paths, scales = [], [], None
    listed = False
    it = iter(args)
    for key in it:
        if key not in ("--inner-lora", "--inner-loras", "--inner-lora-scales"):
            stripped.append(key)
            continue
        value = next(it, "")
        if not value or value.startswith("--"):
            raise ValueError(f"missing {key} value")
        if key == "--inner-lora-scales":
            if scales is not None:
                raise ValueError("duplicate --inner-lora-scales")
            scales = [float(s) for s in value.split(",")]
        else:
            # user_args.merge groups repeated flags, so mixed forms could reorder scales.
            if listed or (paths and key == "--inner-loras"):
                raise ValueError("use --inner-loras once or repeat --inner-lora")
            listed = key == "--inner-loras"
            paths.extend(value.split(",") if listed else [value])
    if scales is None:
        scales = [1.] * len(paths)
    if not 1 <= len(paths) <= 8 or len(scales) != len(paths) or any(not 0 <= s <= 2 for s in scales):
        raise ValueError("use 1..8 internal LoRAs with one scale per file in [0,2]")
    if not all(p.strip() for p in paths):
        raise ValueError("empty adapter path")
    files = [str((Path(cwd or ".") / p.strip()).resolve()) for p in paths]
    if len(set(files)) != len(files):
        raise ValueError("duplicate internal adapter")
    return stripped, [(p, s) for p, s in zip(files, scales) if s]


@contextmanager
def prepare(args, cwd):
    args, adapters = parse(args, cwd)
    if not adapters:
        yield args, {}
        return
    if not sys.platform.startswith("linux") or not hasattr(os, "memfd_create"):
        raise ValueError("Glimmer attention LoRA requires Linux memfd")
    if args.count("--model") != 1 or args.index("--model") + 1 == len(args) or any(
            k in args for k in ("--pack", "--native", "--projection-overlay", "--kv-spill-dir")):
        raise ValueError("Glimmer attention LoRA needs one model without persistent KV spill")
    source = (Path(cwd or ".") / args[args.index("--model") + 1]).resolve(strict=True)
    tool = Path(__file__).resolve().parents[2] / "tools" / "glimmer_inner_lora.py"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with os.fdopen(os.memfd_create("glimmer-attention"), "wb") as buffer:
        # Keep the array library out of the server. Pass the engine a read-only descriptor.
        fd = buffer.fileno()
        path = f"/proc/self/fd/{fd}"
        subprocess.run([sys.executable, "-B", str(tool), path, str(source), json.dumps(adapters)],
                       pass_fds=(fd,), env=quiet_crash_env(env), check=True)
        with open(path, "rb") as overlay:
            reader = overlay.fileno()
            yield [*args, "--projection-overlay", f"/proc/self/fd/{reader}"], {"pass_fds": (reader,)}
