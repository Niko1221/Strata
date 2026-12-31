"""Build a Glimmer attention overlay once per launch, outside the server process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

from strata_control import user_args
from strata_control.childenv import quiet_crash_env


def parse(args, cwd):
    rest, singles, stacks, scales = [], [], [], []
    options = {"--inner-lora": singles, "--inner-loras": stacks, "--inner-lora-scales": scales}
    if options.keys().isdisjoint(args):
        return args, []
    for group in user_args.groups(list(args)):
        key = group[0]
        if key not in options:
            rest.extend(group)
        elif len(group) != 2:
            raise ValueError(f"{key} expects one value")
        else:
            options[key].append(group[1])

    # Profile edits can regroup repeated flags. Never guess which scale belongs to which file.
    if stacks and (singles or len(stacks) > 1):
        raise ValueError("use --inner-loras once or repeat --inner-lora")
    if len(scales) > 1:
        raise ValueError("duplicate --inner-lora-scales")
    paths = stacks[0].split(",") if stacks else singles
    weights = [float(s) for s in scales[0].split(",")] if scales else [1.] * len(paths)
    if not 1 <= len(paths) <= 8 or len(weights) != len(paths) or any(not 0 <= s <= 2 for s in weights):
        raise ValueError("use 1..8 internal LoRAs with one scale per file in [0,2]")
    if not all(p.strip() for p in paths):
        raise ValueError("empty adapter path")
    files = [str((Path(cwd or ".") / p.strip()).resolve()) for p in paths]
    if len(set(files)) != len(files):
        raise ValueError("duplicate internal adapter")
    return rest, [(p, s) for p, s in zip(files, weights) if s]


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
