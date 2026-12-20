"""Run a fixed greedy Muse-Glimmer smoke benchmark through the native line protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def configure(parser):
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device", type=int)
    device.add_argument("--gpus", help="two CUDA indices, e.g. 0,1 (auto-detect by default)")
    parser.add_argument("--julietta-layer0", type=Path, help="research top-3 sidecar for compact MoE-4")
    parser.add_argument("--qsa-index", help="custom packed index or off (default: adjacent muse.qsa)")
    parser.add_argument("--vram-only", action="store_true", help="no weight streaming or CPU hidden-state relay after load")
    parser.add_argument("--vram-budget-mib", type=int)
    parser.add_argument("--ram-budget-mib", type=int)
    parser.add_argument("--nvme-dir", type=Path)
    parser.add_argument("--prompt", help="complete raw text instead of benchmarking (up to 8192 tokens)")
    parser.add_argument("--prompt-env", action="store_true", help=argparse.SUPPRESS)
    return parser


def parse_result(stdout):
    lines = stdout.splitlines()
    tokens = [int(line.split()[1]) for line in lines if line.startswith("T ")]
    done = [line.split() for line in lines if line.startswith("DONE ")]
    if (len(done) != 1 or done[0][1:3] != ["4", "2"] or len(tokens) != 4
            or done[0][5:6] != ["length"] or not any(x.startswith("READY ") for x in lines)
            or any(x.startswith("ERR ") for x in lines)):
        raise ValueError("Incomplete generation: " + stdout[-500:])
    pp, tg = map(float, done[0][3:5])
    if not (0 < pp < float("inf") and 0 < tg < float("inf")):
        raise ValueError("Invalid engine timings")
    # The first token comes from prefill. Only three decode steps are timed.
    return dict(prompt=[15, 198], tokens=tokens, prefill_ms=pp, decode_ms=tg,
                prefill_tps=round(2000 / pp, 4), decode_tps=round(3000 / tg, 4))


def completion(stdout, tokenizer, count):
    lines = stdout.splitlines()
    tokens = [int(line.split()[1]) for line in lines if line.startswith("T ")]
    done = [line.split() for line in lines if line.startswith("DONE ")]
    if (len(done) != 1 or not 1 <= len(tokens) <= 32 or not any(x.startswith("READY ") for x in lines)
            or done[0][1:3] != [str(len(tokens)), str(count)] or done[0][5:6] not in (["length"], ["stop"])
            or any(x.startswith("ERR ") for x in lines)):
        raise ValueError("Incomplete text generation")
    return {"tokens": tokens, "text": tokenizer.decode(tokens[:-1] if done[0][5] == "stop" else tokens)}


def gpu_flags(args):
    if args.device is not None:
        return ["--device", str(args.device)]
    if args.gpus:
        return ["--gpus", args.gpus]
    devices = subprocess.run([str(args.engine.resolve(strict=True)), "--list-devices"],
                             capture_output=True, text=True, timeout=30)
    lines = (devices.stdout + devices.stderr).splitlines()
    ids = [str(i) for i in range(2) if any(s.startswith(f"device {i}:") for s in lines)]
    if len(ids) == 2:
        return ["--gpus", "0,1"]
    return ["--device", ids[0]] if ids else []


def run(args):
    if __package__:
        from .muse_io_guard import guarded_run
    else:
        # The installed GUI invokes this script with isolated Python (-I).
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from muse_io_guard import guarded_run
        finally:
            sys.path.pop(0)
    return guarded_run(_run, args)


def _run(args):
    try:
        cmd = [str(args.engine.resolve(strict=True)), "--model",
               str(args.model_path.resolve(strict=True)), "--serve", "--ctx", "8224"]
        flags = gpu_flags(args)
        cmd.extend(flags)
        if getattr(args, "vram_only", False) or os.environ.get("STRATA_MUSE_VRAM_ONLY") == "1":
            cmd.append("--vram-only")
        elif flags and args.ram_budget_mib is None:
            cmd.extend(["--ram-budget-mib", "12288"])
        for key in ("julietta_layer0", "qsa_index", "vram_budget_mib", "ram_budget_mib", "nvme_dir"):
            value = getattr(args, key)
            if value is not None:
                cmd.extend(["--" + key.replace("_", "-"), str(value)])
        request = "GEN 4 temperature=0 15,198\n"
        if args.prompt_env:
            args.prompt = os.environ.pop("STRATA_MUSE_INPUT", "")
        if args.prompt is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            from strata_tokenizer import Tokenizer
            tokenizer = Tokenizer.from_gguf(args.model_path)
            ids = tokenizer.encode(args.prompt)
            if not 1 <= len(ids) <= 8192:
                raise ValueError("Text must contain 1 to 8192 tokens")
            request = "GEN 32 temperature=0 " + ",".join(map(str, ids)) + "\n"
        proc = subprocess.run(cmd, input=request, text=True,
                              stdout=subprocess.PIPE, timeout=1800, check=True)
        result = (parse_result(proc.stdout) if args.prompt is None
                  else completion(proc.stdout, tokenizer, len(ids)))
        result["device_args"] = flags
        print(json.dumps(result))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run(configure(argparse.ArgumentParser()).parse_args()))
