"""Run a fixed greedy Muse-Glimmer smoke benchmark through the native line protocol."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


Q8_PRESET = "moe4-q8_0"
Q8_ROUTE = Q8_PRESET + "-julietta"
Q8_DRAFT = Q8_PRESET + "-draft"
Q8_BOTH = Q8_ROUTE + "-draft"
Q8_KEYS = (Q8_PRESET, Q8_ROUTE, Q8_DRAFT, Q8_BOTH)
PRESET_ENV = {"dense": "STRATA_MUSE_DENSE", "moe4": "STRATA_MUSE_MOE4",
              **dict.fromkeys(Q8_KEYS, "STRATA_MUSE_MOE4_Q8_0")}


def configure_target(parser, *, required):
    choice = parser.add_mutually_exclusive_group(required=required)
    choice.add_argument("--model-path", type=Path)
    choice.add_argument("--preset", choices=tuple(PRESET_ENV),
                        help="local Muse model, e.g. moe4-q8_0 uses STRATA_MUSE_MOE4_Q8_0")
    parser.add_argument("--qsa-index", help="shared Muse QSA path (default STRATA_MUSE_QSA_INDEX or adjacent muse.qsa), auto or off")


def is_q8(args, model):
    if getattr(args, "preset", None) in Q8_KEYS:
        return True
    table = os.getenv(PRESET_ENV[Q8_PRESET])
    for name in (model, getattr(args, "model_path", None)):
        if not name:
            continue
        path = Path(name)
        if table and path.absolute() == Path(table).absolute():
            return True
        if re.search(r"(?:^|[-_. ])MoE[-_ ]?4[-_. ]+Q8_0(?:[._ -]|$)", path.name, re.IGNORECASE):
            return True
    return False


def qsa_value(args, model):
    return None if args.qsa_index == "auto" else args.qsa_index


def validate_layer0(path, q8):
    # Q8 holds a router only and never skips an expert. Q4 stores the
    # projection as well and places its identifier at the END of the file.
    file = Path(path).expanduser().resolve(strict=True)
    expected = b"MGJQ8001" if q8 else b"MGJT0001"
    size = 8 + 4 * 6656 * (4 if q8 else 4 + 19968)
    if file.is_file() and file.stat().st_size == size:
        with file.open("rb") as stream:
            if not q8:
                stream.seek(-8, os.SEEK_END)
            if stream.read(8) == expected:
                if q8:
                    body = stream.read(size - 8)
                    if (len(body) != size - 8 or stream.read(1) or
                            not all(math.isfinite(value) for (value,) in struct.iter_unpack("<f", body))):
                        raise ValueError("Invalid MGJQ8001 router weights")
                return file
    raise ValueError(f"--julietta-layer0 requires {expected.decode('ascii')} ({size} bytes)")


def configure_julietta(parser):
    # Compatibility depends on the target, which may appear after either flag.
    parser.add_argument("--julietta-layer0", type=Path, metavar="FILE",
                        help="Q8_0 MGJQ8001 orders all 4 experts. Q4_K MGJT0001 selects 3.")
    parser.add_argument("--julietta-engram", type=Path, metavar="FILE",
                        help="compiled MGENGR01 reader for verified greedy Muse proposals")
    parser.add_argument("--julietta-draft", type=Path, metavar="FILE",
                        help="same-vocabulary MGDRAFT1 file, can combine with the Q8_0 router only")


def prepare_target(args, *, chat=False):
    preset = getattr(args, "preset", None)
    if preset:
        key = PRESET_ENV[preset]
        value = os.getenv(key)
        if not value or not Path(value).is_absolute():
            raise ValueError(f"{preset} needs an absolute path in {key}")
        args.model_path = Path(value)
    elif chat and not args.model_path:
        args.model_path = os.getenv("STRATA_MUSE_MOE4")
    if not args.model_path:
        raise ValueError("Provide --model-path or configure --preset")
    args.model_path = Path(args.model_path)
    q8 = is_q8(args, args.model_path)
    # Resolve the route and proposal independently. Never borrow a Q4
    # sidecar implicitly, even if both model presets are configured.
    for target, field, key in ((Q8_ROUTE, "julietta_layer0", "STRATA_MUSE_JULIETTA_Q8_LAYER0"),
                               (Q8_DRAFT, "julietta_draft", "STRATA_MUSE_JULIETTA_Q8_DRAFT")):
        if preset in (target, Q8_BOTH) and getattr(args, field) is None:
            sidecar = os.getenv(key)
            if not sidecar or not Path(sidecar).is_absolute():
                raise ValueError(f"{preset} needs an absolute path in {key}")
            setattr(args, field, Path(sidecar))
    if getattr(args, "julietta_engram", None) is not None:
        path = Path(args.julietta_engram).expanduser().resolve(strict=True)
        if args.julietta_layer0 and not q8:
            raise ValueError("Julietta Engram requires the all-active target")
        if "STRATA_MUSE_FULL_LOGITS" in os.environ:
            raise ValueError("Julietta Engram requires greedy decoding")
        if not path.is_file() or not 44 <= path.stat().st_size <= 262172:
            raise ValueError("invalid Muse Engram file")
        with path.open("rb") as stream:
            magic, vocab, count, order, flags = struct.unpack("<8s4I", stream.read(24))
        if (magic != b"MGENGR01" or vocab != 202048 or order != 2 or flags or
                path.stat().st_size != 28 + 16 * count):
            raise ValueError("invalid MGENGR01 reader")
        args.julietta_engram = path
    if args.julietta_layer0 is not None:
        if args.julietta_draft is not None and not q8:
            raise ValueError("Julietta routing and draft can only be combined on Q8_0")
        args.julietta_layer0 = validate_layer0(args.julietta_layer0, q8)
    if args.qsa_index is None:
        args.qsa_index = os.getenv("STRATA_MUSE_QSA_INDEX") or "auto"
    if not q8:
        return
    if getattr(args, "device", None) is None and not args.gpus:
        args.gpus = os.getenv("STRATA_MUSE_GPUS")
    for attr in ("vram_budget_mib", "ram_budget_mib"):
        if attr == "ram_budget_mib" and (args.vram_only or os.getenv("STRATA_MUSE_VRAM_ONLY") == "1"):
            continue
        value = getattr(args, attr)
        if value is None:
            setting = os.getenv("STRATA_MUSE_" + attr.upper())
            value = int(setting) if setting else None
        if value is not None and not 0 <= value <= 1048576:
            raise ValueError(f"Invalid {attr} for Q8_0")
        setattr(args, attr, value)


def check_experts(args, model, header):
    # Check the stored expert blocks too. Renaming a Q8 file must not make
    # it eligible for the Q4_K-only layer-zero projection.
    q8 = is_q8(args, model)
    if args.julietta_layer0 is None and not q8:
        return
    names = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"}
    experts = [t for t in header.tensors if t.name in names]
    expected = 8 if q8 else 12
    if (len(experts) != 2 or {t.name for t in experts} != names or
            any(t.type_id != expected for t in experts)):
        label = "Q8_0" if q8 else "Q4_K"
        raise ValueError(f"Expected Muse MoE-4 with {label} gate and up tensors on layer 0")


def configure(parser):
    engine = os.getenv("STRATA_MUSE_ENGINE") or None
    parser.add_argument("--engine", required=not engine, default=engine, type=Path)
    configure_target(parser, required=True)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device", type=int)
    device.add_argument("--gpus", help="one or two CUDA ordinals or PCI bus IDs, helper first (auto-detect by default)")
    configure_julietta(parser)
    parser.add_argument("--vram-only", action="store_true", help="no weight streaming or CPU hidden-state relay after load")
    parser.add_argument("--vram-budget-mib", type=int)
    parser.add_argument("--ram-budget-mib", type=int)
    parser.add_argument("--nvme-dir", type=Path)
    parser.add_argument("--prompt", help="complete raw text instead of benchmarking (up to 8192 tokens)")
    parser.add_argument("--prompt-env", action="store_true", help=argparse.SUPPRESS)
    return parser


def validate_julietta_draft(args):
    """Check the small sidecar before touching the model. The engine verifies its checksum and weights."""
    if args.julietta_layer0 is not None and not is_q8(args, args.model_path):
        raise ValueError("Julietta routing and draft can only be combined on Q8_0")
    if "STRATA_MUSE_FULL_LOGITS" in os.environ:
        raise ValueError("--julietta-draft requires greedy decoding. Unset STRATA_MUSE_FULL_LOGITS.")
    path = Path(args.julietta_draft).expanduser().resolve(strict=True)
    # engine/src/muse_glimmer/muse_draft.hpp stores an eight-byte tag, Network, and a four-byte checksum.
    if path.is_file() and path.stat().st_size == 8 + 134272 + 4:
        with path.open("rb") as sidecar:
            if sidecar.read(8) == b"MGDRAFT1":
                return path
    raise ValueError("--julietta-draft requires an MGDRAFT1 file")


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
        prepare_target(args)
        if args.julietta_draft is not None:
            args.julietta_draft = validate_julietta_draft(args)
        model = args.model_path.resolve(strict=True)
        if args.julietta_layer0 is not None or is_q8(args, model):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            try:
                from gguf_reader import GGUFFile
                check_experts(args, model, GGUFFile(model))
            finally:
                sys.path.pop(0)
        cmd = [str(args.engine.resolve(strict=True)), "--model", str(model), "--serve", "--ctx", "8224"]
        flags = gpu_flags(args)
        if args.julietta_draft is not None and (not flags or (args.device is not None and args.device < 0)):
            raise ValueError("--julietta-draft requires a CUDA device")
        cmd.extend(flags)
        strict = args.vram_only or os.getenv("STRATA_MUSE_VRAM_ONLY") == "1"
        if strict:
            cmd.append("--vram-only")
        else:
            if args.ram_budget_mib is not None or flags:
                cmd.extend(["--ram-budget-mib", str(12288 if args.ram_budget_mib is None else args.ram_budget_mib)])
            if args.nvme_dir:
                cmd.extend(["--nvme-dir", str(args.nvme_dir)])
        index = qsa_value(args, model)
        if index is not None:
            cmd.extend(["--qsa-index", index])
        for key in ("julietta_layer0", "julietta_draft", "julietta_engram", "vram_budget_mib"):
            value = getattr(args, key, None)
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
