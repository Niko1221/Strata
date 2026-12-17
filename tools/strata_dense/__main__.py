"""Inspect a dense model or generate one sequence with Strata Dense."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from . import Engine, inspect


def _q38(args) -> int:
    import math
    import subprocess
    from .model import _Header

    if args.library is not None or args.device is not None or args.prompt_ids is None:
        raise ValueError("--q38-engine requires --prompt-ids without --library or --device")
    ids = [int(i) for i in args.prompt_ids.split(",")]
    if min(ids) < 0 or args.max_tokens < 1 or len(ids) + args.max_tokens > args.context:
        raise ValueError("Invalid prompt IDs or context budget")
    cmd = [str(args.q38_engine.resolve()), "--model", str(args.model), "--ctx-size", str(args.context),
           "--tokens", ",".join(map(str, ids)), "--n", str(args.max_tokens)]
    spec = args.control_vector_scaled
    if spec is not None:
        path, sep, scale = spec.rpartition(":")
        if not path or not sep or not math.isfinite(float(scale)) or not float(scale) or "_" in scale:
            raise ValueError("Expected FILE:SCALE with finite nonzero scale")
        cmd.extend(["--control-vector-scaled", spec])
        if args.control_vector_layer_range:
            first, last = args.control_vector_layer_range
            meta = _Header(args.model).metadata
            trunk = meta["qwen35.block_count"] - meta.get("qwen35.nextn_predict_layers", 0)
            if not 1 <= first <= last <= trunk:
                raise ValueError(f"Expected inclusive trunk layers 1..{trunk} (MTP excluded)")
            cmd.extend(["--control-vector-layer-range", str(first), str(last)])
        if args.cvec_mode:
            cmd.extend(["--cvec-mode", args.cvec_mode])
    elif args.control_vector_layer_range or args.cvec_mode:
        raise ValueError("Layer range and mode require --control-vector-scaled")
    # Control vectors belong to the native session, never a shared KV cache.
    return subprocess.run(cmd, check=False).returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--inspect", action="store_true", help="check the GGUF without loading a library")
    action.add_argument("--prompt-ids", help="comma-separated token IDs, no chat formatting or stop tokens")
    action.add_argument("--prompt", help="raw text completion")
    action.add_argument("--chat", help="one Qwen3 user message, thinking disabled")
    parser.add_argument("--library", type=Path, help="path to a trusted Strata dense shared library")
    parser.add_argument("--device", help="cpu (default) or cuda:N")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--q38-engine", type=Path, help="trusted Q38 CUDA executable (token IDs only)")
    parser.add_argument("--control-vector-scaled", metavar="FILE:SCALE")
    parser.add_argument("--control-vector-layer-range", type=int, nargs=2, metavar=("START", "END"))
    parser.add_argument("--cvec-mode", choices=("project", "add"))
    args = parser.parse_args(argv)
    try:
        if args.q38_engine is not None:
            return _q38(args)
        if args.control_vector_scaled is not None or args.control_vector_layer_range or args.cvec_mode:
            parser.error("control vectors require --q38-engine; Dense DLL is not wired")
        if not args.inspect and args.library is None:
            parser.error("generation requires --library")
        if args.device is None:
            args.device = "cpu"
        model = inspect(args.model)
        if args.inspect:
            print(json.dumps(model.summary()))
            return 0
        if args.prompt_ids is not None:
            tokens = [int(i) for i in args.prompt_ids.split(",")]
            text = None
        else:
            from .tokenizer import Qwen3Text
            text = Qwen3Text(model)
            tokens = text.encode(args.chat if args.chat is not None else args.prompt, chat=args.chat is not None)
        if args.max_tokens < 1 or len(tokens) + args.max_tokens > args.context:
            raise ValueError(f"Prompt ({len(tokens)} tokens) and output budget must fit --context")
        if any(i < 0 or i >= model.vocab for i in tokens):
            raise ValueError("Prompt token outside the model vocabulary")
        start = perf_counter()
        with Engine(model, args.library, context=args.context, device=args.device) as engine:
            ready = perf_counter()
            output = engine.generate(tokens, args.max_tokens, stop_ids=text.stop if text else ())
            end = perf_counter()
        report = {"engine": "strata_dense", "device": args.device, "prompt_tokens": len(tokens),
                  "output_ids": output, "load_s": round(ready - start, 4), "inference_s": round(end - ready, 4)}
        if text:
            report["text"] = text.decode(output)
        print(json.dumps(report, ensure_ascii=False))
        return 0
    except (OSError, ImportError, KeyError, ValueError, RuntimeError, AttributeError, ArithmeticError, MemoryError) as error:
        parser.exit(1, f"strata_dense: {error}\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
