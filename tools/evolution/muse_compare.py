"""Matched Dense/MoE benchmark and full-vocabulary teacher-forced checks."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
from muse_weight_io import _mutex, model_io
import re
import statistics
import subprocess

from muse_kl import compare

# Raw IDs shared with the 2026-12-20 Japanese, English, code and arithmetic probes.
PROMPTS = ((15, 198), (76577, 2301, 174911), (954, 7963, 323, 11698, 373),
           (1251, 105436, 2736, 2513), (30, 584, 220, 31, 319),
           (18559, 1169, 15499, 16728, 2130, 5090, 8621, 86066, 27634, 21216, 942),
           (954, 17845, 323, 6633, 373))
BENCH = (15, 198) * 256
DENSE_SHA = "24ae7b3e9eee2b13932d996ede469c20011618a8e29ca7e631757fc34ea0c3e7"


@model_io()
def digest(path):
    if os.name == "nt" and path.suffix.lower() in {".gguf", ".qsa", ".mgjt"}:
        from muse_digest import digest as bounded_digest
        return bounded_digest(path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse(text, requests, vocab):
    rows, tokens, ready = [], [], False
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "READY" and not ready:
            ready = True
        elif not ready or len(rows) >= len(requests):
            raise ValueError("unexpected protocol state")
        elif fields[0] == "T" and len(fields) == 2 and 0 <= int(fields[1]) < vocab:
            tokens.append(int(fields[1]))
        elif fields[0] == "DONE" and len(fields) >= 6:
            ids, limit = requests[len(rows)]
            n, length = map(int, fields[1:3])
            pp, tg = map(float, fields[3:5])
            if (not 0 < n <= limit or n != len(tokens) or length != len(ids)
                    or fields[5] not in ("length", "stop") or (fields[5] == "length" and n != limit)
                    or not math.isfinite(pp) or not math.isfinite(tg) or pp < 0 or tg < 0):
                raise ValueError("invalid completion")
            rows.append(dict(tokens=tokens, pp_ms=pp, tg_ms=tg))
            tokens = []
        elif fields[0] != "PP":
            raise ValueError(line)
    if not ready or tokens or not rows or len(rows) != len(requests):
        raise ValueError("incomplete protocol")
    return rows


def execute(engine, model, flags, requests, base, vocab, dump=False, ctx=4096):
    cmd = [str(engine.resolve(strict=True)), "--model", str(model.resolve(strict=True)),
           "--serve", "--ctx", str(ctx), *flags]
    if dump:
        cmd += ["--dump-logits", str(base.with_suffix(".f32"))]
    inputs = "".join(f"GEN {n} temperature=0 {','.join(map(str, ids))}\n" for ids, n in requests)
    base.with_suffix(".input").write_text(inputs, encoding="ascii")
    # The runner flushes after each step. Keep partial traces after interruption,
    # but never qualify a failed process from its partial output.
    trace = base.with_suffix(".protocol")
    # The parent reserves the launch through process exit. The CUDA child
    # owns GgufIO, so a concurrent digest cannot interleave with model setup.
    launch = _mutex(r"Global\Strata.Muse.Launch.v1") if os.name == "nt" else nullcontext()
    with launch, base.with_suffix(".log").open("wb") as log, trace.open("wb") as protocol:
        proc = subprocess.run(cmd, input=inputs, text=True, stdout=protocol,
                              stderr=log, timeout=3600)
    proc.check_returncode()
    rows = parse(trace.read_text(encoding="utf-8"), requests, vocab)
    if dump and base.with_suffix(".f32").stat().st_size != 4 * vocab * len(requests):
        raise ValueError("wrong number of output logits")
    return rows


def speeds(rows, prompt_len, count):
    timed = rows[1:4]
    if len(timed) != 3 or any(len(r["tokens"]) != count or min(r["pp_ms"], r["tg_ms"]) <= 0
                               for r in timed):
        raise ValueError("timed run stopped early or timing is unavailable")
    return dict(prefill=statistics.median(prompt_len * 1000 / r["pp_ms"] for r in timed),
                decode=statistics.median((count-1) * 1000 / r["tg_ms"] for r in timed))


TARGET_TPS = {"prefill": 2000, "decode": 150}


def meets_target(rates):
    for phase, minimum in TARGET_TPS.items():
        baseline, measured = (rates[arm][phase] for arm in ("dense", "candidate"))
        if not (math.isfinite(baseline) and math.isfinite(measured) and
                baseline > 0 and measured >= max(minimum, baseline)):
            return False
    return True


def draft_counts(log):
    """Check that the CUDA proposal network actually entered target verification."""
    # The server emits a summary per completed GEN. History verification
    # includes both accepted neural offers and fallback n-gram proposals.
    # A sequential Q8 check must never count as a batched verification.
    summary = re.compile(r"Muse Julietta draft: (\d+) attempts, (\d+) accepted for verification")
    ngram = re.compile(r"Muse n-gram \(([^)]+)\): (\d+) continuations offered to target verification")
    verified = re.compile(r"Muse history verification: (\d+) batches, (\d+) predictions delivered")
    piped = re.compile(r"Muse pipelined verification: (\d+) extra eight-row tiles")
    reader = re.compile(r"Muse Engram reader: (\d+) batches, (\d+) target predictions verified")
    attempts = offers = fallback = batches = delivered = 0
    extra_tiles = memory = reader_verified = 0
    tiles = active_reader = 0
    current = None
    backend = None
    for line in log.splitlines():
        line = line.strip()
        if line.startswith("Muse Julietta draft:"):
            match = summary.fullmatch(line)
            if not match or (current and current[1] + current[2]) or tiles or active_reader:
                raise ValueError("incomplete Julietta verification")
            count, neural = map(int, match.groups())
            if not count or neural > count:
                raise ValueError("invalid Julietta attempts")
            current = (count, neural, 0)
            attempts += count
            offers += neural
        elif line.startswith("Muse n-gram "):
            match = ngram.fullmatch(line)
            if not match or current is None or current[2] or backend not in (None, match[1]):
                raise ValueError("unmatched Muse n-gram summary")
            backend, extra = match[1], int(match[2])
            if not 0 < extra <= current[0] - current[1]:
                raise ValueError("invalid Muse n-gram offers")
            current = (current[0], current[1], extra)
            fallback += extra
        elif line.startswith("Muse Engram reader:"):
            match = reader.fullmatch(line)
            if not match or current is None or active_reader:
                raise ValueError("missing or duplicate Engram draft summary")
            active_reader, checked = map(int, match.groups())
            if not (0 < active_reader <= current[0] - current[1] - current[2]
                    and active_reader <= checked <= 8*active_reader):
                raise ValueError("invalid Muse Engram verification")
            memory += active_reader
            reader_verified += checked
        elif line.startswith("Muse pipelined verification:"):
            match = piped.fullmatch(line)
            if not match or current is None or tiles or not 0 < int(match[1]) <= 3*(current[1]+current[2]):
                raise ValueError("invalid Muse verification pipeline")
            tiles = int(match[1])
            extra_tiles += tiles
        elif line.startswith("Muse history verification:"):
            match = verified.fullmatch(line)
            if not match or current is None:
                raise ValueError("unmatched Muse history verification")
            n, tokens = map(int, match.groups())
            if not (n == current[1] + current[2] + active_reader <= current[0] and 0 < n <= tokens <= 8*(n+tiles)):
                raise ValueError("invalid Muse verification counts")
            batches += n
            delivered += tokens
            tiles = active_reader = 0
            current = None
        elif line.startswith("Muse Julietta Q8_0 target:"):
            raise ValueError("sequential verification is not a batched speed measurement")
    if ("Muse Julietta neural draft" not in log or not offers or tiles or batches != offers + fallback + memory):
        raise ValueError("Julietta proposal verification was not confirmed")
    result = dict(attempts=attempts, batches=batches, delivered=delivered, tokens_per_batch=delivered/batches)
    if fallback or memory:
        result.update(neural_offers=offers, ngram_offers=fallback, ngram_backend=backend)
    if memory:
        result.update(engram_offers=memory, engram_verified=reader_verified)
    if extra_tiles:
        result.update(extra_tiles=extra_tiles, target_tiles=batches+extra_tiles)
    return result


def measure(engine, dense, candidate, flags, output, *, vocab=202048, prompts=PROMPTS,
            bench=BENCH, count=32, julietta_layer0=None, julietta_draft=None):
    if julietta_draft and julietta_layer0:
        raise ValueError("choose either the proposal network or the layer-zero router")
    output.mkdir(parents=True, exist_ok=False)
    requests = [(bench, count)] * 4 + [(ids, 8) for ids in prompts]
    runs, rates, prefixes = {}, {}, []
    for label, model in (("dense", dense), ("candidate", candidate)):
        selected = list(flags)
        if label == "candidate" and julietta_layer0:
            selected += ["--julietta-layer0", str(julietta_layer0.resolve(strict=True))]
        if label == "candidate" and julietta_draft:
            selected += ["--julietta-draft", str(julietta_draft.resolve(strict=True))]
        rows = execute(engine, model, selected, requests, output / label, vocab)
        runs[label] = rows
        rates[label] = speeds(rows, len(bench), count)
        if label == "dense":
            for ids, row in zip(prompts, rows[4:]):
                prefixes.extend((tuple(ids) + tuple(row["tokens"][:i]), 1)
                                for i in range(len(row["tokens"])))
        execute(engine, model, selected, prefixes, output / (label + "-forced"), vocab, dump=True)
    if julietta_layer0:
        for log in ("candidate.log", "candidate-forced.log"):
            if "Julietta top-3 active on layer 0" not in (output/log).read_text(encoding="utf-8", errors="replace"):
                raise ValueError("Julietta activation was not confirmed")
    draft_used = None
    if julietta_draft:
        log = (output / "candidate.log").read_text(encoding="utf-8", errors="replace")
        draft_used = draft_counts(log)
    kl = compare(output / "dense-forced.f32", output / "candidate-forced.f32", vocab)
    same = all(a["tokens"] == b["tokens"] for a, b in zip(runs["dense"], runs["candidate"]))
    goal = meets_target(rates)
    draft_sha = digest(julietta_draft) if julietta_draft else None
    mode = ("julietta:" + draft_sha if draft_sha else
            "lookup" if os.environ.get("STRATA_MUSE_LOOKUP") == "1" else "off")
    result = dict(julietta_sha256=digest(julietta_layer0) if julietta_layer0 else None,
                  draft_sha256=draft_sha, draft_mode=mode, engine_sha256=digest(engine), context=4096,
                  draft=draft_used, rates=rates, runs=runs, flags=flags, kl=kl, same_tokens=same,
                  speed_target=goal, target_tps=TARGET_TPS.copy(), exact=kl["passed"] and same)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}), flush=True)
    return result


def add_runner(parser):
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--evidence", type=Path, help="a new directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", type=int)
    group.add_argument("--gpus")
    parser.add_argument("--qsa-index", default=os.environ.get("STRATA_MUSE_QSA_INDEX") or "auto")
    parser.add_argument("--vram-only", action="store_true")


def flags_for(args):
    if not args.engine or not args.evidence or (args.device is None and not args.gpus):
        raise ValueError("supply --engine, --evidence and either --device or --gpus")
    flags = ["--device", str(args.device)] if args.device is not None else ["--gpus", args.gpus]
    if args.vram_only:
        flags.append("--vram-only")
    return flags if args.qsa_index == "auto" else flags + ["--qsa-index", args.qsa_index]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dense", type=Path)
    ap.add_argument("candidate", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--julietta-layer0", type=Path)
    group.add_argument("--julietta-draft", type=Path)
    add_runner(ap)
    args = ap.parse_args()
    flags = flags_for(args)
    if digest(args.dense) != DENSE_SHA:
        ap.error("Dense digest differs from the pinned Q4_K source")
    result = measure(args.engine, args.dense, args.candidate, flags, args.evidence,
                     julietta_layer0=args.julietta_layer0, julietta_draft=args.julietta_draft)
    raise SystemExit(0 if result["exact"] and result["speed_target"] else 1)
