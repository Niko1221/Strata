#!/usr/bin/env python3
"""Compare solo two-GPU GEN windows with a fresh serial run (correctness only).

python kv_pipeline.py ENGINE PROFILE.json --kv kvarn4
python kv_pipeline.py ENGINE PROFILE.json --kv int8 --resident 0

The default request is GEN 128 pin=6103 followed by 6136 comma-separated IDs.
The pin leaves 32 short-read tokens before the last prompt token. Decode
crosses the 6144 seal boundary. Each launch is cold with suffix lookup off.
Mode 1 and 2 require this STRATA_TRACE line after the prompt pipeline drains:
    strata pipeline: prompt N windows, T tokens
Older engines without that evidence cannot pass. In mode 2 a zero threshold
invites every speculative launch. Require actual hits, then force wrong guesses
and check recovery across a seal. BGEN belongs to kv_slots.py.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import kv_parity as kv
from kv_slots import reference


SHORT = 32


class PipelineEngine(kv.Engine):
    def drain(self, pipe):
        if pipe is self.p.stdout:
            return super().drain(pipe)
        for line in pipe:
            if any(tag in line for tag in ("holds its weights, session", "strata pipeline:",
                                           "strata serve: --pipeline-windows", "strata trace: read ")):
                self.logs.append(line)


def evidence(log, mode, force_miss, prompt, decode):
    """Use completed operations, not just startup flags, as evidence."""
    starts = re.findall(r"strata serve: --pipeline-windows (\d+): two verifiers per stage, "
                        r"2 stages overlap across windows", log)
    reads = re.findall(r"strata pipeline: prompt (\d+) windows, (\d+) tokens", log)
    summaries = re.findall(r"strata pipeline: (\d+) windows in [^\n]+? ms/window\): "
                           r"(\d+) speculative, (\d+) on the path, (\d+) rolled back, "
                           r"(\d+) below the gate \(theta 0\.00\)", log)
    kv.require(starts == ([str(mode)] if mode else []), "wrong pipeline startup")
    kv.require(f"strata trace: read {SHORT} tokens (windows)" in log, "missing short read")
    if mode:
        kv.require(len(reads) == 1 and int(reads[0][0]) >= 2 and int(reads[0][1]) == SHORT,
                   "unproven pipelined prompt")
    else:
        kv.require(not reads, "unexpected pipelined prompt")
    result = dict(mode=mode, force_miss=force_miss, prompt_windows=int(reads[0][0]) if reads else 0)
    if mode != 2:
        kv.require(" speculative," not in log and "strata pipeline: verdict" not in log,
                   "unexpected speculative decode")
        return result
    kv.require(len(summaries) == 1, "missing speculative summary")
    windows, spec, hits, undone, gated = map(int, summaries[0])
    verdicts = re.findall(r"strata pipeline: verdict p=(\d+) T=(\d+) a=(\d+) "
                          r"B (launched|ready|none)( ON)? ", log)
    kv.require(len(verdicts) == windows and windows > 1, "missing verdicts")
    pos = prompt - 1
    boundary = ((pos // 128) + 1) * 128
    launches = on_path = 0
    crossed = False
    for i, (p, width, accepted, state, on) in enumerate(verdicts):
        width, accepted = int(width), int(accepted)
        kv.require(int(p) == pos < prompt - 1 + decode and 0 <= accepted < width <= 2,
                   "invalid verdict progression")
        launched = state == "launched"
        kv.require(not on or (launched and accepted == width - 1), "invalid hit")
        launches += int(launched)
        # The final speculative successor is discarded even for a correct guess.
        if i < windows - 1:
            on_path += int(bool(on))
            if launched and not on and pos < boundary <= pos + width:
                crossed = True
        pos += accepted + 1
    kv.require(pos >= prompt - 1 + decode, "incomplete pipeline decode")
    kv.require(launches == spec == hits + undone and hits == on_path and not gated,
               "speculation counters disagree")
    if force_miss:
        kv.require(not hits and undone and crossed, "missing forced seal rollback")
    else:
        kv.require(hits > 0, "missing on-path speculation")
    return dict(result, windows=windows, speculative=spec, hits=hits, rolled_back=undone)


def exercise(case, profile, ids, mode, miss, expected):
    argv, env, _ = kv.command(profile, case, case.kv)
    argv[argv.index("--spec-min-p") + 1] = "0"
    argv.extend(["--pipeline-windows", str(mode), "--short-read", str(SHORT),
                 "--greedy", "--suffix-draft", "0", "--lookup-max-t", "0"])
    env.update(STRATA_PIPELINE_DEBUG="1", STRATA_PIPELINE_THETA="0",
               STRATA_PIPELINE_FORCE_MISS=str(miss), STRATA_PIPELINE_LOG="1",
               STRATA_IQ_MT_MIN="1", STRATA_TRACE="1", STRATA_DECODE_TIMING="1")
    engine = PipelineEngine(case.exe, argv, env, case.timeout)
    ok = False
    try:
        info = engine.ready()
        before = engine.stats()
        job = (f"pin={case.prompt - 1 - SHORT} {ids}", case.decode)
        tokens, = reference(engine, [job], True)
        stats = kv.check_stats(case, case.kv, before, engine.stats())
        ok = True
    finally:
        engine.close(ok)
    logs = "".join(engine.logs)
    kv.check_info(case, case.kv, info, logs)
    result = evidence(logs, mode, miss, case.prompt, case.decode)
    if expected is not None:
        for index, (actual, wanted) in enumerate(zip(tokens, expected, strict=True)):
            kv.require(actual == wanted, f"mode {mode} force_miss={miss} diverged at token {index}")
    print(json.dumps(dict(result, kv=case.kv, tokens=tokens, owners=stats)), flush=True)
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--kv", default="kvarn4")
    parser.add_argument("--gpus", nargs=2, type=int, default=[0, 1])
    parser.add_argument("--split", type=int, default=22)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--resident", type=int, default=4096)
    parser.add_argument("--prompt", type=int, default=6136)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=600)
    case = parser.parse_args()
    if (not re.fullmatch(r"int8|kvarn[2-8](/kvarn[2-8])?", case.kv) or
            min(case.gpus) < 0 or len(set(case.gpus)) != 2 or not 0 < case.split < 40 or
            not 0 <= case.resident <= case.context or case.prompt < 512 or case.timeout <= 0 or
            case.decode <= 4 + 128 - (case.prompt - 1) % 128 or
            case.prompt + case.decode + 4 > case.context):
        parser.error("use two GPUs and a decode that crosses a 128-token seal within context")
    case.exe = case.exe.resolve(strict=True)
    case.split = str(case.split)
    case.slots = case.groups = 1
    case.mtp, case.legacy, case.tail, case.iters, case.mode = True, False, None, None, "cold"
    profile = json.loads(case.profile.read_text(encoding="utf-8-sig"))
    case.prefill = int(profile["args"][profile["args"].index("--prefill") + 1])
    ids, = kv.prompts(case, list(map(str, range(2000, 2512))), 0)
    expected = exercise(case, profile, ids, 0, 0, None)
    for mode, miss in ((1, 0), (2, 0), (2, 1)):
        exercise(case, profile, ids, mode, miss, expected)


if __name__ == "__main__":
    try:
        main()
    except kv.Invalid as exc:
        raise SystemExit(str(exc))
    except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(type(exc).__name__) from None
