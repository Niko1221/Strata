#!/usr/bin/env python3
"""Native greedy slot isolation and BSTOP/reuse probe (not a timing test).

python kv_slots.py ENGINE PROFILE.json --kv kvarn4 --slots 4 --groups 2
Use --gpus 0 --split none --groups 1 for one device. Set --resident 0 for
fully resident caches. The profile is the same local INT8 preset as kv_parity.
Two waves compare every token against an isolated GEN on the same topology.
The staggered wave rotates clients, cancels one and immediately reuses its
slot with a different prompt, only after BDONE. Suffix drafting is disabled
and --spec-min-p is zero to exercise MTP even on low-confidence prompts.
With two GPUs and KVarN, --inject rollback or --inject before-queue rejects
one window on stage 1. Both the native rollback message and its ordered
stdout acknowledgement must match before the replay can count as a pass.
Add --repeat-prompt --slots 2 --groups 1 --prompt 19954 --decode 384
--context 262144 --resident 20480 to repeat the first wave after the
128-row rewind history expires. The extra wave reports reused and freshly
read tokens for each client and checks every output against isolated GEN.
Any divergence needs investigation.
"""
import argparse
import json
import re
import subprocess
from copy import copy
from pathlib import Path

import kv_parity as kv


class RouteProbe(kv.Engine):
    def __init__(self, *args):
        self.routes = []
        super().__init__(*args)

    def drain(self, pipe):
        def capture():
            for line in pipe:
                if line.startswith("strata batch: KVarN "):
                    self.routes.append(line.strip())
                yield line
        super().drain(pipe if pipe is self.p.stdout else capture())


class RejectionProbe(RouteProbe):
    """Use stdout for ordering. The two pipe readers can run in either order."""

    def __init__(self, case, argv, env):
        self.route = "piped" if case.groups > 1 else "serial"
        self.before = case.inject == "before-queue"
        self.rows = None
        self.markers = []
        switches = dict(env, STRATA_KV_BENCH="1", STRATA_KV_FAIL_STAGE="1")
        if self.before:
            switches["STRATA_KV_FAIL_BEFORE_QUEUE"] = "1"
        super().__init__(case.exe, argv, switches, case.timeout)

    def drain(self, pipe):
        def capture():
            for line in pipe:
                if line.startswith("strata verify: injected stage "):
                    self.markers.append(line.rstrip("\r\n"))
                yield line
        super().drain(capture() if pipe is self.p.stderr else pipe)

    def read(self):
        while True:
            stamp, words = super().read()
            if words[0] != "KV_REJECT":
                if words[0] in ("BT", "BDONE"):
                    kv.require(self.rows is not None, "slot output before injected rollback")
                return stamp, words
            kv.require(self.rows is None and len(words) == 3 and words[1] == self.route
                       and re.fullmatch(r"[1-9][0-9]*", words[2]), "unexpected rejection marker")
            self.rows = int(words[2])

    def verify(self):
        suffix = " (before queue)" if self.before else ""
        expected = (f"strata verify: injected stage 1 rejection; rolled back {self.rows} "
                    f"{self.route} rows on 2 stages{suffix}")
        kv.require(self.rows is not None and self.markers == [expected],
                   "missing or inconsistent injected rollback")
        return dict(stage=1, route=self.route, rows=self.rows, before_queue=self.before)


def workload(case):
    # Different first IDs, suffixes, prompt lengths and generation lengths.
    inputs = kv.prompts(case, list(map(str, range(2000, 2512))), 0)
    inputs.append(kv.prompts(case, list(map(str, range(3000, 3512))), 1)[0])
    return [(ids.rsplit(",", i)[0], case.decode - i) for i, ids in enumerate(inputs)]


def check_drafts(proposed, accepted, mtp):
    kv.require(0 <= accepted <= proposed and (proposed > 0) == mtp, "unexpected draft activity")


def reference(engine, jobs, mtp):
    answers = []
    for prompt, limit in jobs:
        engine.begin()
        engine.send(f"GEN {limit} {prompt}")
        ids = []
        while True:
            _, words = engine.read()
            if words[0] == "T":
                ids.append(int(words[1]))
            elif words[0] == "DONE":
                kv.require(int(words[1]) == len(ids) == limit and words[5] == "length" and
                           int(words[2]) == prompt.count(",") + 1, "incomplete isolated request")
                check_drafts(int(words[7]), int(words[6]), mtp)
                break
            else:
                kv.require(words[0] not in ("BT", "BADM", "BDONE"), "unexpected batch output")
        answers.append(ids)
    kv.require(len({tuple(ids[:min(map(len, answers))]) for ids in answers}) == len(answers),
               "isolated outputs indistinguishable across clients")
    return answers


def wave(engine, jobs, answers, mtp, stagger, *, repeat=False):
    """Admission T/DONE are ordered but BT/BDONE can interleave with either."""
    count = len(jobs) - 1
    pending, active, history = [], {}, []
    victim = count - 1
    peak = 0
    engine.begin()

    def dispatch(slot, client):
        kv.require(slot not in active and all(row["slot"] != slot for row in pending), "busy slot")
        prompt, limit = jobs[client]
        row = dict(slot=slot, client=client, emitted=0)
        pending.append(row)
        engine.send(f"BGEN {slot} {limit} {prompt}")

    def next_client(slot):
        dispatch(slot, (slot + int(stagger)) % count)

    for slot in range(1 if stagger else count):
        next_client(slot)
    while pending or active:
        _, words = engine.read()
        op = words[0]
        if op not in ("T", "DONE", "BADM", "BT", "BDONE"):
            continue
        if op in ("T", "DONE", "BADM"):
            kv.require(pending, "orphan admission")
            row = pending[0]
        else:
            kv.require(int(words[1]) in active, "orphan slot event")
            row = active[int(words[1])]
        slot, client = row["slot"], row["client"]
        emitted = row["emitted"]
        prompt, limit = jobs[client]
        if op == "DONE":
            kv.require("done" not in row and int(words[1]) == emitted == 1 and
                       int(words[2]) == prompt.count(",") + 1 and words[5] == "length",
                       "bad admission DONE")
            if repeat:
                kv.require(len(words) >= 15, "missing repeat prompt accounting")
                reused, fresh = int(words[8]), int(words[14])
                kv.require(min(reused, fresh) >= 0 and reused + fresh == int(words[2]),
                           "inconsistent repeat prompt accounting")
                row["prompt_counts"] = dict(reused=reused, fresh=fresh)
            row["done"] = True
        elif op == "BADM":
            kv.require(words[1:] == [str(slot), "1"] and row.get("done"), "bad admission")
            active[slot] = pending.pop(0)
            peak = max(peak, len(active))
        elif op in ("T", "BT"):
            kv.require(op == "BT" or "done" not in row, "late admission token")
            kv.require(emitted < limit and int(words[-1]) == answers[client][emitted],
                       f"slot {slot} client {client} diverged at token {emitted}")
            row["emitted"] += 1
            if stagger and op == "BT" and emitted == 1 and client != count:
                if slot == victim:
                    engine.send(f"BSTOP {slot}")
                    row["stopping"] = True
                else:
                    next_client(slot + 1)
        else:
            stopping = row.get("stopping", False)
            kv.require(int(words[2]) == emitted, "BDONE token count mismatch")
            if stopping:
                kv.require(words[3] == "cancel" and emitted < limit, "BSTOP missed cancellation")
            else:
                kv.require(words[3] == "length" and emitted == limit, "truncated slot")
            offered, kept = map(int, kv.fields(words[5:]).get("drafts", "0:0").split(":"))
            if not stopping:
                check_drafts(offered, kept, mtp)
            history.append(dict(slot=slot, client=client, emitted=emitted, finish=words[3],
                                proposed=offered, accepted=kept, **row.get("prompt_counts", {})))
            del active[slot]
            if stopping:
                kv.require(active, "cancellation did not overlap another client")
                dispatch(slot, count)

    kv.require(peak == count, "missing simultaneous slots")
    kv.require(sorted(r["client"] for r in history) == list(range(count + int(stagger))),
               "missing client or immediate reuse")
    return history


def exercise(case, profile, jobs, answers=None):
    argv, env, _ = kv.command(profile, case, case.kv)
    if case.mtp:
        argv[argv.index("--spec-min-p") + 1] = "0"
        argv.extend(["--suffix-draft", "0", "--lookup-max-t", "0"])
    argv.append("--greedy")
    inject = answers is not None and case.inject
    if answers is not None:
        if case.fixed_graph:
            env.update(STRATA_BATCH_FIXED_GRAPH="1", STRATA_BATCH_SELF_COMMIT="1")
        if case.async_commit:
            env.update(STRATA_BATCH_ASYNC_COMMIT="1")
    engine = RejectionProbe(case, argv, env) if inject else RouteProbe(case.exe, argv, env, case.timeout)
    ok = False
    try:
        info = engine.ready()
        if answers is None:
            result = reference(engine, jobs, case.mtp)
        else:
            result = []
            before = engine.stats()
            waves = ["initial", "staggered"]
            if case.repeat_prompt:
                waves.insert(1, "repeat")
            for name in waves:
                stagger = name == "staggered"
                rows = wave(engine, jobs, answers, case.mtp, stagger, repeat=name == "repeat")
                after = engine.stats()
                stats = kv.check_stats(case, case.kv, before, after)
                result.append(dict(staggered=stagger, clients=rows, owners=stats))
                if name == "repeat":
                    result[-1]["repeat_prompt"] = True
                before = after
        ok = True
    finally:
        engine.close(ok)
    if answers is not None and (case.fixed_graph or case.async_commit):
        width = case.slots // case.groups
        route = "piped" if case.groups > 1 else "serial"
        if case.fixed_graph:
            pattern = rf"fixed {route} rows={width} active=([1-9][0-9]*) idle_keep=0"
        else:
            pattern = rf"async serial rows=[1-9][0-9]* stages={len(case.gpus)} residual_copies=[1-9][0-9]* verdict=ok"
        match = re.fullmatch("strata batch: KVarN " + pattern, engine.routes[0]) if engine.routes else None
        kv.require(match and (not case.fixed_graph or int(match[1]) < width), "missing requested slot route")
        result[0]["activation"] = engine.routes[0]
    if inject:
        result[0]["rejection"] = engine.verify()
    kv.check_info(case, case.kv, info, "".join(engine.logs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--kv", default="kvarn4")
    parser.add_argument("--slots", type=int, choices=(2, 4), default=4)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--split", default="22")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--resident", type=int, default=4096)
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--no-mtp", dest="mtp", action="store_false")
    parser.add_argument("--repeat-prompt", action="store_true",
                        help="repeat both long prompts and report how much was reread")
    parser.add_argument("--inject", choices=("rollback", "before-queue"))
    parser.add_argument("--fixed-graph", action="store_true", help="require a padded KVarN graph with idle rollback")
    parser.add_argument("--async-commit", action="store_true", help="require asynchronous KVarN MTP commit")
    case = parser.parse_args()
    if case.repeat_prompt and (case.slots != 2 or not case.kv.startswith("kvarn") or
                               case.prompt < 1024 or case.decode < 384 or case.inject):
        parser.error("repeat needs two KVarN slots, prompt >= 1024, decode >= 384 and no injection")
    if case.fixed_graph and (case.mtp or not case.kv.startswith("kvarn") or case.slots <= case.groups):
        parser.error("fixed graph needs --no-mtp and at least two KVarN slots per group")
    if case.async_commit and (not case.mtp or not case.kv.startswith("kvarn") or case.groups != 1):
        parser.error("async commit needs KVarN MTP and --groups 1")
    case.split = "" if case.split == "none" else case.split
    cuts = [int(x) for x in case.split.split(",")] if case.split else []
    if case.inject and (not case.kv.startswith("kvarn") or len(cuts) != 1):
        parser.error("injection needs KVarN on two stages")
    if (not re.fullmatch(r"int8|kvarn[2-8](/kvarn[2-8])?", case.kv) or
            len(case.gpus) != len(set(case.gpus)) or min(case.gpus) < 0 or
            len(case.gpus) != len(cuts) + 1 or sorted({0, *cuts, 40}) != [0, *cuts, 40] or
            case.groups < 1 or case.slots % case.groups or (not cuts and case.groups > 1) or
            case.timeout < 1 or case.prompt < 256 or case.decode < 16 or
            case.context < case.prompt + case.decode + 2 or not 0 <= case.resident <= case.context):
        parser.error("invalid format, placement, slot groups, timeout or lengths")
    case.exe = case.exe.resolve(strict=True)
    case.legacy, case.tail, case.iters, case.mode = False, None, None, "cold"
    profile = json.loads(case.profile.read_text(encoding="utf-8-sig"))
    case.prefill = int(profile["args"][profile["args"].index("--prefill") + 1])
    jobs = workload(case)
    solo = copy(case)
    solo.slots = solo.groups = 1
    answers = exercise(solo, profile, jobs)
    results = exercise(case, profile, jobs, answers)
    print(json.dumps(dict(kv=case.kv, slots=case.slots, waves=results)))


if __name__ == "__main__":
    try:
        main()
    except kv.Invalid as exc:
        raise SystemExit(str(exc))
    except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(type(exc).__name__) from None
