"""Continue only the unstarted cells of the fixed pilot after a seven-row prefix.

Run under the same external resource guard as run.py. Keep the original
directory, the new directory and the exclusive .claimed file together as
private evidence. The claim persists after any launch, including failure.
The prefix and its logs can establish the recorded attempts only. Never use
a copied source to bypass a claim. A second session makes this exploratory.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as pilot

ev = pilot.moe_eval
FROZEN = {
    "run.py": "8b1470707bc463e51b32c44c5a0f066ba4716ed3d3315d6c6ab9eaa141d7f284",
    "placement.py": "65e645c4c5764ede198f301396ab864b26ede2b0886d7eefe3fc4fec79d2f836",
    "protocol.json": "6738d765fa71f7241a7503e3d23bc16f0c9ca7acd54e665993989be05bd6dc5c",
}
PREFIX = 7
TOTAL = 54
LOGS = "private-stderr"
BUSY = "busy or insufficient RAM/VRAM"
EOS = (248044, 248046)


def idle(cfg, uid=None):
    """Wait only for the original prelaunch availability gate. Never wrap a trial."""
    waiting = False
    while True:
        try:
            return pilot.placement.available(cfg, uid)
        except RuntimeError as exc:
            if str(exc) != BUSY:
                raise
            if not waiting:
                print("Waiting for idle ports, RAM and VRAM before launch.", flush=True)
                waiting = True
            time.sleep(10)


def rebuild(cfg, uid, env, spec):
    """Reconstruct run.collect's study plan independently of the supplied records."""
    paths = {k: Path(cfg[k]) for k in ("trunk", "ple", "profile", *pilot.ARMS)}
    pack = Path(cfg["pack"])
    paths.update(index=pack / "index.txt", experts=pack / "native_experts.txt", dense=pack / "dense.bin")
    identities = {path: pilot.identity(path) for path in paths.values()}
    hashes = {key: pilot.sha(path) for key, path in paths.items()}
    engines = {key: hashes[key] for key in pilot.ARMS}
    ev.require(len(set(engines.values())) == 3, "need distinct engine builds")
    weights = {key: hashes[key] for key in ("trunk", "ple")}
    pins = {**pilot.PROTOCOL["sha256"], **FROZEN}
    ev.require(spec["pins"] == pins, "fixed inputs changed")
    artifacts = dict(pins, engine_args=ev.digest(pilot.arguments(cfg, uid)), engine_env=ev.digest(env))
    artifacts.update({k: hashes[k] for k in ("profile", "index", "experts", "dense")})
    plan = ev.plan(
        dict(
            synthetic=False,
            engine_sha256=engines,
            gguf_sha256=weights,
            alpha="16 routed weights normalized by prefix mass of 8. Shared untouched.",
            hardware=cfg["hardware"],
            artifacts=artifacts,
            tasks=spec["tasks"],
            shared_settings="Qwen4 GSQ-RCO IQ3_S trunk40 + IQ4_NL PLE. Batch one, greedy, thinking off, "
            "no bias, lookups or draft. New process per trial. Two-token warmup. "
            "Wall time from measured GEN to DONE. Count emitted IDs including EOS. "
            "One device by UUID. Target 6944 physical slots. READY budget 300s.",
            **{k: pilot.PROTOCOL[k] for k in ("cap", "source", "repeats", "timeout_ns", "seed")},
        )
    )
    ev.require(len(plan["trials"]) == TOTAL, "unexpected plan size")
    return plan, identities


def regular(path, directory=False):
    info = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    ev.require(
        check(info.st_mode)
        and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
        "expected ordinary local records and directories",
    )


def logname(trial):
    return f"{LOGS}/{trial['seq']:02d}-{trial['arm']}.log"


def snapshot(root, expected, extra=()):
    """Reject even a zero-length unrecorded log. The original opens it before spawning."""
    regular(root, True)
    ev.require(
        {p.name for p in root.iterdir()} == {"plan.json", "runs.jsonl", LOGS, *extra},
        "unexpected study directory contents",
    )
    regular(root / LOGS, True)
    logs = [logname(trial) for trial in expected]
    ev.require(
        {p.name for p in (root / LOGS).iterdir()} == {Path(p).name for p in logs},
        "missing log or possible unrecorded attempt",
    )
    files = {}
    for name in ("plan.json", "runs.jsonl", *logs, *extra):
        regular(root / name)
        files[name] = pilot.sha(root / name)
    return files


def validate(row, trial, plan, spec, raw_log):
    ev.require(isinstance(row, dict), "invalid row")
    frozen = plan["spec"]
    fields = dict(
        trial,
        plan_sha256=plan["plan_sha256"],
        engine_sha256=frozen["engine_sha256"][trial["arm"]],
        gguf_sha256=frozen["gguf_sha256"],
        prompt_tokens=len(spec["ids"][trial["task"]]),
        draft_accepted=0,
        draft_offered=0,
        resume=0,
        step_basis="emitted_tokens_including_eos",
        stderr_sha256=hashlib.sha256(raw_log).hexdigest(),
        startup=pilot.placement.verify(
            raw_log.decode("utf8", errors="replace"), trial["arm"], spec["cfg"]["device"]
        ),
    )
    ev.require(
        ev.digest({k: row.get(k) for k in fields}) == ev.digest(fields),
        "assignment, digests, prompt or startup changed",
    )
    expected = set(fields) | {
        "produced_toks",
        "generated_tokens",
        "visible_tokens",
        "output",
        "status",
        "finish",
        "cache_counters",
        "prompt_ms",
        "decode_ms",
        "decode_steps",
        "decode_ns",
        "wall_ns",
    }
    if row.get("status") == "truncated":
        expected.add("reason")
    ev.require(set(row) == expected, "failed attempt or unexpected fields")
    ids = row.get("produced_toks")
    ev.require(
        isinstance(ids, list)
        and 0 < len(ids) <= frozen["cap"]
        and all(ev.natural(i) and i < 248320 for i in ids)
        and not any(i in EOS for i in ids[:-1]),
        "bad emitted token sequence",
    )
    stopped = ids[-1] in EOS
    if stopped:
        ev.require(
            row.get("status") == "ok" and row.get("finish") == "stop" and "reason" not in row,
            "failed attempt",
        )
    else:
        ev.require(
            len(ids) == frozen["cap"]
            and row.get("status") == "truncated"
            and row.get("finish") == row.get("reason") == "length",
            "not an original length completion",
        )
    visible = ids[:-1] if stopped else ids
    for key in ("generated_tokens", "visible_tokens", "decode_steps", "wall_ns", "decode_ns"):
        ev.require(ev.natural(row.get(key)), "missing or invalid " + key)
    ev.require(
        row["generated_tokens"] == row["decode_steps"] == len(ids)
        and row["visible_tokens"] == len(visible)
        and row.get("output") == spec["tok"].decode(visible),
        "emitted IDs, counts or text disagree",
    )
    ev.require(0 < row["decode_ns"] <= row["wall_ns"] <= frozen["timeout_ns"], "invalid measured interval")
    for key in ("prompt_ms", "decode_ms"):
        x = row.get(key)
        ev.require(
            type(x) is float and math.isfinite(x) and 0 <= x <= frozen["timeout_ns"] / 1e6, "invalid timing"
        )
    ev.require(row["decode_ms"] == row["decode_ns"] / 1_000_000, "decode times disagree")
    counters = row.get("cache_counters")
    ev.require(
        isinstance(counters, dict)
        and set(counters) in (set(), {"hits", "lookups", "ram_reads", "file_reads"})
        and all(type(v) is int for v in counters.values()),
        "bad counters",
    )


def line_bytes(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")


def verify_prefix(previous, plan, spec):
    trials = plan["trials"][:PREFIX]
    hashes = snapshot(previous, trials)
    ev.require((previous / "plan.json").read_bytes() == pilot.encoded(plan), "frozen plan mismatch")
    lines = (previous / "runs.jsonl").read_bytes().split(b"\n")
    ev.require(len(lines) == PREFIX + 1 and lines[-1] == b"", "expected exactly seven complete rows")
    for raw, trial in zip(lines[:-1], trials, strict=True):
        row = ev.parse(raw.decode("utf8"))
        ev.require(line_bytes(row) == raw + b"\n", "noncanonical JSONL row")
        validate(row, trial, plan, spec, (previous / logname(trial)).read_bytes())
    ev.require(snapshot(previous, trials) == hashes, "source changed during verification")
    return hashes


def append_suffix(previous, root, claim, record, plan, spec, uid, env, identities):
    trials = plan["trials"]
    digest = plan["plan_sha256"]
    frozen = plan["spec"]
    prior = record["previous_sha256"]
    current = {**prior, "continuation.json": hashlib.sha256(pilot.encoded(record)).hexdigest()}
    ledger = hashlib.sha256((root / "runs.jsonl").read_bytes())
    ev.require(ledger.hexdigest() == prior["runs.jsonl"], "prefix copy changed")
    with (root / "runs.jsonl").open("ab") as output:
        for trial in trials[PREFIX:]:
            n = trial["seq"] - 1
            idle(spec["cfg"], uid)
            ev.require(snapshot(previous, trials[:PREFIX]) == prior, "prior records changed")
            ev.require(snapshot(root, trials[:n], ["continuation.json"]) == current, "new records changed")
            if any(pilot.identity(path) != identity for path, identity in identities.items()):
                raise RuntimeError("artifact changed")
            if n == PREFIX:
                # One exclusive sibling per plan across result paths. Never remove after a launch.
                pilot.save(claim, record)
            else:
                ev.require(pilot.sha(claim) == current["continuation.json"], "continuation claim changed")
            row = pilot.launch(
                root,
                trial,
                digest,
                spec["run_trial"],
                spec["cfg"],
                uid,
                env,
                spec["ids"],
                spec["tok"],
                frozen["engine_sha256"],
                frozen["gguf_sha256"],
                False,
            )
            data = line_bytes(row)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
            ledger.update(data)
            print("recorded", trial["seq"], row["status"], flush=True)
            if row["status"] in ("error", "timeout"):
                raise RuntimeError("trial failed, keep the partial record and claim")
            name = logname(trial)
            validate(row, trial, plan, spec, (root / name).read_bytes())
            current[name] = row["stderr_sha256"]
            current["runs.jsonl"] = ledger.hexdigest()
            time.sleep(1)
    ev.require(snapshot(previous, trials[:PREFIX]) == prior, "prior records changed")
    ev.require(snapshot(root, trials, ["continuation.json"]) == current, "completed records changed")
    rows = ev.read_runs(plan, root / "runs.jsonl")
    report = ev.score(plan, {t["id"]: t for t in spec["tasks"]}, rows, [])
    # Preserve the frozen evaluator's numerical result and disclose the interruption alongside it.
    report.update(
        scope="exploratory_only",
        first_new_seq=PREFIX + 1,
        official_pr_eligible=False,
        continuation_sha256=current["continuation.json"],
        runs_sha256=current["runs.jsonl"],
    )
    pilot.save(root / "matched.json", report)
    print("Complete. Two sessions, exploratory only.", flush=True)


def resume(previous, config, root):
    previous = previous.resolve(strict=True)
    if root.exists() or root.is_symlink():
        raise FileExistsError("results already exist")
    root = root.resolve()
    for path in (previous, root):
        ev.require(not path.is_relative_to(HERE.parents[2]), "keep study files outside the checkout")
    ev.require(not root.is_relative_to(previous), "keep the original directory unchanged")
    for name, digest in FROZEN.items():
        ev.require(pilot.sha(HERE / name) == digest, "changed fixed source")
    # Refuse a second launcher before the resource wait and multi-GB model hashes.
    regular(previous / "plan.json")
    recorded = ev.load(previous / "plan.json")
    recorded_digest = ev.digest({key: recorded[key] for key in ("version", "spec", "trials")})
    ev.require(recorded_digest == recorded.get("plan_sha256"), "invalid plan digest")
    claim = previous.parent / f".continue-{recorded_digest}.claimed"
    if claim.exists():
        raise FileExistsError("continuation already claimed, do not reissue trials")
    cfg = ev.load(config)
    spec = pilot.prepare(cfg)
    uid = idle(cfg)
    for key in list(os.environ):
        if key.startswith(("STRATA_", "CUDA_", "NVIDIA_", "HIP_")):
            os.environ.pop(key)
    env = dict(cfg["environment"], CUDA_VISIBLE_DEVICES=uid)
    cuda = Path(cfg["cuda_bin"])
    os.environ["PATH"] = os.pathsep.join([str(cuda / "x64"), str(cuda), os.environ["PATH"]])
    plan, identities = rebuild(cfg, uid, env, spec)
    ev.require(plan["plan_sha256"] == recorded_digest, "frozen plan mismatch")
    hashes = verify_prefix(previous, plan, spec)
    record = dict(
        scope="exploratory_only",
        first_new_seq=PREFIX + 1,
        original_rows=PREFIX,
        total=TOTAL,
        boundary="Stopped at prelaunch availability check. Cells 8 through 54 run in a separate session.",
        previous_sha256=hashes,
        plan_sha256=plan["plan_sha256"],
        created_ns=time.time_ns(),
        runner_sha256=pilot.sha(Path(__file__)),
        claim=claim.name,
    )
    root.mkdir()
    (root / LOGS).mkdir()
    for name in hashes:
        with (root / name).open("xb") as out:
            out.write((previous / name).read_bytes())
    pilot.save(root / "continuation.json", record)
    print("Seven original records verified. Separate exploratory session starts at 8.", flush=True)
    append_suffix(previous, root, claim, record, plan, spec, uid, env, identities)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "config", "results"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    resume(args.previous, args.config, args.results)


if __name__ == "__main__":
    main()
