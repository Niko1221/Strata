"""Diagnose native GSQ STOP with three sequential, guarded process starts.

Use check/run with the same arguments as stop_probe.py. Use replay --results
DIR without the engine. Keep DIR private. It contains the first target logit
row per synthetic GEN, as raw little-endian binary32, including control rows.
This is a new deterministic experiment. It cannot turn a prior failure green.
"""

import argparse
from array import array
from contextlib import suppress
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "stop_probe.py"
if hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != ("ba4b5f05ebe523b4af231840e774f58e61249379e052c4602095bd6ad6554073"):
    raise RuntimeError("expected the frozen STOP probe")
SPEC = importlib.util.spec_from_file_location("stop_probe", SOURCE)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
pair, fixed, driver, require = probe.pair, probe.fixed, probe.driver, probe.require
PIN, PROMPT = probe.PIN, probe.PROMPT
FLAGS = dict(STRATA_DETERMINISTIC="1", STRATA_PREFILL_CPU_SHARE="0", STRATA_SPEC_FIXED="1")
ARMS = ("stopped", "matched", "fresh")
PRE = ("initial", "repeat")
TESTS = ("at2051", "at2052", "branch", "cap", "live")
HASHES = ("gdn", "kv", "ple", "pooled")
# Freeze the two synthetic completion IDs from the first pilot. Never change
# a later comparison prompt in response to a token mismatch in an earlier arm.
TAIL = [443, 4897]
FORK = [443, 11]


def arguments(cfg, uid):
    return [*probe.arguments(cfg, uid), "--pcie-frac", "1"]


def protocol(arm):
    """Return the wire plan including expected source positions for each GEN."""
    require(arm in ARMS, "unknown arm")
    fresh = arm == "fresh"
    for name, resume in zip(PRE, (0, PIN), strict=True):
        yield name, PROMPT, 1, resume, False, False
    for i, (name, ids, limit) in enumerate(
        (
            ("at2051", PROMPT, 1),
            ("at2052", PROMPT + TAIL[:1], 1),
            ("branch", PROMPT + FORK, 4),
            ("cap", PROMPT, 2),
            ("live", PROMPT + TAIL, 1),
            ("long", PROMPT, 3),
        )
    ):
        if fresh:
            yield f"reset{i}", probe.RESET, 1, 0, False, True
        elif name == "long":
            break
        stop = i < 2 and arm == "stopped"
        # ckpt=0 still restores the matching checkpoint. It keeps the clean
        # cap-one session from silently becoming the next live resume point.
        once = i < 2 and arm == "matched"
        resume = 0 if fresh else (len(ids) - 1 if name == "live" else PIN)
        yield name, ids, 32 if stop else limit, resume, stop, once


def command(ids, cap, once):
    mode = "ckpt=0" if once else f"pin={PIN}"
    return (f"GEN {cap} {mode} " + ",".join(map(str, ids)) + "\n").encode("ascii")


class Capture(probe.Session):
    deterministic = False
    full_pcie = False

    def read(self):
        channel, line = super().read()
        if channel == "err" and line.startswith("strata: deterministic mode ON "):
            self.deterministic = "STRATA_PREFILL_CPU_SHARE=0 " in line
        if channel == "out" and line.startswith("INFO "):
            self.full_pcie = "pcie_frac=1.00" in line.split()
        return channel, line

    def ready(self, cfg):
        verified = super().ready(cfg)
        require(self.deterministic and self.full_pcie, "missing deterministic startup or GPU-only misses")
        return dict(verified, deterministic=True, pcie_frac=1.0)

    def record(self, name, ids, cap, resume, stop, once):
        payload = command(ids, cap, once)
        with driver._deadline(self.child, "GEN", pair.GEN_NS / 1e9):
            driver._send(self.child, payload)
            row = probe.consume_response(self.read, lambda data: driver._send(self.child, data), ids, cap, resume, stop, once)
        blob = (self.directory / f"first.{self.index}").read_bytes()
        self.index += 1
        folder = self.directory.parent
        with (folder / f"{name}.f32").open("xb") as out:
            out.write(blob)
        row.update(first_logits=probe.first_logits(blob, row["ids"][0]), command_sha256=hashlib.sha256(payload).hexdigest())
        fixed.save(folder / f"{name}.json", row)
        print(folder.name, name, row["finish"], "resume", resume, "dropped", row["dropped"], flush=True)


def scenario(folder, cfg, exe, uid):
    folder.mkdir()
    env = pair.environment(cfg, uid, 1)
    allowed = {
        "CUDA_VISIBLE_DEVICES",
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
    }
    env = {k: v for k, v in env.items() if k.upper().startswith("STRATA_") or k.upper() in allowed}
    env.update(probe.DIAGNOSTICS, **FLAGS)
    fixed.placement.available(cfg, uid)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        env.update(TMP=temp, TEMP=temp, CUDA_CACHE_PATH=str(Path(temp) / "cuda"))
        child = subprocess.Popen(
            [str(exe), *arguments(cfg, uid)],
            cwd=temp,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            session = Capture(child, Path(temp))
            fixed.save(folder / "ready.json", session.ready(cfg))
            for request in protocol(folder.name):
                session.record(*request)
            session.quit()  # includes the frozen PHOTON, selected-page and residual checks
            fixed.save(folder / "complete.json", dict(verified=True, count=session.index))
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=30)
            for pipe in (child.stdin, child.stdout, child.stderr):
                with suppress(OSError):
                    pipe.close()


def units(word):
    """Integer multiples of 2^-149, including subnormals. Input must be finite."""
    exponent = (word >> 23) & 255
    mantissa = word & 0x7FFFFF
    value = ((mantissa | 0x800000) << (exponent - 1)) if exponent else mantissa
    return -value if word >> 31 else value


def difference(actual, reference):
    """Both byte parity and a retrospective top-1 margin check on two finite rows."""
    require(len(actual) == len(reference) == 4 * probe.VOCAB, "wrong comparison length")
    a, b = (memoryview(blob).cast("I") for blob in (actual, reference))
    changed = numeric = worst = 0
    index = None
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if x == y:
            continue
        changed += 1
        delta = abs(units(x) - units(y))
        numeric += delta != 0
        if delta > worst:
            worst, index = delta, i

    def top(blob, words):
        values = array("f", blob)
        require(all(map(math.isfinite, values)), "nonfinite comparison row")
        winner = values.index(max(values))
        second = max((i for i in range(len(values)) if i != winner), key=values.__getitem__)
        gap = units(words[winner]) - units(words[second])
        return dict(argmax=winner, runner_up=second, gap=math.ldexp(gap, -149), gap_gt_2err=gap > 2 * worst)

    observed, ref = top(actual, a), top(reference, b)
    return dict(
        count=probe.VOCAB,
        different_words=changed,
        different_values=numeric,
        bitwise_equal=changed == 0,
        max_abs=math.ldexp(worst, -149),
        worst_index=index,
        actual=observed,
        reference=ref,
        argmax_equal=observed["argmax"] == ref["argmax"],
    )


def load_arm(folder):
    expected = list(protocol(folder.name))
    ready = json.loads((folder / "ready.json").read_bytes())
    complete = json.loads((folder / "complete.json").read_bytes())
    require(
        ready["deterministic"] and ready["pcie_frac"] == 1 and complete == dict(verified=True, count=len(expected)),
        "incomplete process",
    )
    rows = {}
    for name, ids, cap, resume, stop, once in expected:
        row = json.loads((folder / (name + ".json")).read_bytes())
        require(
            row["command_sha256"] == hashlib.sha256(command(ids, cap, once)).hexdigest()
            and row["prompt_sha256"] == hashlib.sha256(fixed.encoded(ids)).hexdigest()
            and row["prompt"] == len(ids)
            and row["cap"] == cap
            and row["resume"] == resume
            and row["finish"] == ("cancel" if stop else "length")
            and row["dropped"] == ([[len(ids), 2, 1]] if stop else [])
            and len(row["ids"]) == (1 if stop else cap),
            "wrong control request",
        )
        probe.check_reuse(row.get("reuse"), resume, stop, once)
        if ids != probe.RESET:
            require(
                row["retained"] == 1 and row["checkpoint_at"] == ([PIN] if resume == 0 else []),
                "wrong pinned checkpoint",
            )
        else:
            require(row["retained"] == 0, "fresh control retained a checkpoint")
        blob = (folder / (name + ".f32")).read_bytes()
        require(probe.first_logits(blob, row["ids"][0]) == row["first_logits"], "changed private logit row")
        rows[name] = dict(row, blob=blob)
    return rows


def compare(data):
    comparisons = {}

    def add(a, x, b, y):
        row, ref = data[a][x], data[b][y]
        require(row["prompt_sha256"] == ref["prompt_sha256"], "comparison prompt drift")
        metrics = difference(row["blob"], ref["blob"])
        comparisons[f"{a}/{x} vs {b}/{y}"] = dict(
            ids_equal=row["ids"] == ref["ids"],
            actual_ids=row["ids"],
            reference_ids=ref["ids"],
            resumes=[row["resume"], ref["resume"]],
            first_logits=metrics,
            committed_hashes={k: row["state"][k] == ref["state"][k] for k in HASHES},
        )

    for arm in ARMS:
        add(arm, "repeat", arm, "initial")
        add(arm, "at2051", arm, "repeat")
    for a, b in (("stopped", "matched"), ("stopped", "fresh"), ("matched", "fresh")):
        for name in PRE + TESTS:
            add(a, name, b, name)
    # The long suffix window must actually accept a token that the cap clips.
    long = data["fresh"]["long"]
    cap_witness = long["windows"] == [[2050, 1], [2051, 2]] and long["offered"] == long["accepted"] == 1
    for arm in ARMS:
        cap = data[arm]["cap"]
        cap_witness &= cap["windows"] == long["windows"] and cap["offered"] == 1 and cap["accepted"] == 0
    continuation = all(rows["at2051"]["ids"] + rows["at2052"]["ids"] == rows["cap"]["ids"] == TAIL and rows["live"]["ids"] == long["ids"][2:] and long["ids"][:2] == TAIL for rows in data.values())
    failures = dict(
        ids=[k for k, v in comparisons.items() if not v["ids_equal"]],
        argmax=[k for k, v in comparisons.items() if not v["first_logits"]["argmax_equal"]],
        logits=[k for k, v in comparisons.items() if not v["first_logits"]["bitwise_equal"]],
        committed=[k for k, v in comparisons.items() if not all(v["committed_hashes"].values())],
    )
    return dict(
        passed=bool(cap_witness and continuation and not any(failures.values())),
        cap_witness=bool(cap_witness),
        continuation=continuation,
        failures=failures,
        comparisons=comparisons,
        reuse=probe.reuse_report(data),
        scope="First full target row of each paired synthetic GEN. Exact binary32 gap > 2*observed max error "
        "is retrospective only. It cannot override a parity failure. State hashes omit inactive tails. "
        "Deterministic suffix-only settings differ from the original pilot.",
    )


def check_report(saved, current):
    if "reuse" not in saved:
        saved = dict(saved, reuse="unknown")
    require(saved == current, "changed comparison report")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "run", "replay"])
    cli.add_argument("--config", type=Path)
    cli.add_argument("--exe", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--results", type=Path)
    args = cli.parse_args()
    require(sys.byteorder == "little" and array("f").itemsize == array("I").itemsize == 4, "need little-endian float32")
    if args.mode != "check" and not args.results:
        cli.error("run and replay require --results")
    if args.mode == "replay":
        root = args.results.resolve(strict=True)
    else:
        if not (args.config and args.exe and args.sha256):
            cli.error("check and run require --config --exe --sha256")
        config, exe = args.config.resolve(strict=True), args.exe.resolve(strict=True)
        require(fixed.sha(exe) == args.sha256.lower(), "wrong engine SHA-256")
        cfg = json.loads(config.read_bytes())
        paths, identities, *_ = pair.prepare(cfg, config, exe)
        if args.mode == "check":
            print("Verified GSQ inputs and engine. No GPU checks.")
            return
        root = pair.destination(args.results)
        root.mkdir()
        uid = fixed.placement.available(cfg)
        settings = arguments(cfg, "device0")
        for flag in ("--pack", "--native", "--ple-gguf", "--expert-profile"):
            settings[settings.index(flag) + 1] = f"<{flag[2:]}>"
        hashes = {k: fixed.sha(path) for k, path in paths.items()}
        for p in (SOURCE, Path(__file__)):
            hashes[p.name] = fixed.sha(p)
        fixed.save(
            root / "plan.json",
            dict(
                sha256=hashes,
                args=settings,
                pin=PIN,
                prompt=PROMPT,
                tail=TAIL,
                fork=FORK,
                arms=ARMS,
                env={**pair.BASE, **pair.FLAGS, **probe.DIAGNOSTICS, **FLAGS, "STRATA_HP_RESIDUAL": "1"},
            ),
        )

        def unchanged():
            require(
                all(fixed.identity(p) == identities[k] for k, p in paths.items())
                and fixed.sha(exe) == args.sha256.lower()
                and fixed.sha(paths["profile"]) == pair.PINS["profile"]
                and all(fixed.sha(p) == hashes[p.name] for p in (SOURCE, Path(__file__))),
                "study input changed",
            )

        for arm in ARMS:
            unchanged()
            scenario(root / arm, cfg, exe, uid)
        unchanged()
    report = compare({arm: load_arm(root / arm) for arm in ARMS})
    if args.mode == "run":
        fixed.save(root / "report.json", report)
    elif (root / "report.json").exists():
        check_report(json.loads((root / "report.json").read_bytes()), report)
    print(json.dumps({k: v for k, v in report.items() if k != "comparisons"}))
    require(report["passed"], "strict parity or coverage failed. See report and private rows")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        reason = str(e) if isinstance(e, probe.Incomplete) else type(e).__name__
        raise SystemExit("STOP controls failed: " + reason) from None
