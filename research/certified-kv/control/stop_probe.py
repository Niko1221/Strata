"""Native GSQ STOP regression. Run sequentially under an external resource guard.

check --config FILE --exe FILE --sha256 HASH  checks the private inputs offline.
run   adds --results NEW_DIR outside the checkout. Only synthetic IDs enter GEN.
Two processes run in sequence. The second uses fresh reads for every comparison.
The first target logit vector of each GEN is compared byte for byte. The native
serve diagnostic does not export subsequent logits. No private paths, raw logs,
logits, user conversations or device identifiers are saved in the receipts.
"""

import argparse
from array import array
from contextlib import suppress
import hashlib
import importlib.util
import json
from math import isfinite
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import threading

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("pair_language", HERE / "pair_language.py")
pair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pair)
fixed, driver = pair.fixed, pair.driver
PIN = 2049
VOCAB = 248320
# Repeated Qwen4 BPE IDs, synthetic raw completion, no template or sampling.
# Tokyo Kyoto Osaka Nagoya Hiroshima Sapporo Sendai Kobe Nara Kanazawa.\n
LINE = [
    51076,
    15560,
    78229,
    83985,
    28113,
    44525,
    54399,
    88326,
    326,
    658,
    17762,
    10678,
    2075,
    66965,
    443,
    4897,
    29564,
    1322,
    13674,
    13,
    198,
]
PROMPT = (LINE * 98)[:2051]
RESET = [9707, 11, 1879]
DIAGNOSTICS = dict(
    STRATA_TRACE="1",
    STRATA_STOP_TRACE="1",
    STRATA_SERVE_STOP_BOUND="1",
    STRATA_SERVE_STOP_SKIP="1",
    STRATA_STATE_HASH="1",
    STRATA_DUMP_FIRST_LOGITS="first",
)
WINDOW = re.compile(r"strata trace: window (\d+) (\d+) [0-9.]+ ms")
DROP = re.compile(r"strata serve: deferred STOP dropped p=(\d+) T=(\d+) emitted=(\d+)")
SUMMARY = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused .*?, (\d+) checkpoints$")
STATE = ("gdn", "ple", "tail", "pooled", "kv", "mtp", "stale", "dead", "pooled_full")
REUSE = re.compile(r"strata serve: STATE_REUSE resume=(\d+) source=(fresh|live|checkpoint|reread) live_ok=([01]) dropped_window=([01])")


class Incomplete(ValueError):
    """Only static messages belong in the public status."""


def require(condition, message):
    if not condition:
        raise Incomplete(message)


def arguments(cfg, uid):
    args = pair.arguments(cfg, uid)
    args[args.index("--prompt-cache") + 1] = "3"
    args[args.index("--suffix-draft") + 1] = "3"
    # A nonzero --mtp-max-t prevents automatic widening of lookup windows.
    # There is no MTP sidecar. Only a genuine suffix proposal can reach T=2.
    return args + [
        "--mtp-max-t",
        "2",
        "--pipeline-windows",
        "0",
        "--adapt-swaps",
        "0",
        "--prompt-cache-every",
        "0",
        "--prompt-cache-root",
        "0",
        "--short-read",
        "64",
        "--greedy",
    ]


def startup(lines, diagnostics, cfg):
    checked = fixed.placement.verify(diagnostics, "k8", cfg["device"])
    require(
        f"strata generate: profile {cfg['profile']}: 10240 ranked pairs, built for 10240 slots" in diagnostics,
        "profile mismatch",
    )
    require("KV streaming: 20480 of 131072 cells per QSA layer in VRAM" in diagnostics, "missing streaming")
    require(lines[-1].split()[:2] == ["READY", "131072"], "wrong READY")
    raw = [line.split()[1:] for line in lines if line.startswith("INFO ")]
    require(len(raw) == 1, "expected one INFO")
    info = dict(field.split("=", 1) for field in raw[0])
    expected = dict(
        context="131072",
        kv="int8",
        kv_resident="20480",
        spec="2",
        mtp_max="2",
        lookup="3",
        cvec="0",
        prefill_cap="256",
        conversation_cache_mib="0",
        expert_slots="6944",
        expert_slots_primary="6944",
        experts="10240",
    )
    require(
        len(info) == len(raw[0]) and "batch_slots" not in info and expected.items() <= info.items(),
        "unexpected native configuration",
    )
    return dict(checked, info=expected)


def state(line, consumed):
    parts = line.split()[3:]
    fields = dict(item.split("=", 1) for item in parts)
    require(len(parts) == len(fields) and int(fields["L"]) == len(consumed), "wrong committed length")
    require(list(map(int, fields["ple_prev"].split(","))) == consumed[-2:], "wrong PLE history")
    require(all(re.fullmatch("[0-9a-f]{16}", fields[k]) for k in STATE), "malformed state receipt")
    return fields


def first_logits(blob, first):
    require(len(blob) == 4 * VOCAB, "missing or incomplete first logits")
    values = array("f", blob)
    require(len(values) == VOCAB and all(map(isfinite, values)), "invalid first logits")
    require(values[first] == max(values), "first output differs from logit maximum")
    return hashlib.sha256(blob).hexdigest()


def check_reuse(info, resume, dropped, once):
    """Check a reported source against the fixed probe plan, never infer a missing one."""
    if info is None:
        return
    source = {0: "fresh", PIN: "checkpoint", PIN + 3: "live"}.get(resume)
    require(source is not None and info["source"] == source, "unexpected restore source")
    require(info["dropped_window"] is dropped, "drop diagnostic mismatch")
    require(info["live_ok"] is (not dropped and not once), "live eligibility mismatch")


def reuse_report(groups):
    """Old executables provided fingerprints and lengths only."""
    result = {arm: {name: r.get("reuse") for name, r in rows.items()} for arm, rows in groups.items()}
    present = {info is not None for rows in result.values() for info in rows.values()}
    require(len(present) == 1, "partial reuse diagnostics")
    if False in present:
        return "unknown"
    for arm, rows in groups.items():
        for name, row in rows.items():
            once = name.startswith("reset") or (arm == "matched" and name in ("at2051", "at2052"))
            check_reuse(row["reuse"], row["resume"], bool(row["dropped"]), once)
            if row["reuse"]["source"] == "live":
                require(name == "live" and rows["cap"]["reuse"]["live_ok"], "ineligible live source")
    return result


def consume_response(next_line, send, ids, cap, resume, stop, once=False):
    """React to stderr's flushed pre-verification marker, never to a timer."""
    tokens, windows, drops, checkpoints, states = [], [], [], [], []
    done = summary = sent = diagnostic = None
    reuse = []
    while done is None or summary is None:
        channel, line = next_line()
        if channel == "err":
            if m := WINDOW.fullmatch(line):
                p, t = map(int, m.groups())
                windows.append([p, t])
                if stop and sent is None and p >= len(ids):
                    require(p == len(ids) and t == 2, "no deferred two-row window at boundary")
                    send(b"STOP\n")
                    sent = [p, t]
            elif m := DROP.fullmatch(line):
                drops.append(list(map(int, m.groups())))
            elif m := re.match(r"strata trace: checkpoint at (\d+): sync ", line):
                checkpoints.append(int(m[1]))
            elif line.startswith("strata serve: STATE_HASH "):
                states.append(line)
            elif line.startswith("strata serve: STATE_REUSE"):
                m = REUSE.fullmatch(line)
                require(not diagnostic and m and int(m[1]) == resume, "invalid reuse diagnostic")
                diagnostic = dict(source=m[2], live_ok=m[3] == "1", dropped_window=m[4] == "1")
                check_reuse(diagnostic, resume, stop, once or len(ids) < 2051)
            elif m := SUMMARY.fullmatch(line):
                require(summary is None, "duplicate request summary")
                summary = list(map(int, m.groups()))
            elif "STRATA_CKPT_REREAD" in line or "STRATA_DUMP_FIRST_LOGITS: cannot" in line:
                raise ValueError("checkpoint bypass or missing diagnostic")
            continue
        fields = line.split()
        require(channel == "out" and fields and done is None, "invalid protocol order")
        tag = fields[0]
        if tag in ("RESUME", "REUSED"):
            require(len(fields) == 2 and not tokens, "invalid resume")
            reuse.append((tag, int(fields[1])))
        elif tag == "T":
            require(
                len(fields) == 2 and len(tokens) < cap and 0 <= int(fields[1]) < VOCAB and (not tokens or tokens[-1] not in driver.EOS),
                "invalid emitted token",
            )
            tokens.append(int(fields[1]))
        elif tag == "DONE":
            done = fields
        else:
            require(tag == "PP", "unexpected engine response")
    n = len(ids)
    require(reuse == [("RESUME", resume), ("REUSED", resume)], "wrong resume source")
    require(
        len(done) >= 16 and tokens and int(done[1]) == len(tokens) and int(done[2]) == n and int(done[8]) == resume and int(done[14]) == n - resume,
        "inconsistent DONE",
    )
    require(summary[:2] == [n, resume] and len(states) == 1, "missing request evidence")
    if n >= 2051:
        require(summary[2] == 1 and checkpoints == ([PIN] if resume == 0 else []), "missing or unexpected checkpoint")
    accepted, offered = map(int, done[6:8])
    require(0 <= accepted <= offered and windows and windows[0] == [n - 1, 1], "invalid initial window")
    require(all(t in (1, 2) for _, t in windows), "unexpected verify width")
    if stop:
        require(
            done[5] == "cancel" and sent == [n, 2] and windows == [[n - 1, 1], sent] and drops == [[n, 2, 1]] and len(tokens) == 1 and not offered,
            "STOP failed to drop exactly the requested window",
        )
    else:
        require(not drops and done[5] == "length" and len(tokens) == cap, "unexpected finish")
    require(tokens[-1] not in driver.EOS, "premature EOS")
    consumed = ids + tokens[:-1]
    receipt = state(states[0], consumed)
    return dict(
        prompt=n,
        prompt_sha256=hashlib.sha256(fixed.encoded(ids)).hexdigest(),
        cap=cap,
        resume=resume,
        finish=done[5],
        ids=tokens,
        accepted=accepted,
        offered=offered,
        windows=windows,
        dropped=drops,
        checkpoint_at=checkpoints,
        retained=summary[2],
        state=receipt,
        reuse=diagnostic,
    )


class Session:
    """Drain both pipes independently so STOP can arrive before the commit."""

    def __init__(self, child, directory):
        self.child = child
        self.directory = directory
        self.events = queue.Queue()
        self.features = []
        self.index = 0
        self.threads = []
        for channel, pipe in (("err", child.stderr), ("out", child.stdout)):
            thread = threading.Thread(target=self.pump, args=(channel, pipe), daemon=True)
            self.threads.append(thread)
            thread.start()

    def pump(self, channel, pipe):
        try:
            for line in iter(lambda: pipe.readline(65537), b""):
                if not line.endswith(b"\n"):
                    break
                self.events.put((channel, line.decode("utf8", errors="replace").rstrip("\r\n")))
        finally:
            self.events.put((channel, None))

    def read(self):
        channel, line = self.events.get()
        require(line is not None, "engine pipe closed early")
        if channel == "err" and any(k in line for k in ("QSA selection path:", pair.SELECTED, "HP residual mix")):
            self.features.append(line)
        return channel, line

    def ready(self, cfg):
        lines, stderr = [], []
        with driver._deadline(self.child, "startup", pair.READY_SECONDS):
            while not (lines and lines[-1].startswith("READY ") and any("slot 0 verified" in line for line in stderr)):
                channel, line = self.read()
                if channel == "err":
                    stderr.append(line)
                else:
                    require(not line.startswith(("T ", "DONE ", "ERR ")), "startup protocol")
                    lines.append(line)
        return startup(lines, "\n".join(stderr), cfg)

    def request(self, name, ids, cap, resume=0, stop=False):
        payload = f"GEN {cap} " + (f"pin={PIN} " if len(ids) >= 2051 else "ckpt=0 ") + ",".join(map(str, ids)) + "\n"
        with driver._deadline(self.child, "GEN", pair.GEN_NS / 1e9):
            driver._send(self.child, payload.encode("ascii"))
            row = consume_response(self.read, lambda data: driver._send(self.child, data), ids, cap, resume, stop)
        row["first_logits"] = first_logits((self.directory / f"first.{self.index}").read_bytes(), row["ids"][0])
        self.index += 1
        fixed.save(self.directory.parent / (name + ".json"), row)
        print(name, row["finish"], "resume", row["resume"], "dropped", row["dropped"], flush=True)
        return row

    def quit(self):
        with driver._deadline(self.child, "quit", 30):
            driver._send(self.child, b"QUIT\n")
            require(self.child.wait() == 0, "native process failed")
            for thread in self.threads:
                thread.join(timeout=5)
                require(not thread.is_alive(), "pipe reader stuck")
            while not self.events.empty():
                channel, line = self.events.get_nowait()
                require(channel != "out" or not line, "trailing response")
        pair.feature_check("\n".join(self.features), 1)


def stopped(request):
    a = request("stop2051", PROMPT, 32, stop=True)
    second = PROMPT + a["ids"]
    b = request("stop2052", second, 32, PIN, True)
    # The pending output of stop2052 must not become this prompt's next input.
    branch = second + [11 if b["ids"][0] != 11 else 198]
    other = request("branch", branch, 4, PIN)
    cap = request("cap", PROMPT, 2, PIN)
    follow = PROMPT + cap["ids"]
    live = request("live", follow, 1, len(follow) - 1)
    prompts = [("long", PROMPT, 3), ("same", second, 1), ("branch", branch, 4), ("live", follow, 1)]
    return dict(stop2051=a, stop2052=b, branch=other, cap=cap, live=live), prompts


def fresh(request, prompts):
    refs = {}
    for i, (name, ids, limit) in enumerate(prompts):
        if i:
            request(f"reset{i}", RESET, 1)
        refs[name] = request(name, ids, limit)
    return refs


def compare(rows, refs):
    cap, long = rows["cap"], refs["long"]
    require(
        cap["windows"] == long["windows"] == [[2050, 1], [2051, 2]] and cap["offered"] == long["offered"] == 1 and cap["accepted"] == 0 and long["accepted"] == 1,
        "no evidence that the cap cut an accepted window",
    )
    result = {}
    for name, ref in (
        ("stop2051", "long"),
        ("stop2052", "same"),
        ("branch", "branch"),
        ("cap", "long"),
        ("live", "live"),
    ):
        a, b = rows[name], refs[ref]
        require(a["prompt_sha256"] == b["prompt_sha256"] and b["resume"] == 0, "wrong reference")
        info = dict(first_logits_equal=a["first_logits"] == b["first_logits"], ids_equal=a["ids"] == b["ids"][: len(a["ids"])])
        if name in ("branch", "live"):
            # Stale cells, inactive tail slots and scratch are diagnostic only.
            info["committed_hashes"] = {k: a["state"][k] == b["state"][k] for k in ("gdn", "kv", "ple", "pooled")}
        result[name] = info
    passed = all(x["ids_equal"] and x["first_logits_equal"] and all(x.get("committed_hashes", {}).values()) for x in result.values())
    return dict(
        passed=passed,
        comparisons=result,
        reuse=reuse_report({"stopped": rows, "fresh": refs}),
        scope="First full vocabulary logit row per GEN and emitted IDs. State fingerprints are diagnostics, not proofs of cache equality. Synthetic single-GPU suffix windows only.",
    )


def scenario(folder, cfg, exe, uid, work):
    folder.mkdir()
    env = pair.environment(cfg, uid, 1)
    env = {
        k: v
        for k, v in env.items()
        if k.upper().startswith("STRATA_")
        or k.upper()
        in {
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
    }
    env.update(DIAGNOSTICS)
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
            session = Session(child, Path(temp))
            fixed.save(folder / "ready.json", session.ready(cfg))
            result = work(session.request)
            session.quit()
            return result
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=30)
            for pipe in (child.stdin, child.stdout, child.stderr):
                with suppress(OSError):
                    pipe.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "run"])
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--exe", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--results", type=Path)
    args = cli.parse_args()
    if args.mode == "run" and not args.results:
        cli.error("run requires --results")
    exe = args.exe.resolve(strict=True)
    require(fixed.sha(exe) == args.sha256.lower(), "wrong engine SHA-256")
    config = args.config.resolve(strict=True)
    cfg = json.loads(config.read_bytes())
    paths, identities, *_ = pair.prepare(cfg, config, exe)
    if args.mode == "check":
        print("Validated GSQ inputs and engine. No GPU checks.")
        return
    root = pair.destination(args.results)
    root.mkdir()
    uid = fixed.placement.available(cfg)
    hashes = {k: fixed.sha(path) for k, path in paths.items()}
    settings = arguments(cfg, "device0")
    for flag in ("--pack", "--native", "--ple-gguf", "--expert-profile"):
        settings[settings.index(flag) + 1] = "<" + flag[2:] + ">"
    fixed.save(
        root / "plan.json",
        dict(
            sha256=hashes,
            probe=fixed.sha(Path(__file__)),
            args=settings,
            env={**pair.BASE, **pair.FLAGS, **DIAGNOSTICS, "STRATA_HP_RESIDUAL": "1"},
            pin=PIN,
            stop_positions=[2051, 2052],
            prompt=PROMPT,
        ),
    )

    def unchanged():
        require(
            all(fixed.identity(p) == identities[k] for k, p in paths.items()) and fixed.sha(exe) == args.sha256.lower() and fixed.sha(paths["profile"]) == pair.PINS["profile"],
            "study input changed",
        )

    unchanged()
    rows, prompts = scenario(root / "stopped", cfg, exe, uid, stopped)
    unchanged()
    refs = scenario(root / "fresh", cfg, exe, uid, lambda call: fresh(call, prompts))
    unchanged()
    report = compare(rows, refs)
    fixed.save(root / "report.json", report)
    print(json.dumps(report))
    require(report["passed"], "clean comparison differs")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Untrusted OS/child exceptions can contain private paths.
        reason = str(e) if isinstance(e, Incomplete) else type(e).__name__
        raise SystemExit("STOP regression incomplete: " + reason) from None
