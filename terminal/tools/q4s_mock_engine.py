"""A stand-in for `strata-q4-lite --serve` (the standalone engine of Qwen4-35B-A3B's .strata builds) that speaks its line protocol and answers with canned token ids.

For tests of serve against this engine's protocol before (and beside) the real one: it checks the start flags the way the engine does (an unknown flag exits 2; the flags it accepts and ignores
print a stderr note), checks every GEN line (a key outside qwen4_family.STRATA_GEN_KEYS is `ERR unsupported key`, so hold=, logprobs=, image= and the loop keys are errors), records every GEN
line in --record FILE and replays the token ids of --script FILE (a JSON list of ids, or a list of such lists, one per request in turn, the last one repeating).  --delay S waits between tokens
(cancel tests).

    q4s_mock_engine.py --serve --model Q.strata --ple-gguf PLE.gguf --max-ctx 8192 --script ids.json --record gens.txt

The stdout lines are the engine's: INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite ..., READY <ctx> stop, [RESUME n], PP, T, STAT, DONE (11 fields), ERR (the engine stays up).
Environment: Q4S_MOCK_END_IDS ("248046,248044"), Q4S_MOCK_STAT, and for the flags serve does not pass the real engine: Q4S_MOCK_SCRIPT, Q4S_MOCK_RECORD, Q4S_MOCK_DELAY, Q4S_MOCK_ERR_ID.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import sys
import threading
import time

#: flag -> number of values (the engine's list: SHIP's GATE-Q4-SERVE).  Anything else exits 2.
KNOWN = {"--serve": 0, "--model": 1, "--native": 1, "--ple-gguf": 1, "--max-ctx": 1, "--max-context": 1, "--device": 1, "--gpu": 1, "--chunk": 1, "--max-tokens": 1, "--eos": 1,
         "--vram-budget": 1, "--vram-reserve": 1, "--ram-reserve-mib": 1, "--embed-host": 1, "--loop-adapter": 1, "--loop-passes": 1, "--loop": 1, "--loop-file": 1, "--mtp": 1, "--spec": 1, "--kv": 1, "--parallel": 1, "--batch": 1, "--slots": 1,       # --kv fp16|int8|fp8|k8v4|q4_0 (Q4-KV, merged into int-0226)
         "--script": 1, "--record": 1, "--delay": 1}
#: accepted and ignored by the real engine (a stderr note)
IGNORED_FLAGS = {"--vision": 1, "--loop-coda": 1, "--loop-direct-t1": 0, "--spec-min-p": 1,
                 "--conversation-cache-mib": 1, "--ple-io": 1, "--threads": 1, "--batch": 1, "--logits-rows": 1, "--kv-init": 1, "--tail-role-token": 1, "--session-save-reclaim": 0,
                 "--no-mmap": 0, "--ple-ram": 1}
GEN_KEYS = {"temperature", "top_p", "top_k", "min_p", "seed", "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "pen_from", "thinking"}
LOOP_GEN_KEYS = {"loop_passes", "loop_cd_omega", "loop_cd_thinking"}                  # the engine since 2eea8b18f1 (INT #48), and only with a Loop loaded
END_IDS = tuple(int(x) for x in (os.environ.get("Q4S_MOCK_END_IDS") or "248046,248044").split(","))


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_args(argv):
    opts, i = {}, 0
    while i < len(argv):
        a = argv[i]
        table = KNOWN if a in KNOWN else IGNORED_FLAGS if a in IGNORED_FLAGS else None
        if table is None:
            sys.stderr.write(f"unknown flag {a}\n")
            sys.exit(2)
        if table[a]:
            if i + 1 >= len(argv):
                sys.stderr.write(f"{a} needs a value\n")
                sys.exit(2)
            if table is KNOWN:
                opts[a] = argv[i + 1]
            else:
                sys.stderr.write(f"note: {a} is accepted and ignored by this engine\n")
            i += 1
        elif table is KNOWN:
            opts[a] = True
        i += 1
    return opts


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--version"]:
        say("strata-q4-lite 0.0-mock")
        return 0
    opts = parse_args(args)
    if "--serve" not in opts:
        say("ERR this mock only serves")
        return 2
    for flag, env in (("--script", "Q4S_MOCK_SCRIPT"), ("--record", "Q4S_MOCK_RECORD"), ("--delay", "Q4S_MOCK_DELAY")):      # serve passes the engine only the flags the real one takes: the mock's own are in the environment
        if flag not in opts and os.environ.get(env):
            opts[flag] = os.environ[env]
    if opts.get("--kv", "fp16") not in ("fp16", "int8", "fp8", "k8v4", "q4_0", "q4"):                                                       # the real engine: "--kv must be fp16, int8, fp8, k8v4 or q4_0"
        say("ERR --kv must be fp16, int8, fp8, k8v4 or q4_0")
        return 2
    if "--record" in opts:                                                                                                                    # the start line, for the tests: <record file>.argv
        with open(opts["--record"] + ".argv", "w", encoding="utf-8") as f:
            f.write(" ".join(args))
    err_id = os.environ.get("Q4S_MOCK_ERR_ID")                                                                                          # a prompt with this id is answered ERR (the engine stays up)
    ctx = int(opts.get("--max-ctx", opts.get("--max-context", 8192)))
    chunk = int(opts.get("--chunk", opts.get("--max-tokens", 256)))
    delay = float(opts.get("--delay", 0))
    scripts = []
    if "--script" in opts:
        data = json.loads(open(opts["--script"], encoding="utf-8").read())
        scripts = data if data and isinstance(data[0], list) else [data]
    record = open(opts["--record"], "a", encoding="utf-8") if "--record" in opts else None
    base = os.path.basename(str(opts.get("--model") or opts.get("--native") or "mock.strata"))
    asked_slots = int(opts.get("--parallel") or opts.get("--batch") or opts.get("--slots") or 1)
    # Q4-CORE's continuous batching: batch_slots=K (K <= N) in the INFO line; Loop on is ONE slot (absent when 1); Q4S_MOCK_SLOTS=K pretends the card holds only K
    slots = 1 if (opts.get("--loop-adapter") or opts.get("--loop-file")) else min(asked_slots, int(os.environ.get("Q4S_MOCK_SLOTS") or asked_slots))
    loop_file = opts.get("--loop-adapter") or opts.get("--loop-file")                      # Q4S_MOCK_OLD=1: an engine from before the Loop (it rejects the flag's keys)
    loop_passes = int(opts.get("--loop-passes") or opts.get("--loop") or 2) if loop_file and not os.environ.get("Q4S_MOCK_OLD") else 0
    hidden_on = os.environ.get("Q4S_MOCK_HIDDEN") == "1" and slots == 1
    say(f"INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model={base} layers=40 vocab=248320 chunk={chunk} session_reuse=1 tier=A vram_ranks=256 host_ranks=0 "
        f"spec=off images=0 loop={1 if loop_passes else 0}" + (f" loop_passes={loop_passes}" if loop_passes else "") + " vram_experts=10240 host_experts=0 embed_host=0"
        + (" hidden=r39" if hidden_on else "")
        + (f" batch_slots={slots}" if slots > 1 else ""))
    say(f"READY {ctx} stop")
    stop = threading.Event()
    lines: list[str] = []
    cv = threading.Condition()
    eof = []

    def reader():
        for line in sys.stdin:
            if line.startswith("STOP"):
                stop.set()
                continue
            with cv:
                lines.append(line)
                cv.notify()
        with cv:
            eof.append(True)
            cv.notify()
    threading.Thread(target=reader, daemon=True).start()
    n_req = 0
    previous: list[int] = []
    while True:
        with cv:
            while not lines and not eof:
                cv.wait()
            if not lines:
                return 0
            line = lines.pop(0)
        if line.startswith("QUIT"):
            return 0
        if not line.startswith("GEN "):
            say(f"ERR expected: GEN <max_new> [key=value ...] <ids>, got {line.split(' ', 1)[0].strip()}")
            continue
        stop.clear()
        if record:
            record.write(line)
            record.flush()
        parts = line.split()
        try:
            max_new = int(parts[1])
            ids = [int(x) for x in parts[-1].split(",")]
            keys = dict(p.split("=", 1) for p in parts[2:-1])
        except (ValueError, IndexError):
            say("ERR bad GEN line")
            continue
        if err_id and int(err_id) in ids:
            say("ERR mock refused this prompt")
            continue
        if loop_passes and "loop_passes" in keys and keys["loop_passes"] not in ("1", str(loop_passes)):
            say(f"ERR loop_passes: 1 or {loop_passes} (the loaded --loop), got {keys['loop_passes']}")
            continue
        allowed = set(GEN_KEYS)
        if hidden_on:
            allowed.add("hidden")
        bad = [k for k in keys if k not in allowed and not (loop_passes and k in LOOP_GEN_KEYS)]
        if bad:
            say(f"ERR GEN: unsupported key {bad[0]}")
            continue
        if "hidden" in keys and keys["hidden"] != "last_prompt_token":
            say("ERR hidden: unsupported representation " + keys["hidden"])
            continue
        if "top_k" in keys and int(keys["top_k"]) > 64:
            say("ERR GEN: top_k above 64")
            continue
        if len(ids) >= ctx:
            say(f"ERR prompt exceeds context ({len(ids)} of {ctx})")
            continue
        common = 0
        while common < min(len(ids), len(previous)) and ids[common] == previous[common]:
            common += 1
        reused = common if common >= 16 else 0
        previous = ids
        if reused:
            say(f"RESUME {reused}")
        script = scripts[min(n_req, len(scripts) - 1)] if scripts else [ord("o"), ord("k"), END_IDS[0]]
        n_req += 1
        t0 = time.monotonic()
        done_to = reused
        while done_to < len(ids):
            done_to = min(len(ids), done_to + chunk)
            say(f"PP {done_to} {len(ids)} {(time.monotonic() - t0) * 1000:.0f} 1000.0")
        prompt_ms = (time.monotonic() - t0) * 1000
        if keys.get("hidden") == "last_prompt_token" and not stop.is_set():
            # A 3-row chunk whose last row is not the first. Four little-endian floats, stream-major.
            raw = struct.pack("<4f", 9.0, 10.0, 11.0, 12.0)
            say("HS status=ok asked=last_prompt_token rep=r39 point=residual_streams_after_last_layer "
                "layer=39 hc=1 dim=4 dtype=f32 order=stream_major format=f32le_b64 model=Qwen4-35B-A3B-Compact.strata "
                f"rows=3 row=2 {base64.b64encode(raw).decode('ascii')}")
        t1 = time.monotonic()
        made, finish = 0, "length"
        for tok in script:
            if stop.is_set():
                finish = "cancel"
                break
            if made >= max_new:
                break
            say(f"T {tok}")
            made += 1
            if tok in END_IDS:
                finish = "stop"
                break
            if delay:
                time.sleep(delay)
        else:
            finish = "stop" if made < max_new else "length"
        if stop.is_set() and finish != "stop":
            finish = "cancel"
        stat = {"decode_tps": "60.0", "prefill_tps": "900.0"}
        stat.update(dict(p.split("=", 1) for p in str(os.environ.get("Q4S_MOCK_STAT") or "").split() if "=" in p))
        say("STAT " + " ".join(f"{k}={v}" for k, v in stat.items()))
        say(f"DONE {made} {len(ids)} {prompt_ms:.1f} {(time.monotonic() - t1) * 1000:.1f} {finish} 0 0 {reused} 0 0")


if __name__ == "__main__":
    sys.exit(main())
