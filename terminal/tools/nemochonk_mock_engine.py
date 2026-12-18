"""A stand-in for `strata-nemochonk --serve` (the native engine of PR #10138, engine/src/nemochonk/nc_main.cpp `run_serve`) that speaks its line protocol and answers with canned token ids.

For tests of serve, Control and the app against this engine's protocol before (and beside) the real runner.  What it does is what nc_main.cpp does, no more (serve/nemochonk_kind.py lists
the protocol and the gaps against the other engines):

    nemochonk_mock_engine.py --serve --model D --ctx 8192 --chunk 256 --script ids.json --record gens.txt
    nemochonk_mock_engine.py --info --model D          -> the human summary the real `--info` prints (no key=value facts line)

stdout: `INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=N blocks=N vocab=N chunk=N vram_experts=A/B mtp=0|1`, `READY <ctx> stop`, per request `[RESUME n]`, `PP done total ms tok/s`,
`T <id>`, `DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|stopped> <mtp_accepted> <mtp_drafted> <reused>` (8 fields), `ERR <code>` (invalid_max_new, empty_prompt, prompt_exceeds_ctx).
stdin: `GEN <max_new> [temperature=|temp=] [top_p=] [min_p=] [top_k=] [seed=] [prefill=1] <id,id,...>`; an unknown key=value is ignored, as the real one ignores it; `STOP`, `QUIT` / `EXIT`.
NEMOCHONK_MOCK_PREDICT=1 adds `predict=1` to INFO and takes the PROPOSED key `draft=<ids>` (answered by `STAT predict_accepted=A predict_rejected=R`).
--script FILE is a JSON list of ids (or a list of such lists, one per request in turn, the last one repeating), --record FILE keeps every GEN line, --delay S waits between tokens (cancel tests).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

#: flag -> number of values (the real CLI's list, nc_main.cpp print_usage; the last three are this mock's own)
KNOWN = {"--serve": 0, "--info": 0, "--bench": 0, "--version": 0, "--model": 1, "--chat": 1, "--system": 1, "--reasoning": 1, "--prompt": 1, "--ids": 1, "--gen": 1, "--gpus": 1, "--gpu-ids": 1,
         "--peer-device": 1, "--peer-direct": 1, "--peer-auto": 1, "--split": 1, "--ctx": 1, "--chunk": 1, "--vram-experts-gb": 1, "--vram-reserve-gb": 1, "--elastic": 1, "--kv-init": 1,
         "--kv": 1, "--promote": 1, "--expert-profile": 1, "--overlap": 1, "--cpu-threads": 1, "--temp": 1, "--top-p": 1, "--min-p": 1, "--top-k": 1, "--seed": 1, "--mtp": 1, "--mtp-dir": 1,
         "--mtp-gguf": 1, "--mtp-depth": 1, "--mtp-adaptive": 1, "--cuda-graph": 1, "--mtp-sample": 1, "--mmproj": 1, "--image": 1, "--lookup": 1, "--lookup-max-t": 1, "--dump-taps": 1,
         "--pp": 1, "--tg": 1, "--repeats": 1, "--port": 1, "--host": 1, "--served-model-name": 1, "--script": 1, "--record": 1, "--delay": 1}
EOS_ID = 2
#: NEMOCHONK_MOCK_PREDICT=1: the mock says `predict=1` in INFO and takes the proposed GEN key `draft=<ids>` (predicted outputs: serve/nemochonk_kind.py).  The real engine takes neither today.
PREDICT = os.environ.get("NEMOCHONK_MOCK_PREDICT") == "1"
VOCAB = 262144
BLOCKS = 44


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_args(argv):
    opts, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a not in KNOWN:
            sys.stderr.write(f"ERROR: unknown option {a}\n")
            sys.exit(2)
        if KNOWN[a]:
            if i + 1 >= len(argv):
                sys.stderr.write(f"ERROR: {a} needs a value\n")
                sys.exit(2)
            opts[a] = argv[i + 1]
            i += 1
        else:
            opts[a] = True
        i += 1
    return opts


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    opts = parse_args(args)
    if "--version" in opts:
        say("strata-nemochonk 0.0-mock")
        return 0
    if "--info" in opts:
        say("architecture:       MistralLarge5 / NemoChonk")
        say(f"sublayers:          72 -> {BLOCKS} fused blocks (32 GDP, 8 DSA, 28 MoE, 4 Dense)")
        say(f"hidden_dim:         3072 (dense_ffn=12288, vocab={VOCAB})")
        say("mtp:                present (depth=3, layers=1, is_moe=0, shortcut=0)")
        return 0
    if "--serve" not in opts:
        sys.stderr.write("ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n")
        return 2
    ctx = int(opts.get("--ctx", 8192))
    chunk = int(opts.get("--chunk", 0)) or 256
    delay = float(opts.get("--delay", 0))
    gpus = int(opts.get("--gpus", 1))
    mtp = 1 if str(opts.get("--mtp", "0")) == "1" else 0
    scripts = []
    if "--script" in opts:
        data = json.loads(open(opts["--script"], encoding="utf-8").read())
        scripts = data if data and isinstance(data[0], list) else [data]
    record = open(opts["--record"], "a", encoding="utf-8") if "--record" in opts else None
    say(f"INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus={gpus} blocks={BLOCKS} vocab={VOCAB} chunk={chunk} vram_experts=6468/14336 mtp={mtp}" + (" predict=1" if PREDICT else ""))
    say(f"READY {ctx} stop")
    stop = threading.Event()
    lines: list[str] = []
    cv = threading.Condition()
    eof = []

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if line == "STOP":
                stop.set()
                continue
            if not line:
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
        if line in ("QUIT", "EXIT"):
            return 0
        if not line.startswith("GEN "):
            continue                                            # (the real engine ignores other lines)
        stop.clear()
        if record:
            record.write(line + "\n")
            record.flush()
        parts = line[4:].split()
        try:
            max_new = int(parts[0])
        except (ValueError, IndexError):
            say("ERR invalid_max_new")
            continue
        max_new = max(0, max_new)
        prefill_only, csv, draft = False, "", None
        for tok in parts[1:]:
            k, eq, v = tok.partition("=")
            if eq:
                if k == "prefill" and v not in ("0", ""):
                    prefill_only = True
                elif k == "draft" and PREDICT and v:
                    draft = [int(x) for x in v.split(",") if x.isdigit()]
            else:
                csv = tok
        try:
            ids = [int(x) for x in csv.split(",")] if csv else []
        except ValueError:
            ids = []
        if not ids:
            say("ERR empty_prompt")
            continue
        if len(ids) > ctx:
            say("ERR prompt_exceeds_ctx")
            continue
        if prefill_only:
            max_new = 0
        common = 0
        while common < min(len(ids), len(previous)) and ids[common] == previous[common]:
            common += 1
        reused = common if common >= 16 else 0
        previous = ids
        if reused:
            say(f"RESUME {reused}")
        script = scripts[min(n_req, len(scripts) - 1)] if scripts else [ord("o"), ord("k"), EOS_ID]
        n_req += 1
        t0 = time.monotonic()
        done_to, stopped = reused, False
        while done_to < len(ids):
            if stop.is_set():
                stopped = True
                break
            step = min(len(ids) - done_to, chunk)
            done_to += step
            ms = (time.monotonic() - t0) * 1000
            say(f"PP {done_to} {len(ids)} {ms:.2f} {(done_to - reused) * 1000.0 / max(ms, 1e-6):.2f}")
        pp_ms = (time.monotonic() - t0) * 1000
        if stopped:
            say(f"DONE 0 {len(ids)} {pp_ms:.2f} 0.00 stopped 0 0 {reused}")
            continue
        if max_new == 0:
            say(f"DONE 0 {len(ids)} {pp_ms:.2f} 0.00 length 0 0 {reused}")
            continue
        t1 = time.monotonic()
        made, finish = 0, "length"
        for tok in script:
            if stop.is_set():
                finish = "stopped"
                break
            say(f"T {tok}")
            made += 1
            if tok == EOS_ID:
                finish = "stop"
                break
            if made >= max_new:
                finish = "length"
                break
            if delay:
                time.sleep(delay)
        else:
            finish = "length" if made >= max_new else "stop"
        if draft:                                               # the proposed predicted-output protocol: the draft is a lookup source; STAT before DONE
            kept = refused = p = 0
            for t in script[:made]:
                if p < len(draft) and t == draft[p]:
                    kept += 1
                    p += 1
                elif t in draft[p:]:                            # realign: the reply skipped ahead in the draft
                    refused += 1
                    p = draft.index(t, p) + 1
                else:
                    refused += 1
            say(f"STAT predict_accepted={kept} predict_rejected={refused}")
        accepted, drafted = (int(made * 0.6), int(made * 0.9)) if mtp else (0, 0)
        say(f"DONE {made} {len(ids)} {pp_ms:.2f} {(time.monotonic() - t1) * 1000:.2f} {finish} {accepted} {drafted} {reused}")


if __name__ == "__main__":
    sys.exit(main())
