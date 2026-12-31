"""A stand-in for `strata-nemochonk --serve` (the native engine of PR #10138, engine/src/nemochonk/nc_main.cpp `run_serve`) that speaks its line protocol and answers with canned token ids.

For tests of serve, Control and the app against this engine's protocol before (and beside) the real runner.  What it does is what nc_main.cpp does, no more (serve/nemochonk_kind.py lists
the protocol and the gaps against the other engines):

    nemochonk_mock_engine.py --serve --model D --ctx 8192 --chunk 256 --script ids.json --record gens.txt
    nemochonk_mock_engine.py --info --model D          -> the human summary the real `--info` prints (no key=value facts line)

stdout: `INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=N blocks=N vocab=N chunk=N vram_experts=A/B mtp=0|1`, `READY <ctx> stop`, per request `[RESUME n]`, `PP done total ms tok/s`,
`T <id>`, `DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|stopped> <mtp_accepted> <mtp_drafted> <reused>` (8 fields), `ERR <code>` (invalid_max_new, empty_prompt, prompt_exceeds_ctx).
stdin: `GEN <max_new> [temperature=|temp=] [top_p=] [min_p=] [top_k=] [seed=] [prefill=1] <id,id,...>`; an unknown key=value is ignored, as the real one ignores it; `STOP`, `QUIT` / `EXIT`.
NEMOCHONK_MOCK_PREDICT=1 is the nc/fastmtp engine (ncx_serve.inc): it takes the GEN key `predict=<ids>` (greedy requests only) and its DONE is 12 numbers long:
`... <finish> 0 0 <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>`.  Without it the mock is the PR engine (8 fields, `predict=` ignored like any unknown key).
--lose-helper FILE: a JSON list, one entry per request in turn over all runs of the mock (FILE is rewritten): the tokens after which the expert helper is lost (0: while the prompt is read,
null: not lost).  The engine then says so and exits with code 7, as ncx does.  With it, a prompt that ends with the start of the script gets the rest of the script, as from a real model.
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
         "--pp": 1, "--tg": 1, "--repeats": 1, "--port": 1, "--host": 1, "--served-model-name": 1, "--script": 1, "--record": 1, "--delay": 1, "--lose-helper": 1,
         # the flags of the ncx pack runtime (nc/cuda): memory (Computer use rule), pictures, drafting, prefix reuse
         "--ram-gib": 1, "--vram-gib": 1, "--vram-gib1": 1, "--dmtp5": 1, "--vision": 1, "--vision-mode": 1, "--prefix-cache": 1, "--max-ckpts": 1, "--cpu-experts": 1}
EOS_ID = 2
#: NEMOCHONK_MOCK_PREDICT=1: the mock is the nc/fastmtp engine: it takes `predict=<ids>` and prints the longer DONE (see the docstring).  Without it unknown keys are ignored, as the PR engine ignores them.
PREDICT = os.environ.get("NEMOCHONK_MOCK_PREDICT") == "1"
#: NEMOCHONK_MOCK_NCX_IMAGES=1: the mock is the ncx engine with its picture reader (INFO engine=ncx-serve-0 ... images=1): `image=<path>` keys, and like ncx_serve.inc it answers
#: `ERR image_token_count N placeholders vs M image tokens` unless the prompt holds one [IMG] (10) per merged-grid cell of the pictures (sizes: serve/nemochonk_images.py, the engine's rule)
NCX_IMAGES = os.environ.get("NEMOCHONK_MOCK_NCX_IMAGES") == "1"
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
    if NCX_IMAGES:
        say(f"INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks={BLOCKS} vocab={VOCAB} chunk={chunk} vram_experts=6468/14336 expert_slots=6468 experts=14336 "
            f"expert_cache_mib=26000 mtp=0 images=1 prefix_cache=1")
    else:
        say(f"INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus={gpus} blocks={BLOCKS} vocab={VOCAB} chunk={chunk} vram_experts=6468/14336 mtp={mtp}")
    count = os.getenv("NEMOCHONK_MOCK_HEAD_LORAS")
    say(f"READY {ctx} stop" + (f" head_loras={count}" if count else ""))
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
        prefill_only, csv, predict, temp, images = False, "", None, 0.0, []
        for tok in parts[1:]:
            k, eq, v = tok.partition("=")
            if eq:
                if k == "image" and NCX_IMAGES:
                    images.append(v.replace("%20", " ").replace("%25", "%"))
                elif k == "prefill" and v not in ("0", ""):
                    prefill_only = True
                elif k in ("temperature", "temp"):
                    try:
                        temp = float(v)
                    except ValueError:
                        pass
                elif k == "predict" and PREDICT and v:
                    predict = [int(x) for x in v.split(",") if x.isdigit()]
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
        if images:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
            from serve import nemochonk_images
            try:
                cells = sum(gh * gw for gh, gw in (nemochonk_images.file_grid(p) for p in images))
            except (OSError, ValueError) as e:
                say(f"ERR image_failed {e}")
                continue
            if ids.count(10) != cells:
                say(f"ERR image_token_count {ids.count(10)} placeholders vs {cells} image tokens")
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
        lose = None
        if "--lose-helper" in opts:
            with open(opts["--lose-helper"], encoding="utf-8") as f:
                left = json.load(f)
            lose = left.pop(0) if left else None
            with open(opts["--lose-helper"], "w", encoding="utf-8") as f:
                json.dump(left, f)
            script = script[next((k for k in range(min(len(script), len(ids)), 0, -1) if ids[-k:] == script[:k]), 0):]

        def helper_lost() -> int:
            say("ERR the expert helper (process 1) is gone")
            return 7
        if lose == 0:
            return helper_lost()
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
            if made == lose:
                return helper_lost()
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
        pred_drafted = pred_accepted = 0
        if predict and temp <= 0.0:                             # greedy only: the draft source is read at every step, the model's own token is the one that counts
            p = 0
            for t in script[:made]:
                if p < len(predict):
                    pred_drafted += 1                           # proposed predict[p] for this position
                    if t == predict[p]:
                        pred_accepted += 1
                        p += 1
                        continue
                if t in predict[p:]:                            # realign: the reply skipped ahead in the prediction
                    p = predict.index(t, p) + 1
        accepted, drafted = (int(made * 0.6), int(made * 0.9)) if mtp else (0, 0)
        if PREDICT:                                             # nc/fastmtp's line: ... <finish> 0 0 <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>
            say(f"DONE {made} {len(ids)} {pp_ms:.2f} {(time.monotonic() - t1) * 1000:.2f} {finish} 0 0 {reused} {made * 30} {made * 40} {pred_drafted} {pred_accepted}")
        else:
            say(f"DONE {made} {len(ids)} {pp_ms:.2f} {(time.monotonic() - t1) * 1000:.2f} {finish} {accepted} {drafted} {reused}")


if __name__ == "__main__":
    sys.exit(main())
