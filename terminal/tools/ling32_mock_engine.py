"""A stand-in for `strata-ling32 --serve` that speaks the engine line protocol of the Ling-3.2-Air engine (serve/ling32_kind.py has the protocol) and answers with canned token ids.

For tests of serve, Control and the app against this engine's protocol before (and beside) the real runner: it checks the request lines the way the runner does (a bad flag or
key is an ERR), records every GEN line it got in --record FILE, and replays the token ids of --script FILE (a JSON list of ids, or a list of such lists, one per request in turn,
the last one repeating).  --delay S waits between tokens (cancel tests), --ctx N (or --max-context N) is the READY value.

    ling32_mock_engine.py --serve --model F.strata --ctx 8192 --tier hybrid --script ids.json --record gens.txt
    ling32_mock_engine.py --info F.strata --kv            -> arch=ling32 layers=42 vocab=157184 drafter=none images=0 tiers=A,B,C   (LING32_MOCK_CAPS="mtp=1 images=1" changes it: the real engine prints mtp=1 and images=1)

Pictures (the form agreed with L32-VISION, serve/ling32_kind.py): with `--vision FILE` and LING32_MOCK_CAPS "images=1" the INFO line says `images=1 vision=cpu|gpu` and a GEN line may carry one
`image=<path>` key per picture (%20 / %25 decoded) with one placeholder id (LING32_MOCK_PAD_ID, default 157157) per picture in the ids: the mock checks the files, answers
`IMG <i> <n>` per picture (n = LING32_MOCK_IMG_TOKENS, default 196, the 448x448 picture's count) before the first PP and counts the expanded ids (and the newline after <|vision_end|>)
in the prompt tokens, or `ERR image: ...`.

The stdout lines are the engine's: INFO engine=strata-ling32-serve-0 ... tier=A|B|C ..., READY <ctx> stop, [RESUME n], PP, T, STAT, DONE (11 fields), ERR.  The tier numbers in INFO / STAT
come from --tier and from the LING32_MOCK_STAT environment variable ("prefetch_hit=0.4 decode_tps=61.5 ...").
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

#: flag -> number of values.  The real engine's list (batch modes included) is longer; a flag it has that serve may pass is here.
KNOWN = {"--serve": 0, "--model": 1, "--native": 1, "--ctx": 1, "--max-context": 1, "--chunk": 1, "--device": 1, "--tc": 1, "--tc-moe": 1, "--graph": 0, "--no-graph": 0,
         "--mla-kernel": 1, "--tc-mode": 1, "--exact": 0, "--tier": 1, "--vram-budget-gib": 1, "--ram-budget-gib": 1, "--turbo-ssd": 0, "--cpu-coexec": 1, "--prefetch": 1,
         "--map-experts": 0, "--spec": 1, "--threads": 1, "--io-qd": 1, "--stop": 1, "--script": 1, "--record": 1, "--delay": 1, "--resident-experts": 1, "--vision": 1, "--vision-device": 1, "--mtp": 1, "--spec-adaptive": 0, "--spec-block": 1, "--vision-idle": 1, "--vision-max-pixels": 1}
SAMPLING = {"temperature", "top_p", "top_k", "seed"}
IGNORED = {"pcie_frac", "spec_min_p", "prefill_pipe", "thinking"}
PAD_ID = int(os.environ.get("LING32_MOCK_PAD_ID") or 157157)
IMG_TOKENS = int(os.environ.get("LING32_MOCK_IMG_TOKENS") or 196)
END_IDS = tuple(int(x) for x in (os.environ.get("LING32_MOCK_END_IDS") or "156895,156892").split(","))     # the real ids; a test with a small vocabulary names its own
TIERS = {"auto": "A", "vram": "A", "hybrid": "B", "nvme": "C", "a": "A", "b": "B", "c": "C"}


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_args(argv):
    opts, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a not in KNOWN:
            say(f"ERR unknown flag {a}")
            sys.exit(2)
        if KNOWN[a]:
            if i + 1 >= len(argv):
                say(f"ERR {a} needs a value")
                sys.exit(2)
            opts[a] = argv[i + 1]
            i += 1
        else:
            opts[a] = True
        i += 1
    return opts


def caps_of(env) -> dict:
    """What this mock says it can do: LING32_MOCK_CAPS="mtp=1 images=1" (default: no MTP, no images)."""
    return dict(p.split("=", 1) for p in str(env.get("LING32_MOCK_CAPS") or "").split() if "=" in p)


def stat_of(env) -> dict:
    out = {"prefetch_hit": "0", "h2d_mb_per_tok": "0", "ssd_mb_per_tok": "0", "decode_tps": "50.0", "prefill_tps": "500.0"}
    out.update(dict(p.split("=", 1) for p in str(env.get("LING32_MOCK_STAT") or "").split() if "=" in p))
    return out


def tier_numbers(tier: str) -> dict:
    return {"A": dict(vram_ranks=512, ram_ranks=0, ssd_ranks=0, dyn_slots=0, lookahead_k=0, prefetch=0),
            "B": dict(vram_ranks=131, ram_ranks=381, ssd_ranks=0, dyn_slots=672, lookahead_k=4, prefetch=1),
            "C": dict(vram_ranks=22, ram_ranks=83, ssd_ranks=407, dyn_slots=222, lookahead_k=4, prefetch=1)}[tier]


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--info"]:                                  # `exe --info FILE --kv`: the facts serve reads before a start
        caps = caps_of(os.environ)
        if "--kv" in args:
<<<<<<< Updated upstream
<<<<<<< Updated upstream
            say(f"arch=ling32 layers=42 vocab=157184 drafter=none images={caps.get('images', '0')}" + (f" vision={caps['vision']}" if caps.get("vision") in ("gpu", "cpu") else "") + " tiers=A,B,C" + (" mtp=1" if caps.get("mtp") == "1" else "") + (" mtp_auto=1" if caps.get("mtp_auto") == "1" else ""))
=======
            say(f"arch=ling32 layers=42 vocab=157184 drafter=none images={caps.get('images', '0')} tiers=A,B,C" + (" mtp=1" if caps.get("mtp") == "1" else "") + (" mtp_auto=1" if caps.get("mtp_auto") == "1" else ""))
>>>>>>> Stashed changes
=======
            say(f"arch=ling32 layers=42 vocab=157184 drafter=none images={caps.get('images', '0')} tiers=A,B,C" + (" mtp=1" if caps.get("mtp") == "1" else "") + (" mtp_auto=1" if caps.get("mtp_auto") == "1" else ""))
>>>>>>> Stashed changes
        else:
            say("arch=ling32 model=Ling-3.2-Air layers=42 kda=35 mla=7 dense=2 moe=40 hidden=2560 vocab=157184 experts=512 top_k=8 ctx_max=262144")
        return 0
    opts = parse_args(args)
    if "--serve" not in opts:
        say("ERR this mock only serves")
        return 2
    ctx = int(opts.get("--ctx", opts.get("--max-context", 8192)))
    chunk = int(opts.get("--chunk", 1024))
    delay = float(opts.get("--delay", 0))
    tier = TIERS.get(str(opts.get("--tier", "auto")).lower(), "A")
    nums = tier_numbers(tier)
    scripts = []
    if "--script" in opts:
        data = json.loads(open(opts["--script"], encoding="utf-8").read())
        scripts = data if data and isinstance(data[0], list) else [data]
    record = open(opts["--record"], "a", encoding="utf-8") if "--record" in opts else None
    base = os.path.basename(str(opts.get("--model") or opts.get("--native") or "mock.strata"))
    caps = caps_of(os.environ)
    # `--spec mtp` needs `--mtp FILE` (the engine refuses a missing sidecar at load, as the real one does) and the engine's `mtp=1` capability
    sidecar = opts.get("--mtp") or opts.get("--mtp-auto")                          # --mtp-auto FILE: the engine decides (here: always loads it when the mock says mtp_auto=1)
    if opts.get("--spec") == "mtp" and (not sidecar or not os.path.isfile(str(sidecar))):
        say("ERR --spec mtp needs --mtp FILE (the sidecar)")
        return 2
    spec_word = "mtp" if opts.get("--spec") == "mtp" else "off"
    has_vision = "--vision" in opts and caps.get("images") == "1"
    device = str(opts.get("--vision-device") or "cpu")
    images_info = f"images=1 vision={'cpu' if device == 'auto' else device}" if has_vision else "images=0"
    say(f"INFO engine=strata-ling32-serve-0 arch=ling32 backend=cuda model={base} layers=42 vocab=157184 chunk={chunk} session_reuse=1 tier={tier} "
        f"vram_ranks={nums['vram_ranks']} ram_ranks={nums['ram_ranks']} ssd_ranks={nums['ssd_ranks']} dyn_slots={nums['dyn_slots']} lookahead_k={nums['lookahead_k']} "
        f"prefetch={nums['prefetch']} turbo_ssd={1 if '--turbo-ssd' in opts else 0} spec={spec_word} " + (f"h2d_gbps={caps['h2d_gbps']} " if "h2d_gbps" in caps else "") + images_info)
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
            pairs = [p.split("=", 1) for p in parts[2:-1]]
            keys = dict(pairs)
        except (ValueError, IndexError):
            say("ERR bad GEN line")
            continue
        images = [v.replace("%20", " ").replace("%25", "%") for k, v in pairs if k == "image"]
        bad = [k for k in keys if k not in SAMPLING and k not in IGNORED and k != "image"]
        if bad:
            say(f"ERR unsupported key {bad[0]}")
            continue
        if images and "--vision" not in opts:
            say("ERR image: this engine was started without the Vision shard (--vision Ling-3.2-Air-Vision.strata)")
            continue
        pads = ids.count(PAD_ID)
        if images and pads != len(images):
            say(f"ERR image: {len(images)} files for {pads} image placeholders")
            continue
        if not images and pads:
            say(f"ERR image: 0 files for {pads} image placeholders")
            continue
        unreadable = next((p for p in images if not os.path.isfile(p)), None)
        if unreadable is not None:
            say(f"ERR image: cannot read {unreadable}")
            continue
        ptok = len(ids) + sum(IMG_TOKENS - 1 + 1 for _ in images)          # each pad becomes IMG_TOKENS ids, and the processor's newline follows <|vision_end|>
        for i in range(len(images)):
            say(f"IMG {i} {IMG_TOKENS}")
        if ptok >= ctx:
            say(f"ERR prompt exceeds context ({ptok} of {ctx})")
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
        while done_to < ptok:
            done_to = min(ptok, done_to + chunk)
            say(f"PP {done_to} {ptok} {(time.monotonic() - t0) * 1000:.0f} 1000.0")
        prompt_ms = (time.monotonic() - t0) * 1000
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
        st = stat_of(os.environ)
        accepted, offered = 0, 0
        if spec_word == "mtp":                                  # the mock's MTP numbers: LING32_MOCK_MTP="accept=0.82 tok_per_verify=1.85 k=2 drafts=33/40"
            mtp = dict(p.split("=", 1) for p in str(os.environ.get("LING32_MOCK_MTP") or "").split() if "=" in p)
            st.setdefault("spec_accept", mtp.get("accept", "0.82"))
            st.setdefault("tok_per_verify", mtp.get("tok_per_verify", "1.85"))
            st.setdefault("spec_k", mtp.get("k", "2"))
            accepted, offered = (int(x) for x in mtp.get("drafts", "33/40").split("/"))
        hits, lookups = (0, 0) if tier == "A" else (int(made * 40 * 0.4), made * 40)
        say("STAT " + " ".join(f"{k}={v}" for k, v in st.items()))
        say(f"DONE {made} {ptok} {prompt_ms:.1f} {(time.monotonic() - t1) * 1000:.1f} {finish} {accepted} {offered} {reused} {hits} {lookups}")


if __name__ == "__main__":
    sys.exit(main())
