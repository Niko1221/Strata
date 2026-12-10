#!/usr/bin/env python3
"""ling32_serve_test.py - protocol test of `strata-ling32 --serve` on a fixture (or the real file).

  python ling32_serve_test.py STRATA_LING32_BINARY FIXTURE.strata [extra engine args...]

Checks (each prints ok / FAIL): INFO / READY lines and fields; greedy tokens of GEN equal the batch mode (`--ids ... --gen`) for the same ids (short prompt, a prompt longer than
one chunk); STAT before DONE and the DONE field count; prefix reuse (a prompt that extends prompt + generated tokens: RESUME = the resident positions, tokens identical to a fresh
run; the same long prompt again: RESUME = the start of its last prefill chunk, same tokens; an unrelated prompt: no RESUME); seeded sampling is reproducible and differs between
seeds; errors (unsupported key, empty / bad ids, prompt over the context) answer ERR and the engine stays up; STOP ends a running request with `cancel` and the next request still
works; QUIT exits with code 0.
"""
import subprocess
import sys
import threading
import queue

ENGINE, MODEL = sys.argv[1], sys.argv[2]
EXTRA = sys.argv[3:]
CHUNK, CTX = 64, 2048
fails = 0


SPEC = '--spec' in EXTRA   # speculative requests run through the engine cycle loop: one PP line, not one per chunk; DFly: no prefix reuse; MTP: append-only resume (RESUME = the fed positions)
MTP = SPEC and 'mtp' in EXTRA
NA_WITH_SPEC = ('one PP line per prefill chunk', 'same prompt again', 'the same 150-token prompt twice') if MTP else ('one PP line per prefill chunk', 'extension of prompt + generated', 'same prompt again', 'the same 150-token prompt twice')


def _strip_spec(a):   # the batch reference of a speculative run is the plain greedy run
    out, skip = [], False
    for x in a:
        if skip:
            skip = False
        elif x in ('--spec', '--mtp', '--spec-block'):
            skip = True
        elif x != '--spec-adaptive':
            out.append(x)
    return out


def check(ok, what):
    global fails
    if SPEC and what.startswith(NA_WITH_SPEC):
        print(f"  {what:<110} n/a (spec)")
        return
    print(f"  {what:<110} {'ok' if ok else 'FAIL'}")
    if not ok:
        fails += 1


EOS = {3, 0} if "fix" in MODEL.replace("\\", "/").split("/")[-1] else {156895, 156892}   # the fixtures' eos / pad; the real model's


def batch_tokens(ids, gen):
    """greedy continuation of the batch mode (its stop list is the real model's) cut at the first eos / pad of this model, like serve"""
    out = []
    for t in _batch_raw(ids, gen):
        out.append(t)
        if t in EOS:
            break
    return out


def _batch_raw(ids, gen):
    """greedy continuation of the batch mode for the same ids"""
    r = subprocess.run([ENGINE, "--model", MODEL, "--ids", ",".join(map(str, ids)), "--gen", str(gen), "--chunk", str(CHUNK), "--ctx", str(CTX), "--no-selfcheck"] + (_strip_spec(EXTRA) if MTP else EXTRA),
                       capture_output=True, text=True, timeout=600)
    for ln in r.stdout.splitlines():
        if ln.startswith("GEN:"):
            return [int(t) for t in ln[4:].split()]
    raise RuntimeError("no GEN line: " + r.stdout[-300:] + r.stderr[-300:])


class Engine:
    def __init__(self):
        self.p = subprocess.Popen([ENGINE, "--serve", "--model", MODEL, "--ctx", str(CTX), "--chunk", str(CHUNK), "--no-selfcheck"] + EXTRA, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for ln in self.p.stdout:
            self.q.put(ln.rstrip("\n"))
        self.q.put(None)

    def line(self, timeout=600):
        return self.q.get(timeout=timeout)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def start(self):
        info, ready = None, None
        while True:
            ln = self.line()
            if ln is None:
                raise RuntimeError("engine exited before READY")
            if ln.startswith("INFO "):
                info = ln
            if ln.startswith("READY"):
                ready = ln
                break
        return info, ready

    def gen(self, ids, max_new, keys="", stop_after=None):
        """-> dict(tokens, lines, resume, stat, done, pp, err)"""
        self.send(f"GEN {max_new} {keys + ' ' if keys else ''}{','.join(map(str, ids))}")
        r = dict(tokens=[], lines=[], resume=None, stat=None, done=None, pp=[], err=None)
        stopped = False
        while True:
            ln = self.line()
            if ln is None:
                raise RuntimeError("engine exited during a request")
            r["lines"].append(ln)
            w = ln.split()
            if w[0] == "T":
                r["tokens"].append(int(w[1]))
                if stop_after is not None and len(r["tokens"]) >= stop_after and not stopped:
                    self.send("STOP")
                    stopped = True
            elif w[0] == "RESUME":
                r["resume"] = int(w[1])
            elif w[0] == "PP":
                r["pp"].append(ln)
            elif w[0] == "STAT":
                r["stat"] = dict(kv.split("=") for kv in w[1:])
            elif w[0] == "DONE":
                r["done"] = w
                return r
            elif w[0] == "ERR":
                r["err"] = ln
                return r


e = Engine()
info, ready = e.start()
print("INFO:", info)
print("READY:", ready)
fi = dict(kv.split("=", 1) for kv in info.split()[1:])
check(info.startswith("INFO engine=strata-ling32-serve-0 arch=ling32 backend=cuda "), "INFO line starts like hy4's, engine / arch / backend")
for k in ("model", "layers", "vocab", "chunk", "session_reuse", "tier", "vram_ranks", "ram_ranks", "ssd_ranks", "dyn_slots", "lookahead_k", "prefetch", "turbo_ssd", "spec", "images"):
    check(k in fi, f"INFO has {k}={fi.get(k)}")
rw = ready.split()
check(rw[0] == "READY" and int(rw[1]) == CTX and "stop" in rw[2:], "READY <max_ctx> stop")

P1 = [5, 17, 100, 42, 7, 300, 12, 9, 33, 2, 64, 201]
P_LONG = [(7 * i + 3) % 500 + 1 for i in range(150)]      # three chunks of 64: the last one starts at 128
NEW = 40
# greedy identity with the batch mode
for name, ids in (("short prompt", P1), ("150-token prompt (3 chunks)", P_LONG)):
    r = e.gen(ids, NEW)
    ref = batch_tokens(ids, NEW)
    check(r["tokens"] == ref and len(ref) == NEW, f"greedy tokens of GEN equal the batch mode ({name}, {NEW} tokens)")
    d = r["done"]
    check(d is not None and d[0] == "DONE" and int(d[1]) == NEW and int(d[2]) == len(ids) and d[5] == "length" and len(d) == 11, f"DONE <made> <prompt> <ms> <ms> length + 5 more fields: {' '.join(d or [])[:90]}")
    st = r["stat"]
    check(st is not None and all(k in st for k in ("prefetch_hit", "h2d_mb_per_tok", "ssd_mb_per_tok", "decode_tps", "prefill_tps")) and r["lines"].index([x for x in r["lines"] if x.startswith("STAT")][0]) == len(r["lines"]) - 2,
          "STAT with prefetch_hit / h2d / ssd / decode_tps / prefill_tps right before DONE")
    check(len(r["pp"]) == (len(ids) + CHUNK - 1) // CHUNK, f"one PP line per prefill chunk ({len(r['pp'])})")
    last = r

# prefix reuse: the 150-token request is resident (150 + 40 tokens, 189 positions fed); extend it
gen_long = last["tokens"]
ids2 = P_LONG + gen_long + [11, 12, 13, 14, 15]
r = e.gen(ids2, 30)
check(r["resume"] == len(P_LONG) + len(gen_long) - 1, f"extension of prompt + generated: RESUME {r['resume']} (the resident positions {len(P_LONG) + len(gen_long) - 1})")
check(r["tokens"] == batch_tokens(ids2, 30), "tokens after the reused prefix equal a fresh batch run")
if MTP:   # the speculative request keeps a checkpoint 16 tokens before the end of its prompt (the 150-token request: 134); a re-rendered conversation resumes there
    P_RERENDER = P_LONG[:-6] + [201, 202, 203, 204, 205, 206, 207, 208]   # same conversation up to 6 tokens before the end of the first prompt, then different template tokens
    r = e.gen(P_RERENDER, 25)
    check(r["resume"] == len(P_LONG) - 16 and r["tokens"] == batch_tokens(P_RERENDER, 25), f"MTP: a re-rendered turn resumes at the checkpoint {len(P_LONG) - 16}, tokens exact: RESUME {r['resume']}")
# the same prompt again: rewinds to the checkpoint at the start of the last chunk
r = e.gen(ids2, 30)
ck_prev = len(P_LONG) + len(gen_long) - 1     # the previous request read ids2 from there: its last (only) chunk started at that position
check(r["resume"] == ck_prev, f"same prompt again: RESUME {r['resume']} (the start of the last prefill chunk of the previous request, {ck_prev})")
check(r["tokens"] == batch_tokens(ids2, 30), "tokens after the rewind equal a fresh batch run")
if MTP:
    check(r["resume"] == len(P_LONG) - 16, f"MTP: the same prompt again resumes at the older checkpoint {len(P_LONG) - 16}: RESUME {r['resume']}")
# a fresh 150-token prompt twice: the second time rewinds to the start of the last chunk (128)
P5 = [(13 * i + 7) % 500 + 1 for i in range(150)]
e.gen(P5, 10)
r = e.gen(P5, 10)
check(r["resume"] == 128 and r["tokens"] == batch_tokens(P5, 10), f"the same 150-token prompt twice: RESUME {r['resume']} (128), tokens exact")
# an unrelated prompt: nothing reused
ids3 = [(11 * i + 5) % 500 + 1 for i in range(90)]
r = e.gen(ids3, 20)
check(r["resume"] is None and r["tokens"] == batch_tokens(ids3, 20), "an unrelated prompt: no RESUME, tokens equal a fresh batch run")
# edited tail (shares the first 100 tokens of the resident prompt, then differs): rewinds only if it reaches the checkpoint, else resets; tokens exact either way
ids4 = ids3[:70] + [3, 4, 5, 6, 7, 8]
r = e.gen(ids4, 20)
ref4 = batch_tokens(ids4, 20)
check(r["tokens"] == ref4, f"a prompt sharing a prefix with the resident one (RESUME {r['resume']}): tokens equal a fresh batch run")
if r["tokens"] != ref4:
    print("   serve:", r["tokens"])
    print("   batch:", ref4)

# sampling: reproducible with a seed, different between seeds
a = e.gen(P1, 30, "temperature=0.8 top_p=0.95 top_k=20 seed=7")["tokens"]
b = e.gen(P1, 30, "temperature=0.8 top_p=0.95 top_k=20 seed=7")["tokens"]
c = e.gen(P1, 30, "temperature=0.8 top_p=0.95 top_k=20 seed=8")["tokens"]
check(a == b and len(a) >= 5, "temperature sampling with the same seed gives the same tokens (the fixture stops on its eos 3 / 0)")
if a != b:
    print("   a =", a)
    print("   b =", b)
check(a != c, "a different seed gives different tokens")
g = e.gen(P1, 30, "temperature=0")["tokens"]
check(g == batch_tokens(P1, 30), "temperature=0 is greedy")

# errors keep the engine up
r = e.gen(P1, 5, "penalty_repeat=1.1")
check(r["err"] is not None and r["err"].startswith("ERR unsupported key penalty_repeat"), f"unsupported key -> {r['err']}")
e.send("GEN 5 1,x,3")
check(e.line().startswith("ERR"), "a bad id list -> ERR")
e.send("GEN 5 " + ",".join(["1"] * (CTX + 5)))
check(e.line().startswith("ERR prompt exceeds context"), "a prompt over the context -> ERR")
e.send("HELLO")
check(e.line().startswith("ERR"), "an unknown line -> ERR")
r = e.gen(P1, 10)
check(r["tokens"] == batch_tokens(P1, 10), "the engine still answers after the errors")

# STOP: ends a running request, the next one works
r = e.gen(P1, 100000, stop_after=15)
check(r["done"] is not None and r["done"][5] == "cancel" and 15 <= len(r["tokens"]) < 400, f"STOP during decode -> DONE ... cancel after {len(r['tokens'])} tokens")
r = e.gen(P1, 12)
check(r["tokens"] == batch_tokens(P1, 12), "a request after a cancelled one is exact")
# STOP queued before the request: the flag is cleared at each GEN
e.send("STOP")
r = e.gen(P1, 8)
check(r["done"] is not None and r["done"][5] == "length" and len(r["tokens"]) == 8, "a STOP that arrived between requests does not cancel the next one")
# max_new = 0 and max_new above the room
r = e.gen(P1, 0)
check(r["done"] is not None and int(r["done"][1]) == 0, "max_new 0: prompt only, DONE 0")

# QUIT
e.send("QUIT")
try:
    rc = e.p.wait(timeout=60)
except subprocess.TimeoutExpired:
    rc = None
check(rc == 0, f"QUIT exits with code {rc}")
print(f"{'FAIL' if fails else 'PASS'} ({fails} failures)")
sys.exit(1 if fails else 0)
