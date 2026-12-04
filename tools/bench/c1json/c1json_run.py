#!/usr/bin/env python3
"""c1json_run.py - C1 (one request at a time) structured-output benchmark driver (lane Q4-C1, 0.2.27).

Drives an engine directly over Strata's line protocol (`<engine> --serve <args>`: GEN / T / STAT / DONE, ids in, ids out), so that decode time is the
engine's own (DONE decode_ms), without the HTTP server in between.  The prompts come from mk_prompts.py (prompts/*.json); the chat template and the
tokenizer are the pack's (tokenizer.json + chat_template.jinja).  Greedy (temperature 0), thinking off.

  c1json_run.py --prompts DIR --tokenizer tokenizer.json --template chat_template.jinja --label NAME --out results.json \
                [--ref plain-results.json] [--kinds toolcall,extract] [--sizes 1k,8k] [--reps 2] [--env K=V ...] [--grammar] -- ENGINE ARGS...

Per run it records: decode tok/s (made-1 tokens over decode_ms, the first token comes from the prefill logits), prefill tok/s, and when the engine prints a
`SPEC ...` line (rounds, tokens, forced, drafted, width...) the tokens accepted per verify, the forced tokens per verify and the mean verify width.
--ref: the ids of the same prompt in an earlier results file (the plain run); `identical` says whether this run's ids equal them (and the first differing index).
"""
import argparse
import hashlib
import json
import os
import queue
import shlex
import statistics
import subprocess
import sys
import threading
import time


def load_prompts(d, kinds, sizes):
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    out = []
    for m in man["prompts"]:
        if kinds and m["kind"] not in kinds:
            continue
        if sizes and m["size"] not in sizes:
            continue
        out.append(json.load(open(os.path.join(d, m["id"] + ".json"), encoding="utf-8")))
    return out


class Renderer:
    def __init__(self, tok_path, tmpl_path):
        from tokenizers import Tokenizer
        import jinja2
        self.tok = Tokenizer.from_file(tok_path)
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
        self.tpl = env.from_string(open(tmpl_path, encoding="utf-8").read())

    def ids(self, p):
        text = self.tpl.render(messages=p["messages"], tools=p.get("tools"), add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


class Engine:
    def __init__(self, argv, env, log):
        e = dict(os.environ)
        e.update(env)
        self.log = open(log, "wb")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=e, bufsize=0, start_new_session=True)
        self.q = queue.Queue()
        self.info = ""
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        buf = b""
        while True:
            c = self.p.stdout.read(65536)
            if not c:
                self.q.put(None)
                return
            buf += c
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.q.put(line.decode("utf-8", "replace").rstrip("\r"))

    def wait_ready(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                line = self.q.get(timeout=5)
            except queue.Empty:
                if self.p.poll() is not None:
                    raise SystemExit("engine exited early (see the engine log)")
                continue
            if line is None:
                raise SystemExit("engine closed stdout before READY (see the engine log)")
            if line.startswith("INFO"):
                self.info = line
            if line.startswith("READY"):
                return time.time() - t0
            if line.startswith("ERR"):
                raise SystemExit("engine: " + line)
        raise SystemExit("engine not ready in time")

    def gen(self, ids, max_new, extra="temperature=0", timeout=900):
        self.p.stdin.write(("GEN %d %s %s\n" % (max_new, extra, ",".join(map(str, ids)))).encode())
        self.p.stdin.flush()
        toks, stat, spec, done, err = [], {}, {}, None, None
        t0 = time.time()
        while True:
            try:
                line = self.q.get(timeout=30)
            except queue.Empty:
                if time.time() - t0 > timeout or self.p.poll() is not None:
                    raise SystemExit("engine stalled or died during a request")
                continue
            if line is None:
                raise SystemExit("engine closed stdout during a request")
            if line.startswith("T "):
                toks.append(int(line[2:]))
            elif line.startswith("STAT "):
                stat = dict(kv.split("=", 1) for kv in line[5:].split() if "=" in kv)
            elif line.startswith("SPEC "):
                spec.update(dict(kv.split("=", 1) for kv in line[5:].split() if "=" in kv))
            elif line.startswith("SPEC2 "):
                spec.update(dict(kv.split("=", 1) for kv in line[6:].split() if "=" in kv))
            elif line.startswith("DONE "):
                done = line.split()
                break
            elif line.startswith("ERR"):
                err = line
                break
        return toks, stat, spec, done, err

    def close(self):
        try:
            self.p.stdin.write(b"QUIT\n")
            self.p.stdin.flush()
            self.p.wait(60)
        except Exception:
            try:
                os.killpg(self.p.pid, 15)
            except Exception:
                pass


def num(d, k, default=0.0):
    try:
        return float(d.get(k, default))
    except (TypeError, ValueError):
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra", default="temperature=0", help="extra GEN keys (e.g. a grammar key an engine takes)")
    ap.add_argument("--grammar", action="store_true", help="add schema=<file> to the GEN line of prompts that have a schema (engines with --draft-grammar)")
    ap.add_argument("--ready-timeout", type=float, default=1200)
    ap.add_argument("--max-new", type=int, default=0, help="override the prompts' max_new (0 = as in the prompt file)")
    ap.add_argument("engine", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    argv = a.engine[1:] if a.engine and a.engine[0] == "--" else a.engine
    env = dict(kv.split("=", 1) for kv in a.env)
    kinds = [k for k in a.kinds.split(",") if k]
    sizes = [s for s in a.sizes.split(",") if s]
    prompts = load_prompts(a.prompts, kinds, sizes)
    R = Renderer(a.tokenizer, a.template)
    ref = {}
    if a.ref:
        for r in json.load(open(a.ref))["runs"]:
            ref[r["id"]] = r["ids"]
    outdir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(outdir, exist_ok=True)
    eng = Engine(argv, env, os.path.join(outdir, a.label + ".engine.log"))
    load_s = eng.wait_ready(a.ready_timeout)
    print("ready in %.0f s: %s" % (load_s, eng.info[:160]), flush=True)
    runs = []
    for p in prompts:
        ids = R.ids(p)
        mx = a.max_new or p["max_new"]
        extra = a.extra
        if a.grammar and p.get("schema"):
            sf = os.path.join(outdir, "schema-%s.json" % p["id"])
            json.dump(p["schema"], open(sf, "w"))
            extra += " schema=" + sf
        for rep in range(a.reps):
            toks, stat, spec, done, err = eng.gen(ids, mx, extra)
            if err:
                print("%s: %s" % (p["id"], err), flush=True)
                runs.append({"id": p["id"], "rep": rep, "error": err})
                break
            made, ptok, pms, dms = int(done[1]), int(done[2]), float(done[3]), float(done[4])
            tps = (made - 1) / (dms / 1000.0) if made > 1 and dms > 0 else 0.0
            r = {"id": p["id"], "kind": p["kind"], "size": p["size"], "rep": rep, "prompt_tokens": ptok, "made": made, "finish": done[5],
                 "decode_ms": dms, "decode_tps": round(tps, 2), "prefill_tps": round(ptok / (pms / 1000.0), 1) if pms > 0 else 0, "ids": toks,
                 "sha": hashlib.sha256(",".join(map(str, toks)).encode()).hexdigest()[:16]}
            if spec:
                rounds = num(spec, "rounds")
                r["spec"] = spec
                if rounds > 0:
                    r["tok_per_verify"] = round(num(spec, "tokens") / rounds, 3)
                    r["forced_per_verify"] = round(num(spec, "forced") / rounds, 3)
                    r["width_mean"] = round(num(spec, "width") / rounds, 2)
            if p["id"] in ref:
                rid = ref[p["id"]]
                n = min(len(rid), len(toks))
                first = next((i for i in range(n) if rid[i] != toks[i]), None)
                r["identical"] = first is None and len(rid) == len(toks)
                r["common_prefix"] = n if first is None else first
                r["ref_len"] = len(rid)
            runs.append(r)
            print("%-12s rep%d prompt %5d made %4d decode %7.2f tok/s%s%s%s" % (
                p["id"], rep, ptok, made, tps,
                "  tok/verify %.2f" % r["tok_per_verify"] if "tok_per_verify" in r else "",
                "  forced/verify %.2f  width %.1f" % (r["forced_per_verify"], r["width_mean"]) if "forced_per_verify" in r else "",
                "  identical=%s" % r["identical"] if "identical" in r else ""), flush=True)
    eng.close()
    summ = {}
    for r in runs:
        if "error" in r or r["rep"] == 0 and a.reps > 1:
            continue
        summ.setdefault(r["id"], []).append(r["decode_tps"])
    out = {"label": a.label, "argv": argv, "env": env, "load_s": round(load_s, 1), "info": eng.info, "runs": runs,
           "median_tps": {k: round(statistics.median(v), 2) for k, v in summ.items()}}
    json.dump(out, open(a.out, "w"))
    print("MEDIAN tok/s", json.dumps(out["median_tps"]), flush=True)


if __name__ == "__main__":
    main()
