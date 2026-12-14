"""tools/mgpu_identity.py - the identity gate (G1) of the shared multi-GPU layer: a family's golden prompts, greedy, on ONE GPU against the same engine
on SEVERAL, and a comparison of the generated token ids by hash.  PLAN-MULTIGPU.md part (h) and section 4.2.

    python tools/mgpu_identity.py --config strata-q2_0.json --family qfn --multi-args "--peer-device 1 --expert-profile P" [--multi-gpus 0,1]
    python tools/mgpu_identity.py --config RUN.json --family qfn --record golden-qfn.json          # run the single-GPU arm only, keep it
    python tools/mgpu_identity.py --config RUN.json --family qfn --against golden-qfn.json --multi-args "..."   # the multi arm against the kept one

Both arms run the SAME engine on the SAME run config; the arms differ only by what you give them (--single-args/--multi-args, --single-env/--multi-env, the
cards each one sees).  The family's identity flags (qfn: the 0.1.44 gate flags of rules-144.md) go to both arms.  Every prompt is greedy (temperature 0), the
ids it generates are hashed (sha256 over little-endian int32), and an arm "passes" a prompt when its hash equals the other's.  The last lines are
`MGPU-IDENTITY family=F npass=N/M` and the exit code is 0 only when every prompt is identical (1: some differ; 2: the harness could not run an arm).

--long 4096,20000 adds the long-prompt gate (exact_pp): one fresh engine per prompt reads that many tokens and, with --dump-r, the residual rows the prompt
path leaves (STRATA_PREFILL_DUMP_R) are compared byte for byte as well.  A change that is meant to be exact must be IDENTICAL on all of it with the new path ON.
An engine that dies stops the run (exit 2): this harness never starts the next engine after a crash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent

# ------------------------------------------------------------------------------------------------------------------ families

# What each family's identity run fixes in BOTH arms.  qfn is the gate of rules-144.md (10 prompts + exact_pp); the other families name their own at phase start
# (PLAN-MULTIGPU.md 4.2 G1), so they carry no invented flags: pass --base-args/--base-env, or the note says where their own comparison lives.
FAMILIES: dict[str, dict] = {
    "qfn": {
        "args": ["--expert-cache", "1500", "--adapt-every", "100000", "--pcie-frac", "0", "--suffix-draft", "0"],
        "env": {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_PCIE_FRAC_DEFAULT": "old", "STRATA_PF_FUSED": "0"},
        "multi_env": {},
        "note": "rules-144.md identity gate: fixed flags, 10 prompts + exact_pp 4K/20K (--long 4096,20000 --dump-r)",
    },
    "q36": {"args": [], "env": {}, "multi_env": {"STRATA_Q36_PEER_VERIFY": "1"},
            "note": "Qwen3.6 / Ornith: the multi arm turns the engine's own bit check of owner rows on (STRATA_Q36_PEER_VERIFY); fixed flags to be named at P4 start"},
    "inkling": {"args": [], "env": {}, "multi_env": {}, "note": "Inkling 2 Mini: SQ-20/15/10 goldens, drafter off first (PLAN-MULTIGPU.md P5); fixed flags to be named at P5 start"},
    "hy4": {"args": [], "env": {}, "multi_env": {}, "note": "Hy4-Flash native: hy4_strata_verify.cpp goldens and --all-logits compare are the deeper gate; fixed flags to be named at P3 start"},
    "ling32": {"args": [], "env": {}, "multi_env": {},
               "note": "Ling-3.2-Air: engine/tests/ling32/golden_compare.py (logits, --invariance) is the deeper gate; fixed flags to be named at P2 start"},
}

CHAT_QWEN = "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Ten prompts that exercise different routing: arithmetic, code, prose, lists, a long-ish instruction, a non-English one, a table, a summary, a riddle, a repeat-prone count.
GOLDEN_PROMPTS: list[dict] = [
    {"name": "arith", "text": "What is 12*12? Reply with the number.", "max_new": 16},
    {"name": "code-merge", "text": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.", "max_new": 160},
    {"name": "fridge", "text": "Explain in two paragraphs how a refrigerator moves heat from inside to outside.", "max_new": 160},
    {"name": "tips", "text": "List ten practical tips for learning a new language as an adult, one sentence each.", "max_new": 160},
    {"name": "story", "text": "Write a short story about a lighthouse keeper.", "max_new": 160},
    {"name": "csv", "text": "Write a Python function that parses a CSV file into a list of dicts, with tests.", "max_new": 160},
    {"name": "german", "text": "Erkläre in drei Sätzen, warum der Himmel blau ist.", "max_new": 96},
    {"name": "table", "text": "Make a markdown table of the planets of the solar system with their order from the sun and their moons.", "max_new": 160},
    {"name": "riddle", "text": "I speak without a mouth and hear without ears. What am I? Explain your answer.", "max_new": 96},
    {"name": "count", "text": "Count from 1 to 50, separated by commas.", "max_new": 120},
]


# ------------------------------------------------------------------------------------------------------------------ pure parts (unit-tested)

def token_hash(ids) -> str:
    """sha256 over the ids as little-endian int32: the hash two arms must agree on."""
    h = hashlib.sha256()
    for t in ids:
        h.update(struct.pack("<i", int(t)))
    return h.hexdigest()


def first_divergence(a, b):
    """The index of the first token where a and b differ (the shorter length when one is a prefix of the other); None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def merge_args(base: list[str], extra: list[str]) -> list[str]:
    """base with `extra` on top: a flag in extra replaces the same flag (and its values) in base, in place; the others are appended."""
    def split(tokens):
        out, cur = [], None
        for t in tokens:
            if t.startswith("--"):
                cur = [t]
                out.append(cur)
            elif cur is None:
                cur = [t]
                out.append(cur)
            else:
                cur.append(t)
        return out
    groups = split(base)
    for g in split(extra):
        for k, old in enumerate(groups):
            if old[0] == g[0] and g[0].startswith("--"):
                groups[k] = g
                break
        else:
            groups.append(g)
    return [t for g in groups for t in g]


def parse_env(items) -> dict[str, str]:
    env = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise ValueError(f"environment setting must be NAME=VALUE (got {it!r})")
        env[k] = v
    return env


@dataclass
class PromptResult:
    name: str
    n_prompt: int = 0
    tokens: list[int] = field(default_factory=list)
    hash: str = ""
    dump_hash: str | None = None          # sha256 of the residual dump (--dump-r), None when not taken
    tok_s: float = 0.0
    error: str | None = None


@dataclass
class Row:
    name: str
    status: str                            # IDENTICAL | DIFFER | MISSING | ERROR
    detail: str = ""
    div_at: int | None = None
    ha: str = ""
    hb: str = ""


def compare(a: list[PromptResult], b: list[PromptResult]) -> list[Row]:
    """Per prompt of `a` (by name): is `b`'s hash the same, and where the ids first differ if not.  A prompt `b` lacks is MISSING, one either arm errored ERROR."""
    by_b = {r.name: r for r in b}
    rows: list[Row] = []
    for ra in a:
        rb = by_b.get(ra.name)
        if rb is None:
            rows.append(Row(ra.name, "MISSING", "the other arm has no result for this prompt"))
        elif ra.error or rb.error:
            rows.append(Row(ra.name, "ERROR", ra.error or rb.error or ""))
        elif ra.n_prompt != rb.n_prompt:
            rows.append(Row(ra.name, "DIFFER", f"the prompt was read as {ra.n_prompt} and {rb.n_prompt} tokens (not the same input)", ha=ra.hash, hb=rb.hash))
        elif ra.hash != rb.hash:
            at = first_divergence(ra.tokens, rb.tokens)
            rows.append(Row(ra.name, "DIFFER", f"first different token at output {at} (lengths {len(ra.tokens)} and {len(rb.tokens)})", div_at=at, ha=ra.hash, hb=rb.hash))
        elif ra.dump_hash != rb.dump_hash:
            rows.append(Row(ra.name, "DIFFER", "the generated ids agree but the prompt path's residual dumps differ", ha=ra.hash, hb=rb.hash))
        else:
            extra = " + residual dump" if ra.dump_hash else ""
            rows.append(Row(ra.name, "IDENTICAL", f"{len(ra.tokens)} tokens{extra}", ha=ra.hash, hb=rb.hash))
    names_a = {r.name for r in a}
    for rb in b:
        if rb.name not in names_a:
            rows.append(Row(rb.name, "MISSING", "the first arm has no result for this prompt"))
    return rows


def format_rows(rows: list[Row]) -> str:
    w = max([len(r.name) for r in rows] + [6])
    return "\n".join(f"{r.status:<9} {r.name:<{w}}  {r.ha[:12]:<12} {r.hb[:12]:<12}  {r.detail}".rstrip() for r in rows)


def summary_line(family: str, rows: list[Row]) -> str:
    n = sum(r.status == "IDENTICAL" for r in rows)
    verdict = "IDENTICAL" if rows and n == len(rows) else "NOT IDENTICAL"
    return f"MGPU-IDENTITY family={family} npass={n}/{len(rows)} {verdict}"


def golden_to_json(family: str, arm: dict, results: list[PromptResult]) -> dict:
    return {"schema_version": 1, "kind": "mgpu-identity-golden", "family": family, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "arm": arm,
            "prompts": [{"name": r.name, "n_prompt": r.n_prompt, "n_out": len(r.tokens), "hash": r.hash, "dump_hash": r.dump_hash, "tokens": r.tokens} for r in results]}


def golden_from_json(data) -> tuple[str, list[PromptResult]]:
    if not isinstance(data, dict) or data.get("kind") != "mgpu-identity-golden" or data.get("schema_version") != 1:
        raise ValueError("not an mgpu-identity golden file (schema_version 1)")
    out = []
    for p in data.get("prompts", []):
        toks = [int(t) for t in p["tokens"]]
        if token_hash(toks) != p["hash"]:
            raise ValueError(f"golden file is damaged: the tokens of {p['name']!r} do not match their hash")
        out.append(PromptResult(p["name"], int(p["n_prompt"]), toks, p["hash"], p.get("dump_hash")))
    return str(data.get("family", "")), out


def load_prompts(path: str | None, long_lens: list[int]) -> list[dict]:
    if path:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, list) or not data or not all(isinstance(p, dict) and p.get("name") and ("text" in p or "ids" in p) for p in data):
            raise ValueError("--prompts must be a JSON list of {name, text|ids, max_new}")
        prompts = [dict(p) for p in data]
    else:
        prompts = [dict(p) for p in GOLDEN_PROMPTS]
    names = [p["name"] for p in prompts]
    if len(set(names)) != len(names):
        raise ValueError("prompt names must be unique")
    for n in long_lens:
        prompts.append({"name": f"long-{n}", "long": n, "max_new": 48})
    return prompts


# ------------------------------------------------------------------------------------------------------------------ running an arm

class HarnessError(RuntimeError):
    """An arm could not run (engine died, config unreadable): the run stops, exit 2."""


class EngineRunner:
    """Runs prompts through serve.server.StrataEngine, as every gate of the repo does (phaseA-tests exact_pp.py, mg_norepeat.py)."""

    def __init__(self, config: dict, exe: str | None, template: str, workdir: Path, dump_r: bool, log=print):
        self.cfg = config
        self.exe = exe or config.get("exe")
        self.template = template
        self.workdir = workdir
        self.dump_r = dump_r
        self.log = log
        self._tok = None
        if not self.exe:
            raise HarnessError("the run config has no \"exe\" and --exe was not given")
        if str(self.exe).startswith("component:"):
            raise HarnessError(f"exe {self.exe!r} is a component reference: pass --exe with the engine program's path")

    def tokenizer(self):
        if self._tok is None:
            sys.path[:0] = [str(HERE), str(TERMINAL)]
            import strata_tokenizer as ST
            tp = Path(self.cfg["tokenizer"])
            vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
            toks = [None] * len(vocab)
            for t, i in vocab.items():
                toks[i] = t
            self._tok = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tp / "token_type.json").read_text()))
        return self._tok

    def ids_of(self, p: dict) -> list[int]:
        if "ids" in p:
            return [int(t) for t in p["ids"]]
        tok = self.tokenizer()
        if "long" in p:
            sys.path[:0] = [str(HERE), str(TERMINAL)]
            import needle_bench as NB
            n = int(p["long"])
            text = NB.haystack(int(n * NB.CHARS_PER_TOKEN * 1.05))
            ids = tok.encode("<|im_start|>user\n" + text, parse_special=True)[: n - 20]
            return ids + tok.encode("\nSummarize the text above.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
        text = p["text"] if self.template == "raw" else CHAT_QWEN.format(text=p["text"])
        return tok.encode(text, parse_special=True)

    def run_arm(self, label: str, args: list[str], env_extra: dict[str, str], prompts: list[dict]) -> list[PromptResult]:
        sys.path[:0] = [str(TERMINAL)]
        from serve.server import StrataEngine, child_env
        results: list[PromptResult] = []
        shared = [p for p in prompts if "long" not in p]
        fresh = [p for p in prompts if "long" in p]

        def start(tag: str, dump: Path | None):
            env = child_env(self.cfg)
            env.update(env_extra)
            if dump is not None:
                env["STRATA_PREFILL_DUMP_R"] = str(dump)
            log = str(self.workdir / f"{label}-{tag}.log")
            self.log(f"[{label}] starting engine ({tag}) ...")
            try:
                return StrataEngine(self.exe, args, cwd=self.cfg.get("cwd"), log=log, env=env)
            except Exception as exc:                        # noqa: BLE001 - any start failure ends the run, never a retry loop
                raise HarnessError(f"[{label}] the engine did not start ({type(exc).__name__}: {exc}); see {log}") from exc

        def stop(eng):
            try:
                eng.proc.stdin.close()
                eng.proc.wait(60)
            except Exception:                               # noqa: BLE001
                eng.proc.kill()

        def one(eng, p, dump: Path | None) -> PromptResult:
            ids = self.ids_of(p)
            t0 = time.time()
            try:
                out = [t for t in eng.generate(ids, int(p.get("max_new", 128)), {"temperature": 0}, threading.Event()) if t is not None]
            except Exception as exc:                        # noqa: BLE001
                raise HarnessError(f"[{label}] the engine died on prompt {p['name']!r} ({type(exc).__name__}: {exc})") from exc
            dt = max(time.time() - t0, 1e-9)
            dh = None
            if dump is not None and dump.exists():
                dh = hashlib.sha256(dump.read_bytes()).hexdigest()
            r = PromptResult(p["name"], len(ids), out, token_hash(out), dh, len(out) / dt)
            self.log(f"[{label}] {p['name']}: {len(out)} tokens, hash {r.hash[:12]}")
            return r

        if shared:
            eng = start("main", None)
            try:
                for p in shared:
                    results.append(one(eng, p, None))
            finally:
                stop(eng)
        for p in fresh:
            dump = self.workdir / f"R-{label}-{p['long']}.bin" if self.dump_r else None
            if dump is not None and dump.exists():
                dump.unlink()
            eng = start(p["name"], dump)
            try:
                results.append(one(eng, p, dump))
            finally:
                stop(eng)
        order = {p["name"]: i for i, p in enumerate(prompts)}
        return sorted(results, key=lambda r: order[r.name])


# ------------------------------------------------------------------------------------------------------------------ command line

def arm_env(base_env: dict, arm_env_extra: dict, gpus: str | None, backend: str) -> dict[str, str]:
    env = dict(base_env)
    env.update(arm_env_extra)
    if gpus is not None:
        if backend == "hip":
            env["HIP_VISIBLE_DEVICES"] = gpus
        else:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = gpus
    return env


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="greedy token-hash identity of a family's goldens, one GPU against several")
    ap.add_argument("--config", required=True, metavar="RUN.json", help="the run config setup wrote (exe, args, tokenizer, cwd)")
    ap.add_argument("--family", default="qfn", choices=sorted(FAMILIES), help="which family's fixed identity flags go to both arms (default qfn)")
    ap.add_argument("--exe", help="the engine program (default: the config's)")
    ap.add_argument("--prompts", metavar="FILE", help="a JSON list of {name, text|ids, max_new} instead of the built-in ten")
    ap.add_argument("--template", choices=("qwen", "raw"), default="qwen", help="wrap prompts in the Qwen chat template (default) or use the text as is")
    ap.add_argument("--base-args", default="", help="engine arguments for both arms, on top of the config's and the family's")
    ap.add_argument("--base-env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--single-args", default="", help="engine arguments of the single-GPU arm only")
    ap.add_argument("--single-env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--single-gpus", default="0", help="cards the single arm sees (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES; default 0, 'all' = leave it)")
    ap.add_argument("--multi-args", default="", help="engine arguments of the multi-GPU arm only (--peer-device 1 ...)")
    ap.add_argument("--multi-env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--multi-gpus", default="0,1", help="cards the multi arm sees (default 0,1, 'all' = leave it)")
    ap.add_argument("--backend", choices=("cuda", "hip"), default="cuda", help="which variable hides the cards (default cuda)")
    ap.add_argument("--long", default="", metavar="4096,20000", help="add long-prompt cases of these token counts (one fresh engine each)")
    ap.add_argument("--dump-r", action="store_true", help="with --long: also compare the prompt path's residual dumps byte for byte")
    ap.add_argument("--record", metavar="FILE", help="run the single-GPU arm only and write its ids as a golden file")
    ap.add_argument("--against", metavar="FILE", help="compare the multi arm to a golden file instead of running the single arm")
    ap.add_argument("--out", metavar="FILE", help="write the full report as JSON")
    ap.add_argument("--workdir", metavar="DIR", help="engine logs and dumps (default: a new folder under the system temp)")
    return ap


def main(argv=None, runner=None) -> int:
    a = build_parser().parse_args(argv)
    if a.record and a.against:
        print("mgpu_identity: --record and --against exclude each other", file=sys.stderr)
        return 2
    try:
        long_lens = [int(x) for x in a.long.split(",") if x.strip()]
        prompts = load_prompts(a.prompts, long_lens)
        base_env_extra, single_env, multi_env = parse_env(a.base_env), parse_env(a.single_env), parse_env(a.multi_env)
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict) or not isinstance(cfg.get("args", []), list):
            raise ValueError("the run config is not a run config")
    except (OSError, ValueError) as exc:
        print(f"mgpu_identity: {exc}", file=sys.stderr)
        return 2
    fam = FAMILIES[a.family]
    print(f"family {a.family}: {fam['note']}")
    common_args = merge_args(merge_args([str(x) for x in cfg.get("args", [])], fam["args"]), a.base_args.split())
    common_env = {**fam["env"], **base_env_extra}
    single_args = merge_args(common_args, a.single_args.split())
    multi_args = merge_args(common_args, a.multi_args.split())
    single_cards = None if a.single_gpus == "all" else a.single_gpus
    multi_cards = None if a.multi_gpus == "all" else a.multi_gpus
    workdir = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="strata-mgpu-identity-"))
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        run = runner or EngineRunner(cfg, a.exe, a.template, workdir, a.dump_r)
        report = {"family": a.family, "single": {"args": single_args, "cards": single_cards}, "multi": {"args": multi_args, "cards": multi_cards}}
        single = None
        if a.against:
            fam_g, single = golden_from_json(json.loads(Path(a.against).read_text(encoding="utf-8")))
            if fam_g and fam_g != a.family:
                raise ValueError(f"the golden file is for family {fam_g!r}, not {a.family!r}")
        else:
            single = run.run_arm("single", single_args, arm_env({}, {**common_env, **single_env}, single_cards, a.backend), prompts)
        if a.record:
            Path(a.record).write_text(json.dumps(golden_to_json(a.family, report["single"], single), indent=1), encoding="utf-8")
            print(f"recorded {len(single)} prompts to {a.record}")
            return 0
        multi = run.run_arm("multi", multi_args, arm_env({}, {**common_env, **fam.get("multi_env", {}), **multi_env}, multi_cards, a.backend), prompts)
    except (HarnessError, ValueError, OSError, KeyError) as exc:
        print(f"mgpu_identity: {exc}", file=sys.stderr)
        return 2
    rows = compare(single, multi)
    print(format_rows(rows))
    line = summary_line(a.family, rows)
    print(line)
    if a.out:
        report.update({"rows": [r.__dict__ for r in rows], "summary": line})
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if rows and all(r.status == "IDENTICAL" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
