"""The shared test context and the one function every request goes through (measure)."""
from __future__ import annotations

import hashlib
import os
import random
import threading
import time

from . import common, engine as eng_mod
from .prompts import Corpus, Sizer, TokCounter

TRIM = 4000


def _trim(r: dict) -> dict:
    out = dict(r)
    for k in ("content", "reasoning"):
        v = out.get(k)
        if isinstance(v, str):
            out[f"{k}_len"] = len(v)
            out[f"{k}_sha1"] = hashlib.sha1(v.encode()).hexdigest()[:16]
            if len(v) > TRIM:
                out[k] = v[:TRIM // 2] + "\n…[trimmed]…\n" + v[-TRIM // 2:]
    return out


def check_answer(r: dict, accept: list | None, where: str = "content") -> dict | None:
    if accept is None:
        return None
    text = ((r.get("content") or "") + ("\n" + (r.get("reasoning") or "") if where == "any" else "")).lower()
    hit = [a for a in accept if a.lower() in text]
    return {"accept": accept, "pass": bool(hit), "matched": hit, "finish_reason": r.get("finish_reason")}


class Ctx:
    def __init__(self, run: common.Run):
        self.run = run
        self.base = eng_mod.load_prod_config()
        self.max_ctx = int(eng_mod.get_arg(self.base["args"], "--max-context") or 262144)
        self.corpus = Corpus()
        self.sizer = Sizer()
        self.sizer.counter = TokCounter.load(self.base.get("tokenizer"))
        self.rnd = random.Random(20261212)
        self._salt_n = 0
        self.ref_hashes: dict = {}          # temp-0 output hashes of the baseline engine (determinism checks)
        run.record("context", max_ctx=self.max_ctx, prod_args=self.base.get("args"), corpus_chars=self.corpus.n,
                   mock=common.MOCK, scale=common.SCALE)

    def salt(self, tag: str = "") -> str:
        self._salt_n += 1
        return f"{tag}-{self._salt_n}-{self.rnd.randrange(10**9)}"

    def engine(self, name: str, cfg: dict | None = None, **kw) -> eng_mod.Engine:
        return eng_mod.Engine(self.run, name, cfg or self.base, **kw)

    def measure(self, eng, test_id: str, messages: list | None = None, meta: dict | None = None,
                accept: list | None = None, accept_where: str = "content", keep_raw: bool = False,
                note: str | None = None, **chat_kw) -> dict:
        run = self.run
        run.test = test_id
        if eng is not None:
            eng.new_log()
        t0 = time.time()
        r = (eng.client if eng is not None else chat_kw.pop("client")).chat(messages, **chat_kw)
        t1 = time.time()
        time.sleep(0.25)
        log_new = eng.new_log() if eng is not None else ""
        tel = run.sampler.window(t0, t1) if run.sampler else {}
        self.last_tel = tel
        if meta and meta.get("chars") and r.get("prompt_tokens") and r.get("ok"):
            self.sizer.observe(meta["chars"], r["prompt_tokens"])
            if meta.get("counted_tokens") and not meta.get("followup") and len(messages or []) <= 2:
                self.sizer.observe_overhead(meta["counted_tokens"], r["prompt_tokens"])
        chk = check_answer(r, accept, accept_where)
        params = {k: v for k, v in chat_kw.items() if k not in ("body",)}
        if "body" in chat_kw:
            params["body_keys"] = sorted((chat_kw["body"] or {}).keys())
        rec = {"test_id": test_id, "engine": getattr(eng, "name", None), "params": params, "prompt_meta": meta,
               "result": _trim(r), "telemetry": tel, "engine_log": eng_mod.parse_log(log_new) if log_new else {},
               "check": chk, "note": note}
        if keep_raw:
            rec["raw_file"] = run.save_raw(f"{run.phase}_{test_id}_{int(t0)}", {"result": r, "meta": meta})
        run.record("request", **rec)
        status = "ok" if r.get("ok") else f"FAIL({r.get('status')}, {str(r.get('error') or r.get('api_error'))[:120]})"
        extra = f" pass={chk['pass']}" if chk else ""
        run.log(f"{test_id}: {status} pt={r.get('prompt_tokens')} ct={r.get('completion_tokens')} "
                f"pp={r.get('t_prompt_per_second')} tg={r.get('t_predicted_per_second')} wall={r.get('wall_s')}{extra}")
        return r

    # ---- RAM guard for long prompts (the run plan rule 6) ---------------------------------------------------
    # Measured in the main run (attempt 1): the engine's RSS ratchets up with each long prompt (23 GB at 8K -> 29 GB at
    # 196K on one engine) and is only released when the engine exits, so MemAvailable fell to 0.3 GB with 5 GB of
    # swap in P05. Long-prompt phases therefore restart their engine when RAM runs low, skip a request only when a
    # fresh engine still lacks the room, and never repeat a length that took a fresh engine below the floor.
    RAM_RESTART_BELOW_GB = float(os.environ.get("BENCH_RAM_RESTART_GB", "5.0"))
    RAM_SKIP_BELOW_GB = 2.5

    def long_ok(self, eng, length: int, test: str) -> bool:
        run = self.run
        if not hasattr(self, "ram_blocked"):
            self.ram_blocked = []
        if not run.sampler:
            return True
        blocked = [b for b in self.ram_blocked if length >= b]
        if blocked:
            run.record("skipped", why="ram_blocked_length", length=length, blocked_from=min(blocked), test_id=test)
            run.log(f"{test}: skipped - a fresh engine went below {common.MIN_AVAILABLE_RAM_GB} GB at {min(blocked)} tokens")
            return False
        snap = run.sampler.snapshot()
        avail = snap.get("ram_avail_gb")
        if length >= 32768 and eng is not None and avail is not None and avail < self.RAM_RESTART_BELOW_GB:
            run.log(f"{test}: RAM available {avail:.1f} GB < {self.RAM_RESTART_BELOW_GB} - restarting the engine to release its RSS")
            before = {"ram_avail_gb": avail, "eng_rss_gb": snap.get("eng_rss_gb"), "swap_used_gb": snap.get("swap_used_gb")}
            eng.stop()
            time.sleep(3)
            eng.start()
            time.sleep(2)
            snap = run.sampler.snapshot()
            avail = snap.get("ram_avail_gb")
            run.record("engine_restart_ram", test_id=test, length=length, before=before,
                       after={"ram_avail_gb": avail, "eng_rss_gb": snap.get("eng_rss_gb"), "swap_used_gb": snap.get("swap_used_gb")})
            self.fresh_engine = True
        if avail is not None and avail < self.RAM_SKIP_BELOW_GB:
            run.record("skipped", why="ram_below_floor", length=length, ram_avail_gb=avail, test_id=test)
            run.log(f"{test}: skipped - RAM available {avail:.1f} GB")
            return False
        return True

    def after_long(self, length: int, test: str) -> None:
        """Block this length (and longer) when the request just measured took MemAvailable below the floor."""
        tel = getattr(self, "last_tel", {}) or {}
        mn = tel.get("ram_avail_gb_min")
        if mn is not None and mn < common.MIN_AVAILABLE_RAM_GB and length >= 32768:
            if not hasattr(self, "ram_blocked"):
                self.ram_blocked = []
            self.ram_blocked.append(length)
            self.run.record("ram_floor_crossed", test_id=test, length=length, ram_avail_gb_min=mn,
                            swap_used_gb_max=tel.get("swap_used_gb_max"), eng_rss_gb_max=tel.get("eng_rss_gb_max"))
            self.run.log(f"{test}: MemAvailable went to {mn:.2f} GB - no more requests at >= {length} tokens")

    def ram_ok(self) -> bool:
        if not self.run.sampler:
            return True
        avail = self.run.sampler.snapshot().get("ram_avail_gb")
        return avail is None or avail >= common.MIN_AVAILABLE_RAM_GB

    def parallel(self, fns: list) -> list:
        """Run callables at the same moment; returns their results in order."""
        out = [None] * len(fns)
        barrier = threading.Barrier(len(fns))

        def wrap(i, f):
            try:
                barrier.wait(timeout=30)
            except threading.BrokenBarrierError:
                pass
            try:
                out[i] = f()
            except Exception as e:  # recorded by the caller
                out[i] = {"ok": False, "error": repr(e)}
        ts = [threading.Thread(target=wrap, args=(i, f)) for i, f in enumerate(fns)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return out
