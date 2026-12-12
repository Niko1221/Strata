"""Phases P09, P10, P12-P15: configuration matrix, concurrency, edge and failure cases, llama-swap integration,
thermal soak, llama.cpp comparison."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time

from . import common, data, engine as em, prompts
from .client import Client
from .common import scaled, sh
from .ctx import Ctx
from .phases_core import NO_THINK, _hipblaslt_table, _tok_targets


# ------------------------------------------------------------------------------------------------ P09 config matrix
def matrix_configs(ctx: Ctx) -> list:
    b = ctx.base
    v = em.variant
    table, _ = _hipblaslt_table()
    cfgs = [
        ("baseline", b),
        ("kv_fp16", v(b, set_args={"--kv": "fp16"})),
        ("kv_fp8", v(b, set_args={"--kv": "fp8"})),
        ("kv_k8v4", v(b, set_args={"--kv": "k8v4"})),
        ("kv_q4_0", v(b, set_args={"--kv": "q4_0"})),
        ("mtp_off_spec2", v(b, remove=["--mtp", "--spec-min-p"], set_args={"--spec": "2"})),
        ("spec2", v(b, set_args={"--spec": "2"})),
        ("spec4", v(b, set_args={"--spec": "4"})),
        ("spec5", v(b, set_args={"--spec": "5"})),
        ("spec_min_p_0.3", v(b, set_args={"--spec-min-p": "0.3"})),
        ("spec_min_p_0.7", v(b, set_args={"--spec-min-p": "0.7"})),
        ("spec_cost", v(b, env={"STRATA_SPEC_COST": "1"})),
        ("prefill_1024", v(b, set_args={"--prefill": "1024"})),
        ("prefill_2048", v(b, set_args={"--prefill": "2048"})),
        ("prefill_8192", v(b, set_args={"--prefill": "8192"})),
        ("vram_reserve_512", v(b, set_args={"--vram-reserve-mib": "512"})),
        ("vram_reserve_3072", v(b, set_args={"--vram-reserve-mib": "3072"})),
        ("expert_cache_1024", v(b, set_args={"--expert-cache": "1024"})),
        ("expert_cache_3000", v(b, set_args={"--expert-cache": "3000"})),
        ("expert_cache_6000", v(b, set_args={"--expert-cache": "6000"})),
        ("max_ctx_32k", v(b, set_args={"--max-context": "32768"})),
        ("kv_resident_32k", v(b, set_args={"--kv-resident": "32768"})),
        # the engine turns 24 exact + 11 matrix-core gfx11 switches on by default (engine log at 7db5058), so
        # STRATA_HIP_WMMA=1 equals the baseline; measure the defaults off instead
        ("gfx11_wmma_defaults_off", v(b, env={"STRATA_GFX11_WMMA_DEFAULTS": "0"})),
        ("gfx11_defaults_off", v(b, env={"STRATA_GFX11_DEFAULTS": "0"})),
        ("hc_q8_off", v(b, env={"STRATA_HC_Q8": "0"})),
        ("prefill_warm", v(b, env={"STRATA_PREFILL_WARM": "1"})),
        ("scores_thread", v(b, env={"STRATA_SCORES_THREAD": "1"})),
        ("sh_stream", v(b, env={"STRATA_SH_STREAM": "1"})),
        ("rdna23_exact", v(b, env={"STRATA_RDNA23": "1", "STRATA_RDNA23_EXACT": "1"})),
        ("piped_concurrent", v(b, env={"STRATA_PIPED_CONCURRENT": "1"})),
        ("vision_off", v(b, vision=False)),
    ]
    if table:
        cfgs.insert(1, ("hipblaslt_table", v(b, env={"STRATA_HIPBLASLT_TUNING": table})))
    only = os.environ.get("BENCH_MATRIX_ONLY")
    if only:
        keep = set(only.split(","))
        cfgs = [c for c in cfgs if c[0] in keep]
    return cfgs


def mini_suite(ctx: Ctx, e, tag: str):
    run = ctx.run
    hashes = {}
    for pid, p in prompts.SHORT_PROMPTS:
        for rep in range(scaled(2)):
            r = ctx.measure(e, f"{tag}_short_{pid}_r{rep}", [{"role": "user", "content": p}], max_tokens=256, extra=NO_THINK)
            if rep == 0:
                hashes[pid] = hashlib.sha1((r.get("content") or "").encode()).hexdigest()[:16]
    max_ctx = int(em.get_arg(e.cfg["args"], "--max-context") or ctx.max_ctx)
    for L in _tok_targets(ctx, [16384, 65536, 131072]):
        if L > max_ctx - 2000 or not ctx.ram_ok():
            continue
        k = ctx.rnd.randint(10, 99)
        sentence, code = prompts.needle(k, ctx.rnd)
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt(tag), needles=[(0.5, sentence)],
                                         question=f"What is the secret access code for vault {k}? Answer with the code only.")
        ctx.measure(e, f"{tag}_long_{L}", msgs, dict(meta, code=code), max_tokens=64, extra=NO_THINK, accept=[code])
    same = {pid: (ctx.ref_hashes.get(pid) == h) if ctx.ref_hashes.get(pid) else None for pid, h in hashes.items()}
    run.record("matrix_text_vs_baseline", config=tag, hashes=hashes, same_as_baseline=same)
    if tag == "baseline" and not ctx.ref_hashes:
        ctx.ref_hashes = hashes


def p09_config_matrix(ctx: Ctx):
    run = ctx.run
    for name, cfg in matrix_configs(ctx):
        run.test = f"cfg_{name}"
        e = ctx.engine(f"cfg_{name}", cfg)
        try:
            info = e.start(expect_fail=True)
            if not info.get("ready"):
                run.record("config_result", config=name, started=False, error=info.get("error"),
                           log_tail=info.get("log_tail", "")[-3000:])
                e.stop()
                continue
            run.record("config_result", config=name, started=True, load_s=info["load_s"],
                       vram_after_load_gb=info.get("vram_after_load_gb"), log=info.get("log_parsed"))
            mini_suite(ctx, e, f"cfg_{name}")
        except Exception as ex:
            run.exception(f"config {name}", ex)
        finally:
            e.stop()


# ------------------------------------------------------------------------------------------------ P10 concurrency
def p10_concurrency(ctx: Ctx):
    run = ctx.run
    for par in (1, 2, 4):
        cfg = em.variant(ctx.base, extra={"parallel": par}) if par > 1 else ctx.base
        e = ctx.engine(f"par{par}", cfg)
        info = e.start(expect_fail=True)
        if not info.get("ready"):
            run.record("concurrency_config", parallel=par, started=False, error=info.get("error"))
            e.stop()
            continue
        run.record("concurrency_config", parallel=par, started=True, slots=(info.get("log_parsed") or {}).get("batch_slots"))
        try:
            for c in (1, 2, 4, 8, 16):
                if c == 16 and par == 1 and common.SCALE < 1:
                    continue
                t0 = time.time()
                fns = [(lambda i=i: ctx.measure(e, f"par{par}_c{c}_{i}",
                                                [{"role": "user", "content": prompts.SHORT_PROMPTS[i % 5][1]}],
                                                max_tokens=256, extra=NO_THINK, timeout=1800)) for i in range(c)]
                res = ctx.parallel(fns)
                wall = time.time() - t0
                toks = sum((r or {}).get("completion_tokens") or 0 for r in res)
                run.record("concurrency_load", parallel=par, clients=c, wall_s=round(wall, 2), total_tokens=toks,
                           aggregate_tok_s=round(toks / wall, 2) if wall else None,
                           ok=sum(1 for r in res if (r or {}).get("ok")), failed=sum(1 for r in res if not (r or {}).get("ok")))
            # one long reader beside three writers
            L = _tok_targets(ctx, [65536])[0]
            msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("reader"))
            fns = [lambda: ctx.measure(e, f"par{par}_mixed_reader", msgs, meta, max_tokens=64, extra=NO_THINK)] + \
                  [(lambda i=i: ctx.measure(e, f"par{par}_mixed_writer{i}", [{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}],
                                            max_tokens=512, extra=NO_THINK, stream=True)) for i in range(3)]
            ctx.parallel(fns)
        finally:
            e.stop()


# ------------------------------------------------------------------------------------------------ P12 edge / failure
class Edge:
    def __init__(self, ctx: Ctx):
        self.ctx, self.run = ctx, ctx.run
        self.e = None

    def ensure(self, name="edge"):
        if self.e is None or not self.e.alive():
            if self.e is not None:
                self.e.stop()
            self.e = self.ctx.engine(name)
            self.e.start()
        return self.e

    def health(self) -> dict:
        if self.e is None:
            return {"engine": None}
        st, body, wall = self.e.client.get("/health", timeout=10)
        return {"alive": self.e.alive(), "status": st, "body": body if isinstance(body, dict) else str(body)[:300]}

    def case(self, name: str, expected: str, fn) -> None:
        self.run.test = f"edge_{name}"
        t0 = time.time()
        try:
            observed = fn()
            err = None
        except Exception as ex:
            observed, err = None, repr(ex)
            self.run.exception(f"edge {name}", ex)
        after = self.health()
        verdict = "NOTE"
        if isinstance(observed, dict) and "verdict" in observed:
            verdict = observed.pop("verdict")
        self.run.record("edge_case", case=name, expected=expected, observed=observed, error=err, health_after=after,
                        wall_s=round(time.time() - t0, 2), verdict=verdict,
                        telemetry=self.run.sampler.window(t0, time.time()) if self.run.sampler else {})
        self.run.log(f"edge {name}: {verdict} health={after.get('status')}")

    def req(self, tid, **kw) -> dict:
        return self.ctx.measure(self.ensure(), tid, **kw)


def _status_verdict(r: dict, want: set) -> dict:
    st = r.get("status")
    return {"status": st, "error": r.get("error"), "api_error": str(r.get("api_error"))[:500], "wall_s": r.get("wall_s"),
            "finish_reason": r.get("finish_reason"), "completion_tokens": r.get("completion_tokens"),
            "verdict": "PASS" if st in want else "FAIL"}


def p12_edge(ctx: Ctx):
    E = Edge(ctx)
    run = ctx.run
    e = E.ensure()
    port = e.port
    raw = Client(port)
    ok_msg = [{"role": "user", "content": "Reply with OK."}]

    # --- context limits ------------------------------------------------------------------------------
    def at_limit():
        L = ctx.max_ctx - 700
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, int(L * (1 if common.SCALE >= 1 else common.SCALE)),
                                         ctx.salt("limit"), question="Reply with OK.")
        r1 = E.req("limit_probe", messages=msgs, meta=meta, max_tokens=1, extra=NO_THINK)
        P = r1.get("prompt_tokens")
        if not P:
            return {"probe": _status_verdict(r1, {200}), "verdict": "FAIL"}
        room = ctx.max_ctx - P
        r_fit = E.req("limit_exact_fit", messages=msgs, meta=meta, max_tokens=room, extra=NO_THINK)
        r_over = E.req("limit_one_over", messages=msgs, meta=meta, max_tokens=room + 1, extra=NO_THINK)
        # room+1: a 4xx is the strict answer; a 200 that clamps max_tokens and ends normally is legitimate too
        # (nothing is truncated), so it is a NOTE with the evidence, not a FAIL. A 5xx / error is a FAIL.
        over_st = r_over.get("status")
        if r_fit.get("status") != 200 or (over_st not in (200, 400, 413, 422)):
            verdict = "FAIL"
        elif over_st == 200:
            verdict = "NOTE"
        else:
            verdict = "PASS"
        return {"prompt_tokens": P, "room": room, "exact_fit": _status_verdict(r_fit, {200}),
                "one_over": _status_verdict(r_over, {400, 413, 422}), "one_over_clamped": over_st == 200,
                "verdict": verdict}
    E.case("context_exact_fit_and_one_over", "max_tokens = room is served; room+1 is refused with 4xx, never truncated", at_limit)

    def over():
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, ctx.max_ctx + 6000, ctx.salt("over"))
        out = _status_verdict(E.req("over_limit", messages=msgs, meta=meta, max_tokens=64), {400, 413, 422})
        out["counted_tokens"] = meta.get("counted_tokens")    # proves the prompt really was over the limit
        return out
    E.case("prompt_over_context", "4xx quickly, no prefill of the whole prompt", over)

    def huge_body():
        body = {"model": "qwen4", "max_tokens": 16, "messages": [{"role": "user", "content": "x " * 10_000_000}]}
        r = raw.chat(body=body, timeout=600)
        return _status_verdict(r, {400, 413, 422})
    E.case("20MB_request_body", "4xx without the server running out of RAM", huge_body)

    # --- malformed requests --------------------------------------------------------------------------
    def malformed(p: bytes) -> dict:
        st, body, wall = raw.post_raw("/v1/chat/completions", p, timeout=120)
        return {"status": st, "body": str(body)[:500], "wall_s": round(wall, 3),
                "verdict": "PASS" if st and st // 100 == 4 else "FAIL"}
    for name, payload in [("invalid_json", b"{not json"), ("empty_body", b""), ("json_array", b"[1,2,3]"),
                          ("deep_nesting", (b"[" * 5000) + (b"]" * 5000))]:
        E.case(f"malformed_{name}", "4xx, server stays healthy", lambda p=payload: malformed(p))
    bodies = {
        "messages_empty": {"model": "q", "messages": [], "max_tokens": 16},
        "messages_missing": {"model": "q", "max_tokens": 16},
        "role_invalid": {"model": "q", "messages": [{"role": "robot", "content": "hi"}], "max_tokens": 16},
        "content_null": {"model": "q", "messages": [{"role": "user", "content": None}], "max_tokens": 16},
        "content_unknown_part": {"model": "q", "messages": [{"role": "user", "content": [{"type": "audio", "x": 1}]}], "max_tokens": 16},
        "only_system": {"model": "q", "messages": [{"role": "system", "content": "be brief"}], "max_tokens": 32},
        "max_tokens_0": {"model": "q", "messages": ok_msg, "max_tokens": 0},
        "max_tokens_negative": {"model": "q", "messages": ok_msg, "max_tokens": -5},
        "max_tokens_huge": {"model": "q", "messages": ok_msg, "max_tokens": 10_000_000},
        "max_tokens_string": {"model": "q", "messages": ok_msg, "max_tokens": "lots"},
        "temperature_negative": {"model": "q", "messages": ok_msg, "max_tokens": 16, "temperature": -1},
        "temperature_5": {"model": "q", "messages": ok_msg, "max_tokens": 64, "temperature": 5},
        "top_p_0": {"model": "q", "messages": ok_msg, "max_tokens": 64, "top_p": 0},
        "n_2": {"model": "q", "messages": ok_msg, "max_tokens": 64, "n": 2},
        "logprobs": {"model": "q", "messages": ok_msg, "max_tokens": 16, "logprobs": True, "top_logprobs": 5},
        "unknown_model": {"model": "does-not-exist", "messages": ok_msg, "max_tokens": 64},
        "unknown_params": {"model": "q", "messages": ok_msg, "max_tokens": 64, "frobnicate": 7, "x_custom": {"a": 1}},
        "stop_immediate": {"model": "q", "messages": ok_msg, "max_tokens": 64, "stop": ["O", "o", "\n"]},
        "seed": {"model": "q", "messages": ok_msg, "max_tokens": 64, "seed": 1234, "temperature": 0.8},
        "unicode_stress": {"model": "q", "max_tokens": 200, "messages": [{"role": "user", "content":
            "Echo this back exactly: 🙂🚀 مرحبا שלום ಕನ್ನಡ 中文 e\u0301 a\u200bb \u202eRTL\u202c \t tab"}]},
        "null_bytes": {"model": "q", "max_tokens": 32, "messages": [{"role": "user", "content": "a\u0000b\u0000c reply OK"}]},
        "single_token_repeat": {"model": "q", "max_tokens": 32, "messages": [{"role": "user", "content": "a" * (200_000 if common.SCALE >= 1 else 5000) + " reply OK"}]},
        "many_messages": {"model": "q", "max_tokens": 32, "messages": [{"role": ("user" if i % 2 == 0 else "assistant"), "content": f"turn {i}"} for i in range(1999)]},
        "tool_bad_schema": {"model": "q", "max_tokens": 64, "messages": ok_msg, "tools": [{"type": "function", "function": {"name": "x", "parameters": "not-a-schema"}}]},
        "response_format_bad": {"model": "q", "max_tokens": 64, "messages": ok_msg, "response_format": {"type": "xml"}},
    }
    for name, body in bodies.items():
        def one(b=body, n=name):
            r = E.req(f"edge_{n}", body=b, timeout=900)
            out = _status_verdict(r, {200, 400, 404, 413, 422})
            out["content"] = (r.get("content") or "")[:300]
            return out
        E.case(f"req_{name}", "either served sensibly (200) or refused with 4xx; never 5xx, never a crash", one)

    # --- images ----------------------------------------------------------------------------------------
    for iid, url, note in data.image_edge_cases():
        E.case(f"image_{iid}", f"{note}: served or refused cleanly within 120 s",
               lambda u=url, i=iid: _status_verdict(E.req(f"edge_{i}", messages=[{"role": "user", "content": [
                   {"type": "text", "text": "Describe this image in one sentence."}, {"type": "image_url", "image_url": {"url": u}}]}],
                   max_tokens=300, timeout=180), {200, 400, 413, 415, 422}))
    imgs = data.images()
    if imgs:
        E.case("image_10_in_one_request", "served or refused cleanly",
               lambda: _status_verdict(E.req("edge_10_images", messages=[{"role": "user", "content": [{"type": "text", "text": "How many images?"}] +
                       [{"type": "image_url", "image_url": {"url": imgs[i % len(imgs)][1]}} for i in range(10)]}],
                       max_tokens=600, timeout=600), {200, 400, 413, 422}))

    # --- cancellations -----------------------------------------------------------------------------------
    def cancel_decode():
        r = E.req("cancel_mid_decode", messages=[{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}], max_tokens=4000,
                  stream=True, cancel_after_tokens=40, extra=NO_THINK)
        t = time.time()
        r2 = E.req("after_cancel_decode", messages=ok_msg, max_tokens=300)
        return {"cancel": r.get("cancelled"), "next_ok": r2.get("ok"), "next_wall_s": r2.get("wall_s"),
                "verdict": "PASS" if r2.get("ok") else "FAIL"}
    E.case("client_disconnect_mid_decode", "the next request is served promptly", cancel_decode)

    def cancel_prefill():
        L = _tok_targets(ctx, [200000])[0]
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("cancelpf"))
        r = E.req("cancel_mid_prefill", messages=msgs, meta=meta, max_tokens=64, stream=True, cancel_after_s=8)
        r2 = E.req("after_cancel_prefill", messages=ok_msg, max_tokens=300)
        return {"cancel": r.get("cancelled"), "next_wall_s": r2.get("wall_s"), "next_ok": r2.get("ok"),
                "note": "a long next_wall_s means the abandoned prefill kept running",
                "verdict": "PASS" if r2.get("ok") else "FAIL"}
    E.case("client_disconnect_mid_prefill_200k", "the abandoned prefill stops; next request waits little", cancel_prefill)

    def rapid():
        oks = 0
        for i in range(20):
            r = E.e.client.chat(ok_msg, max_tokens=200, stream=True, cancel_after_tokens=1)
            oks += int(r.get("status") == 200)
        r2 = E.req("after_rapid", messages=ok_msg, max_tokens=300)
        return {"opened": oks, "next_ok": r2.get("ok"), "verdict": "PASS" if r2.get("ok") else "FAIL"}
    E.case("20_rapid_open_and_abort", "server healthy afterwards", rapid)

    # --- resource pressure ------------------------------------------------------------------------------------
    def ram_pressure():
        snap = run.sampler.snapshot() if run.sampler else {}
        avail = snap.get("ram_avail_gb") or 0
        # leave the floor + 3 GB: a 64K prompt grows the engine's RSS by ~2 GB (measured in P03), and the test is
        # meant to run close to the floor, never below it (the run plan rule 6)
        headroom = common.MIN_AVAILABLE_RAM_GB + 3.0
        target = max(0.0, avail - headroom)
        if common.MOCK:
            target = min(target, 1.0)
        if target < 1:
            return {"skipped": f"only {avail:.1f} GB available", "verdict": "NOTE"}
        hog = subprocess.Popen([common.python_exe(), "-m", "bench.hog", str(target), str(headroom)],
                               cwd=str(common.ROOT))
        try:
            time.sleep(15)
            L = _tok_targets(ctx, [65536])[0]
            msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("rampress"))
            r = E.req("ram_pressure_64k", messages=msgs, meta=meta, max_tokens=128, extra=NO_THINK)
            return {"hog_gb": round(target, 1), "status": r.get("status"), "pp": r.get("t_prompt_per_second"),
                    "tg": r.get("t_predicted_per_second"), "verdict": "PASS" if r.get("ok") else "FAIL"}
        finally:
            hog.kill()
            hog.wait()
    E.case("ram_pressure_leave_2gb", "slower but served; no OOM kill of the engine", ram_pressure)

    def idle_wake():
        time.sleep(scaled(600, 5))
        r = E.req("after_idle_10min", messages=ok_msg, max_tokens=300)
        return {"wall_s": r.get("wall_s"), "ttfb_s": r.get("ttfb_s"), "verdict": "PASS" if r.get("ok") else "FAIL"}
    E.case("first_request_after_10min_idle", "served; latency recorded (GPU clock/power wake-up)", idle_wake)

    # --- engine death -------------------------------------------------------------------------------------------
    def kill_engine_mid_request():
        L = _tok_targets(ctx, [65536])[0]
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("kill"))
        result = {}
        th = threading.Thread(target=lambda: result.update(E.req("killed_request", messages=msgs, meta=meta, max_tokens=256, timeout=300)))
        th.start()
        time.sleep(4)
        E.e.kill_hard()
        th.join(timeout=320)
        h = E.health()
        r2 = E.e.client.chat(ok_msg, max_tokens=200, timeout=120)
        out = {"killed_request_status": result.get("status"), "killed_request_error": str(result.get("error") or result.get("api_error"))[:400],
               "health_after_kill": h, "next_request_status": r2.get("status"),
               "next_request_error": str(r2.get("error") or r2.get("api_error"))[:300]}
        t = time.time()
        E.e.stop()
        E.e = None
        E.ensure("edge_after_kill")
        out["restart_s"] = round(time.time() - t, 1)
        out["verdict"] = "NOTE"
        return out
    E.case("engine_sigkill_mid_request", "client gets an error (not a hang); server reports unhealthy or restarts the engine", kill_engine_mid_request)

    def sigterm_during_load():
        if E.e:
            E.e.stop()
            E.e = None
        e2 = ctx.engine("edge_sigterm_load")
        th = threading.Thread(target=lambda: e2.start(expect_fail=True, timeout=120))
        th.start()
        time.sleep(4)
        info = e2.stop()
        th.join(timeout=150)
        return {"stop": info, "verdict": "PASS" if (info.get("vram_after_stop_gb") or 0) < 1.5 else "FAIL"}
    E.case("sigterm_during_model_load", "clean exit, VRAM released", sigterm_during_load)

    # --- bad / extreme engine configurations ------------------------------------------------------------------------
    def bad_tokenizer():
        e3 = ctx.engine("edge_bad_tokenizer", dict(ctx.base, tokenizer="/nonexistent/tokenizer"))
        info = e3.start(expect_fail=True, timeout=120)
        e3.stop()
        return {"ready": info.get("ready"), "error": info.get("error"), "log_tail": info.get("log_tail", "")[-800:],
                "verdict": "PASS" if not info.get("ready") else "FAIL"}
    E.case("config_missing_tokenizer", "refuses to start with a clear message", bad_tokenizer)

    def bad_model_path():
        e3 = ctx.engine("edge_bad_model", em.variant(ctx.base, set_args={"--native": "/nonexistent.gguf"}))
        info = e3.start(expect_fail=True, timeout=180)
        e3.stop()
        return {"ready": info.get("ready"), "error": info.get("error"), "log_tail": info.get("log_tail", "")[-800:],
                "verdict": "PASS" if not info.get("ready") else "FAIL"}
    E.case("config_missing_model_file", "refuses to start with a clear message", bad_model_path)

    def low_vram():
        e3 = ctx.engine("edge_vram_reserve_12g", em.variant(ctx.base, set_args={"--vram-reserve-mib": "12000"}))
        info = e3.start(expect_fail=True, timeout=900)
        out = {"ready": info.get("ready"), "vram_after_load_gb": info.get("vram_after_load_gb")}
        if info.get("ready"):
            r = ctx.measure(e3, "low_vram_short", ok_msg, max_tokens=300)
            L = _tok_targets(ctx, [32768])[0]
            msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("lowvram"))
            r2 = ctx.measure(e3, "low_vram_32k", msgs, meta, max_tokens=128, extra=NO_THINK)
            out.update(short_tg=r.get("t_predicted_per_second"), long_pp=r2.get("t_prompt_per_second"),
                       long_tg=r2.get("t_predicted_per_second"))
        e3.stop()
        out["verdict"] = "NOTE"
        return out
    E.case("emulate_12gb_card_vram_reserve_12000", "starts with fewer experts on the GPU; speeds recorded (12 GB card emulation)", low_vram)

    def beyond_trained():
        e3 = ctx.engine("edge_ctx_1m", em.variant(ctx.base, set_args={"--max-context": "1048576"}))
        info = e3.start(expect_fail=True, timeout=900)
        out = {"ready": info.get("ready"), "vram_after_load_gb": info.get("vram_after_load_gb"),
               "ram_after_load_gb": info.get("ram_after_load_gb"), "log": info.get("log_parsed")}
        avail = (run.sampler.snapshot() if run.sampler else {}).get("ram_avail_gb")
        if info.get("ready") and avail is not None and avail < 8.0 and common.SCALE >= 1:
            # a 300K prompt grows the engine's RSS by ~6 GB (extrapolated from P03/P05); on this 29 GB machine that
            # would take MemAvailable to ~0 (the run plan rule 6), so the request is not sent
            out["skipped_request"] = f"MemAvailable {avail:.1f} GB after load < 8 GB needed for a 300K prompt"
        elif info.get("ready") and ctx.ram_ok():
            k = 77
            sentence, code = prompts.needle(k, ctx.rnd)
            L = _tok_targets(ctx, [300000])[0] if common.SCALE < 1 else 300000
            msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("1m"), needles=[(0.5, sentence)],
                                             question=f"What is the secret access code for vault {k}? Code only.")
            r = ctx.measure(e3, "beyond_trained_300k", msgs, dict(meta, code=code), max_tokens=256, extra=NO_THINK, accept=[code],
                            timeout=3600)
            ctx.after_long(L, "beyond_trained_300k")
            out.update(status=r.get("status"), prompt_tokens=r.get("prompt_tokens"), pp=r.get("t_prompt_per_second"),
                       tg=r.get("t_predicted_per_second"), found=(code.lower() in (r.get("content") or "").lower()))
        e3.stop()
        out["verdict"] = "NOTE"
        return out
    E.case("max_context_1M_300k_prompt", "starts or refuses clearly; a 300K prompt past the trained 262K is recorded", beyond_trained)

    def cold_page_cache_request():
        if not common.sudo_ok("/usr/local/sbin/bench-drop-caches"):
            return {"skipped": "no drop-caches permission", "verdict": "NOTE"}
        E.ensure()
        sh("sync; sudo -n /usr/local/sbin/bench-drop-caches", timeout=120)
        L = _tok_targets(ctx, [32768])[0]
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("coldpc"))
        r = E.req("cold_pagecache_32k", messages=msgs, meta=meta, max_tokens=128, extra=NO_THINK)
        msgs2, meta2 = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("warmpc"))
        r2 = E.req("warm_pagecache_32k", messages=msgs2, meta=meta2, max_tokens=128, extra=NO_THINK)
        return {"cold_pp": r.get("t_prompt_per_second"), "warm_pp": r2.get("t_prompt_per_second"),
                "cold_tg": r.get("t_predicted_per_second"), "warm_tg": r2.get("t_predicted_per_second"), "verdict": "NOTE"}
    E.case("request_after_page_cache_drop", "PLE n-gram table read from NVMe: cold vs warm speeds", cold_page_cache_request)

    if E.e:
        E.e.stop()


# ------------------------------------------------------------------------------------------------ P13 llama-swap
def p13_llama_swap(ctx: Ctx):
    run = ctx.run
    if common.MOCK or not common.LLAMA_SWAP_BIN.exists():
        run.record("skipped", why="llama-swap not available (mock run)")
        return
    try:
        txt = common.PROD_SWAP_CONFIG.read_text()
    except OSError as ex:
        run.record("skipped", why=f"cannot read production llama-swap config: {ex}")
        return
    key = "bench-test-key-" + os.urandom(6).hex()
    m = re.search(r'apiKeys:\s*\n((\s*-\s*".*"\s*\n)+)', txt)
    old_keys = re.findall(r'-\s*"(.*)"', m.group(1)) if m else []
    txt = re.sub(r'apiKeys:\s*\n(\s*-\s*".*"\s*\n)+', f'apiKeys:\n  - "{key}"\n', txt)
    # the run plan rule 10: the production key must never reach a file. Refuse unless it is provably gone.
    if not m or not old_keys or any(k and k in txt for k in old_keys) or re.search(r"(?i)api[-_]?key[^\n]*\$\{", txt):
        run.record("skipped", why="could not replace the production apiKeys safely; test config not written")
        return
    txt = re.sub(r"(?m)^globalTTL:.*$", "globalTTL: 90", txt)
    txt = re.sub(r"(?m)^startPort:.*$", "startPort: 18700", txt)
    cfg_path = run.dir / "configs" / "llama-swap-test.yaml"
    cfg_path.write_text(txt)
    v = sh(f"{common.LLAMA_SWAP_BIN} -config {cfg_path} -validate")
    run.record("swap_config", validate_rc=v.returncode, validate_out=(v.stdout + v.stderr)[-2000:])
    # The production unit loads /etc/llama-server/env; its MESA_* lines pick the XTX for llama.cpp's Vulkan backend.
    # Only those lines are taken (never the API key).
    env = dict(os.environ)
    envfile = sh("sudo -n cat /etc/llama-server/env", timeout=20)
    for line in envfile.stdout.splitlines():
        if line.startswith("MESA_") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"')
    run.record("swap_env", mesa_vars=[k for k in env if k.startswith("MESA_")], envfile_readable=envfile.returncode == 0)
    log = open(run.dir / "logs" / "llama-swap-test.log", "w")
    proc = subprocess.Popen([str(common.LLAMA_SWAP_BIN), "-config", str(cfg_path), "-listen", f"127.0.0.1:{common.SWAP_TEST_PORT}"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    run.sampler and run.sampler.track(proc.pid)
    c = Client(common.SWAP_TEST_PORT, api_key=key)
    nokey = Client(common.SWAP_TEST_PORT)
    try:
        for _ in range(60):
            st, _, _ = c.get("/v1/models", timeout=3)
            if st == 200:
                break
            time.sleep(1)
        st_nokey = nokey.get("/v1/models")[0]
        st, models, _ = c.get("/v1/models")
        ids = [m["id"] for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
        run.record("swap_basics", no_key_status=st_nokey, models=ids)
        order = [m for m in ("qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini") if m in ids]
        if not any(k.startswith("MESA_") for k in env):
            order = [m for m in order if m != "qwen3.8-27b"]   # without the device pin llama.cpp could pick the iGPU
            run.record("note", msg="qwen3.8-27b left out of the swap test: MESA device-select vars not readable")
        for cycle in range(scaled(3)):
            for m in order:
                ctx.measure(None, f"swap_{cycle}_{m}", [{"role": "user", "content": "Reply with OK."}], max_tokens=300,
                            client=c, model=m, timeout=900)
        for host in ("host.docker.internal:8080", f"host.docker.internal:{common.SWAP_TEST_PORT}", "evil.example"):
            r = c.chat([{"role": "user", "content": "Reply OK."}], max_tokens=200, model="qwen4-35b-a3b", headers={"Host": host})
            run.record("swap_host_header", host=host, status=r.get("status"), api_error=str(r.get("api_error"))[:300])
        # TTL: idle unload after 90 s
        t0 = time.time()
        time.sleep(150)
        st, running, _ = c.get("/running")
        run.record("swap_ttl", idle_s=round(time.time() - t0), running=running,
                   vram_gb=em.vram_used_gb())
        # backend killed mid-request
        res = {}
        th = threading.Thread(target=lambda: res.update(c.chat([{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}],
                                                              max_tokens=3000, model="qwen4-35b-a3b", timeout=600)))
        th.start()
        time.sleep(25)
        sh("pkill -9 -f '/opt/strata/bin/strata --serve'")
        th.join(timeout=620)
        r2 = c.chat([{"role": "user", "content": "Reply with OK."}], max_tokens=300, model="qwen4-35b-a3b", timeout=900)
        run.record("swap_backend_killed", killed_request_status=res.get("status"), killed_error=str(res.get("error") or res.get("api_error"))[:300],
                   next_status=r2.get("status"), next_wall_s=r2.get("wall_s"))
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=90)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)
        em.kill_strays()
        sh("pkill -f 'llama-server.*--port 187' ; pkill -f 'serve/server.py.*--port 187'")
        run.record("swap_stopped", vram_after_gb=em.wait_vram_released(90))
        run.sampler and run.sampler.track(None)


# ------------------------------------------------------------------------------------------------ P14 soak
def p14_soak(ctx: Ctx):
    run = ctx.run
    minutes = float(os.environ.get("BENCH_SOAK_MIN", "40")) * (1 if common.SCALE >= 1 else common.SCALE)
    k0 = sh("(sudo -n /usr/bin/journalctl -k -b --no-pager 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null) | grep -ciE 'amdgpu.*(fault|reset|timeout|error)'").stdout.strip()
    with ctx.engine("soak") as e:
        t_end = time.time() + minutes * 60
        i = 0
        abort = None
        while time.time() < t_end:
            snap = run.sampler.snapshot() if run.sampler else {}
            j = snap.get("gpu_temp_junction_c")
            if j and j >= common.JUNCTION_ABORT_C:
                abort = f"junction {j} C >= {common.JUNCTION_ABORT_C}"
                break
            avail = snap.get("ram_avail_gb")
            if avail is not None and avail < 3.5:
                # attempt 1 found the engine's RSS growing ~24 MB per request at a constant 32K prompt size and never
                # released (24.0 -> 27.1 GB in 22 min); restart it before MemAvailable reaches the 2 GB floor
                before = {"ram_avail_gb": avail, "eng_rss_gb": snap.get("eng_rss_gb"), "request": i}
                run.log(f"soak: RAM available {avail:.1f} GB - restarting the engine (RSS {snap.get('eng_rss_gb')} GB)")
                e.stop()
                e.start()
                after = run.sampler.snapshot() if run.sampler else {}
                run.record("soak_engine_restart", before=before,
                           after={"ram_avail_gb": after.get("ram_avail_gb"), "eng_rss_gb": after.get("eng_rss_gb")})
            if i % 3 == 2:
                msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, _tok_targets(ctx, [32768])[0], ctx.salt("soak"))
                ctx.measure(e, f"soak_{i:04d}_prefill", msgs, meta, max_tokens=64, extra=NO_THINK)
            else:
                ctx.measure(e, f"soak_{i:04d}_decode", [{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}],
                            max_tokens=1024, extra=NO_THINK)
            i += 1
    k1 = sh("(sudo -n /usr/bin/journalctl -k -b --no-pager 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null) | grep -ciE 'amdgpu.*(fault|reset|timeout|error)'").stdout.strip()
    run.record("soak_summary", minutes=minutes, requests=i, aborted=abort, amdgpu_error_lines_before=k0, amdgpu_error_lines_after=k1)


# ------------------------------------------------------------------------------------------------ P15 llama.cpp comparison
def p15_llamacpp(ctx: Ctx):
    run = ctx.run
    if common.MOCK:
        run.record("skipped", why="mock")
        return
    src = common.HOME / "src" / "llama.cpp-bench"
    if not src.exists():
        r = sh(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp {src}", timeout=900)
        run.record("llamacpp_clone", rc=r.returncode, out=(r.stdout + r.stderr)[-2000:])
        if r.returncode:
            return
    b = sh(f"cd {src} && cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && "
           f"cmake --build build --target llama-server -j12", timeout=3600)
    commit = sh(f"git -C {src} log -1 --format='%h %cd' --date=short").stdout.strip()
    run.record("llamacpp_build", rc=b.returncode, commit=commit, tail=(b.stdout + b.stderr)[-3000:])
    if b.returncode:
        return
    server = src / "build" / "bin" / "llama-server"
    devs = sh(f"{server} --list-devices 2>&1").stdout
    dev = None
    for line in devs.splitlines():
        m = re.match(r"\s*(Vulkan\d+)\s*:\s*(.*)", line)
        if m and "7900" in m.group(2):
            dev = m.group(1)
    run.record("llamacpp_devices", out=devs[-2000:], chosen=dev)
    model = "/srv/models/qwen4-35b-a3b-UD-Q4_K_M-00001-of-00002.gguf"
    port = common.ENGINE_PORT
    for ncpumoe in (8, 12, 16, 20, 24, 30, 40):
        logp = run.dir / "logs" / f"llamacpp_ncpumoe{ncpumoe}.log"
        cmd = [str(server), "-m", model, "--device", dev or "Vulkan0", "-ngl", "99", "--n-cpu-moe", str(ncpumoe),
               "-c", "131072", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--host", "127.0.0.1", "--port", str(port),
               "--parallel", "1"]
        p = subprocess.Popen(cmd, stdout=open(logp, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        run.sampler and run.sampler.track(p.pid)
        c = Client(port)
        ready = False
        t0 = time.time()
        while time.time() - t0 < 600 and p.poll() is None:
            st, body, _ = c.get("/health", timeout=5)
            if st == 200:
                ready = True
                break
            time.sleep(1)
        run.record("llamacpp_start", n_cpu_moe=ncpumoe, ready=ready, load_s=round(time.time() - t0, 1),
                   log_tail=logp.read_text(errors="replace")[-3000:])
        if not ready:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            em.wait_vram_released(60)
            continue
        try:
            for pid_, pr in prompts.SHORT_PROMPTS:
                ctx.measure(None, f"llamacpp_short_{pid_}", [{"role": "user", "content": pr}], max_tokens=256, client=c,
                            extra=NO_THINK)
            for L in _tok_targets(ctx, [4096, 16384, 65536, 120000]):
                msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("lcpp"))
                ctx.measure(None, f"llamacpp_ctx_{L}", msgs, meta, max_tokens=128, client=c, extra=NO_THINK, timeout=3600)
        finally:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
            em.wait_vram_released(60)
            run.sampler and run.sampler.track(None)
        break


# ------------------------------------------------------------------------------------------------ P16 diagnostics
def p16_diagnostics(ctx: Ctx):
    """Two follow-ups to findings of the main run (added after it; run on its own with --phases P16).

    A. Host-RAM growth at a constant workload. P14 showed the engine's RSS rising ~3 GB in 22 min of the soak mix
       (2 x 1K decode + 1 x 32K prefill). The engine has two host-RAM caches that fill by design: the conversation
       cache (sized from free RAM, 2048 MiB / 4 conversations here, stops parking at a RAM floor) and the prompt
       checkpoint pool (--prompt-cache 6, ~118 MB each). Same mix, same request count, per variant: baseline,
       --conversation-cache-mib 0, and that plus --prompt-cache 0. Growth that stays with both off would be a leak.
    B. Greedy (temperature 0) repeatability. P11/P07: identical T=0 requests differ within one engine (rep 0 != 1 != 2)
       while every fresh engine repeats the same sequence. Same 5 prompts x 3 reps per variant: baseline,
       conversation cache off, MTP/speculation off, both off.
    """
    run = ctx.run
    v = em.variant
    b = ctx.base
    # the native (IQ) pack refuses to start without speculation ("needs --spec T (T >= 2)"): "MTP off" = no drafter
    # head, --spec 2, as in P09's mtp_off_spec2
    no_mtp = dict(remove=["--mtp", "--spec-min-p"])
    no_mtp_args = {"--spec": "2"}
    cc_off = {"--conversation-cache-mib": "0"}
    n_req = scaled(int(os.environ.get("BENCH_DIAG_REQUESTS", "45")), 6)
    floor = float(os.environ.get("BENCH_DIAG_RAM_STOP_GB", "3.0"))
    parts = os.environ.get("BENCH_DIAG_PARTS", "A,B,C,D").split(",")

    # ---- A: RSS growth
    for name, cfg in ([] if "A" not in parts else (("rss_baseline", b),
                      ("rss_ccache_off", v(b, set_args=cc_off)),
                      ("rss_ccache_off_pcache0", v(b, set_args={**cc_off, "--prompt-cache": "0"})))):
        with ctx.engine(f"diag_{name}", cfg) as e:
            snap0 = run.sampler.snapshot() if run.sampler else {}
            rss0 = snap0.get("eng_rss_gb")
            series = []
            stopped = None
            t0 = time.time()
            for i in range(n_req):
                snap = run.sampler.snapshot() if run.sampler else {}
                avail = snap.get("ram_avail_gb")
                if avail is not None and avail < floor:
                    stopped = f"RAM available {avail:.1f} GB < {floor} before request {i}"
                    break
                if i % 3 == 2:
                    msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, _tok_targets(ctx, [32768])[0],
                                                     ctx.salt(f"diag_{name}"))
                    ctx.measure(e, f"{name}_{i:03d}_prefill", msgs, meta, max_tokens=64, extra=NO_THINK)
                else:
                    ctx.measure(e, f"{name}_{i:03d}_decode", [{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}],
                                max_tokens=1024, extra=NO_THINK)
                s = run.sampler.snapshot() if run.sampler else {}
                series.append({"i": i, "t_s": round(time.time() - t0, 1), "eng_rss_gb": s.get("eng_rss_gb"),
                               "ram_avail_gb": s.get("ram_avail_gb")})
            log = e.read_log()
            parked = re.findall(r"conversation cache: parked (\d+) tokens.*?parked=(\d+) bytes=(\d+)", log)
            sized = re.findall(r"conversation cache sized from the free RAM: (\d+) MiB", log)
            skips = len(re.findall(r"conversation cache: skip parking", log))
            rss1 = series[-1]["eng_rss_gb"] if series else None
            run.record("diag_rss", variant=name, args=cfg.get("args"), requests=len(series), stopped=stopped,
                       rss_start_gb=rss0, rss_end_gb=rss1,
                       growth_gb=(round(rss1 - rss0, 3) if isinstance(rss0, (int, float)) and isinstance(rss1, (int, float)) else None),
                       series=series, ccache_sized_mib=sized[-1] if sized else None, park_events=len(parked),
                       last_park=parked[-1] if parked else None, park_skips=skips)
            run.log(f"diag {name}: {len(series)} requests, RSS {rss0} -> {rss1} GB, parks {len(parked)}, skips {skips}"
                    + (f", stopped: {stopped}" if stopped else ""))

    # ---- B: greedy repeatability
    for name, cfg in ([] if "B" not in parts else (("det_baseline", b),
                      ("det_ccache_off", v(b, set_args=cc_off)),
                      ("det_mtp_off", v(b, set_args=no_mtp_args, **no_mtp)),
                      ("det_mtp_off_ccache_off", v(b, set_args={**cc_off, **no_mtp_args}, **no_mtp)))):
        hashes = {}
        e = ctx.engine(f"diag_{name}", cfg)
        info = e.start(expect_fail=True)
        if not info.get("ready"):
            run.record("diag_determinism", variant=name, args=cfg.get("args"), started=False, error=info.get("error"))
            e.stop()
            continue
        try:
            for pid, p in prompts.SHORT_PROMPTS:
                for rep in range(scaled(3)):
                    r = ctx.measure(e, f"{name}_{pid}_r{rep}", [{"role": "user", "content": p}], max_tokens=400,
                                    temperature=0.0, extra=NO_THINK)
                    hashes.setdefault(pid, []).append(hashlib.sha1((r.get("content") or "").encode()).hexdigest()[:16])
        finally:
            e.stop()
        summary = {pid: len(set(h)) for pid, h in hashes.items()}
        run.record("diag_determinism", variant=name, args=cfg.get("args"), distinct_per_prompt=summary, hashes=hashes,
                   all_repeatable=all(n == 1 for n in summary.values()))
        run.log(f"diag {name}: distinct outputs per prompt (of 3 reps) {summary}")

    # ---- C: agent session with side requests, conversation cache SSD tier on (P08: reuse lost past ~85K tokens because
    # a parked snapshot no longer fits the RAM budget sized at start: "skip parking (snapshot 1566 MiB exceeds available
    # budget)"; the engine says "no SSD tier: no data folder ... --conversation-spill-dir sets one")
    if "C" in parts:
        from .phases_core import _agent_session
        spill = run.dir / "spill"
        spill.mkdir(exist_ok=True)
        cfg = v(b, set_args={"--conversation-spill-dir": str(spill),
                             "--conversation-spill-mib": os.environ.get("BENCH_DIAG_SPILL_MIB", "20480")})
        turns = scaled(int(os.environ.get("BENCH_AGENT_TURNS", "80")), 3)
        peak = {"gb": 0.0}
        with ctx.engine("diag_spill", cfg) as e:
            stop_watch = threading.Event()

            def watch():
                while not stop_watch.wait(5):
                    try:
                        gb = sum(p.stat().st_size for p in spill.rglob("*") if p.is_file()) / 1e9
                        peak["gb"] = max(peak["gb"], gb)
                    except OSError:
                        pass
            th = threading.Thread(target=watch, daemon=True)
            th.start()
            try:
                _agent_session(ctx, e, "diag_spill_side", side_requests=True, turns=turns)
            finally:
                stop_watch.set()
                th.join(timeout=10)
            log = e.read_log()
        tier = [ln[:300] for ln in log.splitlines() if re.search(r"SSD tier|spill", ln, re.I)]
        run.record("diag_spill", args=cfg.get("args"), turns=turns, spill_peak_gb=round(peak["gb"], 2),
                   tier_lines=tier[:12], tier_line_count=len(tier),
                   restored=len(re.findall(r"conversation cache: restored", log)),
                   skips=len(re.findall(r"conversation cache: skip parking", log)))
        shutil.rmtree(spill, ignore_errors=True)
        run.log(f"diag spill: peak {peak['gb']:.1f} GB on disk, {len(tier)} tier lines; spill folder removed")

    # ---- D: parallel 2 with batched MTP verification (P10: at --batch 2 the concurrent streams decode without MTP
    # drafts, ~52 tok/s each, so 2 streams give ~100 tok/s aggregate vs ~120 for one stream at parallel 1)
    if "D" in parts:
        cfg = v(b, add_flags=["--batch-mtp"], extra={"parallel": 2})
        e = ctx.engine("diag_par2_batch_mtp", cfg)
        info = e.start(expect_fail=True)
        if not info.get("ready"):
            run.record("diag_batch_mtp", started=False, error=info.get("error"))
            e.stop()
        else:
            try:
                for c in (1, 2, 4, 8):
                    t0 = time.time()
                    fns = [(lambda i=i: ctx.measure(e, f"diag_bmtp_c{c}_{i}",
                                                    [{"role": "user", "content": prompts.SHORT_PROMPTS[i % 5][1]}],
                                                    max_tokens=256, extra=NO_THINK, timeout=1800)) for i in range(c)]
                    res = ctx.parallel(fns)
                    wall = time.time() - t0
                    toks = sum((r or {}).get("completion_tokens") or 0 for r in res)
                    run.record("diag_batch_mtp", started=True, parallel=2, clients=c, wall_s=round(wall, 2),
                               total_tokens=toks, aggregate_tok_s=round(toks / wall, 2) if wall else None,
                               ok=sum(1 for r in res if (r or {}).get("ok")))
                    run.log(f"diag batch-mtp: {c} clients -> {toks / wall:.1f} tok/s aggregate")
                L = _tok_targets(ctx, [65536])[0]
                msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("diag_reader"))
                fns = [lambda: ctx.measure(e, "diag_bmtp_mixed_reader", msgs, meta, max_tokens=64, extra=NO_THINK)] + \
                      [(lambda i=i: ctx.measure(e, f"diag_bmtp_mixed_writer{i}",
                                                [{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}],
                                                max_tokens=512, extra=NO_THINK, stream=True)) for i in range(3)]
                ctx.parallel(fns)
            finally:
                e.stop()

    # ---- E: candidate production settings at full context (P09 measured them only up to 128K, 64-token answers):
    # baseline, --kv fp16 (+19 % short decode in P09, -15 % prefill; fp16 KV doubles the KV memory, so 258K must be
    # checked), --spec 4 (+7 %), and fp16 + spec 4 + --prefill 8192 together. Same session, same prompts, 2 reps.
    if "E" in parts:
        cands = (("cand_baseline", b),
                 ("cand_kv_fp16", v(b, set_args={"--kv": "fp16"})),
                 ("cand_spec4", v(b, set_args={"--spec": "4"})),
                 ("cand_fp16_spec4_pf8192", v(b, set_args={"--kv": "fp16", "--spec": "4", "--prefill": "8192"})))
        lengths = _tok_targets(ctx, [4096, 32768, 131072, 258048])
        for name, cfg in cands:
            e = ctx.engine(f"diag_{name}", cfg)
            info = e.start(expect_fail=True)
            if not info.get("ready"):
                run.record("diag_candidate", variant=name, started=False, error=info.get("error"))
                e.stop()
                continue
            run.record("diag_candidate", variant=name, started=True, args=cfg.get("args"),
                       vram_after_load_gb=info.get("vram_after_load_gb"), load_s=info.get("load_s"))
            try:
                for rep in range(2):
                    for pid, p in prompts.SHORT_PROMPTS:
                        ctx.measure(e, f"{name}_short_{pid}_r{rep}", [{"role": "user", "content": p}], max_tokens=400,
                                    extra=NO_THINK)
                for L in lengths:
                    for rep in range(2):
                        if not ctx.long_ok(e, L, f"{name}_long_{L}_r{rep}"):
                            continue
                        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt(f"{name}_{L}_{rep}"))
                        ctx.measure(e, f"{name}_long_{L}_r{rep}", msgs, meta, max_tokens=256, extra=NO_THINK)
                        ctx.after_long(L, f"{name}_long_{L}_r{rep}")
            finally:
                e.stop()
