"""Tune the engine's hardware-dependent settings on this PC (setup's --calibrate).

Hardware-dependent settings measured on this machine (instead of relying on defaults measured on a single reference PC):
  --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                  on the CPU.  Screened with `--adapt-every 0` and speculation off (`spec_min_p=1.0`) for low variance,
                  then confirmed separately under the target mode (Spec-ON by default, or Spec-OFF with `--no-spec`).
                  Skipped automatically when unadapted VRAM hit rate is >= 98.5%.
  --spec-min-p    how sure the draft layer must be to extend a verify window by another guess.  Measured separately
                  from `--pcie-frac` in alternating rounds; skipped automatically for `--no-spec` or `drafting=dflash2`.
  --pool-workers  the CPU threads that compute experts.  On homogeneous single-socket CPUs, the engine's default
                  worker count is kept without restarts; on hybrid P+E or multi-socket CPUs with real CPU misses
                  (hit rate < 95%, pcie_frac < 0.90), candidates are gated by non-overlapping ABBA confirmation.
  --adapt-every / --adapt-swaps / --adapt-decay
                  how the VRAM expert tier follows the conversation.  Skipped when hit rate >= 97% or pcie_frac >= 0.90.
                  At high coverage (85-97%), Start 1 (`--adapt-every 0`) is reused as a zero-reload screen against the
                  default tier (keeping 2 starts total when flat/slower, and remeasuring `--adapt-every 0` between two
                  defaults only if it clears MIN_GAIN); below 85%, compares against 1/160/0.97 (falling back to
                  1/80/0.97 only if 160 fails) with strict non-overlapping ABBA confirmation.
  --prefill-pipe  a layer split only: the prompt chunks that keep the stages reading at once.  Measured at realistic
                  (3072, 8192) prompt lengths; prefers 0 or the smallest chunk size within 1.5% of peak so small noise
                  never pins 6144 and disables pipelining on ~3k coding turns.
  STRATA_SH_STREAM (AMD HIP)
                  the shared expert on its own stream.  Auto-tested on RDNA 2 (`gfx10xx`, #1272); skipped by default
                  on RDNA 3/4 (`gfx11xx`/`gfx12xx`, where it regressed in 18/18 measurements by -2.2% to -38.4% across
                  7900 XT, 7900 XTX, and R9700 on 4 platforms) unless `--test-sh-stream` is passed.

    python tools/calibrate.py strata-q2_0.json               # measure and print; setup.py --calibrate also saves it
    python tools/calibrate.py strata-q2_0.json --no-spec     # calibrate for speculation-off workloads
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import contextlib
import json
import os
import statistics
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

MIN_GAIN = 0.03                    # a setting must beat the default by this much to be kept
WORKER_MIN_GAIN = 0.06             # restart-based worker changes require a clearer win
PCIE_SCREEN_GAIN = 0.01            # only promote a non-default pcie_frac to confirm if Spec-OFF beats default by >1%
PIPE_TIE_BAND = 0.015              # prefer 0 or smallest chunk within 1.5% of peak so noise never pins 6144
PCIE_FRACS = (0.0, 0.15, 0.25, 0.45, 0.70, 1.0)
SPEC_MIN_PS = (0.3, 0.5, 0.7)
PCIE_SWEEP_ROUNDS = 2              # Spec-OFF + adapt=0 has ~20x lower variance than Spec-ON + adapt
SWEEP_ROUNDS = 3                   # alternating rounds for spec_min_p and paired confirmations
RESTART_SAMPLES = 3                # samples per restart candidate for non-overlapping ABBA gating
SH_STREAM = "STRATA_SH_STREAM"
ADAPT_CANDIDATES = (None, ("1", "80", "0.97"), ("1", "160", "0.97"))
ADAPT_FLAGS = ("--adapt-every", "--adapt-swaps", "--adapt-decay")
MAX_NEW = 256
FAST_GPU_MAX_NEW = 384             # smooth Spec-ON bursts when unadapted Spec-OFF decode exceeds 150 tok/s
FAST_GPU_THRESHOLD = 150.0
TIER_MAX_NEW = 512
PREFIX_TOKENS = 4096
PIPE_VALUES = (0, 1, 768, 1536, 3072, 6144)
PIPE_TOKENS = (3072, 8192)         # realistic coding-turn and long-prompt lengths (avoids 6144 no-op bias at 2048)
PROMPTS = (
    "Write a clean Python module with a priority-queue task scheduler, retries, docstrings, and unit tests.",
    "Explain in clear technical detail how CPU caches, TLBs, and PCIe DMA interact during GPU-offloaded inference.",
)


class CalibrationCancelled(RuntimeError):
    """An operator requested a stop; no partial sample may enter the report."""


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise CalibrationCancelled("calibration cancelled")


def _progress(callback, stage: str, completed: int, total: int):
    if callback is not None:
        callback(stage, completed, total)


def chat_ids(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      parse_special=True)


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag value` set (replaced if present), or removed when value is None."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out += [flag, value]
    return out


def worker_candidates(default: int, extra=()) -> list[int]:
    """The engine's own count, and fewer: two thirds, a half and a quarter (at least 2), plus `extra` (the P-cores
    minus one on a hybrid CPU, one socket's cores minus one on a 2-socket PC), without repeats.  Bench #780 #815
    #707 #674: 4 beat 15 by 28.7% on 8P + 16E; 17-18 beat 35 by ~20% on 2-socket Xeons."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2), round(default / 4), *extra):
        if 2 <= w < default and w not in c:
            c.append(w)
    return c


def host_worker_extras() -> list[int]:
    """P-cores - 1 (hybrid CPU) and one socket's cores - 1 (several sockets) of this PC: more counts to try."""
    try:
        import setup
        out = []
        cores, sockets = setup.cpu_cores(), setup.cpu_sockets()
        if cores:
            out.append(cores[0] - 1)
        if sockets and sockets[0] >= 2:
            out.append(sockets[1] - 1)
        return out
    except Exception:
        return []


def host_gpu_arch(cfg: dict | None = None) -> str:
    """Return the AMD/NVIDIA arch string (e.g. 'gfx1100', 'gfx1201', 'gfx1030') if known, else ''."""
    if isinstance(cfg, dict):
        for key in ("gpu_arch", "arch"):
            val = cfg.get(key)
            if isinstance(val, str) and val:
                return val.split(":", 1)[0].lower()
    try:
        import setup
        info = setup.gpu_info()
        arch = (info or {}).get("arch")
        return str(arch).split(":", 1)[0].lower() if arch else ""
    except Exception:
        return ""


def sh_stream_default_skip(gpu_arch: str) -> bool:
    """Skip STRATA_SH_STREAM by default on RDNA 3/4 (gfx11xx/gfx12xx: 0/18 wins, -2.2% to -38.4% across 7900 XT/XTX/R9700),
    keeping auto-testing on RDNA 2 (gfx10xx, #1272)."""
    return bool(gpu_arch) and gpu_arch.lower().startswith(("gfx11", "gfx12"))


def _docs_text() -> str:
    docs_dir = ROOT / "docs" if (ROOT / "docs").is_dir() else ROOT.parent / "docs"
    if not docs_dir.is_dir():
        return ""
    return "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(docs_dir.glob("*.md")))


def doc_prompt(tok):
    """`make(i, n)`: a fresh prompt of about n tokens - the same stretch of the docs' text for every i, after a header
    that differs for every i, so no read reuses an earlier one's cache and the reads differ only in their chunks (where
    experts are streamed, the read speed depends on the text: a different stretch per read measured the text)."""
    text = _docs_text()
    body = tok.encode(text, parse_special=False) or [0]
    tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)

    def make(i: int, n: int) -> list[int]:
        head = tok.encode(f"<|im_start|>user\n[calibration read {i}] Summarize:\n", parse_special=True)
        return head + (body * (n // len(body) + 1))[:n] + tail
    return make


def prefix_prompts(tok, prompts=PROMPTS, prefix_tokens: int = PREFIX_TOKENS) -> tuple[list[int] | None, list[list[int]]]:
    """Build a reusable ~4k-token doc prefix plus coding/technical follow-up turns for low-variance decode timing.
    Falls back to plain chat_ids when docs are unavailable."""
    text = _docs_text()
    if not text:
        return None, [chat_ids(tok, p) for p in prompts]
    body = tok.encode(text, parse_special=False) or [0]
    prefix_body = (body * (prefix_tokens // max(1, len(body)) + 1))[:prefix_tokens]
    head = tok.encode(
        "<|im_start|>system\nYou are a concise technical assistant.<|im_end|>\n<|im_start|>user\nReference docs:\n",
        parse_special=True,
    )
    mid = tok.encode("<|im_end|>\n<|im_start|>assistant\nUnderstood.<|im_end|>\n", parse_special=True)
    warm_ids = head + prefix_body + tok.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True
    )
    turns = [
        head + prefix_body + mid + tok.encode(
            f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            parse_special=True,
        )
        for p in prompts
    ]
    return warm_ids, turns


def measure_pipe(eng, make, say=print, cancel_event=None) -> tuple[float, dict]:
    """--prefill-pipe on one running engine (a layer split): prompt read speed at realistic (3072, 8192) lengths.
    Picks 0 or the smallest chunk size within PIPE_TIE_BAND (1.5%) of peak so noise never pins 6144, then confirms
    against 0 in SWEEP_ROUNDS alternating AB/BA paired rounds (must win every round and median > MIN_GAIN)."""
    reads = [0]

    def rate(v: float) -> float:
        ms = toks = 0.0
        for n in PIPE_TOKENS:
            _check_cancel(cancel_event)
            reads[0] += 1
            sampling = {"temperature": 0, "strata_checkpoint": False, "strata_tune": {"prefill_pipe": v}}
            for _ in eng.generate(make(reads[0], n), 1, sampling, cancel_event or threading.Event()):
                pass
            _check_cancel(cancel_event)
            last = eng.last or {}
            ms += float(last.get("prompt_ms") or 0.0)
            toks += float(last.get("prompt_read") or (last.get("prompt_tokens") or 0) - (last.get("reused") or 0))
        return toks / (ms / 1000.0) if ms > 0 and toks > 0 else 0.0

    rate(0)                                            # the first long read after a start faults the weights in
    by_value = {}
    for v in PIPE_VALUES:
        by_value[v] = [rate(v)]
        say(f"    prompt chunks {'off' if v == 0 else 'evened out' if v == 1 else f'b/a {v}'}: {by_value[v][0]:.0f} tok/s")
    top_rate = max(vals[0] for vals in by_value.values())
    best = next(k for k in PIPE_VALUES if by_value[k][0] >= top_rate * (1.0 - PIPE_TIE_BAND)) if top_rate > 0 else 0
    confirm = {0: [], best: []}
    chosen = 0
    if best != 0:
        for r in range(SWEEP_ROUNDS):
            for k in ((0, best) if r % 2 == 0 else (best, 0)):
                confirm[k].append(rate(k))
        gains = [c / d - 1.0 for d, c in zip(confirm[0], confirm[best]) if d > 0]
        if len(gains) == SWEEP_ROUNDS and min(gains) > 0.0 and statistics.median(gains) > MIN_GAIN:
            chosen = best
    return chosen, {"pipe_sweep": {str(k): v for k, v in by_value.items()},
                    "pipe_confirm": {str(k): v for k, v in confirm.items()}}


def pick(measured: dict, default_key, min_gain: float = MIN_GAIN):
    """The key with the best median tok/s, or `default_key` unless the best beats it by more than min_gain."""
    med = {k: statistics.median(v) for k, v in measured.items() if v}
    if not med or default_key not in med:
        return default_key
    best = max(med, key=med.get)
    return best if med[best] > med[default_key] * (1.0 + min_gain) else default_key


def _strict_abba_win(cand: list[float], dflt_a1: list[float], dflt_a2: list[float], min_gain: float) -> bool:
    """True only when `cand` is strictly non-overlapping above BOTH bracketed default blocks and beats their midpoint
    by more than `min_gain`."""
    if not cand or not dflt_a1 or not dflt_a2:
        return False
    dflt_mid = 0.5 * (statistics.median(dflt_a1) + statistics.median(dflt_a2))
    return (min(cand) > max(dflt_a1)
            and min(cand) > max(dflt_a2)
            and statistics.median(cand) > dflt_mid * (1.0 + min_gain))


class Session:
    """One running engine: measure corpus decode tok/s = sum(tokens) / sum(decode_s) across prompts."""

    def __init__(self, engine, ids_list, cancel_event=None, warm_ids: list[int] | None = None):
        self.engine = engine
        self.ids_list = ids_list
        self.cancel_event = cancel_event
        self.warm_ids = warm_ids
        self.last_hit_pct: float | None = None

    def rate(self, tune: dict | None = None, max_new: int | None = None,
             ids_subset: list[list[int]] | None = None) -> float:
        tot_tok = 0
        tot_ms = 0.0
        tot_hits = 0
        tot_look = 0
        saw_lookups = False
        for ids in (ids_subset if ids_subset is not None else self.ids_list):
            _check_cancel(self.cancel_event)
            sampling = {"temperature": 0, "strata_checkpoint": False}
            if tune:
                sampling["strata_tune"] = tune
            n = sum(1 for t in self.engine.generate(ids, max_new or MAX_NEW, sampling,
                                                   self.cancel_event or threading.Event())
                    if t is not None)
            _check_cancel(self.cancel_event)
            last = self.engine.last or {}
            ms = float(last.get("decode_ms") or 0.0)
            if n > 8 and ms > 0:
                tot_tok += n
                tot_ms += ms
            if "lookups" in last:
                saw_lookups = True
                tot_hits += int(last.get("hits") or 0)
                tot_look += int(last.get("lookups") or 0)
        if tot_look > 0:
            self.last_hit_pct = 100.0 * tot_hits / tot_look
        elif saw_lookups:
            info = getattr(self.engine, "info", None) or {}
            slots = int(info.get("expert_slots") or 0)
            total = int(info.get("experts") or info.get("expert_slots_full") or 0)
            # Only treat lookups==0 as 100% resident when INFO confirms all experts fit in VRAM;
            # backends/drafters that omit decode lookup counters (e.g. SYCL DFlash2 with partial slots) stay unknown.
            self.last_hit_pct = 100.0 if (total > 0 and slots >= total) else None
        else:
            self.last_hit_pct = None
        return (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0

    def warm_up(self, rounds: int = 1, tune: dict | None = None) -> float | None:
        if self.warm_ids is not None:
            _check_cancel(self.cancel_event)
            sampling = {"temperature": 0, "strata_checkpoint": True}
            if tune:
                sampling["strata_tune"] = tune
            for _ in self.engine.generate(self.warm_ids, 1, sampling, self.cancel_event or threading.Event()):
                pass
            _check_cancel(self.cancel_event)
            self.rate(tune=tune, max_new=64, ids_subset=self.ids_list[:1])
            return self.last_hit_pct
        for _ in range(rounds):
            self.rate(tune=tune, max_new=64)
        return self.last_hit_pct


def paired_confirm(s: Session, dflt_tune: dict, cand_tune: dict, *, max_new: int | None = None,
                   rounds: int = SWEEP_ROUNDS, min_gain: float = MIN_GAIN,
                   progress=None, stage: str | None = None) -> tuple[bool, dict]:
    """Alternating AB / BA confirmation; wins only if faster in EVERY round and median gain > min_gain."""
    d_vals, c_vals = [], []
    total = rounds * 2
    if stage is not None:
        _progress(progress, stage, 0, total)
    completed = 0
    for r in range(rounds):
        if r % 2 == 0:
            d_vals.append(round(s.rate(dflt_tune, max_new=max_new), 2))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, total)
            c_vals.append(round(s.rate(cand_tune, max_new=max_new), 2))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, total)
        else:
            c_vals.append(round(s.rate(cand_tune, max_new=max_new), 2))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, total)
            d_vals.append(round(s.rate(dflt_tune, max_new=max_new), 2))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, total)
    gains = [(c / d - 1.0) for d, c in zip(d_vals, c_vals) if d > 0]
    won = len(gains) == rounds and min(gains) > 0.0 and statistics.median(gains) > min_gain
    return won, {"default": d_vals, "cand": c_vals, "gains": [round(g, 4) for g in gains], "won": won}


def _resolve_exe(value: str | None, cfg: dict, *, resolve_relative: bool = False) -> str | None:
    if not isinstance(value, str) or not value:
        return value
    from strata_control import engine_component
    if engine_component.is_reference(value):
        return engine_component.expand(value, cfg)
    if not resolve_relative or os.path.isabs(value) or value.startswith(("/", "\\")):
        return value
    return os.path.abspath(os.path.join(cfg.get("cwd") or ".", value))


def run(cfg: dict, say=print, start_engine=None, *, progress=None, cancel_event=None,
        no_spec: bool = False, test_sh_stream: bool = False) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "env": {...}, "report": {...}}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests).
    A supplied factory manages its own auxiliary resources."""
    exe = _resolve_exe(cfg.get("exe"), cfg)
    with contextlib.ExitStack() as resources:
        if start_engine is None:
            from serve.server import StrataEngine, Vision, child_env, vision_env
            env = child_env(cfg)
            if cfg.get("vision"):
                vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                            if k in ("mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                        for k, v in cfg["vision"].items()}
                if "exe" in vcfg:
                    vcfg["exe"] = _resolve_exe(vcfg["exe"], cfg, resolve_relative=True)
                if vcfg.get("elastic") is True and cfg.get("vram_elastic") is not True:
                    vcfg["elastic"] = False     # as serving: without "vram_elastic" the encoder starts with the model
                log = resources.enter_context(open(cfg["log"], "a", encoding="utf-8")) if cfg.get("log") else None
                vision = Vision(vcfg, log=log, env=vision_env(cfg, env))
                resources.callback(vision.shutdown)

            def start_engine(args, env=None):
                e = child_env(cfg)
                e.update(env or {})
                return StrataEngine(exe, args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=e)
        import strata_tokenizer as ST
        tpath = Path(cfg["tokenizer"])
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        toks = [None] * len(vocab)
        for t, i in vocab.items():
            toks[i] = t
        tok = ST.Tokenizer(toks, (tpath / "merges.txt").read_text(encoding="utf-8").split("\n"),
                           json.loads((tpath / "token_type.json").read_text()))
        warm_ids, ids_list = prefix_prompts(tok)
        args = engine_args(cfg, exe=exe)
        kw = {}
        if progress is not None:
            kw["progress"] = progress
        if cancel_event is not None:
            kw["cancel_event"] = cancel_event
        if warm_ids is not None:
            kw["warm_ids"] = warm_ids
        if no_spec:
            kw["no_spec"] = True
        if test_sh_stream:
            kw["test_sh_stream"] = True
        arch = host_gpu_arch(cfg) if cfg.get("backend") == "hip" else ""
        if arch:
            kw["gpu_arch"] = arch
        return measure(args, ids_list, start_engine, say, host_worker_extras(), doc_prompt(tok),
                       hip=cfg.get("backend") == "hip", **kw)


def engine_args(cfg: dict, exe: str | None = None) -> list[str]:
    """The arguments the server starts this config's engine with (serve.server.engine_args), so the tuning measures
    the engine as it runs."""
    from serve.server import engine_args as server_args
    return server_args(cfg, exe if exe is not None else _resolve_exe(cfg.get("exe"), cfg))


def engine_error(log: str | None, since: int = 0) -> str | None:
    """#447: the engine's own reason for a failed start - the last line of its log written after byte `since` that is
    its own ("strata ..." or "ERR ..."), else the last line there; None without a log or a new line."""
    if not log:
        return None
    try:
        with open(log, "rb") as f:
            f.seek(since)
            lines = [x.strip() for x in f.read()[-16384:].decode("utf-8", "replace").splitlines() if x.strip()]
    except OSError:
        return None
    return next((x for x in reversed(lines) if x.startswith(("strata", "ERR"))), lines[-1] if lines else None)


def sweep(s, values: list, base_tune: dict, key: str, label: str, say,
          progress=None, stage: str | None = None, *, rounds: int = SWEEP_ROUNDS,
          max_new: int | None = None) -> dict:
    """Every value, `rounds` times, one round visiting all of them and every other round in reverse order."""
    out = {v: [] for v in values}
    if stage is not None:
        _progress(progress, stage, 0, len(values) * rounds)
    completed = 0
    for r in range(rounds):
        for v in (values if r % 2 == 0 else values[::-1]):
            out[v].append(round(s.rate({**base_tune, key: v}, max_new=max_new), 2))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, len(values) * rounds)
        say(f"    round {r + 1}/{rounds} {label}: " +
            "  ".join(f"{v:g} {out[v][-1]:.1f}" for v in values))
    med = {v: statistics.median(out[v]) for v in values}
    say(f"    {label}, median of {rounds}: " +
        ", ".join(f"{v:g}: {med[v]:.1f} ({min(out[v]):.1f}-{max(out[v]):.1f})" for v in values) +
        f" -> best {max(med, key=lambda k: med[k]):g}")
    return out


def measure(base_args: list[str], ids_list, start_engine, say=print, extra_workers=(), long_prompt=None, hip: bool = False,
            *, progress=None, cancel_event=None, warm_ids: list[int] | None = None,
            no_spec: bool = False, test_sh_stream: bool = False, gpu_arch: str = "") -> dict:
    t0 = time.time()
    report: dict = {"mode": "no_spec" if no_spec else "spec"}
    settings: dict = {}
    env: dict = {}
    base_rate: float | None = None
    s1_adapt0_vals: list[float] | None = None

    _check_cancel(cancel_event)
    _progress(progress, "loading", 0, 1)
    say("  Loading the model for the measurements (--adapt-every 0 for low-noise screening) ...")
    base_args = apply(base_args, {})                   # the product defaults: what the measurements must beat
    if warm_ids is not None:
        base_args = with_arg(base_args, "--prompt-cache", "6")
        base_args = with_arg(base_args, "--conversation-cache-mib", "0")
    s1_args = with_arg(base_args, "--adapt-every", "0")
    eng = start_engine(s1_args)
    try:
        info = dict(getattr(eng, "info", {}) or {})
        d_pcie = round(float(info.get("pcie_frac", 0.55)), 2)
        d_minp = round(float(info.get("spec_min_p", 0.5)), 2)
        d_workers = int(info.get("pool_workers", 0)) or None
        drafting = str(info.get("drafting") or "").lower()
        if not gpu_arch:
            raw_arch = info.get("gpu_arch") or info.get("arch") or ""
            gpu_arch = str(raw_arch).split(":", 1)[0].lower() if raw_arch else ""
        stages = info.get("prefill_stages")
        split = stages > 1 if isinstance(stages, int) else "--layer-split" in base_args

        s = Session(eng, ids_list, cancel_event, warm_ids=warm_ids)
        unadapted_hit = s.warm_up(1, tune={"pcie_frac": 0.0, "spec_min_p": 1.0})
        if unadapted_hit is not None:
            report["unadapted_hit_pct"] = round(unadapted_hit, 2)

        # Adaptive decode length: on fast GPUs (>150 tok/s Spec-OFF), bump to 384 tok to smooth Spec-ON bursts
        warm_rate = s.rate({"pcie_frac": d_pcie, "spec_min_p": 1.0}, max_new=128, ids_subset=ids_list[:1])
        if warm_rate > 0:
            base_rate = warm_rate
        decode_max_new = FAST_GPU_MAX_NEW if warm_rate > FAST_GPU_THRESHOLD else MAX_NEW
        report["decode_max_new"] = decode_max_new
        _progress(progress, "loading", 1, 1)

        # 0. Layer split prompt chunks (independent of decode settings)
        pipe = 0
        if long_prompt is not None and split:
            say("  Measuring the prompt chunks of the layer split ...")
            pipe, rep_pipe = measure_pipe(eng, long_prompt, say, cancel_event=cancel_event)
            report.update(rep_pipe)
            if pipe:
                settings["--prefill-pipe"] = str(int(pipe))

        # 1. PCIe share screening under Spec-OFF (--adapt-every 0): ~20x lower jitter
        pcie_hw_best = d_pcie
        by_pcie: dict = {}
        med_p: dict = {}
        if unadapted_hit is not None and unadapted_hit >= 98.5:
            say(f"  Skipping --pcie-frac sweep (unadapted hit rate {unadapted_hit:.1f}% >= 98.5%)")
            report["pcie_skipped"] = f"hit_pct={unadapted_hit:.1f}"
            _progress(progress, "pcie_share", 0, 1)
            _progress(progress, "pcie_share", 1, 1)
        else:
            pcie_grid = sorted(set(PCIE_FRACS) | {d_pcie})
            by_pcie = sweep(s, pcie_grid, {"spec_min_p": 1.0}, "pcie_frac", "PCIe share (Spec-OFF)", say,
                            progress, "pcie_share", rounds=PCIE_SWEEP_ROUNDS, max_new=decode_max_new)
            med_p = {k: statistics.median(v) for k, v in by_pcie.items()}
            raw_best = max(med_p, key=med_p.get)
            pcie_hw_best = raw_best if (raw_best != d_pcie and med_p[raw_best] > med_p[d_pcie] * (1.0 + PCIE_SCREEN_GAIN)) else d_pcie
            report["pcie_sweep"] = {str(k): v for k, v in by_pcie.items()}
            report["pcie_hw_best"] = raw_best

        # 2. Draft floor (--spec-min-p), measured independently of pcie_frac
        chosen_minp = 1.0 if no_spec else d_minp
        by_minp: dict = {}
        if no_spec:
            say("  Skipping --spec-min-p sweep (--no-spec mode)")
            report["min_p_skipped"] = "no_spec"
            _progress(progress, "draft_floor", 0, 1)
            _progress(progress, "draft_floor", 1, 1)
            if pcie_hw_best in med_p:
                base_rate = med_p[pcie_hw_best]
        elif drafting == "dflash2":
            say("  Skipping --spec-min-p sweep (drafting=dflash2; strata_tune spec_min_p is a no-op)")
            report["min_p_skipped"] = "drafting=dflash2"
            _progress(progress, "draft_floor", 0, 1)
            _progress(progress, "draft_floor", 1, 1)
            if pcie_hw_best in med_p:
                base_rate = med_p[pcie_hw_best]
        else:
            minp_grid = sorted(set(SPEC_MIN_PS) | {d_minp})
            by_minp = sweep(s, minp_grid, {"pcie_frac": pcie_hw_best}, "spec_min_p", "draft floor", say,
                            progress, "draft_floor", rounds=SWEEP_ROUNDS, max_new=decode_max_new)
            med_m = {k: statistics.median(v) for k, v in by_minp.items()}
            best_minp = max(med_m, key=med_m.get)
            report["min_p_sweep"] = {str(k): v for k, v in by_minp.items()}
            if best_minp != d_minp:
                paired_gains = [c / d - 1.0 for d, c in zip(by_minp[d_minp], by_minp[best_minp]) if d > 0]
                if len(paired_gains) == SWEEP_ROUNDS and min(paired_gains) > 0.0 and statistics.median(paired_gains) > MIN_GAIN:
                    chosen_minp = best_minp
                    settings["--spec-min-p"] = f"{chosen_minp:.2f}"
                    report["min_p_confirm"] = {"paired_gains": [round(g, 4) for g in paired_gains], "won": True}
                else:
                    won, conf = paired_confirm(
                        s, {"pcie_frac": pcie_hw_best, "spec_min_p": d_minp},
                        {"pcie_frac": pcie_hw_best, "spec_min_p": best_minp},
                        max_new=decode_max_new, rounds=SWEEP_ROUNDS, min_gain=MIN_GAIN,
                    )
                    report["min_p_confirm"] = conf
                    if won:
                        chosen_minp = best_minp
                        settings["--spec-min-p"] = f"{chosen_minp:.2f}"
            base_rate = med_m.get(chosen_minp)

        # 3. Unbundled pcie_frac confirmation under target mode (Spec-ON by default, Spec-OFF with --no-spec)
        chosen_pcie = d_pcie
        if (unadapted_hit is None or unadapted_hit < 98.5) and pcie_hw_best != d_pcie:
            won, conf = paired_confirm(
                s, {"pcie_frac": d_pcie, "spec_min_p": chosen_minp},
                {"pcie_frac": pcie_hw_best, "spec_min_p": chosen_minp},
                max_new=decode_max_new, rounds=SWEEP_ROUNDS, min_gain=MIN_GAIN,
                progress=progress, stage="confirmation",
            )
            report["pcie_confirm" if no_spec else "pcie_spec_confirm"] = conf
            report["confirm"] = {f"{d_pcie}/{chosen_minp}": conf["default"], f"{pcie_hw_best}/{chosen_minp}": conf["cand"]}
            if won:
                chosen_pcie = pcie_hw_best
                settings["--pcie-frac"] = f"{chosen_pcie:.2f}"
                base_rate = statistics.median(conf["cand"])
            else:
                base_rate = statistics.median(conf["default"])
        else:
            _progress(progress, "confirmation", 0, 1)
            _progress(progress, "confirmation", 1, 1)
            report["confirm"] = {}

        report["default"] = {"pcie_frac": d_pcie, "spec_min_p": d_minp, "pool_workers": d_workers}

        # Reuse Start 1 (--adapt-every 0) as a zero-reload screen for high-coverage (85%..97%) adapt=0
        if unadapted_hit is not None and 85.0 <= unadapted_hit < 97.0 and chosen_pcie < 0.90:
            say("  Reusing Start 1 (--adapt-every 0) for 512-tok adapt=0 screen ...")
            tune = {"pcie_frac": chosen_pcie, "spec_min_p": chosen_minp}
            s1_adapt0_vals = [round(s.rate(tune=tune, max_new=TIER_MAX_NEW), 2) for _ in range(RESTART_SAMPLES)]
    finally:
        close(eng)

    # 4. Fewer CPU workers: ONLY on hybrid P+E or multi-socket CPUs (extra_workers non-empty) with real CPU misses
    w_cands = [w for w in dict.fromkeys(extra_workers) if d_workers and 2 <= w < d_workers]
    tune_final = {"pcie_frac": chosen_pcie, "spec_min_p": chosen_minp}
    if d_workers and w_cands and (unadapted_hit is None or unadapted_hit < 95.0) and chosen_pcie < 0.90:
        w_args = apply(base_args, settings)
        by_workers: dict = {}
        total_steps = 1 + len(w_cands)
        _progress(progress, "cpu_workers", 0, total_steps)
        say(f"  Measuring with {d_workers} CPU workers (default, restarts the engine) ...")
        measure_candidate(start_engine, w_args, f"{d_workers} workers", say, report, by_workers, d_workers,
                          ids_list, max_new=decode_max_new, cancel_event=cancel_event, warm_ids=warm_ids,
                          tune=tune_final, samples=RESTART_SAMPLES)
        _progress(progress, "cpu_workers", 1, total_steps)
        a1 = by_workers.get(d_workers)
        best_w = d_workers
        best_med = statistics.median(a1) if a1 else 0.0
        for idx, w in enumerate(w_cands, 2):
            _check_cancel(cancel_event)
            say(f"  Measuring with {w} CPU workers (restarts the engine) ...")
            measure_candidate(start_engine, with_arg(w_args, "--pool-workers", str(w)),
                              f"{w} workers", say, report, by_workers, w, ids_list, max_new=decode_max_new,
                              cancel_event=cancel_event, warm_ids=warm_ids, tune=tune_final, samples=RESTART_SAMPLES)
            _progress(progress, "cpu_workers", idx, total_steps)
            bw = by_workers.get(w)
            if a1 and bw and min(bw) > max(a1) and statistics.median(bw) > best_med * (1.0 + WORKER_MIN_GAIN):
                best_w, best_med = w, statistics.median(bw)
        if best_w != d_workers and a1:
            confirm_key = f"{d_workers}_confirm"
            say(f"  Confirming {best_w} vs {d_workers} CPU workers (ABBA bracket, restarts the engine) ...")
            measure_candidate(start_engine, w_args, f"{d_workers} workers confirm", say, report, by_workers,
                              confirm_key, ids_list, max_new=decode_max_new, cancel_event=cancel_event,
                              warm_ids=warm_ids, tune=tune_final, samples=RESTART_SAMPLES)
            a2 = by_workers.get(confirm_key)
            if a2 and _strict_abba_win(by_workers[best_w], a1, a2, WORKER_MIN_GAIN):
                settings["--pool-workers"] = str(best_w)
                base_rate = best_med
            elif a2:
                base_rate = 0.5 * (statistics.median(a1) + statistics.median(a2))
        elif a1:
            base_rate = statistics.median(a1)
        report["workers"] = {str(k): v for k, v in by_workers.items()}
    else:
        hit_str = f"{unadapted_hit:.1f}%" if unadapted_hit is not None else "unknown"
        reason = "homogeneous single-socket CPU" if not w_cands else f"hit={hit_str},pcie={chosen_pcie:.2f}"
        say(f"  Skipping --pool-workers ({reason}; keeping default={d_workers})")
        report["workers_skipped"] = reason
        _progress(progress, "cpu_workers", 0, 1)
        _progress(progress, "cpu_workers", 1, 1)

    # 5. Coverage-aware adaptive expert tier (ABBA-gated)
    if (unadapted_hit is not None and unadapted_hit >= 97.0) or chosen_pcie >= 0.90:
        hit_str = f"{unadapted_hit:.1f}%" if unadapted_hit is not None else "unknown"
        say(f"  Skipping --adapt sweep (hit={hit_str}, pcie={chosen_pcie:.2f})")
        report["adapt_skipped"] = f"hit={hit_str},pcie={chosen_pcie:.2f}"
        _progress(progress, "expert_tier", 0, 1)
        _progress(progress, "expert_tier", 1, 1)
    else:
        tuned = apply(base_args, settings)
        by_adapt: dict = {}
        high_cov = unadapted_hit is not None and unadapted_hit >= 85.0
        reuse_s1 = high_cov and s1_adapt0_vals is not None and "--pool-workers" not in settings
        total_adapt = 1 if reuse_s1 else 2
        _progress(progress, "expert_tier", 0, total_adapt)
        _check_cancel(cancel_event)
        say("  Measuring the expert tier (the engine default) (restarts the engine) ...")
        measure_candidate(start_engine, tuned, "the expert tier default", say, report, by_adapt, "default",
                          ids_list, max_new=TIER_MAX_NEW, cancel_event=cancel_event, warm_ids=warm_ids,
                          tune=tune_final, samples=RESTART_SAMPLES)
        _progress(progress, "expert_tier", 1, total_adapt)

        a1 = by_adapt.get("default")
        cand_label: str | None = None
        if high_cov:
            cand_label = "0"
            if reuse_s1:
                # Start 1 ran before `default` (a1), so use it only as a zero-reload screen.
                # Only if it clears a1 do we remeasure `--adapt-every 0` after a1 so the bracket is true A1 -> B -> A2.
                if (a1 and min(s1_adapt0_vals) > max(a1)
                        and statistics.median(s1_adapt0_vals) > statistics.median(a1) * (1.0 + MIN_GAIN)):
                    by_adapt["0_screen"] = list(s1_adapt0_vals)
                    _check_cancel(cancel_event)
                    say("  Start 1 adapt=0 cleared default; remeasuring --adapt-every 0 between defaults (restarts the engine) ...")
                    measure_candidate(start_engine, with_arg(tuned, "--adapt-every", "0"),
                                      "the expert tier 0", say, report, by_adapt, "0",
                                      ids_list, max_new=TIER_MAX_NEW, cancel_event=cancel_event, warm_ids=warm_ids,
                                      tune=tune_final, samples=RESTART_SAMPLES)
                else:
                    by_adapt["0"] = list(s1_adapt0_vals)
            else:
                _check_cancel(cancel_event)
                say("  Measuring the expert tier off (--adapt-every 0) (restarts the engine) ...")
                measure_candidate(start_engine, with_arg(tuned, "--adapt-every", "0"),
                                  "the expert tier 0", say, report, by_adapt, "0",
                                  ids_list, max_new=TIER_MAX_NEW, cancel_event=cancel_event, warm_ids=warm_ids,
                                  tune=tune_final, samples=RESTART_SAMPLES)
                _progress(progress, "expert_tier", 2, total_adapt)
        else:
            # Low coverage (<85% or unknown): test 1/160/0.97 first; only fall back to 1/80/0.97 if 160 fails (#267)
            for cand in (("1", "160", "0.97"), ("1", "80", "0.97")):
                _check_cancel(cancel_event)
                key = "/".join(cand)
                c_args = tuned
                for flag, val in zip(ADAPT_FLAGS, cand):
                    c_args = with_arg(c_args, flag, val)
                say(f"  Measuring the expert tier every {cand[0]}, {cand[1]} swaps, decay {cand[2]} (restarts the engine) ...")
                measure_candidate(start_engine, c_args, "the expert tier " + key, say, report, by_adapt, key,
                                  ids_list, max_new=TIER_MAX_NEW, cancel_event=cancel_event, warm_ids=warm_ids,
                                  tune=tune_final, samples=RESTART_SAMPLES)
                if key in by_adapt:
                    cand_label = key
                    break
            _progress(progress, "expert_tier", total_adapt, total_adapt)

        b1 = by_adapt.get(cand_label) if cand_label else None
        if a1 and b1 and min(b1) > max(a1) and statistics.median(b1) > statistics.median(a1) * (1.0 + MIN_GAIN):
            say(f"  Confirming the expert tier {cand_label} vs default (ABBA bracket, restarts the engine) ...")
            measure_candidate(start_engine, tuned, "the expert tier default confirm", say, report, by_adapt,
                              "default_confirm", ids_list, max_new=TIER_MAX_NEW, cancel_event=cancel_event,
                              warm_ids=warm_ids, tune=tune_final, samples=RESTART_SAMPLES)
            a2 = by_adapt.get("default_confirm")
            if a2 and _strict_abba_win(b1, a1, a2, MIN_GAIN):
                if cand_label == "0":
                    settings["--adapt-every"] = "0"
                else:
                    for flag, val in zip(ADAPT_FLAGS, cand_label.split("/")):
                        settings[flag] = val
                base_rate = statistics.median(b1)
            elif a2:
                base_rate = 0.5 * (statistics.median(a1) + statistics.median(a2))
        elif a1:
            base_rate = statistics.median(a1)
        report["adapt"] = by_adapt

    # 6. HIP: shared-expert stream fork (auto-tested on RDNA 2 / gfx10xx #1272; opt-in via --test-sh-stream on gfx11/gfx12)
    tuned = apply(base_args, settings)
    run_sh_stream = hip and (test_sh_stream or not sh_stream_default_skip(gpu_arch))
    if run_sh_stream and fork_is_unsafe(tuned):
        say("  Not measuring the shared expert on its own stream: on Windows with KV streaming (--kv-resident) it made the engine fail on the first "
            f"request on one PC (#3895). To try it anyway, put {SH_STREAM}=1 in the config's env.")
        report["sh_stream_skipped"] = "windows with --kv-resident"
    elif run_sh_stream:
        by_fork: dict = {}
        for v in ("0", "1"):
            _check_cancel(cancel_event)
            say(f"  Measuring the shared expert {'on its own stream' if v == '1' else 'on the main stream'}"
                " (restarts the engine) ...")
            measure_candidate(lambda a, _v=v: start_engine(a, {SH_STREAM: _v}), tuned, f"{SH_STREAM}={v}",
                              say, report, by_fork, v, ids_list, max_new=decode_max_new, cancel_event=cancel_event,
                              warm_ids=warm_ids, tune=tune_final, samples=RESTART_SAMPLES)
        report["sh_stream"] = by_fork
        v0, v1 = by_fork.get("0"), by_fork.get("1")
        if v0 and v1 and min(v1) > max(v0) and statistics.median(v1) > statistics.median(v0) * (1.0 + MIN_GAIN):
            env[SH_STREAM] = "1"
            base_rate = statistics.median(v1)
        elif v0:
            env[SH_STREAM] = "0"
            base_rate = statistics.median(v0)
    elif hip:
        say(f"  Skipping {SH_STREAM} on {gpu_arch} (opt-in via --test-sh-stream on gfx11/gfx12)")
        report["sh_stream_skipped"] = f"{gpu_arch} opt-in (--test-sh-stream)"

    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": env, "report": report}


def first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__


def fork_is_unsafe(args) -> bool:
    """The shared-expert fork (STRATA_SH_STREAM) with KV streaming on Windows: the one combination that has made an engine fail on its first
    request (#3895, an RX 6900 XT). Not measured there; a person can still set the variable."""
    return sys.platform == "win32" and arg_value(args, "--kv-resident") is not None


def restart(start_engine, args, what, say, report):
    """#1337: a later step's engine start that fails is a candidate that loses, not a failed run: what the earlier
    steps measured (and the settings they chose) must survive it."""
    try:
        return start_engine(args)
    except Exception as e:  # noqa: BLE001 - whatever the start raised (RuntimeError, EngineDied, OSError ...)
        why = first_line(e)
        say(f"    the engine did not start for {what}: {why} - this candidate is dropped, the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
        return None


def measure_candidate(start_engine, args, what, say, report, by: dict, key, ids_list, max_new: int | None = None,
                      cancel_event=None, *, warm_ids: list[int] | None = None,
                      tune: dict | None = None, samples: int = RESTART_SAMPLES):
    """One restart-and-measure candidate (#1337): a start that fails and an engine that exits mid-measurement are
    both that candidate losing - `by[key]` gets its `samples` rates, or report["failed_starts"] its reason.
    An operator cancel is not a candidate death: it raises."""
    e = restart(start_engine, args, what, say, report)
    if e is None:
        return
    try:
        s = Session(e, ids_list, cancel_event, warm_ids=warm_ids)
        s.warm_up(1, tune=tune)
        by[key] = [round(s.rate(tune=tune, max_new=max_new), 2) for _ in range(samples)]
        say(f"    {what}: {statistics.median(by[key]):.1f} tok/s ({by[key]})")
    except CalibrationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - the engine died mid-measurement: this candidate loses (#1337)
        why = first_line(exc)
        say(f"    the engine died while measuring {what}: {why} - this candidate is dropped, "
            "the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
    finally:
        close(e)


def close(eng):
    proc = getattr(eng, "proc", None)
    if proc is None:
        return
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        proc.wait(60)
    except Exception:
        proc.kill()


DEFAULTS = {"--pcie-frac": None, "--spec-min-p": "0.5", "--pool-workers": None,   # None: the engine's own choice
            "--adapt-every": None, "--adapt-swaps": None, "--adapt-decay": None, "--prefill-pipe": None}


def apply(args: list[str], settings: dict) -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (setup's --spec-min-p 0.5, the engine's own PCIe share and worker count), so an older calibration's
    values never linger."""
    out = list(args)
    for flag, default in DEFAULTS.items():
        out = with_arg(out, flag, settings.get(flag, default))
    return out


ENV_KEYS = (SH_STREAM,)


def apply_env(env: dict | None, calibrated: dict | None) -> dict:
    """The config's "env" with a calibration's engine variables: the ones it chose are set, the others in ENV_KEYS are
    removed (back to the engine's default), so an older calibration's choice never lingers."""
    out = {k: v for k, v in (env or {}).items() if k not in ENV_KEYS}
    out.update(calibrated or {})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tune Strata's hardware-dependent engine settings on this PC.")
    ap.add_argument("config", help="Path to strata-*.json config")
    ap.add_argument("--no-spec", action="store_true",
                    help="Calibrate for speculation-off workloads (skips --spec-min-p and confirms --pcie-frac under Spec-OFF)")
    ap.add_argument("--test-sh-stream", action="store_true",
                    help="Also benchmark STRATA_SH_STREAM=1 on RDNA 3/4 HIP (gfx11xx/gfx12xx; already auto-tested on RDNA 2)")
    cli = ap.parse_args()
    res = run(json.loads(Path(cli.config).read_text(encoding="utf-8-sig")),
              no_spec=cli.no_spec, test_sh_stream=cli.test_sh_stream)
    print(json.dumps(res, indent=1))
