"""The status panel on the right of the app, drawn from plain data (so it is tested without a terminal):

    state       Not loaded / Loading (stage, %) / Ready / Reading the prompt / Thinking / Answering / Stopped / Failed
    uptime      of the endpoint and of the app
    speed       the live decode tok/s with a sparkline of the last minute, the last request's prompt and decode speeds
    work        prompt progress while a prompt is read, tokens generated against the limit, requests running and queued
    hardware    every card's memory, load, temperature and power; RAM; processor load
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from rich.table import Table
from rich.text import Text

SPARK = "▁▂▃▄▅▆▇█"
BLOCKS = "█"


def fmt_dur(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return (f"{d}d " if d else "") + (f"{h:02d}:{m:02d}:{s:02d}" if (h or d) else f"{m:02d}:{s:02d}")


def sparkline(values, width: int = 24) -> str:
    vals = [float(v) for v in values if v is not None][-width:]
    if not vals:
        return " " * width
    top = max(vals) or 1.0
    out = "".join(SPARK[min(len(SPARK) - 1, int(v / top * (len(SPARK) - 1) + 0.5))] for v in vals)
    return out.rjust(width)


def bar(frac: float | None, width: int = 16) -> str:
    if frac is None:
        return "·" * width
    frac = max(0.0, min(1.0, float(frac)))
    full = int(frac * width)
    part = " ▏▎▍▌▋▊▉"[int((frac * width - full) * 8)] if full < width else ""
    return (BLOCKS * full + part).ljust(width, "·")[:width]


@dataclass
class PanelData:
    state: str = "idle"                  # none | loading | ready | busy | stopped | failed | starting
    model: str | None = None
    summary: str = ""
    server_started: float | None = None
    app_started: float = field(default_factory=time.time)
    load_share: float = 0.0
    load_words: str = ""
    load_elapsed: float | None = None
    phase: str | None = None             # reading the prompt | thinking | answering | ...
    prompt_read: int | None = None
    prompt_total: int | None = None
    generated: int | None = None
    max_tokens: int | None = None
    tok_s: float | None = None
    tok_s_mean: float | None = None
    rate_history: list = field(default_factory=list)
    last_prefill: float | None = None
    last_decode: float | None = None
    last_ttft: float | None = None
    last_tokens: int | None = None
    drafts: tuple | None = None          # (offered, accepted)
    running: int = 0
    queued: int = 0
    requests_total: int = 0
    tokens_total: int = 0
    gpus: list = field(default_factory=list)     # dicts: name, used, total, busy, temp, power, role
    ram_used: float | None = None
    ram_total: float | None = None
    cpu_pct: float | None = None
    error: str | None = None
    endpoint: str | None = None


STATE_WORDS = {"none": ("● NOT LOADED", "dim"), "starting": ("◐ STARTING", "yellow"), "loading": ("◐ LOADING", "yellow"),
               "ready": ("● READY", "green"), "busy": ("◉ WORKING", "cyan"), "stopped": ("○ STOPPED", "dim"), "failed": ("✖ FAILED", "red")}


def render(d: PanelData, width: int = 40) -> Table:
    t = Table.grid(padding=(0, 1), expand=True)
    t.add_column(style="bold", no_wrap=True, width=9)
    t.add_column(ratio=1, overflow="fold")
    words, style = STATE_WORDS.get(d.state, (d.state.upper(), "white"))
    state = Text(words, style=f"bold {style}")
    if d.state == "busy" and d.phase:
        state.append(f"  {d.phase}", style=style)
    if d.state == "loading" and d.load_words:
        state.append(f"  {d.load_share:.0%}", style=style)
    t.add_row("State", state)
    if d.model:
        t.add_row("Model", Text(d.model, style="bold"))
    if d.endpoint:
        t.add_row("Endpoint", Text(d.endpoint, style="underline"))
    now = time.time()
    t.add_row("Uptime", Text(f"server {fmt_dur(now - d.server_started) if d.server_started else '-'}   app {fmt_dur(now - d.app_started)}"))
    if d.state == "loading":
        t.add_row("Loading", Text(f"{bar(d.load_share, max(8, width - 16))} {d.load_share:4.0%}"))
        t.add_row("", Text(f"{d.load_words} ({fmt_dur(d.load_elapsed)})", style="italic"))
    speed = Text()
    if d.tok_s is not None and d.state == "busy":
        speed.append(f"{d.tok_s:7.1f} tok/s ", style="bold green")
    elif d.last_decode is not None:
        speed.append(f"{d.last_decode:7.1f} tok/s ", style="green")
    else:
        speed.append("      - tok/s ", style="dim")
    speed.append(sparkline(d.rate_history, max(8, width - 26)), style="green")
    t.add_row("Decode", speed)
    if d.last_prefill is not None or d.last_ttft is not None:
        pre = Text()
        if d.last_prefill is not None:
            pre.append(f"{d.last_prefill:7.0f} tok/s", style="cyan")
        if d.last_ttft is not None:
            pre.append(f"  first token {d.last_ttft:.2f} s", style="dim")
        t.add_row("Prompt", pre)
    if d.state == "busy" and d.prompt_total and d.prompt_read is not None and d.phase and "prompt" in d.phase:
        frac = d.prompt_read / max(1, d.prompt_total)
        t.add_row("Reading", Text(f"{bar(frac, max(8, width - 26))} {d.prompt_read:,}/{d.prompt_total:,}"))
    if d.state == "busy" and d.generated is not None:
        lim = f"/{d.max_tokens:,}" if d.max_tokens else ""
        t.add_row("Tokens", Text(f"{d.generated:,}{lim}" + (f"   mean {d.tok_s_mean:.1f} tok/s" if d.tok_s_mean else "")))
    if d.drafts and d.drafts[0]:
        t.add_row("Drafts", Text(f"{d.drafts[1]}/{d.drafts[0]} accepted ({d.drafts[1] / max(1, d.drafts[0]):.0%})", style="dim"))
    t.add_row("Requests", Text(f"{d.running} run · {d.queued} queued · {d.requests_total} done · {d.tokens_total:,} tok"))
    for g in d.gpus:
        total = g.get("total") or 0
        used = g.get("used")
        frac = (used / total) if (used is not None and total) else None
        line = Text(f"{bar(frac, 7)} ")
        line.append(f"{(used or 0) / 2**30:4.1f}/{total / 2**30:.0f}G", style="bold" if frac and frac > 0.9 else "")
        if g.get("busy") is not None:
            line.append(f" {g['busy']:3.0f}%", style="cyan")
        if g.get("temp") is not None:
            line.append(f" {g['temp']:2.0f}°", style="red" if g["temp"] >= 90 else "")
        if g.get("power") is not None:
            line.append(f" {g['power']:3.0f}W", style="dim")
        t.add_row(g.get("label", "GPU"), line)
    if d.ram_total:
        frac = (d.ram_used or 0) / d.ram_total
        line = Text(f"{bar(frac, 7)} {(d.ram_used or 0) / 2**30:4.1f}/{d.ram_total / 2**30:.0f}G")
        if d.cpu_pct is not None:
            line.append(f"  CPU {d.cpu_pct:3.0f}%", style="cyan")
        t.add_row("RAM", line)
    if d.error:
        t.add_row("Problem", Text(d.error, style="bold red"))
    return t


def panel_from(metrics: dict | None, status: dict | None, health: dict | None, previous: PanelData | None = None) -> PanelData:
    """Fill the server's half of the panel from /metrics, /status and /health."""
    d = previous or PanelData()
    if health:
        d.state = "ready"
    live = (metrics or {}).get("live") or {}
    st = status or {}
    busy = bool(st.get("busy")) or live.get("state") in ("reading", "generating")
    if health and busy:
        d.state = "busy"
    d.phase = st.get("phase") or live.get("phase")
    d.prompt_read, d.prompt_total = live.get("prompt_read"), live.get("prompt_total") or live.get("prompt_tokens")
    if live.get("state") == "generating" and d.prompt_total:
        d.prompt_read = d.prompt_total
    d.generated = st.get("generated") if st.get("generated") is not None else live.get("generated")
    d.max_tokens = st.get("max_tokens") or live.get("max_tokens")
    d.tok_s = live.get("tok_s") if live.get("tok_s") is not None else st.get("tokens_per_s")
    d.tok_s_mean = live.get("tok_s_mean") or st.get("tokens_per_s_mean")
    d.queued = int(st.get("queued") or live.get("queued") or 0)
    d.running = int(live.get("running") or (1 if busy else 0))
    reqs = (metrics or {}).get("requests") or []
    if reqs:
        r = reqs[0]
        d.last_decode = r.get("decode_tok_s")
        read = r.get("prompt_read") or max(0, int(r.get("prompt_tokens") or 0) - int(r.get("reused") or 0))
        d.last_prefill = (read / (r["prompt_ms"] / 1000.0)) if r.get("prompt_ms") and read else None
        d.last_ttft = r.get("first_engine_token_s")
        d.last_tokens = r.get("output_tokens")
        if r.get("drafts_offered"):
            d.drafts = (int(r.get("drafts_offered") or 0), int(r.get("drafts_accepted") or 0))
    totals = (metrics or {}).get("totals") or {}
    d.requests_total = int(totals.get("requests") or 0)
    d.tokens_total = int(totals.get("output_tokens") or 0)
    rate = d.tok_s if (busy and d.tok_s) else 0.0
    d.rate_history = (d.rate_history + [rate])[-120:]
    return d
