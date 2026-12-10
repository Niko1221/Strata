"""serve/savings.py - what the tokens Strata served would have cost on the model's own developer API (opt-in).

Every finished request adds its tokens to the running model's count: the prompt it read new, the prompt it reused from
its own cache (an API bills that as cached input, far cheaper) and what it wrote.  The count is kept per model (per run
config) in token-savings.json beside the config, so it adds up across starts; "this start" is the server's own.  The
server keeps it only while the run config says "savings": true; STRATA_SAVINGS_PATH names the file ("off" keeps none,
the count lives only until the stop).

The prices are the model's own API's (the developer's, not a reseller's), per 1M tokens, as published on the dates the
table names.  A model without a published price is counted in tokens only.  Electricity is not counted.  The file is
the editing surface: "prices" (by model name) overrides a built-in price and every total is counted again with it -
the file keeps tokens, not dollars.

The "usage" part of the file reads the same requests by day: per local date, each model's tokens.  Strata records no
client identity, so usage is per model, not per client.  USAGE_DAYS days are kept; usage_reset() clears only it.

GET /api/savings reports the count, /metrics carries its summary, GET /api/usage the daily buckets.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

FILE = "token-savings.json"
USAGE_DAYS = 400                                       # Token usage: the daily buckets kept (older ones are dropped)
USAGE_KEYS_PER_DAY = 64                                # a day's distinct model rows; more: the day is not extended
PERIODS = {"today": 1, "7": 7, "30": 30, "all": None}


def ledger_path(config: Path, env=None) -> Path | None:
    """Where the count is kept: beside the run config, or STRATA_SAVINGS_PATH (a file; its folder must be writable, the
    temporary file is written next to it).  "off" (or "none", "0") keeps no file: the count lives only until the stop."""
    v = ((os.environ if env is None else env).get("STRATA_SAVINGS_PATH") or "").strip()
    if v.lower() in ("off", "none", "0"):
        return None
    return Path(v).expanduser() if v else Path(config).parent / FILE


PRICES_AS_OF = "2026-12"
# Per 1M tokens, in US dollars, as each developer publishes them (never a reseller's); the date each was read.
# Only models Strata serves are priced.  A model with no published price (Qwen3.6-35B-A3B: Qwen Cloud publishes no
# cached-input price for it; Ornith-1.5-35B-A3B: Ornith AI publishes no API price at all) is counted in tokens only;
# "prices" in the ledger file can give one.
REFERENCES = [
    # Qwen4-35B-A3B: Alibaba's Qwen Cloud, https://docs.qwencloud.com/models/qwen4-35b-a3b (read 2026-12-07; the
    # international tier — the www.qwencloud.com marketplace page lists the same prices).
    # Flat: no peak hours; implicit and explicit cache reads both 0.003
    {"match": r"qwen4[-_.]?35b[-_.]?a3b", "api": "Qwen Cloud", "input": 0.06, "cached": 0.003, "output": 0.36},
    # Qwen3.8-Flash-Next: served on Qwen Cloud as qwen3.8-flash,
    # https://www.qwencloud.com/models/qwen3.8-flash (read 2026-12-07).  Flat
    {"match": r"qwen3\.8[-_.]?flash", "api": "Qwen Cloud", "input": 0.15, "cached": 0.016, "output": 0.47},
    # Hy4-flash: Tencent's own (Tencent Cloud TokenHub, USD list prices),
    # https://www.tencentcloud.com/document/product/1300/78937 (read 2026-12-07; the page's temporary 50% Hy4
    # discount, to 2026-12-31, is not counted).  Flat: no peak hours
    {"match": r"(?:^|[/_.-])hy[-_.]?4[-_.]?flash", "api": "Tencent", "input": 0.07, "cached": 0.003, "output": 0.281},
    # Inkling-2-Mini: Thinking Machines Lab's Tinker service rates
    # (https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/, read 2026-12-07) - the only
    # developer-official per-token prices published for this model (a training/sampling service, not a chat API).
    # Flat.  (ISTA-DASLab is a quant pack provider and publishes no API price)
    {"match": r"inkling[-_.]?2[-_.]?mini", "api": "Thinking Machines", "input": 0.15, "cached": 0.015, "output": 0.50},
]


def reference(model: str | None) -> dict | None:
    for r in REFERENCES:
        if re.search(r["match"], str(model or ""), re.I):
            return {k: v for k, v in r.items() if k != "match"}
    return None


PRICE_KEYS = ("input", "cached", "output")


def check_price(model: str, p: dict) -> dict:
    """A price set for `model` in the ledger file: three numbers of dollars per 1M tokens, checked."""
    if not isinstance(p, dict):
        raise ValueError("a price is input, cached and output, in dollars per 1M tokens")
    out = {}
    for k in PRICE_KEYS:
        v = p.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000:
            raise ValueError(f"{k}: a number of dollars per 1M tokens, from 0 to 1000")
        out[k] = float(v)
    if p.get("api") is not None:
        out["api"] = str(p["api"]).strip()[:40]
    return out


def zero() -> dict:
    return {"input": 0, "cached": 0, "output": 0, "requests": 0}


def cost(tokens: dict, ref: dict | None) -> float | None:
    """The API's charge for these tokens, in dollars (None: no known price)."""
    if ref is None:
        return None
    return (tokens.get("input", 0) * ref["input"] + tokens.get("cached", 0) * ref["cached"]
            + tokens.get("output", 0) * ref["output"]) / 1e6


def token_counts(counts) -> dict:
    """The four counts of a model's entry, whatever the file holds (a hand-edited file may miss one)."""
    c = counts if isinstance(counts, dict) else {}
    return {k: int(c.get(k) or 0) for k in ("input", "cached", "output", "requests")}


def local_day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def day_before(day: str, n: int) -> str:
    """The local date n days before `day` (noon, so a daylight-saving change never skips or repeats a date)."""
    t = time.mktime(time.strptime(day + " 12", "%Y-%m-%d %H")) - n * 86400
    return local_day(t)


def zero_usage() -> dict:
    return {"read": 0, "cached": 0, "written": 0, "requests": 0}


def add_usage(into: dict, row) -> None:
    into["read"] += int(row[0])
    into["cached"] += int(row[1])
    into["written"] += int(row[2])
    into["requests"] += int(row[3])


class Ledger:
    """The running model's count (`key`: its config's file name) and the others' from the file; one lock for both."""

    def __init__(self, path: Path | None, key: str, model: str):
        self.path = Path(path) if path else None
        self.key, self.model = key, model
        self.lock = threading.Lock()
        self.save_failed = False                      # (one log line for a file that cannot be written, not one per request)
        self.started = time.time()
        self.start = zero()
        self.doc = {"since": time.time(), "models": {}}
        if self.path is not None:
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("models"), dict):
                    self.doc = d
            except (OSError, ValueError):
                pass
        me = self.doc["models"].setdefault(key, {"since": time.time(), "tokens": zero()})
        me.update(model=model)
        me["tokens"] = token_counts(me.get("tokens"))
        if not isinstance(self.doc.get("prices"), dict):
            self.doc["prices"] = {}
        u = self.doc.get("usage")
        if not isinstance(u, dict) or not isinstance(u.get("days"), dict):
            self.doc["usage"] = {"since": time.time(), "days": {}}
        else:                                          # (a hand-edited file: only well-formed rows are kept)
            u["days"] = {d: {k: [int(x) for x in r] for k, r in b.items()
                             if isinstance(r, list) and len(r) == 4 and all(type(x) is int and x >= 0 for x in r)}
                         for d, b in u["days"].items() if isinstance(b, dict) and re.fullmatch(r"\d{4}-\d\d-\d\d", d)}

    def price(self, model: str | None) -> dict | None:
        """The model's prices: the ledger file's "prices", else the built-in ones; None: none known."""
        base = reference(model)
        own = self.doc.get("prices", {}).get(model or "")
        if not own:
            return base
        return {"api": (base or {}).get("api") or "your prices", **own, "custom": True}

    @property
    def ref(self) -> dict | None:
        return self.price(self.model)

    def set_price(self, model: str, p: dict | None):
        """The ledger file's "prices": the model's own prices (None: back to the built-in ones); every total follows."""
        model = str(model or "").strip()
        if not model or len(model) > 200:
            raise ValueError("which model's prices?")
        with self.lock:
            if p is None:
                self.doc["prices"].pop(model, None)
            else:
                self.doc["prices"][model] = check_price(model, p)
            self._save()

    def price_list(self) -> list:
        """Every model counted here (and the running one) with its prices and the built-in ones."""
        seen = []
        for m in [self.model] + [x.get("model") for x in self.doc["models"].values()] + list(self.doc["prices"]):
            if m and m not in seen:
                seen.append(m)
        out = []
        for m in seen:
            p, base = self.price(m), reference(m)
            out.append({"model": m, "api": (p or base or {}).get("api"), "custom": bool(p and p.get("custom")),
                        "running": m == self.model, "default": base,
                        **({k: p.get(k) for k in PRICE_KEYS} if p else {k: None for k in PRICE_KEYS})})
        return out

    def add(self, prompt_tokens: int, reused: int, output: int, now: float | None = None):
        """One finished request: `prompt_tokens` in all, `reused` of them from the conversation cache, `output` written."""
        now = time.time() if now is None else now
        reused = max(0, min(int(reused or 0), int(prompt_tokens or 0)))
        fresh = max(0, int(prompt_tokens or 0) - reused)
        with self.lock:
            for c in (self.doc["models"][self.key]["tokens"], self.start):
                c["input"] += fresh
                c["cached"] += reused
                c["output"] += int(output or 0)
                c["requests"] += 1
            self._count_usage(now, fresh + reused, reused, int(output or 0))
            self._save()

    # ------------------------------------------------------------------ Token usage (GET /api/usage)
    def _count_usage(self, now: float, read: int, cached: int, written: int):
        """Under the lock: the request into its local date's bucket, keyed by the model's name."""
        days = self.doc["usage"]["days"]
        day = local_day(now)
        if day not in days:
            days[day] = {}
            oldest = day_before(day, USAGE_DAYS - 1)
            for d in [d for d in days if d < oldest]:
                del days[d]
        bucket = days[day]
        if self.model not in bucket and len(bucket) >= USAGE_KEYS_PER_DAY:
            return                                   # (a day with too many models already: the savings still count)
        row = bucket.setdefault(self.model, [0, 0, 0, 0])
        row[0] += read
        row[1] += cached
        row[2] += written
        row[3] += 1

    def usage(self, period: str = "today", now: float | None = None) -> dict:
        """GET /api/usage: the period's totals (read: every prompt token, cached: those reused from the cache,
        written: the answers'), the chart's bars (per day or month, read + written) and the rows by model."""
        period = period if period in PERIODS else "today"
        now = time.time() if now is None else now
        today = local_day(now)
        with self.lock:
            u = self.doc["usage"]
            days = {d: dict(b) for d, b in u["days"].items()}
            since = u.get("since")
        if days:                                       # (a day counted before "since": a clock moved back)
            since = min(since or now, time.mktime(time.strptime(min(days), "%Y-%m-%d")))
        n = PERIODS[period]
        first = day_before(today, n - 1) if n else min(days, default=today)
        picked = {d: b for d, b in days.items() if first <= d <= today}
        totals, by_model = zero_usage(), {}
        for b in picked.values():
            for model, row in b.items():
                add_usage(totals, row)
                r = by_model.setdefault(model, {"model": model, **zero_usage()})
                add_usage(r, row)
        # the bars: the last 7 days for "today" and "7", 30 for "30"; "all" by day up to 31 days, else by month
        span = 7 if period in ("today", "7") else 30 if period == "30" else None
        if span is None:
            start = min(min(days, default=today), today)
            count = 1
            while count <= 31 and day_before(today, count) >= start:
                count += 1
            span = max(count, 7) if count <= 31 else None
        bars = []
        if span is not None:
            for i in range(span - 1, -1, -1):
                d = day_before(today, i)
                bars.append({"key": d, "tokens": sum(int(r[0]) + int(r[2]) for r in days.get(d, {}).values())})
            unit = "day"
        else:
            months = sorted({d[:7] for d in days} | {today[:7]})
            for m in months:
                month_tokens = 0
                for d, b in days.items():
                    if d.startswith(m):
                        month_tokens += sum(int(r[0]) + int(r[2]) for r in b.values())
                bars.append({"key": m, "tokens": month_tokens})
            unit = "month"
        rows = sorted(by_model.values(), key=lambda r: -(r["read"] + r["written"]))
        return {"period": period, "today": today, "since": since, "first_day": min(days, default=None),
                "totals": totals, "chart": {"unit": unit, "bars": bars}, "rows": rows, "running": self.model}

    def usage_reset(self):
        """The usage buckets' own "start over from 0" (the savings and prices stay)."""
        with self.lock:
            self.doc["usage"] = {"since": time.time(), "days": {}}
            self._save()

    def _save(self):
        if self.path is None:
            return
        try:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.doc, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            self.save_failed = False
        except OSError as e:
            if not self.save_failed:
                print(f"[strata] could not save the token-savings ledger ({self.path.name}): {e}; the count is kept "
                      "in memory (STRATA_SAVINGS_PATH names another file, 'off' keeps none)", flush=True)
            self.save_failed = True

    def summary(self) -> dict:
        """The one-line summary (GET /metrics): the total saved and this start's."""
        with self.lock:
            total = sum(cost(m.get("tokens") or {}, self.price(m.get("model"))) or 0.0
                        for m in self.doc["models"].values())
            priced = any(self.price(m.get("model")) for m in self.doc["models"].values())
            return {"usd": round(total, 6), "start_usd": round(cost(self.start, self.ref) or 0.0, 6), "priced": priced}

    def report(self) -> dict:
        """The breakdown (GET /api/savings): every model's tokens and dollars, this start's, and the prices."""
        with self.lock:
            models, total, refs = [], 0.0, {}
            for key, m in self.doc["models"].items():
                ref = self.price(m.get("model"))
                usd = cost(token_counts(m.get("tokens")), ref)
                total += usd or 0.0
                if ref is not None:
                    refs[m.get("model")] = ref
                models.append({"key": key, "model": m.get("model"), "since": m.get("since"),
                               "running": key == self.key, "tokens": token_counts(m.get("tokens")),
                               "usd": None if usd is None else round(usd, 6)})
            models.sort(key=lambda x: (not x["running"], -(x["usd"] or 0)))
            me = self.ref
            start = cost(self.start, me)
            return {"usd": round(total, 6), "since": self.doc.get("since"), "prices_as_of": PRICES_AS_OF,
                    "start": {"model": self.model, "started": self.started, "tokens": dict(self.start),
                              "usd": None if start is None else round(start, 6)},
                    "models": models,
                    "prices": [{"model": k, **v} for k, v in refs.items()] or
                              ([{"model": self.model, **me}] if me else []),
                    "price_list": self.price_list()}

    def reset(self):
        """Start over from $0: every model's count (this start's too); the prices and the usage stay."""
        with self.lock:
            self.doc = {"since": time.time(), "prices": self.doc.get("prices", {}),   # (the file's prices stay)
                        "usage": self.doc["usage"],                                    # (and the usage: its own reset)
                        "models": {self.key: {"since": time.time(), "tokens": zero(), "model": self.model}}}
            self.start = zero()
            self.started = time.time()
            self._save()