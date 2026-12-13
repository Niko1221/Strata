"""Where a model file comes from when two sources hold the same pinned bytes: the "Download source" setting and the Automatic choice.

Setting (owner 2026-12-04: only files pinned identical by SHA-256 may come from either host, and the choice is the person's):

* ``auto`` (the default): at the start of a download of a file that both Hugging Face and ModelScope hold (Qwen4 Strata packs, Unsloth's GGUFs and the Qwen4
  draft layer: the files Strata pins by SHA-256, so a copy from either is checked against the same hash) the two are measured for a few seconds
  and the faster one is used, wherever the PC is (Hugging Face from the US or Spain, ModelScope where it measures faster); the other is the
  fallback, and a download that crawls or breaks switches to it.  Never silent: the choice and its reason are said.
* ``huggingface`` / ``modelscope``: that source (ModelScope keeps Hugging Face as its fallback after an error; Hugging Face has none).

Where it is kept: ``download-source.json`` beside the user's settings.json (setup.source_home(): the app's data folder, or %APPDATA%/Strata, ~/.config/strata; never the Control folder, which an update replaces) (``{"download_source": "auto"}``); the app's settings screen and
``setup.py --set-source`` write it.  Order of precedence: ``--source`` / ``STRATA_SOURCE`` of this run, then the saved setting, then ``auto``.

Nothing here touches the network by itself except ``measure``, which is given the opener (setup's ``_urlopen``: the acquisition rule applies).
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

CHOICES = ("auto", "huggingface", "modelscope")
FILE_NAME = "download-source.json"
KEY = "download_source"

PROBE_CONNS = 4                 # ranges read side by side (a cold range on Hugging Face's CDN is slow on one connection and fast on several)
PROBE_BYTES = 8 << 20           # bytes asked of each
PROBE_CAP_S = 5.0               # seconds a measurement of one source may take at most
MS_WINS_BY = 1.5                # ModelScope is chosen when it is this many times faster than Hugging Face (Hugging Face stays the default on a tie)
MIN_RATE = 256 << 10            # bytes/s: a source below this has not answered usefully


def settings_path(home: "str | os.PathLike[str]") -> Path:
    return Path(home) / FILE_NAME


def saved(home: "str | os.PathLike[str] | None") -> str | None:
    """The saved choice, or None (nothing saved, unreadable, or not one of CHOICES)."""
    if not home:
        return None
    try:
        value = str(json.loads(settings_path(home).read_text(encoding="utf-8")).get(KEY, "")).strip().lower()
    except (OSError, ValueError, AttributeError):
        return None
    return value if value in CHOICES else None


def save(home: "str | os.PathLike[str]", value: str) -> Path:
    """Write the choice (atomically); ValueError for a word that is not one of CHOICES."""
    word = str(value).strip().lower()
    word = {"ms": "modelscope", "hf": "huggingface"}.get(word, word)
    if word not in CHOICES:
        raise ValueError(f"download source must be one of {', '.join(CHOICES)}, not {value!r}")
    path = settings_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({KEY: word}), encoding="utf-8")
    os.replace(tmp, path)
    return path


def effective(asked: str | None, home: "str | os.PathLike[str] | None") -> tuple[str, str]:
    """(choice, where it came from): this run's word (``--source`` / STRATA_SOURCE) first, then the saved setting, then ``auto``."""
    word = (asked or "").strip().lower()
    word = {"ms": "modelscope", "hf": "huggingface"}.get(word, word)
    if word in CHOICES and word != "auto":
        return word, "this run's --source"
    if word == "auto":                                  # an explicit "auto" is a choice too: it beats a saved one
        return "auto", "this run's --source"
    kept = saved(home)
    if kept:
        return kept, "the Download source setting"
    return "auto", "the default"


def measure(url: str, size: int | None, opener: Callable, *, conns: int = PROBE_CONNS, per: int = PROBE_BYTES, cap: float = PROBE_CAP_S,
            clock: Callable[[], float] = time.monotonic, timeout: float = 12.0) -> float | None:
    """Bytes per second the source gives for `url`: `conns` ranges of `per` bytes read side by side from places spread over the file (not its
    start: that is what everybody reads and what a CDN has warm), stopped after `cap` seconds.  None when nothing came (no answer, an error,
    no ranges).  `opener(request, timeout=...)` is setup's ``_urlopen``."""
    if size and size <= per * conns * 2:              # a tokenizer can be the only file missing: never probe beyond its end
        conns, per = 1, min(size, per)
    offsets = [(size - per) * (i + 1) // (conns + 1) for i in range(conns)] if size else [(256 << 20) * (i + 1) for i in range(conns)]
    got = [0] * conns
    first = [None] * conns                                # (time, bytes) of the first block of each connection: the wait for it is the host's latency, not its speed
    last = [None] * conns                                 # (time, bytes) of the latest block
    stop = threading.Event()
    t0 = clock()

    def one(i: int):
        req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": f"bytes={offsets[i]}-{offsets[i] + per - 1}"})
        try:
            with opener(req, timeout=timeout) as r:
                if getattr(r, "status", 206) != 206:
                    return                                # no range support: nothing to learn about speed from this answer
                while not stop.is_set():
                    block = r.read(256 << 10)
                    if not block:
                        return
                    got[i] += len(block)
                    now = clock()
                    if first[i] is None:
                        first[i] = (now, got[i])
                    last[i] = (now, got[i])
        except Exception:                                 # noqa: BLE001 - a source that fails is a source that did not answer
            return

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(conns)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads) and clock() - t0 < cap:
        time.sleep(0.02)
    stop.set()
    elapsed = max(clock() - t0, 1e-3)
    total = sum(got)
    if total <= 0:
        return None
    # The pace each connection kept once its first block was there (a TLS handshake and a cold range's first byte cost 0.1-3 s on a host that then
    # runs at 100 MB/s: counting them would rate a fast host by its latency), added up over the connections.  A connection too short to time
    # counts as its bytes over the whole measurement.
    rate = 0.0
    for i in range(conns):
        if got[i] <= 0:
            continue
        if first[i] and last[i] and last[i][0] - first[i][0] >= 0.03 and last[i][1] > first[i][1]:
            rate += (last[i][1] - first[i][1]) / (last[i][0] - first[i][0])
        else:
            rate += got[i] / elapsed
    return rate


def choose(hf_rate: float | None, ms_rate: float | None) -> tuple[str, str]:
    """("huggingface" | "modelscope", the sentence that says why): ModelScope when it is MS_WINS_BY times faster than Hugging Face or Hugging Face did not
    answer; Hugging Face otherwise (the default, also when neither answered)."""
    def mb(x):
        return f"{x / 1e6:.1f} MB/s"
    if hf_rate is None or hf_rate < MIN_RATE:
        if ms_rate is not None and ms_rate >= MIN_RATE:
            return "modelscope", f"ModelScope {mb(ms_rate)}; Hugging Face " + ("did not answer" if hf_rate is None else f"only {mb(hf_rate)}")
        return "huggingface", "neither source answered the speed test; Hugging Face is the default"
    if ms_rate is None or ms_rate < MIN_RATE:
        return "huggingface", f"Hugging Face {mb(hf_rate)}; ModelScope " + ("did not answer" if ms_rate is None else f"only {mb(ms_rate)}")
    if ms_rate >= MS_WINS_BY * hf_rate:
        return "modelscope", f"ModelScope {mb(ms_rate)} vs Hugging Face {mb(hf_rate)}"
    return "huggingface", f"Hugging Face {mb(hf_rate)} vs ModelScope {mb(ms_rate)}: no clear gain from ModelScope"
