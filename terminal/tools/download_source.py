"""Where a model file comes from when two sources hold the same pinned bytes: the "Download source" setting and the Automatic choice.

Setting (owner 2026-12-04: only files pinned identical by SHA-256 may come from either host, and the choice is the person's):

* ``auto`` (the default): at the start of a download of a file that both Hugging Face and ModelScope hold (Unsloth's Qwen4 GGUFs and the Qwen4
  draft layer: the files Strata pins by SHA-256, so a copy from either is checked against the same hash) the two are measured for a few seconds
  and the faster one is used, wherever the PC is (Hugging Face from the US or Spain, ModelScope where it measures faster); the other is the
  fallback, and a download that crawls or breaks switches to it.  Never silent: the choice and its reason are said.
* ``huggingface`` / ``modelscope``: that source (ModelScope keeps Hugging Face as its fallback after an error; Hugging Face has none).

Strata's own Qwen4-35B-A3B repo (the ``.strata`` tiers, PLE tables, draft layer, Vision, Loop, tokenizer files; W1-12, 0.2.31) is held by THREE hosts: Hugging Face and ModelScope's two
sites (www.modelscope.ai, www.modelscope.cn).  data/qwen4-sources.json tags each with its ``site``; ``arrange`` / ``rank`` / ``switch_below`` below order them by the setting:
huggingface = Hugging Face, then ModelScope; modelscope = the faster ModelScope site (measured), then Hugging Face; auto = all three measured at download time (16 ranged reads each, 1 MiB
warm-up, 4 s cap, once per run), the fastest first, Hugging Face keeps first place unless another host is 1.25 times faster.  A host whose first byte takes longer than the cap counts as
"did not answer" (ModelScope's .ai answers a cold range after 12-18 s from most places): it stays in the list as a fallback, last.  Measured 2026-12-13 from five places (the owner PC and four rented
boxes, see phaseA-tests/notes-ms0231.md): Hugging Face is the fastest almost everywhere; on a box in mainland China www.modelscope.cn gave 110 MB/s against Hugging Face's 18.

Where it is kept: ``download-source.json`` beside the user's settings.json (setup.source_home(): the app's data folder, or %APPDATA%/Strata, ~/.config/strata; never the Control folder, which an update replaces) (``{"download_source": "auto"}``); the app's settings screen and
``setup.py --set-source`` write it.  Order of precedence: ``--source`` / ``STRATA_SOURCE`` of this run, then the saved setting, then ``auto``.

Nothing here touches the network by itself except ``measure``, which is given the opener (setup's ``_urlopen``: the acquisition rule applies).
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import os
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

CHOICES = ("auto", "huggingface", "modelscope", "hf-mirror")
FILE_NAME = "download-source.json"
KEY = "download_source"
HF_MIRROR_DEFAULT = "https://hf-mirror.com"

UPDATE_CHOICES = ("auto", "official", "mirror", "custom")
KEY_UPDATE_SOURCE = "update_source"
KEY_UPDATE_FEED_URL = "update_feed_url"
KEY_UPDATE_MIRROR_BASE = "update_mirror_base"
ENV_UPDATE_FEED = "STRATA_UPDATE_FEED"
ENV_UPDATE_MIRROR = "STRATA_UPDATE_MIRROR"
ENV_UPDATE_SOURCE = "STRATA_UPDATE_SOURCE"

_ALIASES = {"ms": "modelscope", "hf": "huggingface", "hf_mirror": "hf-mirror", "hfmirror": "hf-mirror"}

PROBE_CONNS = 4                 # ranges read side by side (a cold range on Hugging Face's CDN is slow on one connection and fast on several)
PROBE_BYTES = 8 << 20           # bytes asked of each
PROBE_CAP_S = 5.0               # seconds a measurement of one source may take at most
MS_WINS_BY = 1.5                # ModelScope is chosen when it is this many times faster than Hugging Face (Hugging Face stays the default on a tie)
MIN_RATE = 256 << 10            # bytes/s: a source below this has not answered usefully
WARM_BYTES = 1 << 20            # bytes each connection reads before its pace is timed: TCP slow start and a cold range's first seconds are not the host's speed
AUTO_WINS_BY = 1.25             # three hosts (Qwen4 .strata): the first host (Hugging Face) keeps first place unless another is this many times faster
SWITCH_FRACTION = 0.3           # the first host is left mid-download when its pace falls under this fraction of the next host's measured pace (the 16-connection measurement reads about twice what a download gets, so 0.3 of it is about 0.7 of what the other host would give) ...
SWITCH_FLOOR = 1 << 20          # ... but never under 1 MiB/s, and only toward a host that was measured at least ...
SWITCH_WORTH = 2 << 20          # ... this fast
SWITCH_CAP = 10 << 20           # a download that keeps 10 MB/s is not leaving, whatever the other host measured


def settings_path(home: "str | os.PathLike[str]") -> Path:
    return Path(home) / FILE_NAME


def read_config(home: "str | os.PathLike[str] | None") -> dict:
    """Read `download-source.json` as a dict, or {} when absent/unreadable/corrupt."""
    if not home:
        return {}
    try:
        raw = json.loads(settings_path(home).read_text(encoding="utf-8"))
        return dict(raw) if isinstance(raw, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _write_config(home: "str | os.PathLike[str]", data: dict) -> Path:
    path = settings_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)
    return path


def saved(home: "str | os.PathLike[str] | None") -> str | None:
    """The saved choice, or None (nothing saved, unreadable, or not one of CHOICES)."""
    if not home:
        return None
    try:
        value = str(read_config(home).get(KEY, "")).strip().lower()
    except (OSError, ValueError, AttributeError):
        return None
    value = _ALIASES.get(value, value)
    return value if value in CHOICES else None


def save(home: "str | os.PathLike[str]", value: str) -> Path:
    """Write the choice (atomically), preserving any update mirror settings; ValueError for a word that is not one of CHOICES."""
    word = str(value).strip().lower()
    word = _ALIASES.get(word, word)
    if word not in CHOICES:
        raise ValueError(f"download source must be one of {', '.join(CHOICES)}, not {value!r}")
    data = read_config(home)
    data[KEY] = word
    return _write_config(home, data)


def effective(asked: str | None, home: "str | os.PathLike[str] | None") -> tuple[str, str]:
    """(choice, where it came from): this run's word (``--source`` / STRATA_SOURCE) first, then the saved setting, then ``auto``."""
    word = (asked or "").strip().lower()
    word = _ALIASES.get(word, word)
    if word in CHOICES and word != "auto":
        return word, "this run's --source"
    if word == "auto":                                  # an explicit "auto" is a choice too: it beats a saved one
        return "auto", "this run's --source"
    kept = saved(home)
    if kept:
        return kept, "the Download source setting"
    return "auto", "the default"


def saved_update(home: "str | os.PathLike[str] | None") -> dict:
    """Persisted update mirror settings from `download-source.json` (accepts both `update_feed_url` and the desktop app's `update_feed` key)."""
    data = read_config(home)
    src = str(data.get(KEY_UPDATE_SOURCE) or "").strip().lower()
    if src not in UPDATE_CHOICES:
        src = "auto"
    feed_url = str(data.get(KEY_UPDATE_FEED_URL) or data.get("update_feed") or "").strip()
    mirror_base = str(data.get(KEY_UPDATE_MIRROR_BASE) or "").strip()
    return {
        KEY_UPDATE_SOURCE: src,
        KEY_UPDATE_FEED_URL: feed_url,
        KEY_UPDATE_MIRROR_BASE: mirror_base,
    }


def save_update(home: "str | os.PathLike[str]", *, update_source: str | None = None,
                update_feed_url: str | None = None, update_mirror_base: str | None = None) -> Path:
    """Persist update source/mirror settings in `download-source.json` alongside `download_source`."""
    data = read_config(home)
    if update_source is not None:
        word = str(update_source).strip().lower()
        if word not in UPDATE_CHOICES:
            raise ValueError(f"update source must be one of {', '.join(UPDATE_CHOICES)}, not {update_source!r}")
        data[KEY_UPDATE_SOURCE] = word
    if update_feed_url is not None:
        val = str(update_feed_url).strip()
        if val:
            data[KEY_UPDATE_FEED_URL] = val
        else:
            data.pop(KEY_UPDATE_FEED_URL, None)
    if update_mirror_base is not None:
        val = str(update_mirror_base).strip()
        if val:
            data[KEY_UPDATE_MIRROR_BASE] = val
        else:
            data.pop(KEY_UPDATE_MIRROR_BASE, None)
    return _write_config(home, data)


def _split_mirrors(raw: str | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    for part in str(raw).replace(";", ",").split(","):
        item = part.strip()
        if item and item not in out:
            out.append(item)
    return out


def update_mirror_bases(home: "str | os.PathLike[str] | None" = None, *, env: dict | None = None,
                        extra: str | tuple[str, ...] | list[str] | None = None) -> tuple[str, ...]:
    """Configured update mirror base URLs: explicit `extra`, `STRATA_UPDATE_MIRROR` env, then saved `update_mirror_base`."""
    e = os.environ if env is None else env
    out: list[str] = []
    if isinstance(extra, str):
        out.extend(_split_mirrors(extra))
    elif extra:
        for item in extra:
            out.extend(_split_mirrors(str(item)))
    for item in _split_mirrors(e.get(ENV_UPDATE_MIRROR)):
        if item not in out:
            out.append(item)
    cfg = saved_update(default_home(e) if home is None else home)
    for item in _split_mirrors(cfg.get(KEY_UPDATE_MIRROR_BASE)):
        if item not in out:
            out.append(item)
    return tuple(out)


def rewrite_update_url(url: str, mirror_base: str) -> str | None:
    """Rewrite a GitHub Releases / update feed or asset URL through `mirror_base`.
    Supports:
    - template placeholders: `{url}` (full URL) or `{file}` (asset basename)
    - GitHub proxy prefixes (e.g. `https://ghproxy.example/` or `.../proxy` -> `<base>/<url>`)
    - release-directory mirrors (e.g. `https://mirror.example.com/strata/` -> `<base>/<filename>`)
    Returns None when `mirror_base` is empty or invalid."""
    base = (mirror_base or "").strip()
    if not base or not isinstance(url, str) or not url:
        return None
    parsed_u = urllib.parse.urlparse(url)
    if parsed_u.scheme not in ("http", "https"):
        return None
    filename = parsed_u.path.rsplit("/", 1)[-1]
    if "{url}" in base:
        cand = base.replace("{url}", url)
    elif "{file}" in base:
        cand = base.replace("{file}", filename) if filename else ""
    else:
        parsed_b = urllib.parse.urlparse(base)
        if parsed_b.scheme not in ("http", "https"):
            return None
        host_l = (parsed_b.hostname or "").lower()
        path_r = parsed_b.path.rstrip("/").lower()
        is_prefix_proxy = (
            path_r.endswith(("/proxy", "/ghproxy", "/gh-proxy", "/gh"))
            or any(tok in host_l for tok in ("ghproxy", "gh-proxy", "gitproxy"))
        )
        if is_prefix_proxy:
            cand = base.rstrip("/") + "/" + url
        elif filename:
            cand = base.rstrip("/") + "/" + filename
        else:
            return None
    if not cand or cand == url:
        return None
    p = urllib.parse.urlparse(cand)
    return cand if p.scheme in ("http", "https") and p.netloc else None


_PINNED_OFFICIAL_RELEASE_RE = __import__("re").compile(
    r"^https?://(?:www\.)?github\.com/niko1221/strata/releases/download/[^/]+/strata-feed[^/]*\.json$",
    __import__("re").IGNORECASE,
)


def is_pinned_official_release_feed(url: str | None) -> bool:
    """True when `url` points at a version-specific GitHub release feed of Niko1221/Strata
    (`.../releases/download/<tag>/strata-feed*.json`). Remembered state MUST NEVER trap automatic
    checks on an older release tag (#12388); explicit `--feed`, `STRATA_UPDATE_FEED`, custom
    Settings feed URLs, and non-GitHub mirrors remain honored."""
    if not isinstance(url, str):
        return False
    return bool(_PINNED_OFFICIAL_RELEASE_RE.match(url.strip()))


def _is_remote_http(url: str) -> bool:
    try:
        p = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https"):
        return False
    host = (p.hostname or "").lower()
    return bool(host) and host not in ("localhost", "127.0.0.1", "::1")


def update_feed_plan(official_feed: str, home: "str | os.PathLike[str] | None" = None, *,
                     feed_override: str | None = None, mirror_override: str | None = None,
                     remembered: str | None = None, env: dict | None = None) -> tuple[str, tuple[str, ...]]:
    """Resolve `(primary_feed, mirror_feeds)` honoring CLI overrides, `STRATA_UPDATE_FEED`/`STRATA_UPDATE_MIRROR`,
    and `download-source.json` (`update_source`: auto | official | mirror | custom, `update_feed_url`, `update_mirror_base`)."""
    e = os.environ if env is None else env
    h = default_home(e) if home is None else home
    cfg = saved_update(h)
    env_feed = (e.get(ENV_UPDATE_FEED) or "").strip()
    env_src = (e.get(ENV_UPDATE_SOURCE) or "").strip().lower()
    update_src = env_src if env_src in UPDATE_CHOICES else cfg[KEY_UPDATE_SOURCE]
    explicit_mirrors = _split_mirrors(mirror_override) + _split_mirrors(e.get(ENV_UPDATE_MIRROR))
    all_bases = update_mirror_bases(h, env=e, extra=mirror_override)

    def _rewritten(target_url: str, bases: tuple[str, ...] | list[str]) -> list[str]:
        out: list[str] = []
        for b in bases:
            rw = rewrite_update_url(target_url, b)
            if rw and rw != target_url and rw not in out:
                out.append(rw)
        return out

    # #12388: Never let a remembered version-specific GitHub release URL (`.../releases/download/v.../strata-feed*.json`)
    # trap automatic update checks on an old release forever. Explicit `--feed`, `STRATA_UPDATE_FEED`, saved
    # `update_feed_url`, custom feeds, and mirrors are untouched.
    if is_pinned_official_release_feed(remembered):
        remembered = None

    # Explicit --feed or STRATA_UPDATE_FEED always sets primary.
    direct = (feed_override or "").strip() or env_feed
    if direct:
        bases_for_direct = explicit_mirrors if not _is_remote_http(direct) else list(all_bases)
        mirrors = _rewritten(direct, bases_for_direct)
        if _is_remote_http(direct) and official_feed and direct != official_feed and update_src != "official":
            # Only append official fallback when mirror bases are configured or direct is an update mirror
            if explicit_mirrors or direct in _rewritten(official_feed, all_bases):
                if official_feed not in mirrors:
                    mirrors.append(official_feed)
        return direct, tuple(m for m in mirrors if m != direct)

    if update_src == "official":
        mirrors = _rewritten(official_feed, explicit_mirrors)
        return official_feed, tuple(mirrors)

    if update_src == "custom":
        primary = cfg[KEY_UPDATE_FEED_URL] or remembered or official_feed
        mirrors = _rewritten(official_feed, all_bases)
        if _is_remote_http(primary) and official_feed and primary != official_feed and official_feed not in mirrors:
            mirrors.append(official_feed)
        return primary, tuple(m for m in mirrors if m != primary)

    if update_src == "mirror":
        cands: list[str] = []
        for u in _rewritten(official_feed, all_bases):
            if u not in cands:
                cands.append(u)
        if cfg[KEY_UPDATE_FEED_URL] and cfg[KEY_UPDATE_FEED_URL] not in cands:
            cands.append(cfg[KEY_UPDATE_FEED_URL])
        if cands:
            primary = cands[0]
            mirrors = [u for u in cands[1:] if u != primary]
            if official_feed and official_feed != primary and official_feed not in mirrors:
                mirrors.append(official_feed)
            return primary, tuple(mirrors)
        primary = remembered or official_feed
        return primary, ()

    # "auto": official (or saved custom/remembered feed) first, configured mirrors as automatic failover
    primary = cfg[KEY_UPDATE_FEED_URL] or remembered or official_feed
    mirrors = _rewritten(official_feed, all_bases)
    if _is_remote_http(primary) and official_feed and primary != official_feed and official_feed not in mirrors:
        mirrors.append(official_feed)
    return primary, tuple(m for m in mirrors if m != primary)


def measure(url: str, size: int | None, opener: Callable, *, conns: int = PROBE_CONNS, per: int = PROBE_BYTES, cap: float = PROBE_CAP_S,
            clock: Callable[[], float] = time.monotonic, timeout: float = 12.0, warm: int = WARM_BYTES) -> float | None:
    """Bytes per second the source gives for `url`: `conns` ranges of `per` bytes read side by side from places spread over the file (not its
    start: that is what everybody reads and what a CDN has warm), stopped after `cap` seconds.  None when nothing came (no answer, an error,
    no ranges).  `opener(request, timeout=...)` is setup's ``_urlopen``."""
    warm = max(0, min(warm, per // 4))                    # (a short range keeps most of its bytes for the timing)
    span = size if size and size > per * conns * 2 else None
    offsets = [(span - per) * (i + 1) // (conns + 1) for i in range(conns)] if span else [(256 << 20) * (i + 1) for i in range(conns)]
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
                    if first[i] is None and got[i] >= warm:      # the pace is timed from here: the first `warm` bytes (slow start, the redirect, a cold range) are not counted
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


def rank(rates: dict, static_order: list, home: str | None = None, wins_by: float = AUTO_WINS_BY) -> list:
    """The hosts of one file, best first, from their measured pace (bytes/s, None = did not answer).  Hosts that answered (MIN_RATE or more) come in
    the order of their pace; `home` (Hugging Face under Automatic) keeps first place unless the fastest host is `wins_by` times faster; hosts that
    did not answer come last, in `static_order` (a failed probe is a fluke often enough that they stay as fallbacks).  Nothing measured at all:
    `static_order` as it is."""
    good = [s for s in static_order if (rates.get(s) or 0) >= MIN_RATE]
    rest = [s for s in static_order if s not in good]
    good.sort(key=lambda s: -rates[s])                      # stable: a tie keeps the static order
    if home in good and good[0] != home and rates[good[0]] < wins_by * rates[home]:
        good.remove(home)
        good.insert(0, home)
    return good + rest


# ---- sources of one repository that more than one host holds (Qwen4 .strata: data/qwen4-sources.json tags each shipped source with its "site") ----
SITE_HF = "huggingface"
SITE_MS = "modelscope"          # a site is "huggingface", or "modelscope.<tld>" (modelscope.ai, modelscope.cn, or "modelscope.custom" for MODELSCOPE_ENDPOINT)
SITE_HF_MIRROR = "hf-mirror"
SITE_NAMES = {"huggingface": "Hugging Face", "hf-mirror": "HF Mirror (hf-mirror.com)", "modelscope.ai": "ModelScope (modelscope.ai)", "modelscope.cn": "ModelScope (modelscope.cn)", "modelscope.custom": "ModelScope (your MODELSCOPE_ENDPOINT)"}


def site_of(src: dict) -> str:
    """The site a source is tagged with, "" for a source nobody tagged (one the person set by hand: it keeps its place, first)."""
    return str((src or {}).get("site") or "").strip().lower()


def is_modelscope(site: str) -> bool:
    return site.startswith(SITE_MS)


def with_endpoint(sources: list, endpoint: str | None) -> list:
    """MODELSCOPE_ENDPOINT (a ModelScope host chosen on purpose, e.g. https://www.modelscope.cn): the tagged ModelScope sources are replaced by ONE with the
    same path on that host.  Nothing changes without an endpoint or without a ModelScope source to take the path from."""
    endpoint = (endpoint or "").strip().rstrip("/")
    mine = [s for s in sources if is_modelscope(site_of(s))]
    if not endpoint or not mine:
        return list(sources)
    base = str(mine[0].get("base") or "")
    path = base.split("://", 1)[-1].partition("/")[2]
    swapped = dict(mine[0], site="modelscope.custom", base=f"{endpoint}/{path}")
    return [swapped if s is mine[0] else s for s in sources if s is mine[0] or not is_modelscope(site_of(s))]


def probe_sites(sources: list, setting: str) -> list:
    """The sites worth measuring for this setting: Automatic measures every tagged host; ModelScope measures its own sites (when it has more than one:
    which of them is faster is the only question); Hugging Face measures nothing (its order is fixed, ModelScope after it as the fallback)."""
    sites = list(dict.fromkeys(site_of(s) for s in sources if site_of(s)))
    if setting == "auto":
        return sites if len(sites) > 1 else []
    if setting == "modelscope":
        ms = [s for s in sites if is_modelscope(s)]
        return ms if len(ms) > 1 else []
    return []


def arrange(sources: list, setting: str, rates: dict | None = None) -> list:
    """The sources in the order they are tried: the untagged ones (set by hand) first, in their order; then the tagged hosts.
    huggingface: Hugging Face, then the ModelScope sites.  modelscope: the ModelScope sites (by measured pace, else as listed), then Hugging Face.
    hf-mirror: Hugging Face entries rewritten to HF_MIRROR_DEFAULT first, followed by official Hugging Face and ModelScope fallbacks (#12187).
    auto: every tagged host by measured pace (`rank`; Hugging Face keeps first place unless another is AUTO_WINS_BY times faster); not measured: as listed
    (Hugging Face first). Multiple entries sharing one site (e.g. a pinned revision followed by a `main` fallback, #11894) stay grouped in their listed order."""
    rates = rates or {}
    custom = [s for s in sources if not site_of(s)]
    grouped: dict[str, list[dict]] = {}
    for s in sources:
        site = site_of(s)
        if site:
            grouped.setdefault(site, []).append(s)
    listed = list(grouped)
    hf = [s for s in listed if not is_modelscope(s)]
    ms = [s for s in listed if is_modelscope(s)]
    if setting == "hf-mirror":
        out = list(custom)
        for s in hf:
            for src in grouped[s]:
                base = str(src.get("base") or "")
                if base.startswith(_HF_DEFAULT + "/"):
                    out.append({**src, "site": SITE_HF_MIRROR, "base": HF_MIRROR_DEFAULT + base[len(_HF_DEFAULT):]})
                out.append(src)
        for s in ms:
            out.extend(grouped[s])
        return out
    if setting == "huggingface":
        order = hf + ms
    elif setting == "modelscope":
        order = rank(rates, ms) + hf
    else:
        order = rank(rates, listed, home=SITE_HF)
    return custom + [src for s in order for src in grouped[s]]


def switch_below(rates: dict, ordered: list) -> float | None:
    """The pace (bytes/s) under which a download from `ordered[0]` goes on from the next host: SWITCH_FRACTION of the best pace measured for another host (at least SWITCH_FLOOR, at most
    SWITCH_CAP: a measurement of a warm CDN reads 300 MB/s where the download gets 40, so a fraction of it alone would leave a healthy host), and only when another host was measured at
    SWITCH_WORTH or more.  None: no host worth leaving for, so a slow pace is waited out."""
    others = [rates.get(s) or 0 for s in ordered[1:]]
    alt = max(others, default=0)
    return min(SWITCH_CAP, max(SWITCH_FLOOR, SWITCH_FRACTION * alt)) if alt >= SWITCH_WORTH else None


def describe(rates: dict, ordered: list, names: dict) -> str:
    """One line for the Terminal and the app: every host with its measured pace, best first."""
    def one(s):
        r = rates.get(s)
        return f"{names.get(s, s)} " + (f"{r / 1e6:.1f} MB/s" if r and r >= MIN_RATE else "did not answer" if r is None else f"only {r / 1e6:.2f} MB/s")
    return ", ".join(one(s) for s in ordered)


_HF_DEFAULT = "https://huggingface.co"
_MS_DEFAULT = "https://www.modelscope.cn"
_HF_RESOLVE_RE = __import__("re").compile(r"^https?://huggingface\.co/(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[^/]+)/(?P<path>.+)$")
_MS_PICTURE_REPOS = frozenset({
    "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
    "unsloth/Muse-Glimmer-1.5-30B-GGUF",
    "meta-models/Muse-Glimmer-1.5-30B-GGUF",
    "strata-engine/Hy4.1-Flash-Strata",
    "strata-engine/Inkling-2-Mini-Strata",
    "strata-engine/Ling-3.2-Air-Strata",
    "strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata",
    "strata-engine/Qwen4-35B-A3B-Strata",
    "unsloth/Qwen4-35B-A3B-GGUF",
    "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    "incoai/Qwen3.8-Flash-Next-DFlash2",
    "RadixArk/Qwen4-35B-A3B-Dflash2",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF",
})


def default_home(env: dict | None = None) -> Path:
    """Folder holding `download-source.json`: beside STRATA_SETTINGS_FILE, else %APPDATA%/Strata or ~/.config/strata."""
    e = os.environ if env is None else env
    settings_file = (e.get("STRATA_SETTINGS_FILE") or "").strip()
    if settings_file:
        return Path(settings_file).parent
    if os.name == "nt":
        return Path(e.get("APPDATA") or (Path.home() / "AppData" / "Roaming")) / "Strata"
    return Path(e.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "strata"


def _match_hf_resolve(url: str, hf_ep: str):
    """Match a /<org>/<repo>/resolve/<rev>/<path> URL on huggingface.co or an already-rehosted HF_ENDPOINT."""
    if not isinstance(url, str):
        return None
    m = _HF_RESOLVE_RE.match(url)
    if m is not None:
        return m
    if hf_ep and url.startswith(hf_ep + "/"):
        return _HF_RESOLVE_RE.match(_HF_DEFAULT + url[len(hf_ep):])
    return None


def picture_urls(urls: list[str], *, ms_repo_override: str | None = None, env: dict | None = None) -> list[str]:
    """Apply HF_ENDPOINT / hf-mirror rehosting and, when Download source is ModelScope, prepend verified modelscope.cn mirrors with HF fallback."""
    e = os.environ if env is None else env
    choice, _ = effective(e.get("STRATA_SOURCE") or e.get("STRATA_DOWNLOAD_SOURCE"), default_home(e))
    hf_ep = (e.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if not hf_ep and choice == "hf-mirror":
        hf_ep = HF_MIRROR_DEFAULT
    ms_ep = (e.get("MODELSCOPE_ENDPOINT") or "").strip().rstrip("/") or _MS_DEFAULT
    want_ms = choice == "modelscope"
    ms_list: list[str] = []
    rest: list[str] = []
    for u in urls:
        m = _match_hf_resolve(u, hf_ep)
        if want_ms and m is not None:
            repo = ms_repo_override or m.group("repo")
            if repo in _MS_PICTURE_REPOS:
                ms_u = f"{ms_ep}/models/{repo}/resolve/master/{m.group('path')}"
                if ms_u not in ms_list:
                    ms_list.append(ms_u)
        rehosted = (hf_ep + u[len(_HF_DEFAULT):]) if (hf_ep and isinstance(u, str) and u.startswith(_HF_DEFAULT + "/")) else u
        if rehosted not in rest:
            rest.append(rehosted)
        if choice == "hf-mirror" and isinstance(u, str) and u.startswith(_HF_DEFAULT + "/") and u not in rest:
            rest.append(u)
    return ms_list + [u for u in rest if u not in ms_list]
