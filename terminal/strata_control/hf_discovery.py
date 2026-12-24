"""Optional Hugging Face Hub discovery: GGUF repositories this engine can run.

The same feature as the app host's ``app/host/server/hf-discovery.mjs``: it lists
GGUF repositories whose declared architecture is one the Strata engine runs,
using only the Hub's metadata (no weights are downloaded). The two read and write
the same cache, ``<STRATA_HOME>/data/hf-discovery.json`` (``~/.strata`` when
STRATA_HOME is not set), so ``strata models remote`` and the Models screen's
"Browse HF Hub" action share one answer.

Everything here is opt-in: importing this module touches no network, and only
:func:`discover` (with ``refresh`` or an old/no saved answer) asks the Hub.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from strata_control.universal_family import UNIVERSAL_ARCHITECTURES

HF_API = "https://huggingface.co/api"
CACHE_FILE = "hf-discovery.json"
CACHE_SCHEMA = 1
DEFAULT_LIMIT = 20
MAX_LIMIT = 50
MAX_SEARCH = 100
MAX_ANSWER_BYTES = 8 * 1024 * 1024
DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_AGE_HOURS = 24.0

#: GGUF architecture -> the engine family Strata runs it as. Keep in step with
#: SUPPORTED_ARCHITECTURES in app/host/server/hf-discovery.mjs and with
#: strata_control/models.py SUPPORTED_ARCHITECTURES when an engine family is added.
SUPPORTED_ARCHITECTURES: dict[str, str] = {
    **dict.fromkeys(UNIVERSAL_ARCHITECTURES, "universal"),
    "qwen": "qwen",                 # Qwen3.8-Flash-Next (the qwen/swift/coder/unsloth/gyro packs)
    "qwen2": "qwen",
    "qwen35": "qwen",               # dense Qwen3.8 (the fork's Qwen3.8 program)
    "qwen35moe": "qwen36",
    "qwen4exp": "qwen4-35b-a3b",
    "deepseek": "deepseek-v4.1-flash",
    "deepseek2": "deepseek-v4.1-flash",
    "dsv41": "deepseek-v4.1-flash",
    "deepseek41": "deepseek-v4.1-flash",
    "inkling2": "inkling-2-mini",
    "inkling2_loop": "inkling-2-mini",
    "hy_v4_flash": "hy4-flash",
    "ling32": "ling-3.2-air",
    "nemochonk": "nemochonk",
    "glm-loop": "glm54",
    "muse-glimmer": "glimmer",
}


class HubError(RuntimeError):
    """The Hub could not be read (its HTTP status is kept when it answered)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _compact(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


_ARCHITECTURE_KEYS = {_compact(name): name for name in SUPPORTED_ARCHITECTURES}
_CONFIG_ALIASES = {"deepseekv2": "deepseek2"}     # DeepSeek-V2's GGUF says deepseek2; its config.json says deepseek_v2


def architecture(info: dict) -> str | None:
    """The engine architecture a Hub model info answer names, or None."""
    gguf = info.get("gguf") if isinstance(info.get("gguf"), dict) else {}
    config = info.get("config") if isinstance(info.get("config"), dict) else {}
    class_names = config.get("architectures") if isinstance(config.get("architectures"), list) else []
    for raw in (gguf.get("architecture"), config.get("model_type"), *class_names):
        if not isinstance(raw, str) or not raw.strip():
            continue
        name = re.sub(r"^architecture:", "", raw.strip(), flags=re.I)
        name = re.sub(r"(ForCausalLM|ForConditionalGeneration|ForSeq2SeqLM|ForSequenceClassification|Model)$", "", name, flags=re.I)
        key = _compact(name)
        found = _ARCHITECTURE_KEYS.get(key) or _CONFIG_ALIASES.get(key)
        if found and found in SUPPORTED_ARCHITECTURES:
            return found
        if raw == gguf.get("architecture"):
            return None
    return None


_QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:IQ\d[A-Z0-9_]*|Q\d[A-Z0-9_]*|BF16|F16|F32|MXFP4|NVFP4|TQ[12]_0))(?=[-_.]|$)", re.I)


def quant_from_file(name: object) -> str | None:
    """The quantization a GGUF file name carries (Q4_K_M, UD-Q4_K_XL, IQ3_XXS...), upper-cased, or None."""
    base = str(name or "").split("/")[-1]
    base = re.sub(r"\.gguf$", "", base, flags=re.I)
    base = re.sub(r"-\d{5}-of-\d{5}$", "", base)
    found = _QUANT.search(base)
    return found.group(1).upper() if found else None


def gguf_files(siblings: object) -> list[dict]:
    """The model's GGUF files in a Hub file list, without picture readers and calibration files."""
    files: list[dict] = []
    for item in siblings if isinstance(siblings, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("rfilename") or item.get("path") or "")
        if not re.search(r"\.gguf$", name, re.I) or re.search(r"(^|/)(mmproj|imatrix)", name, re.I):
            continue
        raw = (item.get("lfs") or {}).get("size") if isinstance(item.get("lfs"), dict) else item.get("size")
        size = raw if type(raw) is int and raw > 0 else None
        files.append({"name": name, "bytes": size})
    return files


def quants_of(files: list[dict]) -> list[dict]:
    """The files grouped by quantization, with the bytes of every shard added up."""
    rows: dict[str, dict] = {}
    for item in files:
        quant = quant_from_file(item["name"])
        if not quant:
            continue
        row = rows.setdefault(quant, {"quant": quant, "bytes": 0, "sized": True, "files": []})
        row["files"].append(item["name"])
        if item["bytes"] is None:
            row["sized"] = False
        else:
            row["bytes"] += int(item["bytes"])
    return [rows[key] for key in sorted(rows)]


def _printable(value: object) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", str(value or ""))).strip()[:160]


_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")


def catalog_entry(info: dict, arch: str) -> dict | None:
    """One catalog entry for a Hub repository, or None when it holds no GGUF file we can name."""
    family = SUPPORTED_ARCHITECTURES.get(arch)
    repo = _printable(info.get("id"))
    if not family or not _REPO.match(repo):
        return None
    quants = quants_of(gguf_files(info.get("siblings")))
    if not quants:
        return None
    short = repo.split("/")[-1]
    short = re.sub(r"-GGUF$", "", short, flags=re.I)
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    slug = re.sub(r"[^a-z0-9]+", "-", repo.lower()).strip("-")[:96]
    return {
        "id": f"hf-{slug}",
        "family": family,
        "architecture": arch,
        "name": _printable(card.get("model_name")) or short,
        "repo": repo,
        "quants": quants,
        "bytes": sum(row["bytes"] for row in quants),
        "downloads": info.get("downloads") if type(info.get("downloads")) is int else 0,
        "likes": info.get("likes") if type(info.get("likes")) is int else 0,
        "gated": info.get("gated") is True or (isinstance(info.get("gated"), str) and info.get("gated") != "false"),
        "updatedAt": info.get("lastModified") if isinstance(info.get("lastModified"), str) else None,
    }


# ----------------------------------------------------------------------------------------------- the cache

def cache_dir(environ: dict | None = None) -> Path:
    """The host's data folder: STRATA_HOME/data, the same place store.mjs chooses (~/.strata by default)."""
    env = os.environ if environ is None else environ
    home = Path(env.get("STRATA_HOME") or (Path.home() / ".strata"))
    return home / "data"


def cache_path(environ: dict | None = None) -> Path:
    return cache_dir(environ) / CACHE_FILE


def read_cache(environ: dict | None = None) -> dict | None:
    try:
        value = json.loads(cache_path(environ).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(value, dict) or value.get("schema") != CACHE_SCHEMA or \
            not isinstance(value.get("fetchedAt"), str) or not isinstance(value.get("models"), list):
        return None
    return value


def write_cache(payload: dict, environ: dict | None = None) -> None:
    """One complete file, written beside the old one and moved over it: a stopped write never leaves half a cache."""
    path = cache_path(environ)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(temp, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink()
        except OSError:
            pass
        raise


# ----------------------------------------------------------------------------------------------- asking the Hub

Fetch = Callable[[str, float], Any]


def _http_json(url: str, timeout: float) -> Any:
    """GET one JSON answer from the fixed Hub host, bounded in size (the only network code here)."""
    request = urllib.request.Request(url, headers={"accept": "application/json", "user-agent": "strata-hf-discovery"})
    with urllib.request.urlopen(request, timeout=timeout) as response:   # noqa: S310 - fixed https host, bounded read
        raw = response.read(MAX_ANSWER_BYTES + 1)
    if len(raw) > MAX_ANSWER_BYTES:
        raise HubError("The Hugging Face Hub answer is too large.")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        raise HubError("The Hugging Face Hub sent an answer that is not JSON.") from None


def _read(fetch: Fetch, url: str, timeout: float) -> Any:
    try:
        return fetch(url, timeout)
    except HubError:
        raise
    except TimeoutError:
        raise HubError("The Hugging Face Hub did not answer in time. Check the connection and try again.") from None
    except OSError as exc:                        # urllib.error.HTTPError is an OSError with .code
        status = getattr(exc, "code", None)
        if isinstance(status, int):
            raise HubError(f"The Hugging Face Hub returned HTTP {status}.", status=status) from None
        raise HubError("Could not reach the Hugging Face Hub. Check the connection and try again.") from None
    except ValueError:
        raise HubError("The Hugging Face Hub sent an answer that is not JSON.") from None


def resolve_gguf(repo: str, revision: str, name: str) -> str:
    """Only public model files at a fixed Hub revision can become download sources."""
    if not _REPO.fullmatch(repo) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Invalid Hub repository or revision.")
    for part in (repo + "/" + name).split("/"):
        if (not part or part.endswith((".", " ")) or re.search(r'[\\:*?"<>|\x00-\x1f]', part)
                or re.match(r"^(con|prn|aux|nul|com\d|lpt\d)\.", part, re.I)):
            raise ValueError("Invalid Hub file name.")
    if not name.lower().endswith(".gguf") or not quant_from_file(name):
        raise ValueError("Select a GGUF quantization.")
    return f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(name)}"


def download_files(repo: str, revision: str, name: str, dest: str, *, fetch: Fetch = _http_json) -> list[dict]:
    """Re-read the immutable file list. Paths, sizes and hashes never come from the UI."""
    resolve_gguf(repo, revision, name)
    info = _read(fetch, f"{HF_API}/models/{repo}/revision/{revision}?blobs=true", DEFAULT_TIMEOUT)
    if (not isinstance(info, dict) or info.get("id") != repo or info.get("sha") != revision
            or info.get("private") or info.get("disabled") or info.get("gated") not in (None, False, "false")
            or not architecture(info)):
        raise ValueError("Choose a public repository with a supported architecture.")
    siblings = {item["rfilename"]: item for item in info.get("siblings", []) if isinstance(item, dict) and "rfilename" in item}
    split = re.fullmatch(r"(.+)-00001-of-(\d{5})(\.gguf)", name, re.I)
    if split:
        count = int(split[2])
        if not 1 <= count <= len(siblings):
            raise ValueError("Incomplete GGUF shard set.")
        names = [f"{split[1]}-{i:05d}-of-{split[2]}{split[3]}" for i in range(1, count + 1)]
    else:
        if re.search(r"-\d+-of-\d+\.gguf$", name, re.I):
            raise ValueError("Choose the first GGUF shard.")
        names = [name]
    identity = hashlib.sha256(f"{repo}@{revision}/{name}".encode()).hexdigest()[:20]
    root = Path(dest).resolve()
    folder = root / f"hf-{identity}"
    files = []
    for path in names:
        item = siblings.get(path, {})
        lfs = item.get("lfs") or {}
        size, sha = lfs.get("size"), lfs.get("sha256")
        if (not gguf_files([item]) or type(size) is not int or size <= 0
                or not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)):
            raise ValueError("Missing GGUF shard, size or SHA-256. Refresh the Hub list.")
        target = folder / Path(path).name
        if target.resolve() != target or target.parent != folder:
            raise ValueError("Choose a download location without linked files.")
        files.append({"name": target.name, "bytes": size, "sha256": sha, "to": str(target),
                      "role": "model", "key": f"hf-gguf|{repo}|{revision}|{path}"})
    folder.mkdir(parents=True, exist_ok=True)
    return files


def _query(search: object, limit: object) -> tuple[str, int]:
    if not isinstance(search, str) or len(search) > MAX_SEARCH or re.search(r"[\x00-\x1f\x7f]", search):
        raise ValueError(f"Search for at most {MAX_SEARCH} printable characters.")
    count = DEFAULT_LIMIT if limit is None else limit
    if type(count) is not int or not 1 <= count <= MAX_LIMIT:
        raise ValueError(f"Look at 1 to {MAX_LIMIT} repositories at a time.")
    return search.strip(), count


def fetch_now(search: str = "", limit: int = DEFAULT_LIMIT, *, timeout: float = DEFAULT_TIMEOUT,
              fetch: Fetch | None = None) -> dict:
    """Ask the Hub once and build the complete answer (the caller saves it)."""
    asked, count = _query(search, limit)
    reader = fetch or _http_json
    params = {"filter": "gguf", "sort": "downloads", "direction": "-1", "limit": str(count)}
    if asked:
        params["search"] = asked
    rows = _read(reader, f"{HF_API}/models?{urllib.parse.urlencode(params)}", timeout)
    if not isinstance(rows, list):
        raise HubError("The Hugging Face Hub sent an unexpected model list.")
    repos = [row for row in rows
             if isinstance(row, dict) and isinstance(row.get("id"), str)
             and row.get("private") is not True and row.get("disabled") is not True][:count]
    entries: list[dict] = []
    unreadable = 0
    for row in repos:
        repo = "/".join(urllib.parse.quote(part, safe="") for part in row["id"].split("/"))
        try:
            info = _read(reader, f"{HF_API}/models/{repo}?blobs=true", timeout)
        except HubError as exc:
            if exc.status in (401, 403, 404, 410):    # private, gated away or gone: skipped, not fatal
                continue
            unreadable += 1
            continue
        if not isinstance(info, dict) or info.get("private") is True or info.get("disabled") is True:
            continue
        arch = architecture(info)
        if not arch:
            continue
        entry = catalog_entry({**row, **info}, arch)
        if entry:
            entries.append(entry)
    if repos and unreadable == len(repos):
        raise HubError("The Hugging Face Hub answered, but none of the repositories could be read. Try again later.")
    entries.sort(key=lambda row: (-row["downloads"], -row["likes"], row["repo"]))
    return {"schema": CACHE_SCHEMA, "fetchedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "query": {"search": asked, "limit": count}, "models": entries}


def _fresh(saved: dict, max_age_hours: float) -> bool:
    try:
        stamp = datetime.fromisoformat(str(saved["fetchedAt"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - stamp).total_seconds() / 3600
    return 0 <= age <= max_age_hours


def discover(search: str = "", limit: int = DEFAULT_LIMIT, *, timeout: float = DEFAULT_TIMEOUT,
             fetch: Fetch | None = None, refresh: bool = False, max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
             environ: dict | None = None) -> dict:
    """The saved answer when it is recent (and not ``refresh``), else a fresh Hub answer, saved.

    ``fetch`` (a callable of url and timeout) is for tests; the real one is urllib.
    """
    saved = read_cache(environ)
    if saved is not None and not refresh and saved.get("query", {}).get("search") == search.strip() and _fresh(saved, max_age_hours):
        return {**saved, "cached": True}
    payload = fetch_now(search, limit, timeout=timeout, fetch=fetch)
    write_cache(payload, environ)
    return {**payload, "cached": False}
