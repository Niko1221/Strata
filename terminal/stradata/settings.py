"""The persistent settings: one JSON file, global defaults plus per-model overrides.

Every setting is described once in FIELDS (its kind, its default, its range or choices, the words the app shows), so the
in-terminal app draws its Settings page from this table and a value from the file is checked against it: a value that
does not fit is replaced by the default and the reason is kept in `problems` (shown once), never a crash.

    {"version": 1,
     "settings": {"port": 8080, "context": 65536, ...},       global values (a key left out is the default)
     "models":   {"<model id>": {"context": 131072, ...}},     overrides for one model (only per-model keys)
     "custom_themes": {"<name>": {...}}}                       themes the person saved (themes.py)

The file is written atomically (a temporary file, then a rename) and readable by its owner only (it can hold the API key).
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stradata import paths

AUTO = "auto"
VERSION = 1


@dataclass(frozen=True)
class Field:
    key: str
    kind: str                      # int | float | bool | choice | str | secret | path | cards | auto_int | auto_float | opt_int | opt_float
    default: Any
    section: str
    label: str
    help: str
    choices: tuple = ()
    lo: float | None = None
    hi: float | None = None
    per_model: bool = False        # may be overridden for one model
    restart: bool = True           # takes effect when the model is (re)loaded

    def describe_range(self) -> str:
        if self.kind == "choice":
            return " / ".join(str(c) for c in self.choices)
        if self.kind == "bool":
            return "on / off"
        if self.kind == "cards":
            return "auto, or card numbers like 0,1"
        parts = []
        if self.kind.startswith("auto"):
            parts.append("auto")
        if self.kind.startswith("opt"):
            parts.append("empty = from the model")
        if self.lo is not None and self.hi is not None:
            whole = self.kind.endswith("int")
            parts.append(f"{int(self.lo):,} to {int(self.hi):,}" if whole else f"{self.lo:g} to {self.hi:g}")
        return ", ".join(parts)


CONTEXT_CHOICES = (8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 524288, 1048576)

FIELDS: tuple[Field, ...] = (
    # ---- the endpoint
    Field("host", "str", "0.0.0.0", "Endpoint", "Listen address",
          "0.0.0.0 answers on every network address of this machine (http://<machine address>:<port>/v1); 127.0.0.1 only on this machine."),
    Field("port", "int", 8080, "Endpoint", "Port", "The endpoint's TCP port. The API is at http://<machine address>:<port>/v1.", lo=1, hi=65535),
    Field("api_key", "secret", "", "Endpoint", "API key",
          "Empty: no key (anyone who can reach the port can use the model). Clients send it as 'Authorization: Bearer <key>'."),
    Field("model_alias", "str", "", "Endpoint", "Model name",
          "The name /v1/models lists for the loaded model (empty: the model's own name). Requests may use any name.", per_model=True),
    Field("allowed_hosts", "str", "", "Endpoint", "Extra host names",
          "Host names (comma separated) clients may use besides IP addresses, this machine's name and localhost."),
    # ---- the model
    Field("context", "int", 65536, "Model", "Context length",
          "How many tokens the model can see at once. More context needs more graphics memory; the plan shows what fits.",
          choices=CONTEXT_CHOICES, lo=2048, hi=1048576, per_model=True),
    Field("kv", "choice", "int8", "Model", "Context memory format",
          "int8: same quality as fp16 and faster prompt reading (recommended). k8v4 / q4_0 need less memory for long contexts.",
          choices=("int8", "fp16", "k8v4", "q4_0", "fp8"), per_model=True),
    Field("effort", "choice", "high", "Model", "Thinking effort",
          "How much the model thinks before it answers, for requests that do not say (off = no thinking, fastest answers).",
          choices=("off", "low", "high", "xhigh"), per_model=True),
    Field("vision", "choice", AUTO, "Model", "Read pictures",
          "auto: on when the model folder has a picture reader (Vision.strata or an mmproj file).", choices=(AUTO, "on", "off"), per_model=True),
    Field("vision_device", "choice", AUTO, "Model", "Picture reader on",
          "gpu: fastest pictures, keeps graphics memory free for the reader. cpu: no graphics memory, slower pictures. "
          "auto: cpu when the model's experts do not all fit the cards (so decoding stays fastest), else gpu.",
          choices=(AUTO, "gpu", "cpu"), per_model=True),
    Field("loop", "bool", False, "Model", "Loop (2 steps)",
          "Thinks each word twice with the model's recurrent-depth adapter (needs the Loop file). Slower; turns the draft layer off.", per_model=True),
    # ---- sampling
    Field("sampling_source", "choice", "model", "Sampling", "Sampling settings",
          "model: the values the model ships with (its generation_config.json / GGUF metadata, thinking and non-thinking). "
          "custom: the values below for every request that does not send its own.", choices=("model", "custom"), per_model=True),
    Field("temperature", "opt_float", None, "Sampling", "Temperature", "0 = always the most likely token.", lo=0.0, hi=2.0, per_model=True),
    Field("top_p", "opt_float", None, "Sampling", "Top-p", "Nucleus sampling.", lo=0.01, hi=1.0, per_model=True),
    Field("top_k", "opt_int", None, "Sampling", "Top-k", "The engine takes 1 to 64.", lo=1, hi=64, per_model=True),
    Field("min_p", "opt_float", None, "Sampling", "Min-p", "", lo=0.0, hi=1.0, per_model=True),
    Field("presence_penalty", "opt_float", None, "Sampling", "Presence penalty", "", lo=0.0, hi=2.0, per_model=True),
    Field("repetition_penalty", "opt_float", None, "Sampling", "Repetition penalty", "1 = off.", lo=0.5, hi=2.0, per_model=True),
    # ---- graphics cards
    Field("gpu_mode", "choice", AUTO, "Graphics cards", "Use the cards as",
          "replicas: one engine per card, each with the whole model; requests are spread over them (two requests at once run on two cards). "
          "single: one engine on one card. auto: replicas when there are two or more matching cards and the RAM holds two copies, else single.",
          choices=(AUTO, "replicas", "single"), per_model=True),
    Field("gpus", "cards", AUTO, "Graphics cards", "Cards to use",
          "auto: every card the engine can run. Or the card numbers, for example 0,1 (as the System page lists them).", per_model=True),
    Field("main_gpu", "auto_int", AUTO, "Graphics cards", "Main card (single mode)",
          "The card a single engine runs on. auto: the card with the most free memory and the fastest link, preferring one with no screen attached.",
          lo=0, hi=15, per_model=True),
    Field("parallel", "auto_int", AUTO, "Graphics cards", "Requests at once per engine",
          "Batch slots of each engine. Each slot keeps its own context memory; the draft layer only helps while one slot is busy. auto: 1.",
          lo=1, hi=64, per_model=True),
    Field("vram_reserve_mib", "auto_int", AUTO, "Graphics cards", "Graphics memory kept free (MiB)",
          "Per card, for the desktop and other programs. auto: 1024 on a card that drives a screen, 512 otherwise.", lo=0, hi=16384, per_model=True),
    # ---- speed
    Field("mtp", "choice", AUTO, "Speed", "Draft layer (MTP)",
          "The model's own multi-token-prediction layer drafts a few tokens per step; the answers are the same, decoding is faster. "
          "auto: on when the folder has the MTP file.", choices=(AUTO, "on", "off"), per_model=True),
    Field("spec_k", "int", 2, "Speed", "Draft length", "Tokens the draft layer proposes per step (the engine's measured best for .strata packs is 2).",
          lo=1, hi=8, per_model=True),
    Field("prefill_chunk", "auto_int", AUTO, "Speed", "Prompt chunk (tokens)",
          "Tokens read per step while a prompt is read. auto: the engine's own (1024 on AMD).", lo=64, hi=8192, per_model=True),
    Field("ple_io", "choice", AUTO, "Speed", "PLE table placement",
          "Where the per-layer-embedding table lives. auto: locked in RAM for one engine, shared page cache (mmap) for replicas. "
          "ram: always locked in RAM. mmap: page cache. direct: read from the drive (least RAM, slowest).",
          choices=(AUTO, "ram", "mmap", "direct"), per_model=True),
    Field("ram_reserve_gib", "auto_float", AUTO, "Speed", "RAM kept free (GiB)",
          "RAM left to the system and your programs. auto: 6 GiB.", lo=1.0, hi=512.0, per_model=True),
    Field("idle_unload_min", "int", 0, "Speed", "Unload after idle (minutes)", "Give the memory back after this many minutes without requests (0 = never).",
          lo=0, hi=10080, per_model=True),
    # ---- the app
    Field("theme", "str", "stradata", "Interface", "Theme", "The colour theme (press t to cycle, or pick one on the Themes page).", restart=False),
    Field("refresh_ms", "int", 500, "Interface", "Refresh (ms)", "How often the status panel updates.", lo=200, hi=5000, restart=False),
    Field("show_token_stream", "bool", True, "Interface", "Show the streamed text", "The status panel shows the tokens as they are generated.", restart=False),
    Field("stop_server_on_exit", "bool", False, "Interface", "Stop the server when the app closes",
          "Off: the endpoint keeps serving after you quit the app (stradata stop ends it).", restart=False),
    Field("autoload_last", "bool", False, "Interface", "Load the last model at start", "When the app opens and nothing is serving.", restart=False),
    # ---- folders and sources
    Field("models_dir", "path", "", "Folders", "Models folder",
          "One sub-folder per model (a .strata pack or GGUF files with their companions). Empty: ~/stradata/models.", restart=False),
    Field("scan_strata_models", "bool", True, "Folders", "Also list Strata's downloads",
          "Models the `strata` command downloaded (~/.local/share/strata/models) are listed too.", restart=False),
    Field("feed", "str", "", "Folders", "Engine source",
          "Where the engine is downloaded from (Strata's signed release feed). Empty: Strata's official releases.", restart=False),
)

BY_KEY = {f.key: f for f in FIELDS}
SECTIONS = tuple(dict.fromkeys(f.section for f in FIELDS))
PER_MODEL_KEYS = tuple(f.key for f in FIELDS if f.per_model)
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")


class SettingError(ValueError):
    pass


def check(key: str, value: Any) -> Any:
    """The value to store for `key` (converted from text where the app sends text), or SettingError with the reason."""
    if key not in BY_KEY:
        raise SettingError(f"{key}: not a setting")
    f = BY_KEY[key]
    if isinstance(value, str):
        value = value.strip()
    kind = f.kind
    if kind == "bool":
        if isinstance(value, bool):
            return value
        low = str(value).lower()
        if low in ("1", "true", "on", "yes"):
            return True
        if low in ("0", "false", "off", "no"):
            return False
        raise SettingError(f"{f.label}: on or off, not {value!r}")
    if kind == "choice":
        if value in f.choices:
            return value
        for c in f.choices:                                    # a number typed as text ("65536")
            if str(c) == str(value):
                return c
        raise SettingError(f"{f.label}: one of {f.describe_range()}, not {value!r}")
    if kind in ("str", "secret"):
        if not isinstance(value, str):
            raise SettingError(f"{f.label}: text, not {value!r}")
        if any(ch in value for ch in "\r\n\t"):
            raise SettingError(f"{f.label}: one line of text")
        return value
    if kind == "path":
        if not isinstance(value, str):
            raise SettingError(f"{f.label}: a folder, not {value!r}")
        return value
    if kind == "cards":
        if value in (None, "", AUTO):
            return AUTO
        items = value if isinstance(value, (list, tuple)) else str(value).replace(" ", "").split(",")
        try:
            cards = [int(x) for x in items if str(x) != ""]
        except (TypeError, ValueError):
            raise SettingError(f"{f.label}: auto, or card numbers like 0,1, not {value!r}") from None
        if not cards or any(c < 0 or c > 63 for c in cards) or len(set(cards)) != len(cards):
            raise SettingError(f"{f.label}: auto, or different card numbers like 0,1, not {value!r}")
        return cards
    if kind.startswith("auto") and (value in (None, "", AUTO)):
        return AUTO
    if kind.startswith("opt") and (value in (None, "")):
        return None
    whole = kind.endswith("int")
    try:
        number = int(value) if whole and not isinstance(value, float) else float(value)
    except (TypeError, ValueError):
        raise SettingError(f"{f.label}: a {'whole ' if whole else ''}number{', or auto' if kind.startswith('auto') else ''}, not {value!r}") from None
    if isinstance(value, bool):
        raise SettingError(f"{f.label}: a number, not {value!r}")
    if whole and int(number) != number:
        raise SettingError(f"{f.label}: a whole number, not {value!r}")
    if (f.lo is not None and number < f.lo) or (f.hi is not None and number > f.hi):
        raise SettingError(f"{f.label}: {f.lo:g} to {f.hi:g}, not {value!r}")
    return int(number) if whole else float(number)


def defaults() -> dict:
    return {f.key: copy.deepcopy(f.default) for f in FIELDS}


@dataclass
class Settings:
    path: Path
    values: dict = field(default_factory=defaults)
    models: dict = field(default_factory=dict)
    custom_themes: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)               # the app's own memory: the last model, the last tab
    problems: list = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    # ---- reading
    def get(self, key: str, model_id: str | None = None):
        with self._lock:
            if model_id and key in PER_MODEL_KEYS:
                over = self.models.get(model_id) or {}
                if key in over:
                    return over[key]
            return self.values.get(key, BY_KEY[key].default)

    def effective(self, model_id: str | None = None) -> dict:
        """Every setting as it applies to this model."""
        with self._lock:
            out = dict(self.values)
            if model_id:
                out.update({k: v for k, v in (self.models.get(model_id) or {}).items() if k in PER_MODEL_KEYS})
            return out

    def overridden(self, model_id: str | None) -> set:
        with self._lock:
            return set((self.models.get(model_id) or {}).keys()) if model_id else set()

    def models_dir(self) -> Path:
        raw = self.values.get("models_dir") or ""
        return paths.expand(raw) if raw else paths.default_models_dir()

    # ---- changing
    def set(self, key: str, value, model_id: str | None = None) -> Any:
        """Check and store one value (for one model when model_id is given and the key may be overridden). Returns the stored value."""
        stored = check(key, value)
        with self._lock:
            if model_id:
                if key not in PER_MODEL_KEYS:
                    raise SettingError(f"{BY_KEY[key].label} is the same for every model")
                self.models.setdefault(model_id, {})[key] = stored
            else:
                self.values[key] = stored
        return stored

    def clear(self, key: str, model_id: str | None = None) -> None:
        """Back to the default (globally) or to the global value (for one model)."""
        with self._lock:
            if model_id:
                over = self.models.get(model_id)
                if over:
                    over.pop(key, None)
                    if not over:
                        self.models.pop(model_id, None)
            else:
                self.values[key] = copy.deepcopy(BY_KEY[key].default)

    def remember(self, key: str, value) -> None:
        with self._lock:
            self.state[key] = value

    # ---- the file
    def to_json(self) -> dict:
        with self._lock:
            changed = {k: v for k, v in self.values.items() if k in BY_KEY and v != BY_KEY[k].default}
            return {"version": VERSION, "settings": changed, "models": copy.deepcopy(self.models),
                    "custom_themes": copy.deepcopy(self.custom_themes), "state": copy.deepcopy(self.state)}

    def save(self) -> Path:
        data = json.dumps(self.to_json(), indent=2, sort_keys=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".json", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(data + "\n")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return self.path


def load(path: Path | None = None) -> Settings:
    """The settings from the file (a missing file: the defaults; a damaged one: the defaults, the file is kept as .bad)."""
    path = Path(path) if path else paths.settings_file()
    s = Settings(path=path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return s
    except (OSError, ValueError) as exc:
        s.problems.append(f"The settings file could not be read ({exc}); the defaults are used and the file was kept as {path.name}.bad.")
        try:
            os.replace(path, path.with_name(path.name + ".bad"))
        except OSError:
            pass
        return s
    if not isinstance(raw, dict):
        s.problems.append("The settings file is not a JSON object; the defaults are used.")
        return s
    for key, value in (raw.get("settings") or {}).items():
        if key not in BY_KEY:
            continue
        try:
            s.values[key] = check(key, value)
        except SettingError as exc:
            s.problems.append(f"{exc} (the default is used)")
    for model_id, over in (raw.get("models") or {}).items():
        if not isinstance(over, dict):
            continue
        for key, value in over.items():
            if key not in PER_MODEL_KEYS:
                continue
            try:
                s.models.setdefault(str(model_id), {})[key] = check(key, value)
            except SettingError as exc:
                s.problems.append(f"{model_id}: {exc} (the global value is used)")
    themes = raw.get("custom_themes")
    if isinstance(themes, dict):
        s.custom_themes = {str(k): v for k, v in themes.items() if isinstance(v, dict)}
    state = raw.get("state")
    if isinstance(state, dict):
        s.state = state
    return s
