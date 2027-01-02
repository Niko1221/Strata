"""Streaming Simplified<->Traditional Chinese conversion of model output via OpenCC (opt-in).

The model's reply is converted token by token as it streams, so the client reads Traditional Chinese
(e.g. `s2tw`, `s2twp`, `s2t`, `s2hk`) without re-running the engine or distorting logits. OpenCC
performs phrase-aware conversion (`后` -> `後` in `后山`, `后` stays `后` in `皇后`), which a static
token mask cannot do.

The converter uses system `libopencc` through `ctypes` when present, falling back to the pure-Python
`opencc` package (`opencc-python-reimplemented` or `opencc`). Neither is required: without either,
this module stays importable and the server runs normally without conversion.

Tool-call payloads pass through untouched except for whitelisted display fields in
`DEFAULT_TOOL_DISPLAY_FIELDS` (`question`, `header`, `label`, `description`, `title`, `hint`,
`summary`, `message`, `prompt`), so user-facing prompt/pause dialogs read Traditional while execution
fields (`path`, `command`, `code`, `id`, ...) and path/URL-like strings never change.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import threading
import unicodedata

OPENCC_PRESETS = frozenset(("s2tw", "s2twp", "tw2s", "tw2sp", "s2t", "s2hk", "s2twb", "hk2s", "tw2t", "t2s", "t2tw", "t2hk"))

_DATA_DIRS = (
    "/opt/homebrew/share/opencc",
    "/usr/local/share/opencc",
    "/usr/share/opencc",
)

# libopencc is searched for under these names, in this order. OPENCC_LIB names one library directly.
_CANDIDATE_LIBRARIES = (
    "libopencc.so",
    "libopencc.so.1.1",
    "libopencc.dylib",
    "/opt/homebrew/lib/libopencc.dylib",
    "/usr/local/lib/libopencc.dylib",
    "/usr/lib/libopencc.so",
    "opencc.dll",
)


def _resolve_config_spec(value: str) -> str:
    """`value` is a preset name or a path to a `.json` config. Return the path OpenCC is given."""
    value = (value or "").strip()
    if not value:
        raise ValueError("an OpenCC config is required")
    if value.lower() in OPENCC_PRESETS:
        for directory in _DATA_DIRS:
            candidate = os.path.join(directory, f"{value.lower()}.json")
            if os.path.isfile(candidate):
                return candidate
        return f"{value.lower()}.json"          # the library searches its own data directory
    path = os.path.expanduser(value)
    if not path.lower().endswith(".json"):
        raise ValueError(f"OpenCC config {value!r} is not a preset or a .json file")
    if not os.path.isfile(path):
        raise ValueError(f"OpenCC config {value!r} does not exist")
    return path


def libopencc_available() -> bool:
    """True when a `libopencc` this process can load is present."""
    try:
        return _load_library() is not None
    except Exception:
        return False


def _load_library():
    explicit = os.environ.get("OPENCC_LIB", "").strip()
    names = (explicit,) if explicit else _CANDIDATE_LIBRARIES
    data_dir = os.environ.get("OPENCC_DATA_DIR", "").strip()
    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        # Verify expected C API symbols before accepting the library.
        if not all(hasattr(lib, sym) for sym in ("opencc_config_from_file", "opencc_convert", "opencc_config_free")):
            continue
        lib.opencc_config_from_file.argtypes = [ctypes.c_char_p]
        lib.opencc_config_from_file.restype = ctypes.c_void_p
        lib.opencc_convert.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.opencc_convert.restype = ctypes.c_ssize_t
        if hasattr(lib, "opencc_free"):
            lib.opencc_free.restype = None
        lib.opencc_config_free.argtypes = [ctypes.c_void_p]
        lib.opencc_config_free.restype = None
        if data_dir and hasattr(lib, "opencc_set_data_path"):
            try:
                lib.opencc_set_data_path(data_dir.encode("utf-8"))
            except OSError:
                pass
        return lib
    return None


class OpenCCError(Exception):
    """The requested OpenCC conversion could not be set up."""


def open_converter(target: str) -> "OpenCCConverter":
    """Open a converter for `target` — a preset name (`s2tw`, `s2twp`, ...) or a path to a `.json` config.

    `libopencc` is used when the system provides it; otherwise the pure-Python `opencc` package is used.
    Raises `OpenCCError` when neither can serve `target` or when `target` is invalid.
    """
    try:
        resolved = _resolve_config_spec(target)
    except ValueError as exc:
        raise OpenCCError(str(exc)) from exc
    lib = _load_library()
    if lib is not None:
        try:
            return OpenCCConverter(lib, resolved)
        except OpenCCError:
            pass                        # fall through to the Python package
    try:
        opencc_mod = importlib.import_module("opencc")
    except ImportError as exc:
        raise OpenCCError(
            f"OpenCC conversion '{target}' is unavailable: no libopencc and no Python 'opencc' package "
            f"(install opencc-python-reimplemented or opencc: {exc})") from exc
    # A resolved .json path is passed as a path; a preset name is passed by name (the package knows them).
    preset = target.strip().lower()
    py_targets = [resolved] if os.path.isabs(resolved) and os.path.isfile(resolved) else [preset, f"{preset}.json"]
    last = None
    for py_target in py_targets:
        try:
            return OpenCCConverter(opencc_mod.OpenCC(py_target), py_target)
        except Exception as exc:        # the package raises its own errors; try the next form
            last = exc
    raise OpenCCError(f"OpenCC could not open '{target}': {last}")


class OpenCCConverter:
    """One OpenCC converter, safe to share across threads (OpenCC itself is not thread-safe)."""

    def __init__(self, lib_or_module, config: str):
        self._lock = threading.Lock()
        if hasattr(lib_or_module, "opencc_config_from_file"):
            self._lib = lib_or_module
            self._config = lib_or_module.opencc_config_from_file(config.encode("utf-8"))
            if not self._config:
                raise OpenCCError(f"libopencc could not load the config {config!r}")
            self._native = True
        else:
            self._module = lib_or_module      # a python opencc.OpenCC instance
            self._native = False

    def convert(self, text: str) -> str:
        if not text:
            return ""
        with self._lock:
            if self._native:
                source = text.encode("utf-8")
                buffer = ctypes.create_string_buffer(len(source) * 4 + 16)
                written = self._lib.opencc_convert(self._config, source, buffer)
                if written < 0:
                    return text
                return buffer.raw[:written].decode("utf-8", "replace")
            return self._module.convert(text)

    def close(self) -> None:
        with self._lock:
            if self._native and getattr(self, "_config", None):
                self._lib.opencc_config_free(self._config)
                self._config = None


def _is_key_char(ch: str) -> bool:
    """True for characters that may join an OpenCC phrase across a token boundary."""
    if ch.isalpha():
        return True
    category = unicodedata.category(ch)
    return category in ("Lo", "Lm")        # other letters, modifier letters


class OpenCCStreamFilter:
    """Converts streamed text, holding back only the tail that a later token could still re-map.

    Feed it the text of one chunk; it returns the part that is already decided. Anything ambiguous
    stays buffered until a character that cannot be part of a phrase arrives, or `flush()` is called.
    Tool-call payloads go through `notify_tag` / are not fed, so execution payloads are never altered.
    """

    def __init__(self, converter):
        self._converter = converter
        self._buf = ""

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        if piece.isascii():               # ASCII, code, and punctuation are never re-mapped
            out, self._buf = self._buf + piece, ""
            return self._converter.convert(out)
        # The buffered tail plus this piece: convert what cannot change, hold the ambiguous remainder.
        candidate = self._buf + piece
        cut = len(candidate)
        while cut > 0 and _is_key_char(candidate[cut - 1]):
            cut -= 1
        decided, held = candidate[:cut], candidate[cut:]
        self._buf = held
        return self._converter.convert(decided) if decided else ""

    def notify_tag(self, tag_text: str = "") -> str:
        """A tokenizer-level tag is arriving: flush what is buffered, then let the tag through unconverted."""
        return self.flush()

    def flush(self) -> str:
        out, self._buf = self._buf, ""
        return self._converter.convert(out) if out else ""

    def close(self) -> None:
        self._converter.close()


# Tool-argument display-field filter: pause/ask-user dialogs render a tool call's display parameters
# (`question`, `header`, `label`, ...), which the prose filter never sees. Only these whitelisted
# string fields are converted so dialogs read Traditional; execution fields (paths, commands, code,
# ids, ...) pass through byte-for-byte unchanged.
DEFAULT_TOOL_DISPLAY_FIELDS = frozenset((
    "question", "header", "label", "description", "title",
    "hint", "summary", "message", "prompt",
))

_PATH_MARKERS = (":\\", "://", "\\\\")


def _looks_like_path(value: str) -> bool:
    """True for values that read as a file path, UNC share, or URL — never converted."""
    if not value:
        return False
    if value[0] in "/\\~":
        return True
    if any(marker in value for marker in _PATH_MARKERS):
        return True
    return len(value) >= 2 and value[0].isalpha() and value[1] == ":"


class ToolArgDisplayFilter:
    """Converts only the display fields of a tool call's arguments.

    `convert_obj` walks a whole arguments dict (or any nested value); `convert_value(key, v)`
    handles one parameter; `new_stream()` returns an `OpenCCStreamFilter` for a string value that
    streams piece by piece. Field names come from `OPENCC_TOOL_FIELDS` (comma-separated) when set,
    else `fields` or `DEFAULT_TOOL_DISPLAY_FIELDS`.
    """

    def __init__(self, converter, fields=None):
        self._converter = converter
        env = os.environ.get("OPENCC_TOOL_FIELDS", "").strip()
        if env:
            self._fields = frozenset(part.strip() for part in env.split(",") if part.strip())
        else:
            self._fields = frozenset(DEFAULT_TOOL_DISPLAY_FIELDS) if fields is None else frozenset(fields)

    def new_stream(self) -> OpenCCStreamFilter:
        return OpenCCStreamFilter(self._converter)

    def is_display_field(self, key: str | None) -> bool:
        """True when this parameter name is a display field (converted), false for execution fields."""
        return key in self._fields

    def _convert_str(self, value):
        if isinstance(value, str) and value and not _looks_like_path(value):
            return self._converter.convert(value)
        return value

    def convert_value(self, key: str | None, value):
        """One parameter's value: strings under a display field convert (path-like values never do);
        containers are walked so nested display fields convert too."""
        if isinstance(value, str):
            return self._convert_str(value) if key in self._fields else value
        if isinstance(value, dict):
            return {k: self.convert_value(k, v) for k, v in value.items()}
        if isinstance(value, list):
            if key in self._fields:
                return [self._convert_str(x) if isinstance(x, str) else self.convert_value(None, x)
                        for x in value]
            return [self.convert_value(None, x) for x in value]
        return value

    def convert_obj(self, value):
        """Walk a whole arguments dict (recursively; same rules as `convert_value`)."""
        if isinstance(value, dict):
            return {k: self.convert_value(k, v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.convert_value(None, x) for x in value]
        return self.convert_value(None, value)
