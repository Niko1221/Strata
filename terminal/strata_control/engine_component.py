"""Finding the engine package for this machine in a local component folder. There is no download path.

The engine (the C++ `strata` binary and its GPU runtime libraries) is a separate, independently versioned
component. The desktop app and the terminal start whatever is installed in the component folder; nothing here, and
nothing on the start path, fetches an engine. A missing or unusable engine is a typed error that says what to do
(`EngineMissing`, exit code 5, the same family as `acquisition.AcquisitionRefused`) and never an attempt to get one.

Layout (``components_dir()``)::

    <components>/engine/<version>-<platform>-<backend>/
        engine-component.json        the manifest (below)
        strata.exe | strata          the entrypoint (path from the manifest)
        *.dll | *.so                 the GPU runtime libraries, hashed in the manifest too
        BUILD.json                   optional, the engine's own build record

Manifest (``engine-component.json``, schema 2; schema 1 packages still load). packaging/README.md has the full table::

    {"schema_version": 2, "id": "strata-engine", "name": "strata-engine", "version": "0.1.45",
     "platform": "linux-x86_64", "backend": "cuda", "archs": ["sm_86", "compute_89"],
     "min_driver": {"nvidia": "580.65"}, "build_id": "be885026f9-cuda13.0", "min_runtime": "0.1.45",
     "entrypoint": "strata", "files": [{"path": "strata", "sha256": "...", "bytes": 1}, ...],
     "signature": null}                      # S6 fills it; verify_signature() is the hook

Checks, in order, and each one names what failed:

* the manifest parses strictly; file paths are relative, plain, and stay inside the component folder;
* the platform and backend are combinations the project commits to (`components.BACKEND_MATRIX`);
* the backend is the one this machine's GPU needs (detected, or asked for);
* the signature (none yet; a verifier registered by S6 is called, and `STRATA_REQUIRE_SIGNED_COMPONENTS=1` refuses
  an unsigned or unverifiable package);
* every listed file exists with the listed size, and every file's SHA-256 matches (`verify(full=True)`, which is what
  a start does; the quick listing/status path hashes only the entrypoint);
* the runtime that is asking is new enough for `min_runtime`, and the GPU driver (when it can be read) for
  `min_driver`. A package that fails an integrity check is `EngineIntegrityError`: nothing is started.

Nothing here imports anything outside the standard library and `strata_control`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

from strata_control import acquisition, longpath
from strata_control.targets import BACKEND_MATRIX, backend_supported, host_platform

SCHEMA_VERSION = 2
READABLE_SCHEMAS = (1, 2)           # schema 1 (S3's first packages: no archs/min_driver/build_id/signature) still loads
MANIFEST = "engine-component.json"
COMPONENT_ID = "strata-engine"
ENV_DIR = "STRATA_COMPONENTS_DIR"
ENV_BACKEND = "STRATA_ENGINE_BACKEND"
ENV_REQUIRE_SIGNED = "STRATA_REQUIRE_SIGNED_COMPONENTS"
#: The updater's state (``strata update``, ``strata components rollback``) lives in the component folder; the only member the
#: start path reads is ``engine.pinned``: the folder a manual rollback chose, which wins over a newer installed package.
UPDATE_STATE = Path(".updates") / "state.json"

#: the version of the control/runtime that is asking; the app reads it from VERSION when it has one.
RUNTIME_VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"


class EngineMissing(acquisition.AcquisitionRefused):
    """No usable engine component for this machine. Nothing was fetched and nothing will be."""

    code = "engine_component_missing"
    exit_code = 5

    def __init__(self, reason: str, root: Path | None = None, *, problems: list[dict] | None = None, notice: str | None = None):
        self.reason = reason
        self.root = root
        self.problems = problems or []
        self.plain_notice = notice
        where = f" in {root}" if root else ""
        RuntimeError.__init__(
            self,
            (f"{notice} (" if notice else "") + f"No engine for this PC was found{where}: {reason}" + (")" if notice else "") + ". The app never downloads an engine while it "
            f"starts or serves. Download the engine for your GPU with Update engine in the app's Settings, or with "
            f"`strata update` (or `strata install`) in the Terminal, or copy an engine package into the component folder.")
        self.what = "the engine component"
        self.command = "strata install"


class EngineIntegrityError(EngineMissing):
    """A package is installed but is not what its manifest says (a changed or missing file, a bad signature). Nothing
    was started. The message names the file; the fix is to repair or reinstall the component, never to run it anyway."""

    code = "engine_component_integrity"

    def __init__(self, reason: str, root: Path | None = None, *, problems: list[dict] | None = None):
        self.reason = reason
        self.root = root
        self.problems = problems or []
        RuntimeError.__init__(
            self,
            f"The engine package failed its integrity check, so it was not started: {reason}. Repair or reinstall "
            f"the engine component with Update engine in the app's Settings or `strata update` in the Terminal "
            f"(`strata install` also works); the app never downloads one while it runs.")
        self.what = "the engine component"
        self.command = "strata install"


class ComponentProblem(ValueError):
    """One engine package is unusable. The message says why; the caller decides what to do next."""


class IntegrityProblem(ComponentProblem):
    """The package's files or signature do not match its manifest (as opposed to a package for another PC)."""


@dataclass
class EngineComponent:
    id: str
    version: str
    platform: str
    backend: str
    entrypoint: str
    files: tuple[tuple[str, str, int], ...]      # (relative path, sha256, bytes)
    root: Path
    min_runtime: str | None = None
    archs: tuple[str, ...] = ()
    notes: str = ""
    min_driver: dict = field(default_factory=dict)       # {"nvidia": "580.65"}: the oldest driver the build runs on
    build_id: str = ""                                    # which engine build this is (source commit + toolkit)
    variant: str = ""                                     # optional tag when one backend has several builds (cuda13, cuda12)
    signature: dict | None = None                         # S6: {"alg", "key_id", "value"} over signing_payload()
    raw: dict = field(default_factory=dict, repr=False)   # the manifest as read, for the signature check
    shape: str = ""                                       # the engine of one model shape (strata_control/shape_engine.py): its compiled geometry's name; "" for the Strata engine
    local: bool = False                                   # (#5114) built on this computer and added with `strata components add-build`: unsigned, used only when chosen

    @property
    def exe(self) -> Path:
        return self.root / self.entrypoint

    @property
    def cuda_archs(self) -> tuple[str, ...]:
        return tuple(item for item in self.archs if item.startswith(("sm_", "compute_")))

    @property
    def hip_archs(self) -> tuple[str, ...]:
        return tuple(item for item in self.archs if item.startswith("gfx"))

    def to_dict(self) -> dict:
        return {"id": self.id, "version": self.version, "platform": self.platform, "backend": self.backend,
                "entrypoint": self.entrypoint, "exe": str(self.exe), "root": str(self.root),
                "min_runtime": self.min_runtime, "archs": list(self.archs), "min_driver": dict(self.min_driver),
                "build_id": self.build_id, "variant": self.variant, "signed": bool(self.signature), "local": self.local, "file_count": len(self.files), "bytes": sum(item[2] for item in self.files),
                **({"shape": self.shape} if self.shape else {})}


def package_lib_dirs(folder) -> list[str]:
    """The folders an engine package needs on the library path (``PATH`` on Windows, ``LD_LIBRARY_PATH`` elsewhere): its own folder, then
    the ones its BUILD.json names in ``lib_dirs`` (relative; the Windows HIP package keeps the ROCm DLLs in ``rocm/bin``, which
    rocblas.dll's kernel data and ``../.kpack`` are laid out around). Only folders that exist inside the package."""
    folder = Path(folder)
    dirs = [str(folder)]
    try:
        names = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig")).get("lib_dirs") or []
    except (OSError, ValueError, AttributeError):
        names = []
    for name in names:
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            continue
        path = folder / name
        if path.is_dir() and str(path) not in dirs:
            dirs.append(str(path))
    return dirs


# ----------------------------------------------------------------------------------------------- where

def components_dir(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    """The per-user component folder. ``STRATA_COMPONENTS_DIR`` wins (the app and the tests set it)."""
    environ = os.environ if environ is None else environ
    explicit = environ.get(ENV_DIR)
    if explicit:
        return Path(explicit)
    windows = os.name == "nt" if windows is None else windows
    home = Path.home() if home is None else home
    if windows:
        return Path(environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")) / "Strata" / "components"
    return Path(environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")) / "strata" / "components"


def engine_dir(root: Path | None = None) -> Path:
    return (root or components_dir()) / "engine"


def newest_installed_version(root: Path | None = None) -> str | None:
    """The highest engine version in the component folder, or None. A quick scan; nothing is hashed."""
    try:
        found, _ = scan(root)
    except Exception:                                   # noqa: BLE001 - informational only
        return None
    return max((item.version for item in found), key=_version_key, default=None)


def _shape_label(shape: str) -> str:
    """The plain name of a model shape's engine for a line a person reads (shape_engine.label: the model's own name off AMD, never `q4_lite`)."""
    from strata_control import shape_engine
    return shape_engine.label(shape)


def cached_notice(root: Path | None = None) -> str | None:
    """"update available (x.y.z): run `strata update`" from the last explicit check, or None. Reads one small local file; it never
    touches the network, so showing it at a start does not break the rule that only an update step downloads.

    The notice belongs to the versions the check was made for: it is dropped when Control or the installed engine is not the one
    recorded then (an app install, an update, a rollback), and an engine that is not newer than the installed one is never offered."""
    offers = cached_offers(root)
    parts = ([f"engine {offers['engine']}"] if offers.get("engine") else []) + \
            [f"engine {row['version']} for {row.get('title') or _shape_label(shape)}" for shape, row in (offers.get("shapes") or {}).items()] + \
            ([f"app {offers['app']}"] if offers.get("app") else [])
    return f"update available ({', '.join(parts)}): run `strata update`" if parts else None


def cached_offers(root: Path | None = None) -> dict:
    """What the last explicit check found newer, as {"engine": version|None, "app": version|None}; local reads only (the cached
    check, the installed packages), never the network.  The same rules as `cached_notice`: it belongs to the Control and the packages it was made for,
    and a package that is not newer than the installed one is never offered."""
    base = root or components_dir()
    none = {"engine": None, "app": None, "shapes": {}}
    try:
        last = (json.loads((base / UPDATE_STATE).read_text(encoding="utf-8-sig")).get("last_check") or {})
    except (OSError, ValueError, AttributeError):
        return none
    if not isinstance(last, dict):
        return none
    control = runtime_version()
    if "control" in last and last["control"] != control:
        return none
    engine, app = last.get("engine"), last.get("app")
    installed = newest_installed_version(base)
    if "engine_installed" in last and last["engine_installed"] != installed:
        engine = None
    if engine and installed and _version_key(str(engine)) <= _version_key(installed):
        engine = None
    return {"engine": engine or None, "app": app or None, "shapes": _cached_shape_offers(last, base)}


def app_offers(root: Path | None = None) -> dict:
    """`cached_offers` as the app reads it (`update_available` of `strata components engine`). The app has one place for "a newer engine is waiting" (its card, and the
    forced engine step of its one-click update), and it reads only `engine`. A model shape's engine (q4-lite's) is its own component and its newer version sat only under `shapes`,
    so an app-only person was never told of it and its Update never brought it (0.2.28: Control moved to 0.1.75.1, q4-lite stayed 0.1.74). `engine` is therefore also the newest
    version offered for an installed shape when the Strata engine has no offer of its own; `shapes` stays as it is. The Terminal's notices use `cached_offers` and are unchanged."""
    offers = cached_offers(root)
    shapes = offers.get("shapes") or {}
    if not offers.get("engine") and shapes:
        offers = {**offers, "engine": max((row["version"] for row in shapes.values()), key=_version_key)}
    return offers


def _cached_shape_offers(last: dict, base: Path) -> dict:
    """The engines of model shapes (Inkling-2-Mini's) the last check found newer: {shape: {"version", "title", "installed"}}.  Same rules as the Strata engine's: a shape
    engine that is installed now at another version than the one the check was made for, or that is not older than the offer, is not offered."""
    out: dict = {}
    shapes = last.get("shapes")
    if not isinstance(shapes, dict):
        return out
    try:
        from strata_control import shape_engine
    except Exception:                                   # noqa: BLE001 - informational only
        return out
    for shape, row in shapes.items():
        if not isinstance(row, dict) or not shape_engine.valid(shape) or not row.get("version"):
            continue
        backend = row.get("backend")
        any_have = shape_engine.newest_version(shape, base)
        if not any_have:
            continue
        have = shape_engine.newest_version(shape, base, backend=backend) if backend else any_have
        if have != row.get("installed") or (have is not None and _version_key(str(row["version"])) <= _version_key(have)):
            continue
        out[shape] = {"version": str(row["version"]), "title": str(row.get("title") or shape), "installed": have, "bytes": int(row.get("bytes") or 0)}
    return out


def previous_folder(root: Path | None = None) -> str | None:
    """The package folder the last update kept as the version to roll back to, if it is still installed."""
    base = root or components_dir()
    try:
        value = json.loads((base / UPDATE_STATE).read_text(encoding="utf-8-sig"))["engine"]["previous"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(value, str) and value and "/" not in value and "\\" not in value and (engine_dir(base) / value / MANIFEST).is_file():
        return value
    return None


def _cached_withdrawn_entries(root: Path | None = None) -> tuple[dict, ...]:
    """N8: read the signed withdrawn-versions list from the cached verified feed on disk (no network)."""
    try:
        from strata_control import feed_models
        f = feed_models.cached_feed(root)
        return tuple(getattr(f, "withdrawn", ()) or ()) if f is not None else ()
    except Exception:  # noqa: BLE001
        return ()


def _update_state_engine(root: Path | None = None) -> dict:
    try:
        data = json.loads(((root or components_dir()) / UPDATE_STATE).read_text(encoding="utf-8-sig"))
        eng = data.get("engine") if isinstance(data, dict) else None
        return eng if isinstance(eng, dict) else {}
    except (OSError, ValueError):
        return {}


def older_engine_warning(picked: EngineComponent, found: list[EngineComponent], base: Path,
                         reasons: list[str]) -> str | None:
    """N8 (#11075): return a clear warning string when `picked` is older than the newest package on disk, stating why."""
    if not found:
        return None
    newest = max(found, key=lambda item: _version_key(item.version))
    if _version_key(picked.version) >= _version_key(newest.version):
        return None
    eng_state = _update_state_engine(base)
    pin = pinned_folder(base)
    if pin and picked.root.name == pin:
        if eng_state.get("auto_rollback"):
            why = eng_state.get("auto_rollback_reason") or "previous candidate failed before completing a >2-chunk prompt"
            reason = f"auto-rolled back to {pin} ({why})"
        else:
            reason = f"pinned to {pin} (run `strata components use newest` to unpin)"
    else:
        matching = [r for r in reasons if newest.version in r]
        reason = "; ".join(matching[:2]) if matching else f"newer package {newest.version} ({newest.root.name}) did not qualify"
    return (f"warning: running older engine {picked.version} ({picked.root.name}) while {newest.version} "
            f"({newest.root.name}) is installed on disk: {reason}")


def pinned_folder(root: Path | None = None) -> str | None:
    """The package folder a manual rollback pinned, or None. Read-only; a missing or damaged state file means no pin."""
    try:
        data = json.loads(((root or components_dir()) / UPDATE_STATE).read_text(encoding="utf-8-sig"))
        value = data["engine"]["pinned"]
        return value if isinstance(value, str) and value and "/" not in value and "\\" not in value else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ----------------------------------------------------------------------------------------------- manifest

def _version_key(value: str) -> tuple:
    return tuple(int(part) if part.isdigit() else 0 for part in re.split(r"[.\-+]", value))


def _plain_relative(path: str) -> str:
    if not isinstance(path, str) or not path or "\0" in path:
        raise ComponentProblem("a file path is empty")
    for flavour in (PurePosixPath(path), PureWindowsPath(path)):
        if flavour.is_absolute() or flavour.drive or flavour.root:
            raise ComponentProblem(f"file path {path!r} is absolute")
        if ".." in flavour.parts:
            raise ComponentProblem(f"file path {path!r} leaves the component folder")
    return path.replace("\\", "/")


def read_manifest(folder: Path, component_id: str = COMPONENT_ID) -> EngineComponent:
    """The manifest of the package in `folder`. `component_id` is the component the caller expects: the Strata engine (``strata-engine``) or the engine of
    one model shape (``strata-q4-lite``, strata_control/shape_engine.py). A package of one kind is never read as the other: the id and the ``shape`` member
    must agree with it, so an older Control (which only knows ``strata-engine``) refuses a shape engine that was put into its engine folder by hand."""
    path = folder / MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ComponentProblem(f"{MANIFEST} is missing") from None
    except (OSError, ValueError) as exc:
        raise ComponentProblem(f"{MANIFEST} is not valid JSON ({type(exc).__name__})") from None
    if not isinstance(data, dict) or data.get("schema_version") not in READABLE_SCHEMAS:
        raise ComponentProblem(f"{MANIFEST} has an unsupported schema_version")
    schema = data["schema_version"]
    if data.get("id") != component_id or data.get("name", component_id) != component_id:
        raise ComponentProblem(f"{MANIFEST} is not an engine component (id {data.get('id')!r})")
    shape = ""
    if component_id == COMPONENT_ID:
        if data.get("shape"):
            raise ComponentProblem(f"{MANIFEST} is the engine of a model shape, not the Strata engine")
    else:
        from strata_control import shape_engine
        shape = str(data.get("shape") or "")
        if not shape or shape_engine.component_id(shape) != component_id:
            raise ComponentProblem(f"{MANIFEST} names the shape {shape!r}, which is not the one of {component_id}")
    for key in ("version", "platform", "backend", "entrypoint"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise ComponentProblem(f"{MANIFEST} has no {key}")
    if schema >= 2 and (not isinstance(data.get("build_id"), str) or not data["build_id"].strip()):
        raise ComponentProblem(f"{MANIFEST} has no build_id")
    if data["backend"] not in BACKEND_MATRIX:
        raise ComponentProblem(f"unknown backend {data['backend']!r}")
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ComponentProblem(f"{MANIFEST} lists no files")
    parsed = []
    for item in files:
        if not isinstance(item, dict):
            raise ComponentProblem("a file entry is not an object")
        rel = _plain_relative(item.get("path"))
        digest = str(item.get("sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ComponentProblem(f"{rel} has no valid sha256")
        size = item.get("bytes")
        if type(size) is not int or size < 0:
            raise ComponentProblem(f"{rel} has no valid size")
        parsed.append((rel, digest, size))
    entry = _plain_relative(data["entrypoint"])
    if entry not in {item[0] for item in parsed}:
        raise ComponentProblem(f"the entrypoint {entry} is not in the file list")
    if len({item[0] for item in parsed}) != len(parsed):
        raise ComponentProblem(f"{MANIFEST} lists a file twice")
    archs = data.get("archs", data.get("cuda_archs")) or []        # schema 1 called the list cuda_archs
    if not isinstance(archs, list) or not all(isinstance(a, str) and a for a in archs):
        raise ComponentProblem("archs must be a list of strings")
    if schema >= 2 and data["backend"] != "cpu" and not archs:
        raise ComponentProblem(f"{MANIFEST} lists no archs for a {data['backend']} engine")
    driver = data.get("min_driver") or {}
    if not isinstance(driver, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in driver.items()):
        raise ComponentProblem("min_driver must map a vendor to a version string")
    signature = data.get("signature")
    if signature is not None and not (isinstance(signature, dict) and isinstance(signature.get("alg"), str)
                                      and isinstance(signature.get("value"), str)):
        raise ComponentProblem("signature must be null or {alg, key_id, value}")
    return EngineComponent(
        id=data["id"], version=data["version"], platform=data["platform"], backend=data["backend"],
        entrypoint=entry, files=tuple(parsed), root=folder, min_runtime=data.get("min_runtime"),
        archs=tuple(archs), notes=str(data.get("notes") or ""), min_driver=dict(driver),
        build_id=str(data.get("build_id") or ""), variant=str(data.get("variant") or ""), signature=signature,
        raw=data, shape=shape, local=data.get("local") is True and not signature)


def read_manifest_any(folder: Path) -> EngineComponent:
    """The manifest of a package of either kind: the Strata engine, or the engine of a model shape (its id names the shape's component). For the release tools, which
    handle both; the start path asks for the one it wants (read_manifest with the component's id)."""
    try:
        raw_id = json.loads((folder / MANIFEST).read_text(encoding="utf-8-sig")).get("id")
    except (OSError, ValueError, AttributeError):
        raw_id = None
    if isinstance(raw_id, str) and raw_id != COMPONENT_ID:
        from strata_control import shape_engine
        if shape_engine.shape_of_component(raw_id):
            return read_manifest(folder, raw_id)
    return read_manifest(folder)


# ----------------------------------------------------------------------------------------------- signature (S6)

#: A signature verifier is ``fn(payload: bytes, signature: dict, component) -> None``; it raises
#: ``IntegrityProblem`` (or any exception) when the signature does not hold. S6 registers one that checks the project's
#: key; until then there is none, unsigned packages load (unless ``STRATA_REQUIRE_SIGNED_COMPONENTS=1``), and a package
#: that carries a signature nobody can check is reported as "signature not verified", never as verified.
_verifier: Callable[[bytes, dict, "EngineComponent"], None] | None = None


def register_signature_verifier(fn: Callable[[bytes, dict, "EngineComponent"], None] | None) -> None:
    global _verifier
    _verifier = fn


def signing_payload(manifest: dict) -> bytes:
    """The bytes a signature covers: the manifest without its ``signature`` member, as canonical JSON (sorted keys,
    no spaces, UTF-8). The file hashes are inside it, so one signature covers every file."""
    body = {key: value for key, value in manifest.items() if key != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def verify_signature(component: "EngineComponent", environ=None) -> str:
    """"verified", "unsigned" or "unverified" (signed, no verifier yet). Raises IntegrityProblem for a bad signature,
    and for an unsigned or unverifiable package when ``STRATA_REQUIRE_SIGNED_COMPONENTS`` is set."""
    environ = os.environ if environ is None else environ
    required = environ.get(ENV_REQUIRE_SIGNED, "").strip().lower() in ("1", "true", "yes", "on")
    if not component.signature:
        if required:
            raise IntegrityProblem("the package is not signed and this PC requires signed components")
        return "unsigned"
    if _verifier is None:
        # the keys this build trusts (update_keys.json, plus the explicit test-key file) become the verifier on first use, so
        # a signed package is verified on every start without anything having to register it first
        from strata_control import signing
        try:
            signing.ensure_component_verifier()
        except signing.SignatureError as exc:
            raise IntegrityProblem(f"this PC's update keys cannot be read ({exc})") from None
    if _verifier is None:
        if required:
            raise IntegrityProblem("the package is signed but this build cannot check signatures yet")
        return "unverified"
    try:
        _verifier(signing_payload(component.raw), component.signature, component)
    except IntegrityProblem:
        raise
    except Exception as exc:
        raise IntegrityProblem(f"the signature does not verify ({type(exc).__name__}: {exc})") from None
    return "verified"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_settled(path: Path, digest: str) -> str | None:
    """The file's SHA-256, read again once when the first read fails or differs: a file that was just unpacked or is
    being scanned by a virus checker can read short or locked for a moment, and a failure must not be kept (#3488)."""
    actual = None
    for attempt in range(2):
        try:
            actual = _sha256(path)
        except OSError:
            actual = None
        if actual == digest:
            break
        if attempt == 0:
            time.sleep(0.5)
    return actual


#: Files (path, size, modification time in ns, recorded SHA-256) whose content was read in this process and matched. The quick check a listing makes
#: hashes the engine's entrypoint (170 MB on Windows CUDA); the setup screens asked about the engine on every key and read it every time, which is
#: what made `strata launch` take seconds per key on a PC with a slow disk or a virus checker (#6278, #5940). A file that changed has another size or
#: time and is read again; `full=True` (a start) never uses this.
_HASHED_OK: set = set()


def verify(component: EngineComponent, *, full: bool = False, structure_only: bool = False, on_progress=None) -> None:
    """Raise IntegrityProblem unless the files are what the manifest says. `full` hashes every file; without it only
    the entrypoint is hashed (sizes are always checked), once per file as it is on disk (see _HASHED_OK).
    `structure_only` hashes nothing (every file is there, a regular file inside the folder, of the manifest's size; the entrypoint can run):
    the first look `resolve(full=True)` takes at the copies before it hashes the one it picks (#7622).
    Optional `on_progress(done_bytes, total_bytes, rel_path)` reports per-file verification progress (#12397)."""
    # extended-length paths: under a long user name an AMD engine's files pass 259 characters, which Windows (long paths off)
    # reports as "missing" for an ordinary path
    folder = longpath.long_path(component.root)
    root = folder.resolve()
    total_bytes = sum(max(0, int(sz)) for _r, _d, sz in component.files) if on_progress is not None else 0
    done_bytes = 0
    for rel, digest, size in component.files:
        target = folder / rel
        try:
            info = target.lstat()
        except OSError:
            raise IntegrityProblem(f"{rel} is missing") from None
        if target.is_symlink() or not target.is_file():
            raise IntegrityProblem(f"{rel} is not a regular file")
        if not longpath.same_tree(target.resolve(), root):
            raise IntegrityProblem(f"{rel} resolves outside the component folder")
        if info.st_size != size:
            raise IntegrityProblem(f"{rel} is {info.st_size} bytes, the manifest says {size}")
        if (full or rel == component.entrypoint) and not structure_only:
            seen = (str(target), info.st_size, info.st_mtime_ns, digest)
            if not full and seen in _HASHED_OK:
                done_bytes += max(0, int(size))
                if on_progress is not None:
                    on_progress(done_bytes, total_bytes or 1, rel)
                continue                           # the quick check a listing makes: this very file was read and matched a moment ago (#6278)
            actual = _hash_settled(target, digest)
            if actual != digest:
                raise IntegrityProblem(f"{rel} does not match its recorded SHA-256 (expected {digest[:12]}, "
                                       f"found {actual[:12] if actual else 'unreadable'})")
            if len(_HASHED_OK) >= 64:
                _HASHED_OK.clear()
            _HASHED_OK.add(seen)
        done_bytes += max(0, int(size))
        if on_progress is not None:
            on_progress(done_bytes, total_bytes or 1, rel)
    if os.name != "nt" and not os.access(component.exe, os.X_OK):
        raise IntegrityProblem(f"{component.entrypoint} is not executable")


def runtime_version() -> str | None:
    try:
        return RUNTIME_VERSION_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


# ----------------------------------------------------------------------------------------------- the GPU

def split_backend(value) -> tuple[str, str]:
    """(backend, variant) for a name the person typed: "hip-rdna2" is the hip family and its rdna2 package (the way the feed labels an AMD
    package, #4013), "hip" is the family alone, a make's own name is its family ("amd" -> hip, "nvidia" -> cuda, "intel" -> sycl: the words
    `strata launch --backend` takes, so `strata update --backend amd` means the same), any other name is returned as it is with no variant."""
    name = str(value or "").strip().lower()
    if name not in BACKEND_MATRIX and name.startswith("hip-") and len(name) > 4:
        return "hip", name[4:]
    if name not in BACKEND_MATRIX and name in BACKEND_ALIASES:
        return BACKEND_ALIASES[name], ""
    return name, ""


BACKEND_ALIASES = {"nvidia": "cuda", "amd": "hip", "intel": "sycl", "arc": "sycl"}
SAVED_KEY = "engine_backend"


def clean_backend_name(value) -> str:
    """What the person typed for --backend, as an engine family name: 'intel' -> 'sycl', 'NVIDIA' -> 'cuda'; '' when it names none."""
    name = str(value or "").strip().lower()
    name = BACKEND_ALIASES.get(name, name)
    return name if name in ("cuda", "hip", "sycl") else ""


def saved_backend(environ=None) -> str | None:
    """The engine family the person chose with `strata launch --backend` (kept in the settings file), or None. It is ignored when this PC
    has no card of that make (the choice was made on other hardware): the PC's own detection then decides again."""
    try:
        from strata_control import discovery
        value = clean_backend_name(discovery._read_json(discovery.own_settings_file(environ)).get(SAVED_KEY))        # noqa: SLF001
    except Exception:                                    # noqa: BLE001 - a settings file that cannot be read is no choice
        return None
    if not value:
        return None
    here = gpu_makes_present()
    return value if (not here or value in here) else None


def save_backend(value, environ=None) -> Path | None:
    """Keep (or, with a falsy value, forget) the person's engine family choice in the settings file, leaving every other key as it is."""
    from strata_control import discovery
    path = discovery.own_settings_file(environ)
    data = discovery._read_json(path)                    # noqa: SLF001
    name = clean_backend_name(value)
    if name:
        data[SAVED_KEY] = name
    else:
        data.pop(SAVED_KEY, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


_BACKEND_CACHE: dict = {}            # (env override, saved choice, platform, os, cache path) -> (backend, how): the probes run
                                     # tools that cost ~17 ms each when warm and up to 8 s each when cold, and a launch
                                     # asks for the backend hundreds of times (once per model row). The cards do not
                                     # change inside one command, so the answer is kept for the process.
_BACKEND_DISK_TTL_S = 86400          # the cards do not change between commands; a cold driver costs up to 8 s per probe


def _backend_disk_file(environ) -> Path:
    return components_dir(environ) / ".backend-cache.json"


def _backend_disk_read(key, environ):
    try:
        data = json.loads(_backend_disk_file(environ).read_text(encoding="utf-8"))
        if tuple(data.get("key") or ()) == key and time.time() - float(data.get("ts") or 0) < _BACKEND_DISK_TTL_S:
            backend, how = data["result"]
            return (backend, how) if isinstance(backend, (str, type(None))) and isinstance(how, str) else None
    except Exception:                                    # noqa: BLE001 - no cache, no answer: probe as before
        pass
    return None


def _backend_disk_write(key, result, environ) -> None:
    try:
        path = _backend_disk_file(environ)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": list(key), "result": list(result), "ts": time.time()}), encoding="utf-8")
    except Exception:                                    # noqa: BLE001 - the cache is an optimisation, never a failure
        pass


def detect_backend(environ=None) -> tuple[str | None, str]:
    """(backend, how) for this machine: the engine family its GPU needs. Bounded, read-only probes of tools that are
    already installed; ``STRATA_ENGINE_BACKEND`` overrides (the tests and the support desk use it)."""
    use_cache = (environ is None or any(k in environ for k in (ENV_DIR, "LOCALAPPDATA", "XDG_DATA_HOME", "HOME", "USERPROFILE")))
    environ = os.environ if environ is None else environ
    forced = split_backend(environ.get(ENV_BACKEND, ""))[0]      # "hip-rdna2" starts the hip family (the package choice reads the variant)
    if forced:
        if forced not in BACKEND_MATRIX:
            raise ComponentProblem(f"{ENV_BACKEND}={forced!r} is not one of {', '.join(sorted(BACKEND_MATRIX))}")
        return forced, "environment"
    chosen = saved_backend(environ)
    if chosen:
        return chosen, "saved choice"
    if host_platform().startswith("macos"):
        return "metal", "platform"
    if not use_cache:
        return _detect_backend_probes()
    disk_key = (environ.get(ENV_BACKEND, ""), chosen, host_platform(), os.name)
    mem_key = (*disk_key, str(_backend_disk_file(environ)))
    if mem_key in _BACKEND_CACHE:
        return _BACKEND_CACHE[mem_key]
    result = _backend_disk_read(disk_key, environ)
    if result is None:                                   # only a real probe writes the disk entry: a hit must not
        result = _detect_backend_probes()                # slide the timestamp forward and keep the answer (even a
        _backend_disk_write(disk_key, result, environ)   # transient "no GPU tool answered") alive indefinitely
    _BACKEND_CACHE[mem_key] = result
    return result


def _detect_backend_probes() -> tuple[str | None, str]:
    # Windows: the display adapters are the machine's own statement about which cards it has, so they decide first. A leftover
    # nvidia-smi from a card that was taken out, or a toolkit installed for another card, must never outvote them: that is how an
    # AMD PC was given a CUDA engine (#3688). A tool is only asked about a make that has an adapter here.
    adapters = windows_display_adapters() if host_platform().startswith("windows") else []
    present = adapter_makes(adapters)
    if present:
        return _first_make(present), "display adapters"
    probes = (("cuda", ("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")),
              ("hip", ("rocminfo",) if os.name != "nt" else ("hipInfo",)),
              ("sycl", ("sycl-ls",)))
    vendor_of = {"cuda": "10de", "hip": "1002", "sycl": "8086"}
    # only a card of a make Strata has an engine for can say "this PC has no card of that make". A virtual adapter (Microsoft's
    # Virtual Render Driver, vendor 1414, in a Hyper-V GPU-PV guest, #4718) names no make, so it must not hide the NVIDIA card
    # that nvidia-smi still reports inside the guest.
    vendors_here = {a.get("vendor") for a in adapters} & set(vendor_of.values())
    for backend, command in probes:
        if vendors_here and vendor_of[backend] not in vendors_here:
            continue                                  # the adapters list no card of this make: a tool that answers is a leftover
        tool = nvidia_smi_path() if command[0] == "nvidia-smi" else shutil.which(command[0])
        if not tool:
            continue
        try:
            done = subprocess.run([tool, *command[1:]], capture_output=True, timeout=8, text=True, errors="replace",
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0 and (done.stdout or "").strip():
            if backend == "hip" and "gfx" not in done.stdout:
                continue
            if backend == "sycl" and "level_zero" not in done.stdout.lower() and "gpu" not in done.stdout.lower():
                continue
            return backend, command[0]
    found = _drm_vendor_backend() if os.name != "nt" else _windows_vendor_backend()
    if found:
        return found, "sysfs pci vendor" if os.name != "nt" else "display adapters"
    return None, "no GPU tool answered"


def _first_make(makes) -> str:
    """The make Strata uses when a PC has cards of several: NVIDIA, then AMD, then Intel (the order of every probe)."""
    return next(m for m in ("cuda", "hip", "sycl") if m in makes)


def adapter_makes(adapters: list[dict] | None) -> set[str]:
    """The engine families the Windows display adapters call for: cuda (an NVIDIA adapter), hip (an AMD card, not an integrated
    Radeon), sycl (an Intel adapter). Empty when the list is empty. Read-only, nothing is run."""
    makes = set()
    for adapter in adapters or []:
        vendor = adapter.get("vendor")
        if vendor == "10de":
            makes.add("cuda")
        elif vendor == "8086":
            makes.add("sycl")
    if windows_amd_cards(adapters or []):
        makes.add("hip")
    return makes


def gpu_makes_present() -> set[str]:
    """The engine families this PC has a graphics card for, from the display adapters (Windows) or the PCI vendors (Linux); empty
    when that cannot be read. Used to keep an update on the make the installation was built for (#3688)."""
    if os.name == "nt":
        return adapter_makes(windows_display_adapters())
    return _drm_vendor_makes()


def _drm_vendor_makes(root: str = "/sys/class/drm") -> set[str]:
    vendors = set()
    try:
        for card in sorted(Path(root).glob("card[0-9]*")):
            if "-" not in card.name:
                try:
                    vendors.add((card / "device" / "vendor").read_text().strip().lower())
                except OSError:
                    continue
    except OSError:
        return set()
    return {backend for vendor, backend in (("0x10de", "cuda"), ("0x1002", "hip"), ("0x8086", "sycl")) if vendor in vendors}


def wsl_amd_note(backend: str | None, dev_root: str = "/dev", wsl: bool | None = None) -> str | None:
    """Under WSL (the GPU is reached through /dev/dxg, there is no /dev/kfd) the Linux AMD (HIP) engines hang: librocdxg 1.2.2
    never completes a barrier-AND packet, so the first GPU command never returns. A plain sentence with one next step for that
    case, else None. A warning only: the caller goes on (recommend, never force)."""
    if backend != "hip":
        return None
    if wsl is None:
        import platform
        import sys
        wsl = sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower()
    if not wsl or not Path(dev_root, "dxg").exists() or Path(dev_root, "kfd").exists():
        return None
    return ("The AMD engines do not run under WSL yet: the driver layer WSL uses for the card never finishes a GPU command, so the engine "
            "would hang at its first step. Use the Strata app or Terminal for Windows, which run the AMD engine directly.")


#: The most own memory an integrated GPU reports: its BIOS carve-out (a Raphael iGPU reported 512 MiB, #4971). A card below this is not the one this
#: PC's engine is chosen for while another card is present. A card that reports no size (NVIDIA and Intel write no such file) is never called integrated
#: by its missing file; a large unified-memory APU (a Strix Halo with a 32 GiB carve-out) reports a large size and counts as a card.
INTEGRATED_MAX_VRAM_MIB = 2048


def _own_vram(card: Path) -> bool | None:
    """Whether a display adapter has its own memory above `INTEGRATED_MAX_VRAM_MIB`; None when it reports no size. Read-only sysfs."""
    try:
        total = int((card / "device" / "mem_info_vram_total").read_text().strip())
    except (OSError, ValueError):
        return None
    return total > INTEGRATED_MAX_VRAM_MIB * 1024 * 1024


def _drm_vendor_backend(root: str = "/sys/class/drm") -> str | None:
    """Linux without the vendor tools on PATH (a HIP box that runs ROCm from Python wheels has no rocminfo): the PCI
    vendor of the display adapters decides. NVIDIA 0x10de -> cuda, AMD 0x1002 -> hip, Intel 0x8086 -> sycl, in that
    order. An integrated GPU does not decide while another make has a card that is not integrated (#4971: a 512 MiB
    Radeon APU made the whole PC an AMD machine beside the user's Intel Arc); when every card is integrated the old
    order stands. Read-only sysfs, nothing is run."""
    if not os.path.isdir(root):
        return None
    cards: dict[str, list[bool | None]] = {}
    try:
        for card in sorted(Path(root).glob("card[0-9]*")):
            if "-" in card.name:
                continue
            try:
                vendor = (card / "device" / "vendor").read_text().strip().lower()
            except OSError:
                continue
            drv_link = card / "device" / "driver"
            drv = os.path.basename(os.path.realpath(drv_link)) if drv_link.exists() else ""
            # #7264: CUDA cannot run on Linux's nouveau display driver; treat a nouveau-bound NVIDIA card as non-decisive so an
            # Intel Arc or AMD GPU beside it wins, while a PC whose only card is on nouveau still falls back to cuda below.
            own = False if (vendor == "0x10de" and drv == "nouveau") else _own_vram(card)
            cards.setdefault(vendor, []).append(own)
    except OSError:
        return None
    order = (("0x10de", "cuda"), ("0x1002", "hip"), ("0x8086", "sycl"))
    if not any(v in cards for v, _ in order):
        return None
    # a make whose every card is positively integrated (a small own-memory reading) is skipped while another make has a card that is not
    decisive = [v for v, _ in order if any(flag is not False for flag in cards.get(v, []))]
    chosen = decisive[0] if decisive else next(v for v, _ in order if v in cards)
    return dict(order)[chosen]


#: Windows AMD cards by PCI device id (VEN_1002), the same table as setup.py's _WIN_AMD_DID (tests/terminal/test_engine_component.py
#: keeps the two equal): the architecture Strata runs the card as. Integrated Radeons are not in it (the one APU that is supported,
#: Strix Halo, 0x1586, is in WIN_AMD_UMA_IDS), so an integrated Radeon beside a card never counts as "the GPU".
WIN_AMD_DEVICE_ARCH = {0x744C: "gfx1100", 0x7448: "gfx1100", 0x745E: "gfx1100", 0x747E: "gfx1101", 0x7480: "gfx1102",
                       0x7590: "gfx1200", 0x7550: "gfx1201", 0x7551: "gfx1201",
                       0x73BF: "gfx1030", 0x73AF: "gfx1030", 0x73A5: "gfx1030", 0x73A1: "gfx1030", 0x73DF: "gfx1031",
                       0x73FF: "gfx1032", 0x73EF: "gfx1032", 0x73E3: "gfx1032"}
WIN_AMD_UMA_IDS = {0x1586: "gfx1151",                                   # Strix Halo (8060S/8050S/8040S): unified memory, supported
                   0x150E: "gfx1150",                                   # Strix Point (890M/880M): unified memory, supported
                   0x15BF: "gfx1103", 0x15C8: "gfx1103", 0x164F: "gfx1103",  # Phoenix (780M/760M/740M): unified memory, supported
                   0x1900: "gfx1103", 0x1901: "gfx1103"}                # Hawk Point (780M/760M): unified memory, supported
WIN_AMD_IGPU_IDS = {0x1114, 0x1902, 0x164E, 0x1681, 0x1638, 0x1636, 0x15D8, 0x15E7}
_WIN_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def gfx_from_name(name: str) -> str:
    """The AMD architecture a card's marketing name implies ("" when the name says nothing): the fallback when the PCI device id is
    not in the table. Only names Strata knows a gfx for; an integrated Radeon with no supported build still maps (it then simply
    fits no package)."""
    text = re.sub(r"\s+", " ", str(name or "")).upper()
    if "AMD" not in text and "RADEON" not in text and "RYZEN" not in text:
        return ""
    if re.search(r"\b(?:8060S|8050S)\b", text) or "RYZEN AI MAX" in text:
        return "gfx1151"
    if re.search(r"\bR9700\b|\bR97\d\d\b|\bAI PRO R97", text) or re.search(r"\bRX 9070\b", text):
        return "gfx1201"
    if re.search(r"\bRX 906\d\b|\bR96\d\d\b|\bAI PRO R96", text):
        return "gfx1200"
    found = re.search(r"\b(?:RX |W)(7[5-9]\d\d)\b", text)
    if found:
        series = int(found.group(1)) // 100
        return {79: "gfx1100", 78: "gfx1101", 77: "gfx1101", 76: "gfx1102", 75: "gfx1102"}[series]
    if re.search(r"\b(?:780M|760M|740M)\b", text):
        return "gfx1103"
    if re.search(r"\b(?:880M|890M)\b", text):
        return "gfx1150"
    if re.search(r"\b8[46]0M\b", text):
        return "gfx1152"
    found = re.search(r"\bRX (6\d{3})\b", text)
    if found:
        number = int(found.group(1))
        if number >= 6800:
            return "gfx1030"
        if number in (6700, 6750) or "6700 XT" in text:
            return "gfx1031"
        if 6600 <= number < 6700:
            return "gfx1032"
        if number in (6500, 6400):
            return "gfx1034"
    return ""


_CIM_CACHE: dict = {}
CIM_CACHE_SECONDS = 120.0        # one answer (a failed or timed-out one too) serves every caller of this process for this long
_WIN_DISPLAY_GUID = "{4d36e968-e325-11ce-bfc1-08002be10318}"
_CM_GETIDLIST_FILTER_PRESENT = 0x00000100
_CM_GETIDLIST_FILTER_CLASS = 0x00000200
_CR_SUCCESS = 0
_CR_BUFFER_SMALL = 0x0000001A


def _windows_present_adapters_cfgmgr32() -> list[dict]:
    """Direct Win32 cfgmgr32 query for currently present display-class PCI adapters (~0.3 ms, zero subprocesses).
    Replaces spawning Windows PowerShell 5.1 `Get-CimInstance` (12-15 s on dual-vendor laptops, #10418 / #8780).
    Returns [{"vendor", "device", "name": "", "vram_gb": 0.0}, ...] or [] off Windows / on error."""
    if os.name != "nt":
        return []
    try:
        import ctypes
        cm = ctypes.WinDLL("cfgmgr32")
        flags = _CM_GETIDLIST_FILTER_CLASS | _CM_GETIDLIST_FILTER_PRESENT
        get_size = cm.CM_Get_Device_ID_List_SizeW
        get_size.argtypes = [ctypes.POINTER(ctypes.c_ulong), ctypes.c_wchar_p, ctypes.c_ulong]
        get_size.restype = ctypes.c_ulong
        get_list = cm.CM_Get_Device_ID_ListW
        get_list.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong]
        get_list.restype = ctypes.c_ulong
        raw = ""
        for _ in range(2):
            size = ctypes.c_ulong(0)
            if get_size(ctypes.byref(size), _WIN_DISPLAY_GUID, flags) != _CR_SUCCESS or size.value == 0:
                return []
            buf = ctypes.create_unicode_buffer(size.value)
            rc = get_list(_WIN_DISPLAY_GUID, buf, size.value, flags)
            if rc == _CR_SUCCESS:
                raw = ctypes.wstring_at(buf, size.value)
                break
            if rc != _CR_BUFFER_SMALL:
                return []
        else:
            return []
    except (OSError, AttributeError, ValueError):
        return []
    found: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for entry in raw.split("\0"):
        if not entry:
            continue
        match = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", entry, re.I)
        if not match:
            continue
        pair = (match.group(1).lower(), int(match.group(2), 16))
        if pair in seen:
            continue
        seen.add(pair)
        found.append({"vendor": pair[0], "device": pair[1], "name": "", "vram_gb": 0.0})
    return found


def _windows_present_adapters_native() -> list[dict]:
    """Cached per-process wrapper around `_windows_present_adapters_cfgmgr32`."""
    if os.name != "nt":
        return []
    now = time.monotonic()
    hit = _CIM_CACHE.get("present")
    if hit is not None and now - hit[0] < CIM_CACHE_SECONDS:
        return [dict(a) for a in hit[1]]
    found = _windows_present_adapters_cfgmgr32()
    _CIM_CACHE["present"] = (now, found)
    return [dict(a) for a in found]


def _windows_adapters_cim() -> list[dict]:
    """The PowerShell/WMI query below, asked once per process and 2 minutes: one `strata launch --plan` asked it 18 times (17 s on a healthy PC) and, with the WMI
    service stuck, 18 times its 15 s timeout, far beyond the 60 s the app waits for Control (#4975). The adapters do not change inside a command."""
    if os.name != "nt":
        return []
    now = time.monotonic()
    hit = _CIM_CACHE.get("adapters")
    if hit is not None and now - hit[0] < CIM_CACHE_SECONDS:
        return [dict(a) for a in hit[1]]
    found = _windows_adapters_cim_query()
    _CIM_CACHE["adapters"] = (now, found)
    return [dict(a) for a in found]


def _windows_adapters_cim_query() -> list[dict]:
    """Fallback source when native cfgmgr32 or the registry key lists nothing: PowerShell's Win32_VideoController
    (PNPDeviceID has VEN_/DEV_). Prefers PowerShell 7 (`pwsh`, ~0.13 s) over Windows PowerShell 5.1, and uses
    `Get-WmiObject` (~0.09 s) before `Get-CimInstance` (12-15 s on affected laptops, #10418) under PowerShell 5.1.
    Every failure is an empty answer."""
    if os.name != "nt":
        return []
    pwsh = shutil.which("pwsh")
    ps5 = None if pwsh else shutil.which("powershell")
    shell = pwsh or ps5
    if not shell:
        return []
    if pwsh:
        script = "Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.Name + '|' + $_.AdapterRAM }"
    else:
        script = ("$r = @(Get-WmiObject Win32_VideoController -ErrorAction SilentlyContinue); "
                  "if (-not $r) { $r = @(Get-CimInstance Win32_VideoController) }; "
                  "$r | ForEach-Object { $_.PNPDeviceID + '|' + $_.Name + '|' + $_.AdapterRAM }")
    try:
        done = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                              capture_output=True, text=True, errors="replace", timeout=15, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in (done.stdout or "").splitlines():
        match = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", line, re.I)
        if not match:
            continue
        parts = line.split("|")
        ram = int(parts[2]) if len(parts) > 2 and parts[2].strip().isdigit() else 0
        found.append({"vendor": match.group(1).lower(), "device": int(match.group(2), 16),
                      "name": parts[1].strip() if len(parts) > 1 else "",
                      "vram_gb": (ram / 2 ** 30) if ram > 0 else 0.0})
    return found


def windows_display_adapters() -> list[dict]:
    """The display adapters Windows has a driver for: the display-class registry key (readable without admin and without running
    anything), filtered by currently present devices when more than one vendor is listed (#3892, #8780, #10418), then
    Win32_VideoController when the key lists nothing: {"vendor": "10de"|"1002"|"8086"|..., "device": int, "name",
    "vram_gb"}. Empty off Windows or when neither can be read."""
    found = _windows_display_adapters_registry()
    if found:
        # The registry keeps the driver entry of a card that was taken out (#3892, #8780, #12563).
        # Ask native Win32 cfgmgr32 (~0.3 ms, 0 subprocesses) whenever registry adapters exist; fall back to
        # the cached CIM query only when multiple vendors are listed and native returns nothing.
        live = _windows_present_adapters_native()
        if not live and len({a.get("vendor") for a in found} & {"10de", "1002", "8086"}) > 1:
            live = _windows_adapters_cim()
        if live:
            present = {(a["vendor"], a["device"]) for a in live}
            now = [a for a in found if (a["vendor"], a["device"]) in present]
            if now:
                return now
    return found or _windows_adapters_cim()


def _windows_display_adapters_registry() -> list[dict]:
    found: list[dict] = []
    try:
        import winreg
        cls = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WIN_DISPLAY_CLASS)
    except (ImportError, OSError):
        return found
    index = 0
    while True:
        try:
            sub = winreg.EnumKey(cls, index)
        except OSError:
            break
        index += 1
        if not sub.isdigit():
            continue
        try:
            key = winreg.OpenKey(cls, sub)
        except OSError:
            continue
        values = {}
        for name in ("DriverDesc", "MatchingDeviceId", "HardwareInformation.qwMemorySize"):
            try:
                values[name] = winreg.QueryValueEx(key, name)[0]
            except OSError:
                pass
        match = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", str(values.get("MatchingDeviceId") or ""), re.I)
        if not match:
            continue
        memory = values.get("HardwareInformation.qwMemorySize")
        if isinstance(memory, bytes):
            memory = int.from_bytes(memory[:8], "little")
        found.append({"vendor": match.group(1).lower(), "device": int(match.group(2), 16),
                      "name": str(values.get("DriverDesc") or ""),
                      "vram_gb": (int(memory) / 2 ** 30) if isinstance(memory, int) and memory > 0 else 0.0})
    return found


def windows_amd_cards(adapters: list[dict] | None = None) -> list[dict]:
    """The AMD graphics devices Strata supports among the Windows display adapters. Discrete Radeon cards always take
    precedence over integrated UMA APUs when both are present; when only a supported UMA APU (Strix Halo gfx1151,
    Strix Point 890M/880M gfx1150, or Radeon 780M/760M/740M gfx1103) is present, it is returned."""
    discrete = []
    uma = []
    for adapter in (windows_display_adapters() if adapters is None else adapters):
        if adapter.get("vendor") != "1002":
            continue
        device = adapter.get("device")
        d_arch = WIN_AMD_DEVICE_ARCH.get(device) or ""
        u_arch = WIN_AMD_UMA_IDS.get(device) or ""
        if d_arch:
            discrete.append({"arch": d_arch, "name": adapter.get("name", ""), "device": device})
            continue
        if u_arch:
            uma.append({"arch": u_arch, "name": adapter.get("name", ""), "device": device})
            continue
        if device not in WIN_AMD_IGPU_IDS:
            guess = gfx_from_name(adapter.get("name", ""))              # a card whose id is not in the table: its name says
            if guess in ("gfx1151", "gfx1150", "gfx1103", "gfx1152"):
                uma.append({"arch": guess, "name": adapter.get("name", ""), "device": device})
                continue
            if guess or float(adapter.get("vram_gb") or 0) >= 3.0:
                discrete.append({"arch": guess, "name": adapter.get("name", ""), "device": device})
    return discrete if discrete else uma


def _windows_vendor_backend(adapters: list[dict] | None = None) -> str | None:
    """Windows without nvidia-smi / hipInfo on PATH: the display adapters decide, NVIDIA first, then an AMD card (an AMD
    integrated GPU alone is not one), as on Linux. Read-only registry, nothing is run."""
    adapters = windows_display_adapters() if adapters is None else adapters
    if any(a.get("vendor") == "10de" for a in adapters):
        return "cuda"
    if windows_amd_cards(adapters):
        return "hip"
    return None


def cuda_archs_present(environ=None) -> list[str]:
    """``sm_XX`` for each NVIDIA card nvidia-smi reports; empty when it cannot say."""
    found = []
    for line in _smi_query("compute_cap"):
        match = re.fullmatch(r"(\d+)\.(\d+)", line.strip())
        if match:
            found.append(f"sm_{match.group(1)}{match.group(2)}")
    return found


def cuda_cards_present() -> list[dict]:
    """[{"arch": "sm_86", "mib": 24576, "name": "NVIDIA GeForce RTX 3090"}, ...] for each NVIDIA card nvidia-smi reports, in its order (the compute capability, the total memory in MiB and the name; mib 0 when the
    memory field is not a number, e.g. a chip that shares the system memory).  Empty when nvidia-smi cannot say or its three answers do not line up.  Windows and Linux (the same nvidia-smi)."""
    caps, mems, names = _smi_query("compute_cap"), _smi_query("memory.total"), _smi_query("name")
    if not caps or not (len(caps) == len(mems) == len(names)):
        return []
    out = []
    for cap, mem, name in zip(caps, mems, names):
        match = re.fullmatch(r"(\d+)\.(\d+)", cap.strip())
        size = re.match(r"\s*(\d+)\s*(MiB)?\s*$", mem)
        out.append({"arch": f"sm_{match.group(1)}{match.group(2)}" if match else "", "mib": int(size.group(1)) if size else 0, "name": name.strip()})
    return out


def narrow_archs(archs: list[str], devices) -> list[str]:
    """The architectures of the cards a model runs on: `archs` is every NVIDIA card in nvidia-smi order (cuda_archs_present), `devices` their numbers as nvidia-smi gives them.
    No devices named, or none of them is a card of this PC: every card (nothing is judged from a list that cannot be read)."""
    picked = [archs[i] for i in (devices or []) if isinstance(i, int) and 0 <= i < len(archs)]
    return picked or list(archs)


def cuda_archs_of(devices) -> list[str] | None:
    """``sm_XX`` of the named NVIDIA cards (numbers as nvidia-smi gives them), read with each card's own index (#9718): cuda_archs_present() leaves out
    a card whose capability nvidia-smi gives as ``[N/A]``, so a position in its list is not a card number once one row is missing.
    None when it cannot say: nvidia-smi does not answer, none of the numbers is a card of this PC, or a named card's capability is not given
    (the caller then keeps every card, as before; nothing is judged from a row that cannot be read)."""
    table: dict[int, str | None] = {}
    for line in _smi_query("index,compute_cap"):
        index, _, cap = line.partition(",")
        if not index.strip().isdigit():
            continue
        match = re.fullmatch(r"(\d+)\.(\d+)", cap.strip())
        table[int(index.strip())] = f"sm_{match.group(1)}{match.group(2)}" if match else None
    named = [i for i in (devices or []) if isinstance(i, int) and not isinstance(i, bool) and i in table]
    if not named or any(table[i] is None for i in named):
        return None
    return [table[i] for i in named]


def cuda_devices_of_config(cfg) -> list[int] | None:
    """The NVIDIA cards (numbers as nvidia-smi gives them) a run config runs its model on: its "gpu" (one card or a layer split), else its saved card roles (Main / Helper; Off cards left out).
    None when it names none: the engine then takes its own default card, which is not known here (#8520)."""
    if not isinstance(cfg, dict):
        return None
    try:
        from strata_control import gpu_roles
        roles, _ = gpu_roles.saved_roles(cfg)
        raw = cfg.get("gpu")
        items = raw if isinstance(raw, (list, tuple)) else ([] if raw is None or raw == "" else str(raw).split(","))
        named = [int(str(x).strip()) for x in items if str(x).strip() != ""]
        if roles is not None and not named:
            named = gpu_roles.engine_order(roles)
        return named or None
    except (ValueError, TypeError, ImportError):
        return None


def arch_covers_every(archs, present: list[str]) -> bool:
    """Whether a build with `archs` holds code for EVERY card of `present` (a card it has no code for cannot start the model: "no kernel image is available").  True when the cards are not known."""
    cards = [item for item in present if item.startswith("sm_") and item[3:].isdigit()]
    return not cards or all(arch_covers(archs, [card]) for card in cards)


def hip_archs_present(kfd_root: str | None = None) -> list[str]:
    """``gfxNNNN`` for each AMD GPU the Linux kernel driver lists (``gfx_target_version`` is MMmmss: gfx1201 = 120001,
    gfx1103 = 110003, gfx90a = 90010); Windows: from the display adapters' PCI ids (integrated Radeons left out); empty when
    it cannot say (no amdgpu/kfd, no permission, an id not in the table)."""
    if kfd_root is None:
        if os.name == "nt":
            return sorted({c["arch"] for c in windows_amd_cards() if c["arch"]})
        kfd_root = "/sys/class/kfd/kfd/topology/nodes"
    found = []
    try:
        nodes = sorted(Path(kfd_root).iterdir())
    except OSError:
        return []
    for node in nodes:
        try:
            for line in (node / "properties").read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition(" ")
                if key == "gfx_target_version" and value.strip().isdigit() and int(value) > 0:
                    number = int(value)
                    found.append(f"gfx{number // 10000}{number // 100 % 100:x}{number % 100:x}")
        except OSError:
            continue
    return found


def hip_archs_from_pci(drm_root: str = "/sys/class/drm", lspci: bool = True) -> list[str]:
    """Linux, third probe for the AMD architectures when the kernel driver's topology (hip_archs_present) and rocminfo said nothing (no
    /sys/class/kfd access in an AppImage or a container, no ROCm tools installed): the PCI ids of the AMD display devices, in sysfs
    (``card0/device/{vendor,device}``) and then ``lspci -nn`` (``[1002:744c]``), mapped through the same tables the Windows probe uses.
    An integrated Radeon and an id the tables do not know give nothing. Read-only; empty when it cannot say."""
    ids: list[int] = []
    try:
        for card in sorted(Path(drm_root).glob("card[0-9]*")):
            if "-" in card.name:                                            # card0-DP-1 and the like are connectors
                continue
            try:
                vendor = (card / "device" / "vendor").read_text().strip().lower()
                device = (card / "device" / "device").read_text().strip().lower()
            except OSError:
                continue
            if vendor == "0x1002" and device.startswith("0x"):
                ids.append(int(device, 16))
    except OSError:
        pass
    if not ids and lspci and os.name != "nt":
        tool = shutil.which("lspci")
        if tool:
            try:
                done = subprocess.run([tool, "-nn"], capture_output=True, text=True, errors="replace", timeout=10)
                for line in (done.stdout or "").splitlines():
                    if re.search(r"VGA|Display|3D", line):
                        found = re.search(r"\[1002:([0-9a-f]{4})\]", line, re.I)
                        if found:
                            ids.append(int(found.group(1), 16))
            except (OSError, subprocess.SubprocessError):
                pass
    discrete = sorted({WIN_AMD_DEVICE_ARCH[i] for i in ids if i in WIN_AMD_DEVICE_ARCH})
    if discrete:
        return discrete
    return sorted({WIN_AMD_UMA_IDS[i] for i in ids if i in WIN_AMD_UMA_IDS})


_SMI_CACHE: dict = {}
SMI_CACHE_SECONDS = 30.0         # a card's capability and the driver version do not change inside one command


def _smi_query(field_name: str) -> list[str]:
    """nvidia-smi for one field, asked once per process and 30 s: one `strata launch --plan` on Windows with an engine installed started it 19 times (10 for the
    compute capability, 9 for the driver version), and a stuck driver would have cost its 8 s timeout each time. A failed answer is kept for the same time."""
    now = time.monotonic()
    hit = _SMI_CACHE.get(field_name)
    if hit is not None and now - hit[0] < SMI_CACHE_SECONDS:
        return list(hit[1])
    found = _smi_query_now(field_name)
    _SMI_CACHE[field_name] = (now, found)
    return list(found)


def _driver_store_smi(base: str | None = None) -> str | None:
    """#4718: in a Hyper-V GPU-PV guest the NVIDIA driver is copied from the host into C:\\Windows\\System32\\HostDriverStore\\FileRepository\\nv*\\ and
    nothing puts that folder on PATH, so `nvidia-smi` is not found although it works there.  The newest nvidia-smi.exe of that store, or None.
    Plain string paths (no pathlib): the tests set os.name to "nt" on Linux."""
    import glob
    root = base or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "HostDriverStore", "FileRepository")
    try:
        found = sorted(glob.glob(os.path.join(root, "nv*", "nvidia-smi.exe")), key=os.path.getmtime, reverse=True)
    except OSError:
        return None
    return found[0] if found else None


def nvidia_smi_path() -> str | None:
    """nvidia-smi on PATH, else (Windows only) the one in the driver store of a GPU-PV guest; None when there is none."""
    tool = shutil.which("nvidia-smi")
    if tool:
        return tool
    return _driver_store_smi() if os.name == "nt" else None


def _smi_query_now(field_name: str) -> list[str]:
    tool = nvidia_smi_path()
    if not tool:
        return []
    try:
        done = subprocess.run([tool, f"--query-gpu={field_name}", "--format=csv,noheader"], capture_output=True,
                              timeout=8, text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in (done.stdout or "").splitlines() if line.strip()] if done.returncode == 0 and done.stdout else []


def nvidia_driver_version() -> str | None:
    """The NVIDIA driver version nvidia-smi reports (the oldest one when several cards disagree); None when unreadable."""
    versions = _smi_query("driver_version")
    if not versions:                      # Linux without nvidia-smi (Fedora: it is in xorg-x11-drv-nvidia-cuda): the kernel module says
        try:
            found = re.search(r"Kernel Module\s+(\d+(?:\.\d+)+)", Path("/proc/driver/nvidia/version").read_text())
            versions = [found.group(1)] if found else []
        except OSError:
            versions = []
    return min(versions, key=_version_key) if versions else None


def _capability(number: str) -> tuple[int, int]:
    """``86`` -> (8, 6), ``120`` -> (12, 0): the last digit is the minor version."""
    return int(number[:-1] or 0), int(number[-1])


def arch_covers(archs, present: list[str]) -> bool:
    """Whether a build with `archs` (``sm_86`` = machine code for that card, ``compute_89`` = PTX that any card of
    that generation or newer can JIT) can run on at least one of the `present` cards (``sm_XX``).
    Machine code also runs on a card of the same major version with an equal or newer minor version (CUDA's cubin
    compatibility rule): ``sm_86`` code runs on an ``sm_89`` card (RTX 40) but not on ``sm_80`` (older minor),
    ``sm_90`` (other major) or ``sm_75``; ``sm_120`` code runs on ``sm_121``."""
    cards = {item[3:] for item in present if item.startswith("sm_") and item[3:].isdigit()}
    if not cards:
        return True              # cannot tell: not a refusal
    for arch in archs:
        kind, _, number = arch.partition("_")
        if not number.isdigit():
            continue
        if kind == "sm" and any(number == card or (len(number) > 1 and len(card) > 1 and _capability(card)[0] == _capability(number)[0]
                                                   and _capability(card)[1] >= _capability(number)[1]) for card in cards):
            return True
        if kind == "compute" and any(int(card) >= int(number) for card in cards):
            return True
    return False


def arch_native(archs, present: list[str]) -> bool:
    """Whether a build with `archs` holds machine code made for one of the `present` cards itself (``sm_89`` on an ``sm_89`` card),
    not only code that runs there through the same-major rule of `arch_covers` (``sm_86`` on an RTX 40) or as PTX. Only a tie-breaker
    between packages that fit equally: a package with the card's own image is taken first (#3935)."""
    cards = {item[3:] for item in present if item.startswith("sm_") and item[3:].isdigit()}
    return any(arch.startswith("sm_") and arch[3:] in cards for arch in archs)


# ----------------------------------------------------------------------------------------------- resolve

def scan(root: Path | None = None, component_id: str = COMPONENT_ID) -> tuple[list[EngineComponent], list[dict]]:
    """Every readable engine package in the folder, and the ones that were not (with the reason). `component_id`: see read_manifest."""
    folder = engine_dir(root)
    found, problems = [], []
    try:
        entries = sorted(item for item in folder.iterdir() if item.is_dir() and not item.name.startswith("."))
    except OSError:
        return [], []
    for entry in entries[:64]:
        try:
            found.append(read_manifest(entry, component_id))
        except ComponentProblem as exc:
            problems.append({"folder": str(entry), "problem": str(exc)})
    return found, problems


def driver_notice(have: str | None, need: str) -> str:
    """The plain sentence for an NVIDIA driver that is too old for every engine on this PC."""
    major = str(need).split(".")[0]
    how = ("download it from nvidia.com/drivers" if os.name == "nt" else
           "on Ubuntu open Software & Updates > Additional Drivers, or run: sudo ubuntu-drivers install")
    return (f"Your NVIDIA graphics driver ({have}) is too old for Strata. Install driver {major} or newer ({how}), "
            "restart the computer and open Strata again.")


#: The AMD card families a person knows by the box they bought, for the one plain line when a build is for another family.
HIP_FAMILIES = (("RX 9000", ("gfx1200", "gfx1201")), ("RX 7000", ("gfx1100", "gfx1101", "gfx1102")), ("RX 6000", ("gfx1030", "gfx1031", "gfx1032")),
                ("Ryzen AI Max", ("gfx1151",)), ("Ryzen AI 300", ("gfx1150",)), ("Radeon 780M", ("gfx1103",)),
                ("Radeon 860M / 840M", ("gfx1152",)))   # Krackan Point: supported since this version, unvalidated


def hip_family(arch: str) -> str:
    return next((name for name, archs in HIP_FAMILIES if arch in archs), arch)


#: AMD architectures no ready-made engine package of this release covers. Empty since 0.2.2: the RX 6000 series (gfx1030 / gfx1031; gfx1032 from 0.2.16) has
#: its own package (Linux `rx6000`, Windows `rdna2`; built, not tested on a real RX 6000 card). The mechanism stays for the next card family
#: that has none: a family in this table gets the plain "no ready-made engine" line instead of "Ask for the X build".
NO_PACKAGE_HIP: dict[str, str] = {}
NO_PACKAGE_SENTENCE = ("This release has no ready-made Strata engine for the AMD {0} series. Strata can only run on it with an engine built for "
                       "that card (docs/AMD_HIP.md, \"RDNA2\").")


def no_package_note(archs) -> str | None:
    """One plain sentence when some of these architectures (gfx1030 ...) have no ready-made package in this release, else None."""
    families = sorted({NO_PACKAGE_HIP[a] for a in archs if a in NO_PACKAGE_HIP})
    return NO_PACKAGE_SENTENCE.format(" and ".join(families)) if families else None


def hip_preference(archs) -> int:
    """Tie-break between two AMD engine packages of one version that both cover a PC (a computer with an RX 7900 beside an RX 6800): the
    RX 6000 package (gfx103x code only) never wins over another family's, so adding it changed nothing for a PC that was served before."""
    archs = [str(a) for a in archs or ()]
    return 0 if archs and all(a.startswith("gfx103") for a in archs) else 1


#: AMD chips that share the system memory (an iGPU): a card with memory of its own is preferred over them, and an engine build that has
#: code only for such a chip does not "fit" a PC that also has a discrete card (#6650: an RX 7900 build chosen for an R9700 beside a 780M).
HIP_IGPU_ARCHS = ("gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c")


def _gfx_base(arch) -> str:
    return str(arch or "").split(":", 1)[0].strip().lower()


def hip_counted(present, main: str = "") -> list[str]:
    """The AMD architectures an engine build has to cover on this PC: the discrete cards, or every card when the PC has only integrated
    ones (a Strix Halo alone), or just  when that is an integrated chip the person chose. An iGPU beside a discrete card does not count: the model runs on the discrete card, and a build with code for the
    iGPU only would start and give garbage or be refused there (#6650)."""
    base = [a for a in (_gfx_base(x) for x in present or ()) if a]
    if _gfx_base(main) in HIP_IGPU_ARCHS and _gfx_base(main) in base:      # the person pointed the model at the integrated chip (HIP_VISIBLE_DEVICES)
        return [_gfx_base(main)]
    discrete = [a for a in base if a not in HIP_IGPU_ARCHS]
    return discrete or base


def hip_covers_main(archs, main: str) -> int:
    """1 when the build has code for the card the model will run on (`hip_main_arch`), else 0 (also 0 when that card is not known)."""
    wanted = _gfx_base(main)
    return 1 if wanted and any(_gfx_base(a) == wanted for a in archs or ()) else 0


def hip_cards_present(kfd_root: str | None = None) -> list[dict]:
    """Linux: ``[{"index", "arch", "vram_gb", "cus"}]`` for each AMD GPU of the kernel driver's topology, numbered as the HIP runtime numbers them
    (GPU nodes in node order). ``vram_gb`` is 0.0 when the memory banks cannot be read. Empty when there is no topology."""
    root = Path(kfd_root or "/sys/class/kfd/kfd/topology/nodes")
    try:
        nodes = sorted((n for n in root.iterdir() if n.name.isdigit()), key=lambda n: int(n.name))
    except OSError:
        return []
    cards: list[dict] = []
    for node in nodes:
        try:
            props = dict(line.split(None, 1) for line in (node / "properties").read_text(encoding="utf-8").splitlines() if len(line.split(None, 1)) == 2)
            version, simd = int(props.get("gfx_target_version", "0")), int(props.get("simd_count", "0"))
            simd_per_cu = int(props.get("simd_per_cu", "0"))
        except (OSError, ValueError):
            continue
        if version <= 0 or simd <= 0:
            continue
        vram = 0
        try:
            for bank in sorted((node / "mem_banks").iterdir()):
                text = dict(line.split(None, 1) for line in (bank / "properties").read_text(encoding="utf-8").splitlines() if len(line.split(None, 1)) == 2)
                if str(text.get("heap_type", "")).strip() in ("1", "2"):
                    vram += int(str(text.get("size_in_bytes", "0")).strip() or 0)
        except (OSError, ValueError):
            pass
        cards.append({"index": len(cards), "arch": f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}", "vram_gb": vram / 2 ** 30,
                      "cus": simd // simd_per_cu if simd_per_cu > 0 else 0})   # 0 when the topology does not say
    return cards


def hip_main_arch(cards: list[dict], environ=None) -> str:
    """The architecture of the card the model runs on when the person has not said otherwise: the first card of HIP_VISIBLE_DEVICES /
    ROCR_VISIBLE_DEVICES, else a discrete card before an integrated one, then the most memory (the order setup's ``amd_rank`` uses).
    "" when `cards` is empty."""
    cards = [c for c in cards or () if isinstance(c, dict) and c.get("arch")]
    if not cards:
        return ""
    env = os.environ if environ is None else environ
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        first = str(env.get(name) or "").split(",", 1)[0].strip()
        if first.isdigit():
            picked = [c for c in cards if int(c.get("index", -1)) == int(first)]
            if picked:
                return _gfx_base(picked[0]["arch"])
    best = min(cards, key=lambda c: (_gfx_base(c["arch"]) in HIP_IGPU_ARCHS, -round(float(c.get("vram_gb") or 0)), int(c.get("index", 0))))
    return _gfx_base(best["arch"])


def hip_environ(devices, environ=None):
    """The environment `hip_main_arch` reads for a start whose run config names its cards (`devices`, the config's "gpu"): the first named card as
    HIP_VISIBLE_DEVICES, the same way the install's and the launch's package step tell the package choice which card (QA34-AMD-d).  A person's own
    HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES still wins; None (= os.environ) when the config names no card (RC34-X5-03: with the RX 6000 and
    the RX 7000 build of one version installed, a start on the 6700 XT ran the 7900 XT's build)."""
    env = os.environ if environ is None else environ
    if any(str(env.get(name) or "").strip() for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
        return None if environ is None else environ
    first = next(iter(devices or ()), None)
    if first is None or not str(first).strip().isdigit():
        return None if environ is None else environ
    return {**env, "HIP_VISIBLE_DEVICES": str(int(str(first).strip()))}


def arch_notice(built: tuple[str, ...], here: list[str]) -> str:
    """The plain sentence for an AMD engine that has code for other cards than this computer's (a tester build for another card)."""
    if here and all(a in NO_PACKAGE_HIP for a in here):      # asking for "the RX 6000 build" would send the person to one that does not exist
        have = sorted({hip_family(a) for a in here})
        return (f"This computer has an AMD {' and '.join(have)} card ({', '.join(sorted(set(here)))}). {no_package_note(here)}")
    built_for = sorted({hip_family(a) for a in built})
    have = sorted({hip_family(a) for a in here})
    make = lambda names: " and ".join(names)  # noqa: E731
    return (f"This build of Strata is for AMD {make(built_for)} cards. This computer has an AMD {make(have)} card ({', '.join(sorted(set(here)))}). "
            f"Ask for the {make(have)} build.")


RELEASES_URL = "https://github.com/Niko1221/Strata/releases"
MAKE_NAMES = {"cuda": "NVIDIA", "hip": "AMD", "sycl": "Intel"}


def wrong_make_notice(built: str, archs: tuple[str, ...], here: str) -> str:
    """The plain sentence for a build made for another make of graphics card than this computer has (an AMD build on an NVIDIA PC)."""
    families = sorted({hip_family(a) for a in archs if any(a in group for _, group in HIP_FAMILIES)})
    built_for = f"AMD {' and '.join(families)}" if built == "hip" and families else MAKE_NAMES.get(built, built)
    make = MAKE_NAMES.get(here, here)
    return f"This Strata is for {built_for} cards. Your PC has an {make} card: download the {make} version from {RELEASES_URL}"


def _folder_world(folder: Path, *, stat_entrypoints: bool = False) -> tuple:
    """Cheap fingerprint of one `engine/` folder: each entry's name, manifest SHA-256, and (when `stat_entrypoints`)
    its entrypoint lstat `(size, mtime_ns)`. Never walks the package's full file list."""
    packages = []
    try:
        items = sorted(folder.iterdir(), key=lambda p: p.name)
    except OSError:
        return ()
    for item in items:
        try:
            raw = (item / MANIFEST).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if stat_entrypoints:
                ep_stat = None
                try:
                    ep = json.loads(raw.decode("utf-8-sig")).get("entrypoint")
                    if isinstance(ep, str) and ep:
                        st = (longpath.long_path(item) / ep).lstat()
                        ep_stat = (st.st_size, st.st_mtime_ns)
                except (OSError, ValueError, AttributeError):
                    ep_stat = False
                packages.append((item.name, digest, ep_stat))
            else:
                packages.append((item.name, digest))
        except OSError:
            packages.append((item.name, None, None) if stat_entrypoints else (item.name, None))
    return tuple(packages)


def _feed_cache_stat(base: Path, component_id: str = COMPONENT_ID) -> tuple | None:
    """Stat of the cached signed feed file (for withdrawn-version checks in `resolve`), or None."""
    try:
        from strata_control import feed_models
        feed_root = base.parents[1] if component_id != COMPONENT_ID and len(base.parents) >= 2 else base
        info = feed_models.cache_file(feed_root).stat()
        return (info.st_mtime_ns, info.st_size)
    except Exception:  # noqa: BLE001
        return None


def engine_world(root: Path | None = None, *, include_shapes: bool = False, stat_entrypoints: bool = False) -> tuple:
    """A cheap fingerprint of everything `resolve()` and `status()` read on disk (#9631, #11807): each package
    folder's name and manifest SHA-256 (plus entrypoint lstat when `stat_entrypoints=True`), and `update-state.json`'s
    stat. With `include_shapes=True`, also includes every `shapes/<shape>/engine` folder so `Catalog.engine_world()`
    and `status()` share one implementation. Small reads only — never walks a package's 1,000+ manifest entries."""
    base = Path(root) if root is not None else components_dir()
    folders: list[tuple[str, Path]] = [("", engine_dir(base))]
    if include_shapes:
        try:
            from strata_control import shape_engine
            folders += [(shape.name, engine_dir(shape_engine.root(shape.name, base)))
                        for shape in sorted((p for p in shape_engine.shapes_dir(base).iterdir()
                                             if shape_engine.valid(p.name) and p.is_dir()),
                                            key=lambda p: p.name)]
        except Exception:                                    # noqa: BLE001 - no model shapes here, or nothing that reads as one
            pass
    world: list = [(where, _folder_world(folder, stat_entrypoints=stat_entrypoints)) for where, folder in folders]
    try:
        info = (base / UPDATE_STATE).stat()
        world.append((info.st_mtime_ns, info.st_size))
    except OSError:
        world.append(None)
    return tuple(world)


#: Per-process memo of `resolve(full=False)` (#11807): `models list --installed` inspects every run config and used to
#: re-walk every file of every installed engine package for every config (77 s on AMD with many packages). Keyed by
#: (components_dir, component_id, target, backend, cards, driver, runtime, program, signing/feed state, engine_world)
#: so any manifest, entrypoint, pin, feed, backend, card, or program change invalidates automatically. `full=True`
#: never uses this cache.
_RESOLVE_CACHE: dict = {}
_RESOLVE_CACHE_MAX = 64


def clear_resolve_cache() -> None:
    """Drop all cached `resolve(full=False)` results."""
    _RESOLVE_CACHE.clear()


def _clone_missing(exc: EngineMissing) -> EngineMissing:
    if isinstance(exc, EngineIntegrityError):
        return EngineIntegrityError(exc.reason, exc.root, problems=[dict(p) for p in exc.problems])
    dup = EngineMissing(exc.reason, exc.root, problems=[dict(p) for p in exc.problems],
                        notice=getattr(exc, "plain_notice", None))
    if hasattr(exc, "missing_program"):
        dup.missing_program = exc.missing_program
    if hasattr(exc, "driver_notice"):
        dup.driver_notice = exc.driver_notice
    return dup


def _store_resolve_cache(key: tuple, entry: tuple) -> None:
    if len(_RESOLVE_CACHE) >= _RESOLVE_CACHE_MAX:
        _RESOLVE_CACHE.clear()
    _RESOLVE_CACHE[key] = entry


def resolve(root: Path | None = None, *, backend: str | None = None, target: str | None = None,
            full: bool = False, runtime: str | None = None, component_id: str = COMPONENT_ID, cuda_devices=None, program: str | None = None) -> EngineComponent:
    """The engine to start on this machine, or `EngineMissing` / `EngineIntegrityError`. Never downloads, never creates
    the folder. `full=True` hashes every file of the engine it returns (a start does; the copies it does not pick are only looked at, #7622); the default is the quick check the listings use.
    `cuda_devices`: the NVIDIA cards (nvidia-smi numbers) the model will run on, when the run config names them: the build must hold code for them, and of two builds that do the
    one for the newer driver wins; without them every card of the PC counts and a build with code for all of them goes first (#8520). `program`: the sibling program a run config names
    (`component:strata-q4-lite/strata-q4-lite`); only a package that holds it is usable, and the pin is applied among those."""
    base = root or components_dir()
    target = target or host_platform()
    world = engine_world(base, stat_entrypoints=True) if not full else None
    has_entries = bool(world[0][1]) if world is not None else True
    found: list[EngineComponent] | None = None
    problems: list[dict] | None = None
    if full or not has_entries:
        found, problems = scan(base, component_id)
        if not found and not problems:
            msg = "the component folder holds no engine package"
            if component_id == COMPONENT_ID and (base / "shapes").is_dir():
                # #10788: shapes/* engines exist (e.g. Qwen4 q4_lite) but generic components/engine/ is absent.
                try:
                    has_shapes = any((p / "engine").is_dir() and any((p / "engine").iterdir()) for p in (base / "shapes").iterdir() if p.is_dir())
                except OSError:
                    has_shapes = False
                if has_shapes:
                    msg += " (only model-specific shape engines were found under shapes/; run `strata update --want-engine` to install the generic engine)"
            raise EngineMissing(msg, base)
    wanted = split_backend(backend)[0] or None if backend else backend     # "amd" / "hip-rx6000" name the hip family
    how = "requested"
    if wanted is None:
        wanted, how = detect_backend()
    if wanted is None:
        # no GPU tool answered: only a CPU engine can be started
        wanted = "cpu"
    archs_here = narrow_archs(cuda_archs_present(), cuda_devices) if wanted == "cuda" else []
    driver_here = nvidia_driver_version() if wanted == "cuda" else None
    hip_here = hip_archs_present() if wanted == "hip" else []
    if wanted == "hip" and not hip_here and os.name != "nt":
        hip_here = hip_archs_from_pci()
    hip_here_base = set(hip_counted(hip_here))            # the discrete cards; the iGPU only when it is the only one (#6650)
    hip_main = hip_main_arch(hip_cards_present(), hip_environ(cuda_devices)) if (wanted == "hip" and len(hip_here_base) > 1) else ""
    have_runtime = runtime if runtime is not None else runtime_version()
    cache_prefix = None
    if not full:
        require_signed = os.environ.get(ENV_REQUIRE_SIGNED, "").strip().lower() in ("1", "true", "yes", "on")
        feed_stat = _feed_cache_stat(base, component_id)
        cache_prefix = (str(base), component_id, target, wanted, how, have_runtime,
                        tuple(archs_here), driver_here, tuple(hip_here), hip_main,
                        program or "", require_signed, feed_stat, world)
        hit = _RESOLVE_CACHE.get(cache_prefix + (id(_verifier),))
        if hit is not None:
            if hit[0] == "ok":
                return copy.copy(hit[1])
            raise _clone_missing(hit[1])
    if found is None:
        found, problems = scan(base, component_id)
        if not found and not problems:
            msg = "the component folder holds no engine package"
            if component_id == COMPONENT_ID and (base / "shapes").is_dir():
                try:
                    has_shapes = any((p / "engine").is_dir() and any((p / "engine").iterdir()) for p in (base / "shapes").iterdir() if p.is_dir())
                except OSError:
                    has_shapes = False
                if has_shapes:
                    msg += " (only model-specific shape engines were found under shapes/; run `strata update --want-engine` to install the generic engine)"
            exc = EngineMissing(msg, base)
            if cache_prefix is not None:
                _store_resolve_cache(cache_prefix + (id(_verifier),), ("err", _clone_missing(exc)))
            raise exc
    usable, reasons, broken = [], [], []
    compatible, driver_blocked, arch_blocked, program_blocked = 0, [], [], []
    for item in found:
        label = f"{item.version} {item.platform}-{item.backend}"
        if item.platform != target:
            reasons.append(f"{label} is for {item.platform}, this PC is {target}")
            continue
        ok, why = backend_supported(item.backend, target)
        if not ok:
            reasons.append(f"{label}: {why}")
            continue
        if item.backend != wanted:
            reasons.append(f"{label} is a {item.backend} engine, this PC needs {wanted} ({how})")
            continue
        compatible += 1
        if item.min_runtime and have_runtime and _version_key(have_runtime) < _version_key(item.min_runtime):
            reasons.append(f"{label} needs control {item.min_runtime} or newer, this is {have_runtime}")
            continue
        if item.cuda_archs and archs_here and not arch_covers(item.cuda_archs, archs_here):
            reasons.append(f"{label} has code for {', '.join(item.cuda_archs)}, this PC's GPU is "
                           f"{', '.join(archs_here)}")
            continue
        if item.hip_archs and hip_here_base and not ({a.split(":", 1)[0].lower() for a in item.hip_archs} & hip_here_base):
            reasons.append(f"{label} has code for {', '.join(item.hip_archs)}, this PC's GPU is "
                           f"{', '.join(hip_here)}")
            arch_blocked.append(item)
            continue
        need = item.min_driver.get("nvidia")
        if need and driver_here and _version_key(driver_here) < _version_key(need):
            reasons.append(f"{label} needs NVIDIA driver {need} or newer, this PC has {driver_here}")
            driver_blocked.append(need)
            continue
        try:
            verify_signature(item)
            verify(item, full=full, structure_only=full)       # a start hashes the engine it picks, not every copy that fits (#7622)
        except ComponentProblem as exc:
            reasons.append(f"{label}: {exc}")
            broken.append(f"{label}: {exc}")
            continue
        # N8: never start an engine version listed in the signed feed's withdrawn list.
        try:
            from strata_control import feed as _feedmod
            _w_entries = _cached_withdrawn_entries(base.parents[1] if item.shape and len(base.parents) >= 2 else base)
            _w_why = _feedmod.withdrawn_reason(_w_entries, version=item.version, component=item.id, shape=item.shape)
            if _w_why:
                reasons.append(f"{label}: withdrawn in the signed feed ({_w_why})")
                continue
        except Exception:  # noqa: BLE001
            pass
        if program and not program_path(item.exe, program).is_file():       # a run config that names a sibling program: only a package that holds it can start that config.
            reasons.append(f"{label} has no {program} program")            # After the checks: a package the manifest says holds it and no longer does is damage, not a missing program.
            program_blocked.append(item)
            continue
        usable.append(item)
    while True:
        if not usable:
            everything = reasons + [p["folder"] + ": " + p["problem"] for p in problems]
            if broken and len(broken) == len(reasons):       # every package that fits this PC failed its integrity check
                err = EngineIntegrityError("; ".join(broken), base, problems=problems)
                if cache_prefix is not None:
                    _store_resolve_cache(cache_prefix + (id(_verifier),), ("err", _clone_missing(err)))
                raise err
            plain = None
            if arch_blocked and len(arch_blocked) == compatible and not broken:      # every engine that fits this PC is built for other cards
                plain = arch_notice(tuple(sorted({a for item in arch_blocked for a in item.hip_archs})), hip_here)
            if plain is None and not compatible and not broken and wanted in MAKE_NAMES:       # every engine here is for another make of card
                here_target = [item for item in found if item.platform == target]
                other = [item for item in here_target if item.backend in MAKE_NAMES and item.backend != wanted]
                if other and len(other) == len(here_target):
                    top = max(other, key=lambda item: _version_key(item.version))
                    plain = wrong_make_notice(top.backend, top.archs, wanted)
            missing = EngineMissing("; ".join(everything) or "nothing matched", base, problems=problems, notice=plain)
            if program and program_blocked and len(program_blocked) == compatible and not broken:
                missing.missing_program = program          # every usable package of this PC lacks the program the run config asks for
            if driver_blocked and len(driver_blocked) == compatible and not broken:
                # the only thing in the way is the NVIDIA driver: one plain line that names the version to install
                missing.driver_notice = driver_notice(driver_here, min(driver_blocked, key=_version_key))
            if cache_prefix is not None:
                _store_resolve_cache(cache_prefix + (id(_verifier),), ("err", _clone_missing(missing)))
            raise missing
        picked = None
        pin = pinned_folder(base)
        if pin:                                   # a manual rollback: the pinned package wins while it is usable
            picked = next((item for item in usable if item.root.name == pin), None)
        if picked is None:
            # (#5114) a local build is only ever the chosen engine (the pin above), never picked by itself
            chosen_only = [item for item in usable if item.local]
            candidates = [item for item in usable if not item.local]
            if not candidates:
                names = ", ".join(item.root.name for item in chosen_only)
                local_err = EngineMissing(f"the only engine for this PC is a local build you haven't chosen ({names}): `strata components use {chosen_only[0].root.name}` uses it",
                                          base, problems=problems)
                if cache_prefix is not None:
                    _store_resolve_cache(cache_prefix + (id(_verifier),), ("err", _clone_missing(local_err)))
                raise local_err
            # newest version first; with equal versions the build for the newer driver (the CUDA 13 build beside the CUDA 12 one)
            picked = max(candidates, key=lambda item: (_version_key(item.version), arch_covers_every(item.cuda_archs, archs_here) if item.cuda_archs else True,
                                                       _version_key(item.min_driver.get("nvidia", "0")),
                                                       hip_covers_main(item.hip_archs, hip_main), hip_preference(item.hip_archs),
                                                       arch_native(item.cuda_archs, archs_here)))
        if not full:
            warn_line = older_engine_warning(picked, found, base, reasons)
            if warn_line:
                picked.older_engine_notice = warn_line
            if cache_prefix is not None:
                _store_resolve_cache(cache_prefix + (id(_verifier),), ("ok", copy.copy(picked)))
            return picked
        try:                                      # every file of the engine that will run is hashed, once; the copies that were not picked are not (#7622: 13 copies took 13 s per start)
            verify(picked, full=True)
        except ComponentProblem as exc:
            label = f"{picked.version} {picked.platform}-{picked.backend}"
            reasons.append(f"{label}: {exc}")
            broken.append(f"{label}: {exc}")
            usable.remove(picked)                 # the next best copy is picked and checked the same way
            continue
        warn_line = older_engine_warning(picked, found, base, reasons)
        if warn_line:
            picked.older_engine_notice = warn_line
            import sys as _sys
            print(warn_line, file=_sys.stderr, flush=True)
        return picked


#: A run config can name its engine as "component:strata-engine" instead of a path: the server then asks the
#: component folder for the engine that fits this PC when it starts (a config written before an engine update keeps
#: working after it, and a config copied to another PC finds that PC's engine).
REFERENCE_PREFIX = "component:"


def is_reference(value: object) -> bool:
    return isinstance(value, str) and value.startswith(REFERENCE_PREFIX)


#: A shape's component can hold more than one program (strata-q4-lite: `strata` for the GGUF build, `strata-q4-lite` for the .strata builds). A run config names the one it wants after the
#: component: "component:strata-q4-lite/strata-q4-lite". Without the suffix the reference is the component's own program (the manifest's exe), exactly as before.
PROGRAM_SEP = "/"
PROGRAM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")


def split_reference(value: object) -> tuple[str, str]:
    """("strata-q4-lite", "strata-q4-lite") for "component:strata-q4-lite/strata-q4-lite"; ("strata-q4-lite", "") for the plain reference; ("", "") for a value that is not a reference.
    A program name has no .exe (a trailing one is dropped) and no path."""
    if not is_reference(value):
        return "", ""
    name, _, program = value[len(REFERENCE_PREFIX):].partition(PROGRAM_SEP)
    name, program = name.strip(), program.strip()
    if program.lower().endswith(".exe"):
        program = program[:-4]
    return name, program


def reference_component(value: object) -> str:
    """The component a reference names, whatever program it asks for ("" when it is not a reference)."""
    return split_reference(value)[0]


def reference_program(value: object) -> str:
    """The program a reference asks for inside the component ("" = the component's own)."""
    return split_reference(value)[1]


def program_reference(component: str, program: str = "") -> str:
    """"component:<component>" for no program, "component:<component>/<program>" for one; byte-identical to the plain reference when `program` is empty."""
    return REFERENCE_PREFIX + component + (PROGRAM_SEP + program if program else "")


def program_path(exe: Path, program: str) -> Path:
    """The sibling program of the component's own program, in the same folder, with the platform's suffix (.exe beside a .exe)."""
    suffix = ".exe" if (os.name == "nt" or str(exe).lower().endswith(".exe")) else ""
    return Path(exe).parent / (program + suffix)


_VISION_PROGRAMS = frozenset({"strata-vision", "strata-vision-hip", "strata-vision-sycl"})


def expand(value: str, cfg: dict | None = None, *, root: Path | None = None, full: bool = True) -> str:
    """The engine path for `value`: unchanged when it is a path, resolved when it is a component reference. This is the
    start path, so every file's SHA-256 is checked (`full`): a changed file refuses the start instead of running.
    "component:<id>/<program>" resolves the component the same way (hashes, signature) and returns that program from the same folder."""
    exe, _ = expand_with_backend(value, cfg, root=root, full=full)
    return exe


def expand_with_backend(value: str, cfg: dict | None = None, *, root: Path | None = None, full: bool = True) -> tuple[str, str | None]:
    """The executable path and the selected component's backend, if a component was resolved."""
    if not is_reference(value):
        return value, None
    name, program = split_reference(value)
    backend = (cfg or {}).get("backend")
    if program and not PROGRAM_RE.fullmatch(program):
        raise EngineMissing(f"the run config names an unknown program {program!r} of the component {name!r}", root or components_dir())
    if name not in ("", COMPONENT_ID):
        from strata_control import shape_engine
        shape = shape_engine.shape_of_component(name)
        if shape is None:
            raise EngineMissing(f"the run config names an unknown component {name!r}", root or components_dir())
        try:                                              # the engine of a model shape: its own folder, never the Strata engine's
            found = resolve(shape_engine.root(shape, root), backend=backend if backend in BACKEND_MATRIX else None, full=full, component_id=name,
                            cuda_devices=cuda_devices_of_config(cfg), program=program or None)
        except EngineIntegrityError:
            raise
        except EngineMissing as exc:
            plain = None
            if getattr(exc, "missing_program", None):
                plain = shape_engine.missing_program_words(shape, (cfg or {}).get("shape_title"), program)
            raise shape_engine.ShapeEngineMissing(shape, exc.reason, shape_engine.root(shape, root), problems=exc.problems, title=(cfg or {}).get("shape_title"),
                                                  plain=plain) from None
        if not program:
            return str(found.exe), found.backend
        wanted = program_path(found.exe, program)
        if wanted.is_file():
            return str(wanted), found.backend
        raise shape_engine.ShapeEngineMissing(shape, f"the installed engine {found.version} has no {program}", shape_engine.root(shape, root),
                                              title=(cfg or {}).get("shape_title"), plain=shape_engine.missing_program_words(shape, (cfg or {}).get("shape_title"), program))
    if program:
        if program in _VISION_PROGRAMS:
            found = resolve(root, backend=backend if backend in BACKEND_MATRIX else None, full=full, cuda_devices=cuda_devices_of_config(cfg))
            wanted = program_path(found.exe, program)
            if wanted.is_file():
                return str(wanted), getattr(found, "backend", None)
            raise EngineMissing(f"the installed engine {found.version} has no {program}", root or components_dir())
        raise EngineMissing(f"the run config names a program {program!r} of the component {name or COMPONENT_ID!r}, which has only its own", root or components_dir())
    found = resolve(root, backend=backend if backend in BACKEND_MATRIX else None, full=full, cuda_devices=cuda_devices_of_config(cfg))
    return str(found.exe), found.backend


def status(root: Path | None = None, *, backend: str | None = None, full: bool = False) -> dict:
    """What `strata components engine` and the app's host report. Always answers; never raises for a missing engine."""
    base = root or components_dir()
    found, problems = scan(base)
    backend = split_backend(backend)[0] or None if backend else backend    # `components engine --backend amd` = the hip family
    try:
        detected, how = detect_backend()
    except ComponentProblem as exc:
        detected, how = None, str(exc)
    report = {"schema_version": 1, "components_dir": str(base), "platform": host_platform(),
              "backend": backend or detected, "backend_source": "requested" if backend else how,
              "installed": [item.to_dict() for item in found], "problems": problems,
              "engine": None, "usable": False, "notice": None, "acquires": False,
              "pinned": pinned_folder(base), "previous": previous_folder(base), "update_notice": cached_notice(base),
              "update_available": app_offers(base)}
    try:
        chosen = resolve(base, backend=backend, full=full)
        report["engine"] = chosen.to_dict()
        report["usable"] = True
    except EngineMissing as exc:
        report["notice"] = getattr(exc, "driver_notice", None) or getattr(exc, "plain_notice", None) or str(exc)
    try:                                              # the engines of model shapes (strata_control/shape_engine.py): reported only when this PC has one
        from strata_control import shape_engine
        shapes = shape_engine.status(root)
        if shapes:
            report["shapes"] = shapes
    except Exception:                                 # noqa: BLE001 - informational only
        pass
    return report
