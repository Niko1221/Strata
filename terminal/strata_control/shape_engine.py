"""The engine of one Qwen4 model shape, as its own component (feed member ``shape_engines``), picked by the model.

An engine is compiled for ONE model geometry (``-DSTRATA_GEOMETRY=...``, cmake/strata_geometry.cmake) and refuses a GGUF of another one at load. The Strata engine is
built for Flash-Next. A Qwen4 model of a different shape therefore ships with its own engine package, and that package never replaces the Strata engine:

* name: the shape is the compiled geometry's name (``q4_lite``); its component is ``strata-q4-lite``; a feed model of that shape has the family ``qwen4exp_q4_lite``;
* place: ``<components>/shapes/<shape>/engine/<version>-<platform>-<backend>[-<variant>]/``, beside the Strata engine's ``<components>/engine/`` and never inside it. The
  manifest's id is the shape's component (``strata-q4-lite``) and it carries ``"shape"``, so the Strata engine's scan never reads it and an older Control (which reads only
  ``strata-engine``) refuses one that was copied into its engine folder;
* feed: member ``shape_engines`` (the same entry as ``engine``, plus ``shape``). A Control from before this member ignores it, and ignores the models of those shapes too (their
  family is one it does not know);
* use: the run config of a model of that shape says ``"exe": "component:strata-q4-lite"``. Every start asks ``engine_component.expand``, which resolves it in the shape's folder
  (checks every file's SHA-256 and the signature, as for the Strata engine). The Strata engine and every model that runs on it are not touched;
* fetch: setup (the app's Download and the Terminal's launch) fetches the shape's engine through the signed feed when the model is chosen, as it does for DeepSeek's. An explicit
  `strata update` brings an installed shape engine up to date. Starting a model never downloads anything.

Nothing in this module imports anything outside the standard library and ``strata_control`` at load time.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

from strata_control import engine_component as ec

DIR = "shapes"
FAMILY_PREFIX = "qwen4exp_"
SHAPE_RE = re.compile(r"[a-z][a-z0-9_]{1,21}[a-z0-9]")                    # q4_lite, q4_mid: the geometry header's name (include/strata/core/geometries/<name>.hpp)
#: component ids that already mean something else; a shape never becomes one of them
RESERVED = frozenset({"strata-engine", "strata-control", "strata-vision", "strata-device", "strata-terminal", "strata-app", "strata-drafter"})
#: The reason, inside WORDS["start_failed"]'s "...did not start correctly ({why})", when a shape engine cannot say its shape (owner, 11-09)
NO_SHAPE_ANSWER = "it does not say which model shape it was built for"
KEEP_VERSIONS = 2                                                           # the installed shape engine and the one before it
#: What a person reads in the lines below where "{model}" stands: the model's title ("Q4 Lite Shape"), not the geometry's name (q4_lite). One switch: False puts the geometry
#: name back everywhere (the owner decides; `strata components engine` and the JSON always name the shape).
USE_TITLE = True

# ---- the words a person can see: approved by the owner 11-08 ("A ok"), pinned by tests/terminal/test_shape_engine.py ApprovedWords. {model} is the model's title (see USE_TITLE).
# Detail (reasons lists, platform-backend, folders) is in the result rows, the JSON and the log, never in these lines.
WORDS = {
    "checking": "Checking the engine for {model}\u2026",
    "fetching": "{model} needs its own engine. It downloads separately, and the Strata engine stays as it is.",
    "installed": "Engine for {model} {version} ({backend}) is installed.",
    "ready": "Engine for {model} {version} ({backend}) is installed.",
    "updated": "Engine for {model} updated from {old} to {new}.",
    "not_in_feed": "The update feed has no engine for {model} for this computer.",
    "kept": "The update feed has no newer engine for {model} for this computer; the installed engine {version} is used.",
    "start_failed": "The engine for {model} {version} was not installed because it did not start correctly ({why}). The Strata engine is unchanged.",
    "fetch_failed": "The engine for {model} could not be downloaded: {why}",
    "newer_failed": "A newer engine for {model} is available but could not be installed ({why}). Still using {have}.",
    "missing": ("{model} needs its own engine, which is not installed or does not fit this PC: {reason}. Run `strata launch` again, or Download / repair in the app, "
                "to fetch it. Starting a model never downloads an engine."),
    "current": "The engine for {model} is up to date.",
    # setup.py (the [X] / [ok] marks are setup's)
    "setup_failed": "the engine for {model} could not be installed",
    "setup_failed_hint": "See the line above. Nothing was downloaded for the model. Run this again when the update feed has it.",
    # #7119: the app shows only the stopping line and its hint, never the lines before it, so "See the line above" pointed at nothing. The hint carries the reason itself.
    "setup_failed_why": "{why} Nothing was downloaded for the model. Run this again when the update feed has it.",
    "setup_ok": "engine for {model}: {version} in {folder}",
    "setup_skip": "no engine for {model} is installed: the model is downloaded and prepared now; set it up again when the engine can be fetched",
    "update_label": "Model engine",
    # 0.2.25 (LIVE-TEST-0171): the new engine is placed beside the old one; a model that is running keeps the old one until it is started again
    "restart": "Restart the model to use it: the one that is running keeps the old engine.",
}


# ---------------------------------------------------------------------------------------------- names

def _pc_backend() -> str | None:
    """The engine backend of this PC ("cuda" / "hip" / "sycl" / "metal"), None when it cannot be told.  Never raises."""
    try:
        return ec.detect_backend()[0]
    except Exception:                                        # noqa: BLE001 - not judged
        return None


def label(shape: str, title: str | None = None, backend: str | None = None) -> str:
    """The plain name of the engine of `shape` for a person: the model's title when there is one, else (one engine, owner decision 2026-12-14) the model's own name from PROGRAM_TITLES, never the
    geometry's name `q4_lite` or the component id `strata-q4-lite`; the id stays in the JSON and the details.  AMD too since 0.2.34 (no package holds the program `strata-q4-lite` any more; `backend` is
    kept for the callers)."""
    if isinstance(title, str) and title.strip():
        return title.strip()
    name = PROGRAM_TITLES.get(shape)
    if name:
        return name
    return shape


def shown(shape: str, title: str | None = None) -> str:
    """The name a person reads for the engine of `shape`: the model's title when there is one (and USE_TITLE), else its plain label (label), else the shape's name."""
    return label(shape, title) if USE_TITLE else shape


def title_from_feed(feed, shape: str) -> str | None:
    """The title of the feed's model of `shape` (the first one), for a line of `strata update`, which does not know which model asked."""
    for model in getattr(feed, "models", ()) or ():
        if model.shape == shape and model.title:
            return model.title
    return None


def valid(shape) -> bool:
    """Is `shape` a name this Control accepts for a model shape?"""
    return isinstance(shape, str) and bool(SHAPE_RE.fullmatch(shape)) and "__" not in shape and component_id(shape) not in RESERVED


def component_id(shape: str) -> str:
    """``q4_lite`` -> ``strata-q4-lite``; ``inkling2`` -> ``strata-inkling``."""
    if shape == INKLING_SHAPE:
        return "strata-inkling"
    return "strata-" + str(shape).replace("_", "-")


def shape_of_component(component: str) -> str | None:
    """``strata-q4-lite`` -> ``q4_lite``; None for anything that is not a shape's component (``strata-engine`` included)."""
    if not isinstance(component, str) or not component.startswith("strata-"):
        return None
    if component == "strata-inkling":
        return INKLING_SHAPE
    shape = component[len("strata-"):].replace("-", "_")
    return shape if valid(shape) and component_id(shape) == component else None


def family_of(shape: str) -> str:
    """The feed model family of a shape: ``q4_lite`` -> ``qwen4exp_q4_lite`` (a family older Controls do not know, so they never offer the model)."""
    return FAMILY_PREFIX + shape


def shape_of_family(family) -> str | None:
    """``qwen4exp_q4_lite`` -> ``q4_lite``; None for ``qwen4exp`` and every other family."""
    if not isinstance(family, str) or not family.startswith(FAMILY_PREFIX):
        return None
    shape = family[len(FAMILY_PREFIX):]
    return shape if valid(shape) else None


def reference(shape: str) -> str:
    """The run config's ``exe`` for a model of this shape: ``component:strata-q4-lite``."""
    return ec.REFERENCE_PREFIX + component_id(shape)


#: The engines of Tencent Hy4-Flash and Thinking Machines Inkling-2-Mini are "shapes" in this module's sense (each is its own component next to the Strata engine, fetched
#: through the signed feed, named by the run config's exe "component:strata-hy4" / "component:strata-inkling") but not a compile of the Qwen Strata engine: each has its own
#: program (`strata-hy4`, `strata-inkling`) and no Qwen geometry, so it identifies itself with `--version` / `--info`.
HY4_SHAPE = "hy4"
INKLING_SHAPE = "inkling2"
#: inclusionAI Ling-3.2-Air is the third one (`strata-ling32`, component id strata-ling32 by the general rule): own program, no Qwen geometry, `--version` names it.
LING32_SHAPE = "ling32"
#: Mistral 5 NemoChonk-Nano-95B-A7B is the fourth (`strata-nemochonk`, component id strata-nemochonk by the general rule): own program, no Qwen geometry, `--version` names it.
NEMOCHONK_SHAPE = "nemochonk"
#: Meta Muse-Glimmer 1.5 30B is the fifth (`strata-glimmer`, component id strata-glimmer by the general rule): own program, no Qwen geometry, `--version` names it.
GLIMMER_SHAPE = "glimmer"
#: DeepSeek-V4.1-Flash-1214 is the sixth (`strata-dsv41`, component id strata-dsv41 by the general rule): own program, no Qwen geometry, `--version` names it.
DSV41_SHAPE = "dsv41"
CUSTOM_SHAPES = frozenset({HY4_SHAPE, INKLING_SHAPE, LING32_SHAPE, NEMOCHONK_SHAPE, GLIMMER_SHAPE, DSV41_SHAPE})


def exe_name(shape: str | None = None, *, target: str | None = None) -> str:
    if shape == HY4_SHAPE:
        base = "strata-hy4"
    elif shape == INKLING_SHAPE:
        base = "strata-inkling"
    elif shape == LING32_SHAPE:
        base = "strata-ling32"
    elif shape == NEMOCHONK_SHAPE:
        base = "strata-nemochonk"
    elif shape == GLIMMER_SHAPE:
        base = "strata-glimmer"
    elif shape == DSV41_SHAPE:
        base = "strata-dsv41"
    else:
        base = "strata"
    win = target.startswith("windows") if target else (os.name == "nt")
    return base + (".exe" if win else "")


#: Programs a shape's component holds besides its own `exe_name` (the manifest's exe): q4_lite carries `strata` (the qwen4exp engine at the q4_lite geometry: the Unsloth GGUF builds) and
#: `strata-q4-lite` (the standalone host of the owner's .strata builds); hy4 carries `strata-hy4` (legacy SQ `.strata` packs) and `strata-hy4-gguf` (Hy4.1-Flash GGUF-native engine, #12158).
EXTRA_PROGRAMS = {"q4_lite": ("strata-q4-lite",), HY4_SHAPE: ("strata-hy4-gguf",)}
#: The model a person reads in the "needs a newer engine" line of a shape whose run config carries no title (Qwen4-35B-A3B is the only one with extra programs; NemoChonk has its own name here too, so no list or line shows the geometry key).
PROGRAM_TITLES = {"q4_lite": "Qwen4-35B-A3B", HY4_SHAPE: "Tencent Hy4.1-Flash", NEMOCHONK_SHAPE: "NemoChonk-Nano-95B-A7B", GLIMMER_SHAPE: "Muse-Glimmer 1.5 30B", DSV41_SHAPE: "DeepSeek-V4.1-Flash-1214"}          # NemoChonk: nemochonk_family.MODEL_NAME (a test pins the two)
NEEDS_NEWER = ("{model} needs a newer engine than the one installed. Run `strata update` (or Download / repair in the app) to fetch the engine for it; "
               "the Strata engine and your other models are not changed.")


def needs_newer_words(shape: str, title: str | None = None) -> str:
    """The plain sentence for an installed engine package that lacks a program the model needs (the same words as qwen4_fit.ENGINE_TOO_OLD)."""
    return NEEDS_NEWER.format(model=PROGRAM_TITLES.get(shape) or shown(shape, title))


MISSING_PROGRAM = ("{model}: the engine installed here does not have the {program} program that the saved run settings ask for. "
                   "The newer engine packages run .strata tiers on the main Strata engine and no longer ship {program}. "
                   "Run `strata update` to move the model to the main engine, or `strata components use <version>` to pick an engine that has {program}.")


def missing_program_words(shape: str, title: str | None = None, program: str = "") -> str:
    """The plain sentence for an installed engine that has no `program` the saved run config names (it is not a too-old engine: the newest packages no longer ship it)."""
    model = PROGRAM_TITLES.get(shape) or shown(shape, title)
    return MISSING_PROGRAM.format(model=model, program=program or (extra_programs(shape) or ("",))[0])


def extra_programs(shape: str | None) -> tuple[str, ...]:
    return tuple(EXTRA_PROGRAMS.get(shape or "", ()))


# ---------------------------------------------------------------------------------------------- where, what is installed

def shapes_dir(components: Path | None = None) -> Path:
    return (Path(components) if components else ec.components_dir()) / DIR


def root(shape: str, components: Path | None = None) -> Path:
    """The component folder of a shape (it holds ``engine/<package>/``, as the Strata engine's component folder does)."""
    if not valid(shape):
        raise ValueError(f"{shape!r} is not a model shape name")
    return shapes_dir(components) / shape


def installed(shape: str, components: Path | None = None) -> list[ec.EngineComponent]:
    """The engine packages of `shape` that can be read (nothing is hashed), oldest first."""
    found, _ = ec.scan(root(shape, components), component_id(shape))
    return sorted(found, key=lambda item: (ec._version_key(item.version), item.root.name))


def installed_shapes(components: Path | None = None) -> list[str]:
    """The shapes that have at least one readable engine package here."""
    try:
        names = sorted(d.name for d in shapes_dir(components).iterdir() if d.is_dir() and valid(d.name))
    except OSError:
        return []
    return [name for name in names if installed(name, components)]


def newest_version(shape: str, components: Path | None = None, *, backend: str | None = None, variant: str | None = None) -> str | None:
    """The highest installed version, optionally only for one backend (and variant).

    A shape can have packages for several graphics cards.  Update decisions must compare the offered package with the same backend, not with a newer
    package installed for another card.
    """
    found = installed(shape, components)
    if backend:
        family, _variant = ec.split_backend(backend)
        found = [item for item in found if item.backend == family]
    if variant is not None:
        found = [item for item in found if item.variant == variant]
    return max((item.version for item in found), key=ec._version_key, default=None)


def _version_for_package(shape: str, components: Path, package) -> str | None:
    """The version for a candidate's backend and, for HIP builds, its GPU variant."""
    variant = (package.variant or None) if package.backend == "hip" else None
    return newest_version(shape, components, backend=package.backend, variant=variant)


def find(shape: str, components: Path | None = None, *, backend: str | None = None, full: bool = False, title: str | None = None) -> ec.EngineComponent:
    """The engine of `shape` for this PC (`ShapeEngineMissing` / `EngineIntegrityError` when there is none that can start)."""
    try:
        return ec.resolve(root(shape, components), backend=backend, full=full, component_id=component_id(shape))
    except ec.EngineIntegrityError:
        raise
    except ec.EngineMissing as exc:
        raise ShapeEngineMissing(shape, exc.reason, root(shape, components), problems=exc.problems, title=title) from None


class ShapeEngineMissing(ec.EngineMissing):
    """No usable engine of this model's shape on this PC. Nothing was fetched; the message says how to get it."""

    code = "shape_engine_missing"

    def __init__(self, shape: str, reason: str, where: Path | None = None, *, problems: list | None = None, title: str | None = None, plain: str | None = None):
        self.shape = shape
        self.reason = reason
        self.root = where
        self.problems = problems or []
        self.plain_notice = plain                                  # an installed engine that lacks a program of the component: the plain "needs a newer engine" sentence
        RuntimeError.__init__(self, plain or WORDS["missing"].format(model=shown(shape, title), reason=reason))
        self.what = f"the engine for {shown(shape, title)}"
        self.command = "strata launch"


def status(components: Path | None = None) -> list[dict]:
    """The shape engines installed here, for `strata components engine` and the app: one row per shape with its packages. Empty when there are none (a PC that
    never had a model of another shape reports exactly what it did before)."""
    rows = []
    for shape in installed_shapes(components):
        row = {"shape": shape, "component": component_id(shape), "installed": [item.to_dict() for item in installed(shape, components)], "usable": False, "engine": None}
        try:
            chosen = find(shape, components)
            row["engine"], row["usable"] = chosen.to_dict(), True
        except ec.EngineMissing as exc:
            row["notice"] = str(exc)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- fetching from the signed feed

def _test_start(exe: Path, timeout: float = 120.0, shape: str | None = None) -> tuple[bool, str]:
    """The new engine starts: ``strata --version`` runs, loads its libraries and names itself (it needs no graphics card and no model),
    and a fast safe GPU runtime init probe verifies bundled device/HIP runtimes do not crash on init (#12253, #12273, #12278).
    The package's own folders go on the library path first, as the start path does. With `shape`, ``strata --geometry`` (engine 0.2.13 and later)
    must name that shape: an engine compiled for another geometry than the signed manifest says is refused here, not at its first load, and so is
    one that cannot answer the flag (NO_SHAPE_ANSWER, owner 11-09)."""
    import subprocess
    from strata_control import updater
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))                  # no debugger when a program of the package crashes in the test (strata_control/childenv.py)
    var = "PATH" if sys.platform == "win32" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    dirs = [d for d in ec.package_lib_dirs(Path(exe).parent) if Path(d).is_dir()]
    if dirs:
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--version"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(exe).parent), env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"it could not be started ({exc})"
    first = ((done.stdout or "").strip().splitlines() or [""])[0]
    if done.returncode != 0 or not first.startswith("strata"):
        sig = updater.crash_signal_words(done.returncode)
        if sig:
            return False, f"it crashed on startup ({sig})"
        tail = ((done.stderr or "").strip().splitlines() or [first or f"exit {done.returncode}"])[-1]
        return False, tail[:160]
    if shape == HY4_SHAPE:
        # Hy4-Flash's engine has no geometry: `strata-hy4 --version` named it ("strata-hy4 <version>") and that is the whole check
        if not first.startswith("strata-hy4"):
            return False, NO_SHAPE_ANSWER
    elif shape == INKLING_SHAPE:
        # Inkling-2-Mini's engine has no Qwen geometry: `strata-inkling --version` names it ("strata-inkling <version>")
        if not first.startswith("strata-inkling"):
            return False, NO_SHAPE_ANSWER
    elif shape == LING32_SHAPE:
        # Ling-3.2-Air's engine has no Qwen geometry either: `strata-ling32 --version` names it ("strata-ling32 <version>")
        if not first.startswith("strata-ling32"):
            return False, NO_SHAPE_ANSWER
    elif shape == NEMOCHONK_SHAPE:
        # NemoChonk-Nano-95B-A7B's engine has no Qwen geometry either: `strata-nemochonk --version` names it ("strata-nemochonk <version> ...")
        if not first.startswith("strata-nemochonk"):
            return False, NO_SHAPE_ANSWER
    elif shape == GLIMMER_SHAPE:
        # Muse-Glimmer 1.5's engine has no Qwen geometry either: `strata-glimmer --version` names it ("strata-glimmer <version> ...")
        if not first.startswith("strata-glimmer"):
            return False, NO_SHAPE_ANSWER
    elif shape == DSV41_SHAPE:
        # DeepSeek-V4.1-Flash-1214's engine has no Qwen geometry either: `strata-dsv41 --version` names it ("strata-dsv41 <version> ...")
        if not first.startswith("strata-dsv41"):
            return False, NO_SHAPE_ANSWER
    elif shape:
        ok, why = check_geometry(exe, shape, env, timeout)
        if not ok:
            return False, why
    for program in extra_programs(shape):
        ok, why = check_program(ec.program_path(Path(exe), program), program, env, timeout)
        if not ok:
            return False, why
    probe_ok, probe_why = updater.probe_gpu_runtime(Path(exe).parent, env, timeout=min(float(timeout), 30.0))
    if not probe_ok:
        return False, probe_why
    return True, first


def check_program(path: Path, program: str, env: dict | None = None, timeout: float = 60.0) -> tuple[bool, str]:
    """An extra program of a shape's component (EXTRA_PROGRAMS) that is in the package: ``<program> --version`` must name itself ("strata-q4-lite <version>"), the way Ling's engine does.
    A package without the program is fine (True): it is the GGUF-only engine, and a .strata build asks for the update. A program that does not answer is NO_SHAPE_ANSWER."""
    import subprocess
    from strata_control import updater
    if not Path(path).is_file():
        return True, ""
    if env is None:
        from strata_control.childenv import quiet_crash_env
        env = quiet_crash_env(dict(os.environ))
    try:
        done = subprocess.run([str(path), "--version"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(path).parent), env=env)
    except (OSError, subprocess.SubprocessError):
        return False, NO_SHAPE_ANSWER
    sig = updater.crash_signal_words(done.returncode)
    if sig:
        return False, f"{program} crashed on startup ({sig})"
    words = (((done.stdout or "").strip().splitlines() or [""])[0]).split()
    if done.returncode != 0 or not words or words[0] != program:
        return False, NO_SHAPE_ANSWER
    return True, ""


def check_geometry(exe: Path, shape: str, env: dict | None = None, timeout: float = 60.0) -> tuple[bool, str]:
    """Does ``strata --geometry`` name `shape`? (True, "") when it does; (False, plain reason) when it names another, or names none: every engine of a model shape is built
    after the flag existed (0.2.13, and the Intel engine since 0.2.14), so one that cannot say its shape is refused (owner, 11-09). The Strata engine is never asked."""
    import subprocess
    from strata_control import updater
    try:
        done = subprocess.run([str(exe), "--geometry"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(exe).parent), env=env)
    except (OSError, subprocess.SubprocessError):
        return False, NO_SHAPE_ANSWER
    sig = updater.crash_signal_words(done.returncode)
    if sig:
        return False, f"it crashed on startup ({sig})"
    named = ((done.stdout or "").strip().splitlines() or [""])[0].strip()
    if done.returncode != 0 or not named or named.startswith("strata") or " " in named:
        return False, NO_SHAPE_ANSWER                     # an engine that does not know the flag (or answers something else)
    if named != shape:
        return False, f"it was built for a different model shape ({named})"
    return True, ""


#: Model shapes whose CUDA 12 engine package is never chosen for a Blackwell card (sm_100 / 103 / 120 / 121): Qwen4-35B-A3B on an RTX 5090 measured 28 tok/s with a CUDA 12.8 build against 249 on CUDA 13
#: (Q4-SMALL).  Only this shape: the Strata engine's own choice (feed.select_engine) is untouched.
CUDA13_ONLY_ON_BLACKWELL = frozenset({"q4_lite"})
BLACKWELL_CUDA12_REASON = "update the NVIDIA driver: Qwen4-35B-A3B on this card needs the CUDA 13 engine (the CUDA 12 build is about 9 times slower)"


def blackwell_card(hardware: dict) -> bool:
    """Is a Blackwell card (compute capability 10.0 or newer: sm_100 / 103 / 110 / 120 / 121) in this PC's CUDA archs?"""
    for arch in (hardware or {}).get("cuda_archs") or []:
        n = str(arch)[3:] if str(arch).startswith("sm_") else str(arch)
        if n.isdigit() and int(n) >= 100:
            return True
    return False


def choose(feed, shape: str, hardware: dict, title: str | None = None):
    """The feed's engine of `shape` that fits this PC: (package, reasons) as ``feed.select_engine``; package None when the feed has none for it."""
    from strata_control import feed as feedmod
    mine = [p for p in feed.shape_engines if p.shape == shape]
    if not mine:
        return None, [f"the feed lists no engine for {shown(shape, title)}"]
    # N8: filter out versions listed in the signed feed's withdrawn list (never install or offer them).
    withdrawn_reasons: list[str] = []
    allowed = []
    comp = component_id(shape)
    withdrawn = getattr(feed, "withdrawn", ())
    for p in mine:
        w = feedmod.withdrawn_reason(withdrawn, version=getattr(p, "version", ""), component=comp, shape=shape) if withdrawn else None
        if w:
            withdrawn_reasons.append(f"{getattr(p, 'label', shape)} was withdrawn in the signed feed ({w})")
        else:
            allowed.append(p)
    if not allowed:
        return None, withdrawn_reasons or [f"the feed lists no non-withdrawn engine for {shown(shape, title)}"]
    mine = allowed
    if shape in CUDA13_ONLY_ON_BLACKWELL and blackwell_card(hardware):         # an old driver must not turn the pick into the CUDA 12 package (28 tok/s against 249 on an RTX 5090)
        kept = [p for p in mine if not (p.backend == "cuda" and str(p.variant or "").lower().startswith("cuda12"))]
        if len(kept) != len(mine):
            if not kept:
                return None, withdrawn_reasons + [BLACKWELL_CUDA12_REASON]
            picked, reasons = feedmod.select_engine(kept, hardware)
            return picked, withdrawn_reasons + reasons + ([BLACKWELL_CUDA12_REASON] if picked is None else [])
    picked, reasons = feedmod.select_engine(mine, hardware)
    return picked, withdrawn_reasons + reasons


# ---------------------------------------------------------------------------------------------- N8: unproven promotion, auto-rollback, withdrawn check

#: N8 (#10724/#11502/#12278): shape engines that stay marked `unproven` after install/update until they complete a
#: real answer to a prompt longer than `2 * prefill_chunk` tokens (e.g., > 8,192 tokens at 4,096 chunk).
UNPROVEN_PROMOTION_SHAPES = frozenset({
    "q4_lite",
    HY4_SHAPE,
    INKLING_SHAPE,
    LING32_SHAPE,
    NEMOCHONK_SHAPE,
    GLIMMER_SHAPE,
    DSV41_SHAPE,
})


def _shape_state_path(shape: str, components: Path | None = None) -> Path:
    return root(shape, components) / ec.UPDATE_STATE


def _read_shape_state(shape: str, components: Path | None = None) -> dict:
    import json
    p = _shape_state_path(shape, components)
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_shape_state(shape: str, data: dict, components: Path | None = None) -> None:
    import json
    from strata_control import atomic
    p = _shape_state_path(shape, components)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(p, json.dumps(data, indent=2) + "\n")


def mark_unproven(shape: str, folder: str, version: str, *, previous_folder: str | None = None,
                  components: Path | None = None) -> dict:
    """N8 (#10724/#11502): record a newly installed/updated shape engine as unproven until a real >2-chunk prompt completes."""
    data = _read_shape_state(shape, components)
    eng = dict(data.get("engine") or {})
    eng["unproven"] = {"folder": str(folder), "version": str(version)}
    if previous_folder:
        eng["previous"] = str(previous_folder)
    # Installing a newer candidate clears any previous Strata-owned auto-rollback pin so the candidate runs.
    if eng.get("auto_rollback"):
        eng.pop("pinned", None)
        eng["auto_rollback"] = False
    data["engine"] = eng
    _write_shape_state(shape, data, components)
    return eng


def unproven_info(shape: str, components: Path | None = None) -> dict | None:
    """Return `{"folder", "version"}` if `shape` currently has an unproven engine awaiting >2-chunk promotion."""
    eng = (_read_shape_state(shape, components).get("engine") or {})
    info = eng.get("unproven")
    return dict(info) if isinstance(info, dict) and info.get("folder") else None


def mark_proven(shape: str, *, prompt_tokens: int, prefill_chunk: int = 4096,
                folder: str | None = None, components: Path | None = None) -> bool:
    """N8 (#10724): promote an unproven `shape:q4_lite` engine ONLY after a real answer completes to a prompt
    strictly longer than 2 prefill chunks (`prompt_tokens > 2 * prefill_chunk`, e.g. > 8192 at chunk 4096).
    Returns True if promoted, False if prompt was too short or no unproven engine was pending."""
    chunk = max(1, int(prefill_chunk or 4096))
    if int(prompt_tokens or 0) <= 2 * chunk:
        return False
    data = _read_shape_state(shape, components)
    eng = dict(data.get("engine") or {})
    unp = eng.get("unproven")
    if not isinstance(unp, dict) or not unp.get("folder"):
        return False
    if folder and unp.get("folder") != str(folder):
        return False
    eng.pop("unproven", None)
    eng["proven_folder"] = unp["folder"]
    eng["proven_version"] = unp.get("version")
    eng["proven_prompt_tokens"] = int(prompt_tokens)
    data["engine"] = eng
    _write_shape_state(shape, data, components)
    return True


def rollback_unproven(shape: str, *, reason: str = "", oom: bool = False,
                      components: Path | None = None) -> dict:
    """N8 (#10724/#11502/#11075): if an unproven shape engine crashes (and NOT due to OOM), roll back automatically
    to `engine.previous` and set a Strata-owned pin (`auto_rollback: True`) so the next newer release is still tried."""
    if oom:
        return {"rolled_back": False, "reason": "oom_excluded"}
    data = _read_shape_state(shape, components)
    eng = dict(data.get("engine") or {})
    unp = eng.get("unproven")
    if not isinstance(unp, dict) or not unp.get("folder"):
        return {"rolled_back": False, "reason": "already_proven"}
    prev = eng.get("previous")
    place = root(shape, components)
    if not prev or not (ec.engine_dir(place) / str(prev) / ec.MANIFEST).is_file():
        return {"rolled_back": False, "reason": "no_previous_folder"}
    failed_list = list(eng.get("failed_unproven") or [])
    bad_ver = str(unp.get("version") or "")
    if bad_ver and bad_ver not in failed_list:
        failed_list.append(bad_ver)
    eng.pop("unproven", None)
    eng["pinned"] = str(prev)
    eng["auto_rollback"] = True
    eng["auto_rollback_reason"] = str(reason or "unproven engine crashed before completing a >2-chunk prompt")
    eng["failed_unproven"] = failed_list
    data["engine"] = eng
    _write_shape_state(shape, data, components)
    return {
        "rolled_back": True,
        "from_folder": unp["folder"],
        "from_version": bad_ver,
        "to_folder": str(prev),
        "auto_rollback": True,
        "reason": eng["auto_rollback_reason"],
    }


def failed_unproven_versions(shape: str, components: Path | None = None) -> set[str]:
    """Versions of `shape` previously auto-rolled back before passing the >2-chunk promotion check."""
    eng = (_read_shape_state(shape, components).get("engine") or {})
    raw = eng.get("failed_unproven") or []
    return {str(v) for v in raw if isinstance(v, str) and v}


def is_auto_rollback_pin(shape: str, components: Path | None = None) -> bool:
    """True when the current pin on `shape` was set by Strata's unproven auto-rollback (so a newer version is still tried)."""
    eng = (_read_shape_state(shape, components).get("engine") or {})
    return bool(eng.get("auto_rollback") and eng.get("pinned"))


def withdrawn_version_reason(shape: str, version: str, *, components: Path | None = None, feed=None) -> str | None:
    """N8: check if `(shape, version)` is listed as withdrawn in `feed` (or in the cached verified feed on disk)."""
    from strata_control import feed as feedmod
    if feed is None:
        try:
            from strata_control import feed_models
            feed = feed_models.cached_feed(components)
        except Exception:  # noqa: BLE001
            feed = None
    if feed is None:
        return None
    return feedmod.withdrawn_reason(getattr(feed, "withdrawn", ()), version=version, component=component_id(shape), shape=shape)


_PLANNED: dict = {}


def planned_package(shape: str, components: Path | None = None, hardware: dict | None = None):
    """The engine package of `shape` that THIS PC would be offered, from the last verified feed it kept (no network): what an install of a model of that shape is about to download, so a decision that depends on what
    the engine declares (the Qwen4 route, pictures, the Intel Arc tier list) can be taken before the engine is on the disk.  None when no feed is kept, it has no engine of the shape for this PC, or anything fails."""
    try:
        from strata_control import feed_models, updater
        feed = feed_models.cached_feed(components)
        if feed is None:
            return None
        key = (shape, feed.sequence)
        if hardware is None and key in _PLANNED:
            return _PLANNED[key]
        pkg, _reasons = choose(feed, shape, hardware if hardware is not None else updater.detect_hardware())
        if hardware is None:
            _PLANNED[key] = pkg
        return pkg
    except Exception:                                    # noqa: BLE001 - not judged
        return None


def _prune(shape_root: Path, shape: str, keep_name: str) -> list[str]:
    """Keep the newest builds of this engine variant and any pinned, previous or in-use package."""
    from strata_control import folder_use, longpath
    found, _ = ec.scan(shape_root, component_id(shape))
    current = next((item for item in found if item.root.name == keep_name), None)
    if current is None:
        return []
    same_variant = [item for item in found
                    if getattr(item, "backend", None) == getattr(current, "backend", None)
                    and getattr(item, "platform", None) == getattr(current, "platform", None)
                    and (getattr(item, "variant", None) or "") == (getattr(current, "variant", None) or "")]
    ordered = sorted(same_variant, key=lambda item: (ec._version_key(item.version), item.root.name), reverse=True)
    kept = {keep_name, ec.pinned_folder(shape_root), ec.previous_folder(shape_root)} - {None}
    removed = []
    for item in ordered[KEEP_VERSIONS:]:
        if item.root.name in kept or folder_use.in_use(item.root):
            continue
        shutil.rmtree(longpath.long_path(item.root), ignore_errors=True)
        removed.append(item.root.name)
    return removed


def decide_one(feed, ctx, shape: str, title: str | None = None) -> dict:
    """What an update would do for the engine of `shape`, from the feed alone (nothing is downloaded): ``status`` available,
    failed-before, current or none-for-this-pc, with complete offer fields (`identity` 64-hex, `version`, `installed`, `shape`,
    `backend`, `variant`, `size_bytes`, `download_bytes`, `url`, `sha256`) matching Manage Engines and `update_one`."""
    name = shown(shape, title or title_from_feed(feed, shape))
    pkg, reasons = choose(feed, shape, ctx.hardware, title=name if name != shape else None)
    backend = pkg.backend if pkg is not None else (ctx.hardware or {}).get("backend")
    have = newest_version(shape, ctx.components, backend=backend)
    row = {"shape": shape, "component": component_id(shape), "title": name, "installed": have, "backend": backend,
           "offered": None, "version": None, "identity": "", "size_bytes": 0, "download_bytes": 0,
           "url": "", "sha256": "", "status": "none-for-this-pc"}
    if pkg is None:
        row.update(note=WORDS["not_in_feed"].format(model=name), reasons=reasons)
        return row
    have = _version_for_package(shape, ctx.components, pkg)
    if have is not None:
        row["installed"] = have
    row.update(
        offered=pkg.version,
        version=pkg.version,
        identity=getattr(pkg, "manifest_sha256", "") or "",
        manifest_sha256=getattr(pkg, "manifest_sha256", "") or "",
        size_bytes=int(pkg.size or 0),
        url=getattr(pkg, "url", "") or "",
        sha256=getattr(pkg, "sha256", "") or "",
        platform=getattr(pkg, "platform", "") or "",
    )
    if getattr(pkg, "variant", ""):
        row["variant"] = pkg.variant
    if not newer_or_other_build(shape, ctx.components, pkg, have):
        row["status"] = "current"
        return row
    if not getattr(ctx, "force", False) and pkg.version in failed_unproven_versions(shape, ctx.components):
        row.update(
            status="failed-before",
            download_bytes=int(pkg.size or 0),
            note=f"Engine for {name} {pkg.version} previously failed unproven startup and was rolled back; run `strata update --force` to try it again.",
        )
        return row
    row.update(status="available", download_bytes=int(pkg.size or 0))
    return row


def title_of(shape: str) -> str | None:
    """The title a person reads for the engine of `shape` when no feed is at hand (an engine file): Inkling-2-Mini's; the model's own name for Qwen4 and NemoChonk (PROGRAM_TITLES); None for the others (their geometry's name is shown)."""
    if shape == INKLING_SHAPE:
        from strata_control import inkling_family
        return inkling_family.TITLE
    return PROGRAM_TITLES.get(shape)          # Qwen4-35B-A3B: its own name, not `q4_lite` (on AMD too since 0.2.34)


def install_staged(ctx, component: "ec.EngineComponent", folder: Path, archive: Path, fmt: str, total: int) -> dict:
    """`strata components install-file` for the engine of a model shape (0.2.25; it used to answer "engine-component.json is not an engine component (id 'strata-inkling')"):
    the unpacked package in `folder` is checked as the feed's packages are (the feed key's signature on the manifest, every file's hash, the shape named in the manifest, a fit for
    this PC), put NEXT TO the older ones, test-started and only then kept. The Strata engine is not touched, and the file the person chose stays where it is. Same result row as
    ``update_one`` (status installed / updated / current)."""
    from strata_control import feed as feedmod, longpath, signing, transfer, updater
    shape = component.shape
    comp = component_id(shape)
    name = shown(shape, title_of(shape))
    ctx.say("verify", "Checking the package signature and every file", component=comp)
    outer = ec._verifier
    signing.install_component_verifier(ctx.trusted)
    try:
        ec.verify_signature(component, {**ctx.environ, ec.ENV_REQUIRE_SIGNED: "1"})
        ec.verify(component, full=True)
    except ec.ComponentProblem as exc:
        raise updater.UpdateError(f"this file did not pass the security check, so it was not used ({exc})", 5) from None
    finally:
        ec.register_signature_verifier(outer)
    pkg = feedmod.EnginePackage(
        version=component.version, platform=component.platform, backend=component.backend, variant=component.variant or "", archs=tuple(component.archs),
        min_driver=dict(component.min_driver or {}), min_runtime=component.min_runtime, build_id=component.build_id, url="", format=fmt, size=archive.stat().st_size,
        sha256=transfer.sha256_file(archive), manifest_sha256=transfer.sha256_file(folder / ec.MANIFEST), installed_bytes=total, shape=shape)
    why = feedmod.engine_fit_reasons(pkg, ctx.hardware)
    if why:
        raise updater.UpdateError("this file is not an engine for this PC: " + "; ".join(why), 5)
    have = _version_for_package(shape, ctx.components, pkg)
    result = {"component": comp, "shape": shape, "title": name, "status": "installed" if not have else "updated", "changed": False, "installed_before": have, "source": "file"}
    if have and feedmod.version_key(have) >= feedmod.version_key(pkg.version) and not ctx.force:
        result.update(status="current", note=f"The engine for {name} {have} is already installed and is not older than this file ({pkg.version}); nothing was changed.")
        return result
    place = root(shape, ctx.components)
    target = ec.engine_dir(place) / updater.folder_name(pkg)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(longpath.long_path(target), ignore_errors=True)
    updater._move_dir(folder, target)
    if os.name != "nt":
        (target / exe_name(shape)).chmod(0o755)
    ctx.say("test", f"Test-starting the engine for {name} {pkg.version}", component=comp)
    ok, why_not = _test_start(target / exe_name(shape), shape=shape)
    if not ok:
        shutil.rmtree(longpath.long_path(target), ignore_errors=True)         # (never an older one)
        refused = updater.UpdateError(WORDS["start_failed"].format(model=name, version=pkg.version, why=why_not), 6)
        refused.refused_why = why_not
        raise refused
    removed = _prune(place, shape, target.name)
    result.update(changed=True, installed_after=pkg.version, folder=target.name, removed=removed,
                  note=(WORDS["updated"].format(model=name, old=have, new=pkg.version) if have
                        else WORDS["installed"].format(model=name, version=pkg.version, backend=pkg.backend)))
    try:
        serving = bool(ctx.serving())                      # a model that is serving keeps the old engine until it is started again
    except Exception:                                      # noqa: BLE001 - not knowing is not a reason to fail the install
        serving = False
    if serving:
        result["restart_needed"] = True
        result["note"] += " " + WORDS["restart"]
    return result


def same_build_installed(shape: str, components: Path | None, pkg, *, check_files: bool = True) -> bool:
    """Is a package of the SAME version, backend, variant and archs as the feed's `pkg` installed? An engine is the right one for a PC by its card family, not only by its
    version: a PC whose first install saw only its RX 6000 card holds 0.1.84 rdna2, and when the feed now picks 0.1.84 rx9070 for the R9700 the versions are equal but the package
    is not the one installed (QA0234 GHV-N-9290a). With `check_files` a damaged package (a missing or changed file) does not count either: a start refuses it,
    so it is fetched again (#10186)."""
    from strata_control import feed as feedmod
    want = feedmod.version_key(pkg.version)
    for item in installed(shape, components):
        if (feedmod.version_key(item.version) == want and item.backend == pkg.backend and (item.variant or "") == (pkg.variant or "")
                and getattr(item, "platform", pkg.platform) == pkg.platform and set(item.archs) == set(pkg.archs)):
            if check_files:
                try:
                    ec.verify(item, full=True)        # the check a start makes: every file's size and hash
                except ec.ComponentProblem:
                    continue
            return True
    return False


def newer_or_other_build(shape: str, components: Path | None, pkg, have: str | None, *, check_files: bool = True) -> bool:
    """Whether the feed's package is to be installed.  Compare it with the newest package of the SAME backend and platform: ``have`` may be the newest
    version across all backends, and a newer HIP package must not make an older CUDA package look current."""
    from strata_control import feed as feedmod
    if not have:
        return True
    mine = [item for item in installed(shape, components)
            if item.backend == pkg.backend and getattr(item, "platform", pkg.platform) == pkg.platform]
    if not mine:
        return True
    have = max((item.version for item in mine), key=feedmod.version_key)
    if feedmod.version_key(pkg.version) > feedmod.version_key(have):
        return True
    if feedmod.version_key(pkg.version) < feedmod.version_key(have):
        return False
    return not same_build_installed(shape, components, pkg, check_files=check_files)


def not_in_use(folder: Path, name: str, version: str) -> None:
    """Refuse to replace a package folder a running engine was started from. Not exit code 7: ensure() reads that as another update and waits for it."""
    from strata_control import folder_use, updater
    if folder_use.in_use(folder):
        raise updater.UpdateError(f"The engine for {name} {version} is damaged and a running model uses it. {updater.LAUNCH_NEXT_STEP}", 6)


def update_one(ctx, feed, shape: str, *, install_missing: bool = True, title: str | None = None) -> dict:
    """Bring the engine of `shape` up to the feed's: fetch the newest package that fits this PC (resumable download, archive SHA-256, the manifest hash the signed feed names,
    the package signature, every file's hash, the shape named in the manifest), put it NEXT TO the older ones, start it once (`--version`) and only then keep it. The Strata engine is
    never touched. `install_missing` False: nothing is done for a shape that has no engine installed yet (an explicit `strata update` only updates what is there).
    Returns the result row (``status``: installed, updated, current, none-installed, none-for-this-pc)."""
    from strata_control import feed as feedmod, longpath, updater
    comp = component_id(shape)
    name = shown(shape, title or title_from_feed(feed, shape))                   # what a person reads; `shape` and `comp` stay the keys
    any_installed = newest_version(shape, ctx.components)
    result = {"component": comp, "shape": shape, "title": name, "status": "current" if any_installed else "none-installed", "changed": False, "installed_before": any_installed}
    if not any_installed and not install_missing:
        return result
    pkg, reasons = choose(feed, shape, ctx.hardware, title=name if name != shape else None)
    if pkg is None:
        result.update(status="none-for-this-pc", note=WORDS["not_in_feed"].format(model=name), reasons=reasons)
        return result
    have = _version_for_package(shape, ctx.components, pkg)
    result["installed_before"] = have
    # N8: if a version failed unproven promotion and was auto-rolled back, do not re-install that same version
    # (unless --force), while STILL allowing any strictly newer release to be tried.
    if not getattr(ctx, "force", False) and pkg.version in failed_unproven_versions(shape, ctx.components):
        result["status"] = "failed-before"
        result["note"] = f"Engine for {name} {pkg.version} previously failed unproven startup and was rolled back; waiting for a newer version."
        return result
    # a launch (automatic) does not check the files: seconds of hashing at every start, and a download each time when a virus scanner keeps taking the same file
    if not newer_or_other_build(shape, ctx.components, pkg, have, check_files=not getattr(ctx, "automatic", False)):
        result["note"] = WORDS["current"].format(model=name)
        return result
    place = root(shape, ctx.components)
    prev_items = installed(shape, ctx.components)
    prev_folder_name = prev_items[-1].root.name if prev_items else None
    target = ec.engine_dir(place) / updater.folder_name(pkg)
    not_in_use(target, name, pkg.version)
    updater._free_space_check(place, pkg.size + pkg.installed_bytes, ctx, pkg.sha256, comp)
    archive = updater._download(ctx, comp, pkg.url, pkg.size, pkg.sha256, f"the engine for {name} {pkg.version}", feed)
    stage_root = old = None
    try:
        try:
            stage_root, _staged = updater.stage_engine(ctx, feed, pkg, archive, component_id=comp)
        except updater.UpdateError as exc:
            if exc.exit_code == 5:
                archive.unlink(missing_ok=True)                 # a refused package is not kept for a retry
            raise
        folder = stage_root / "engine" / updater.folder_name(pkg)
        target.parent.mkdir(parents=True, exist_ok=True)
        ctx.emit({"event": "progress", "phase": "install", "component": comp, "label": f"the engine for {name} {pkg.version}",
                  "done": 0, "total": 100, "percent": 0, "message": f"Installing engine for {name} {pkg.version}..."})
        if target.exists():
            not_in_use(target, name, pkg.version)                  # a model may have been started during the download
            old = stage_root / "replaced"
            try:
                os.replace(target, old)                            # must atomically rename aside (never copytree over a locked folder)
            except OSError as exc:
                raise updater.UpdateError(f"the damaged engine for {name} {pkg.version} could not be replaced, another program is using it ({exc}). "
                                          "Nothing was changed; run `strata update` again.", 6) from None
        try:
            updater._move_dir(folder, target)
            if os.name != "nt":
                (target / exe_name(shape)).chmod(0o755)
            ctx.emit({"event": "progress", "phase": "install", "component": comp, "label": f"the engine for {name} {pkg.version}",
                      "done": 100, "total": 100, "percent": 100, "message": f"Installed engine for {name} {pkg.version}"})
            ctx.say("test", f"Testing new engine for {name} {pkg.version}...", component=comp)
            ctx.emit({"event": "progress", "phase": "test", "component": comp, "label": f"the engine for {name} {pkg.version}",
                      "done": 25, "total": 100, "percent": 25, "stage": "probing", "message": f"Testing new engine for {name} {pkg.version}..."})
            ok, why = _test_start(target / exe_name(shape), shape=shape)
            if not ok:
                refused = updater.UpdateError(WORDS["start_failed"].format(model=name, version=pkg.version, why=why), 6)
                refused.refused_why = why                          # ensure() says the approved line as it is (never inside another line)
                raise refused
            ctx.emit({"event": "progress", "phase": "test", "component": comp, "label": f"the engine for {name} {pkg.version}",
                      "done": 100, "total": 100, "percent": 100, "stage": "passed", "message": f"Engine for {name} {pkg.version} test passed"})
        except BaseException:
            shutil.rmtree(longpath.long_path(target), ignore_errors=True)         # (never an older one)
            if old is not None:
                updater._move_dir(old, target)                     # the repair did not work: the folder is as it was
            raise
        # N8 (#10724/#11502): record unproven state (and updated `previous` folder) BEFORE pruning so `_prune`
        # keeps only the newest KEEP_VERSIONS packages plus the active rollback target.
        if shape in UNPROVEN_PROMOTION_SHAPES:
            mark_unproven(shape, target.name, pkg.version, previous_folder=prev_folder_name if prev_folder_name != target.name else None, components=ctx.components)
        removed = _prune(place, shape, target.name)
        archive.unlink(missing_ok=True)
        same_version = bool(have) and feedmod.version_key(have) == feedmod.version_key(pkg.version)
        result.update(status="updated" if have else "installed", changed=True, installed_after=pkg.version, folder=target.name, removed=removed,
                      note=(f"Engine for {name} {pkg.version} was damaged and is installed again." if old is not None
                            else f"Engine for {name} {pkg.version}: the build for this computer's graphics card ({pkg.backend}{'-' + pkg.variant if pkg.variant else ''}) is installed." if same_version
                            else WORDS["updated"].format(model=name, old=have, new=pkg.version) if have
                            else WORDS["installed"].format(model=name, version=pkg.version, backend=pkg.backend)))
        return result
    finally:
        if stage_root is not None:
            shutil.rmtree(longpath.long_path(stage_root), ignore_errors=True)


def hand_install_note(shape: str, components: Path | None = None) -> str:
    """#7119: why a package somebody unpacked by hand is not used, in one plain sentence ("" when there is nothing of the kind). The right place is
    ``<components>/shapes/<shape>/engine/<package>/`` with ``engine-component.json`` directly inside the package folder. Three mistakes are named: a
    package folder with an unreadable manifest, the files one folder too deep, and a shape engine in the Strata engine's own folder. Reads folder names and
    ``engine-component.json`` only (nothing is hashed, nothing is changed)."""
    import json
    comp = component_id(shape)
    components = Path(components) if components else ec.components_dir()
    place = ec.engine_dir(root(shape, components))
    right = f"{place}{os.sep}<package folder>{os.sep}"
    notes: list[str] = []
    try:
        entries = sorted(item for item in place.iterdir() if item.is_dir() and not item.name.startswith("."))[:64]
    except OSError:
        entries = []
    for entry in entries:
        try:
            ec.read_manifest(entry, comp)
            continue
        except ec.ComponentProblem as exc:
            problem = str(exc)
        deeper = None
        try:
            deeper = next((sub for sub in sorted(entry.iterdir()) if sub.is_dir() and (sub / ec.MANIFEST).is_file()), None)
        except OSError:
            pass
        if deeper is not None and not (entry / ec.MANIFEST).is_file():
            notes.append(f"the package in {entry.name} is one folder too deep: move {deeper.name} up so that {ec.MANIFEST} is directly inside a folder of {place}")
        else:
            notes.append(f"the package folder {entry.name} cannot be used ({problem})")
    strata = ec.engine_dir(components)
    try:
        wrong = sorted(item for item in strata.iterdir() if item.is_dir() and not item.name.startswith("."))[:64]
    except OSError:
        wrong = []
    for entry in wrong:
        try:
            data = json.loads((entry / ec.MANIFEST).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("id") == comp:
            notes.append(f"the engine for this model is in the Strata engine's folder ({entry.name}): move it to {place}")
    if not notes:
        return ""
    return "A package unpacked by hand: " + "; ".join(notes[:3]) + f". The right place is {right}."


LOCK_WAIT_S = 120.0
LOCK_POLL_S = 1.0


def refresh(shape: str, source: str, *, components: Path | None = None, hardware: dict | None = None, emit: Callable[[str], None] = print, cancel=None,
            title: str | None = None, progress: Callable[[int, int], None] | None = None) -> dict:
    """The explicit "bring the engine of `shape` up to the feed's" of a person's Update (the Qwen4 v3 update, strata_control/qwen4_update.py): the same signed feed, download, checks and test start as
    ``ensure`` / ``update_one``, but the outcome is a RESULT the caller can act on (``ensure`` hides an offline feed and a refused package behind the engine that is installed).  An engine that is current
    downloads nothing.  ``progress(done, total)`` is the package download in bytes.
    Returns {"ok", "changed", "status", "version", "note"}: ok False with the one plain line in ``note`` when the feed cannot be read, the package is refused or does not start, or there is no engine of
    this shape for this PC and none installed; ok True otherwise (installed, updated, current, or nothing for this PC while one is installed).  Never raises for what goes wrong on a PC."""
    from strata_control import acquisition, feed as feedmod, signing, updater
    components = Path(components) if components else ec.components_dir()
    hw = hardware or updater.detect_hardware()
    backend = hw.get("backend")
    have = newest_version(shape, components, backend=backend)
    name = shown(shape, title)

    def on_event(event: dict) -> None:
        if event.get("event") == "progress" and event.get("phase") in (None, "download") and progress is not None:
            progress(int(event.get("done") or 0), int(event.get("total") or 0))
        elif event.get("event") == "phase" and event.get("message") and event.get("phase") != "feed":
            emit(event["message"])
    ctx = updater.Context(components=components, source=source, trusted=signing.load_trusted_keys(), hardware=hw, cancel=cancel, feed_timeout=30.0, emit=on_event)
    try:
        with updater.update_lock(components):
            state = updater.State(components)
            try:
                feed = updater.open_feed(ctx, state)
            except feedmod.FeedError as exc:
                return {"ok": False, "changed": False, "status": "feed", "version": have, "note": WORDS["fetch_failed"].format(model=name, why=str(exc).rstrip("."))}
            state.save()
            result = update_one(ctx, feed, shape, title=title)
            state.save()
    except (updater.UpdateError, feedmod.FeedError, signing.SignatureError, acquisition.AcquisitionRefused, OSError) as exc:
        why = getattr(exc, "refused_why", None) or str(exc).rstrip(".")
        return {"ok": False, "changed": False, "status": "failed", "version": have, "note": WORDS["newer_failed"].format(model=name, why=why, have=have) if have else WORDS["fetch_failed"].format(model=name, why=why)}
    status = result.get("status")
    ok = status in ("installed", "updated", "current") or (status == "none-for-this-pc" and bool(have))
    return {"ok": ok, "changed": bool(result.get("changed")), "status": status, "version": newest_version(shape, components, backend=backend), "note": result.get("note") or ""}


def ensure(shape: str, source: str, *, components: Path | None = None, hardware: dict | None = None, emit: Callable[[str], None] = print, cancel=None,
           quiet_when_current: bool = True, title: str | None = None, automatic: bool = False, progress: Callable[[int], None] | None = None) -> Path | None:
    """The engine of `shape` is installed and up to date, from the signed feed at `source` (a URL or a folder). Returns its program, or None with one plain line through `emit` when
    there is none (not in the feed, nothing for this PC, the feed cannot be read). A newer package is fetched only when the feed can be read; an installed one keeps running when it
    cannot. This is what setup and `strata launch` call when a model of that shape is chosen.  `automatic` (`strata launch`): with an engine installed,
    the check for a newer one is a read nobody asked for, so a feed host that refused within the last hours is not asked again (netpolicy rule 4b);
    without one the feed is always read.  ``progress(percent)``: the download of the package, for a screen with a bar (0.2.25: the launch's bar stayed at 0% for the whole download)."""
    from strata_control import acquisition, feed as feedmod, signing, updater
    components = Path(components) if components else ec.components_dir()
    hw = hardware or updater.detect_hardware()
    backend = hw.get("backend")
    have = newest_version(shape, components, backend=backend)
    name = shown(shape, title)
    no_auto_raw = os.environ.get("STRATA_NO_AUTO_UPDATE")
    in_container = (
        Path("/.dockerenv").is_file()
        or str(os.environ.get("STRATA_CONTAINER") or "").strip().lower() in ("1", "true", "yes")
        or str(os.environ.get("STRATA_IN_DOCKER") or "").strip().lower() in ("1", "true", "yes")
    )
    no_auto = (str(no_auto_raw).strip().lower() in ("1", "true", "yes")) if no_auto_raw is not None and str(no_auto_raw).strip() != "" else in_container
    if automatic and have and no_auto:
        # #10274 / A25 (#8839): opt-out (and default inside container images) keeps the bundled engine version.
        try:
            return find(shape, components, backend=backend, full=False, title=title).exe
        except ec.EngineMissing:
            pass
    if not have:
        emit(WORDS["fetching"].format(model=name))
    ctx = updater.Context(components=components, source=source, trusted=signing.load_trusted_keys(), hardware=hw, cancel=cancel,
                          feed_timeout=5.0 if have else 30.0,           # an installed engine: a launch must not wait long for a feed that is not there
                          automatic=bool(automatic and have),
                          emit=lambda event: (progress(int(event.get("percent") or 0)) if progress is not None else None) if (event.get("event") == "progress" and event.get("phase") in (None, "download")) else
                          (emit(event["message"]) if event.get("event") == "phase" and event.get("message") and event.get("phase") != "feed" else None))
    try:
        deadline = time.monotonic() + (0.0 if automatic or acquisition.is_forbidden() else LOCK_WAIT_S)
        while True:
            try:
                with updater.update_lock(components):
                    state = updater.State(components)
                    try:
                        feed = updater.open_feed(ctx, state)
                    except feedmod.FeedError as exc:
                        if have:                                          # offline with an engine installed: the engine runs, nothing to say
                            return find(shape, components, backend=backend, full=False, title=title).exe
                        emit(WORDS["fetch_failed"].format(model=name, why=exc))
                        return None
                    state.save()
                    result = update_one(ctx, feed, shape, title=title)
                    state.save()
                break
            except updater.UpdateError as exc:
                if automatic or exc.exit_code != 7 or time.monotonic() >= deadline:
                    raise
                if cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else cancel()):
                    raise
                time.sleep(min(LOCK_POLL_S, max(0.0, deadline - time.monotonic())))
    except Exception as exc:                                      # noqa: BLE001 - with an engine installed, a check for a newer one never stops a launch
        if not isinstance(exc, (updater.UpdateError, feedmod.FeedError, signing.SignatureError, acquisition.AcquisitionRefused, OSError)) and not have:
            raise
        if have:
            if isinstance(exc, (updater.UpdateError, signing.SignatureError)):         # the feed was read and the newer package was refused or did not start: said, the old one runs
                emit(WORDS["newer_failed"].format(model=name, why=getattr(exc, "refused_why", None) or str(exc).rstrip("."), have=have))
            try:
                return find(shape, components, backend=backend, full=False, title=title).exe
            except ec.EngineMissing:
                pass
        emit(str(exc) if getattr(exc, "refused_why", None) else WORDS["fetch_failed"].format(model=name, why=str(exc).rstrip(".")))
        return None
    if result["status"] == "none-for-this-pc":
        if have:                                                      # the feed is readable but holds nothing for this shape / PC (a platform whose entry lands later): an engine that is installed
            try:                                                      # and passes the version and binary check keeps running, with one line
                kept = find(shape, components, backend=backend, full=False, title=title).exe
            except ec.EngineMissing:
                kept = None
            if kept is not None:
                emit(WORDS["kept"].format(model=name, version=have))
                return kept
        emit(result["note"])
        return None
    if result.get("changed") or not quiet_when_current:
        emit(result.get("note") or WORDS["ready"].format(model=name, version=newest_version(shape, components, backend=backend), backend=""))
    try:
        return find(shape, components, backend=backend, full=False, title=title).exe
    except ec.EngineMissing as exc:
        emit(str(exc))
        return None
