"""Bounded, read-only discovery of setup-written local model run configs.

The setup installer writes strata-*.json beside setup.py. A configured model is
not automatically a compatible or loadable model: component presence and native
engine compatibility are reported separately.

Finding an existing install: a terminal archive is a new folder with no run configs in it. The places where Strata
installs keep run configs (the Terminal's own folder, the folders earlier installs remembered in the user's settings file,
and the desktop app's install folder, which the Terminal shares) are searched read-only by strata_control/discovery.py,
the same function the launch screens use; the first place that has any is the main one. Nothing is copied or moved:
the configs name their engine and model files by absolute path, so the old install and its data folder keep
serving the models.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

from strata_control import custom_models, discovery, strata_manifest
from strata_control.doctor import inspect as inspect_components
from strata_control import gguf_preflight, hy4_flash, hy4_gguf, nemochonk_family
from strata_control.gguf_preflight import inspect_metadata, real_model_file
from strata_control.profiles import ProfileError


ROOT = Path(__file__).resolve().parents[1]
# a dot is allowed inside the name (DeepSeek-V4.1-Flash: "deepseek-v4.1-flash-ist-das-2.00bpw"), never two in a row and never first
MODEL_ID = re.compile(r"[a-z0-9](?:[a-z0-9_-]|\.(?!\.)){0,127}\Z")
MAX_CONFIG_BYTES = 1024 * 1024
MAX_CONFIGS = 128
MAX_IMPORT_SHARDS = 128
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf\Z", re.I)
STRATA_MAGIC = b"STRATA\x00\x01"
INKLING_ARCHS = frozenset({"inkling2", "inkling2_loop"})
SUPPORTED_ARCHITECTURES = INKLING_ARCHS | frozenset({
    "hy_v4_flash",
    "qwen4exp", "qwen35", "qwen2", "qwen", "deepseek2", "deepseek", "dsv41", "deepseek41", "qwen35moe", "muse-glimmer", "nemochonk"
})
SUPPORTED_SELECTIONS = frozenset({"qwen/Q2_0", "qwen/IQ2_XS", "qwen/IQ3_XXS", "qwen/IQ3_S",
                                   "swift/IQ2_XS", "swift/IQ3_XXS", "swift/IQ3_S", "coder/IQ1_M",
                                   "unsloth/UD-IQ4_XS", "unsloth/UD-Q4_K_XL", "unsloth/UD-Q5_K_XL", "unsloth/UD-Q6_K_XL",
                                   # round 0214: Unsloth's v3.1 sets (revision d9620119); the v3.1 UD-IQ4_XS has its own name, its Hub file names are UD-IQ4_XS's with four shards
                                   "unsloth/UD-IQ1_M", "unsloth/UD-Q2_0", "unsloth/UD-IQ2_XS", "unsloth/UD-Q2_K_XL", "unsloth/UD-IQ3_XXS",
                                   "unsloth/UD-Q3_K_XL", "unsloth/UD-IQ4_XS-v31",
                                   "unsloth/Q8_0", "gyro/Gyro-S", "gyro/Gyro-M"})


def settings_path() -> Path:
    """The user's Strata settings file: the same place setup.py writes it (%APPDATA%/Strata/settings.json, or
    $XDG_CONFIG_HOME/strata/settings.json). The desktop app sets STRATA_SETTINGS_FILE to a file of its own (in its data folder), so it
    never reads an older command-line install's list of Strata folders."""
    return discovery.own_settings_file()


def remembered_installs() -> list[Path]:
    """Earlier Strata folders recorded in the settings file, newest first. Read-only; a missing or unreadable file
    is an empty list."""
    return discovery._installs_in(discovery._read_json(settings_path()))        # noqa: SLF001


def _has_configs(directory: Path) -> bool:
    try:
        return directory.is_dir() and bool(_paths(directory))
    except (ProfileError, OSError):
        return False


def resolve_install(override: str | None = None) -> tuple[Path, str]:
    """(the main install folder, how it was found): explicit (an argument or STRATA_INSTALL_DIR), here (this folder has run
    configs), remembered (an earlier install from the settings file), app (the desktop app's install folder, shared with the
    Terminal) or default (the app's folder, with no model in it yet)."""
    raw = override or os.environ.get("STRATA_INSTALL_DIR")
    if raw is not None:
        path = Path(raw).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ProfileError("install directory must be an existing absolute directory", 5)
        return path.resolve(), "explicit"
    return discovery.find_install(here=ROOT)


def all_installs(override: str | None = None) -> list[tuple[Path, str]]:
    """Every folder with run configs, main one first: what `strata models list` shows and what the launch screens read."""
    directory, source = resolve_install(override)
    if source == "explicit":
        return [(directory, source)]
    found = [(p.path, p.source) for p in discovery.places(here=ROOT)]
    return found or [(directory, source)]


def install_dir(override: str | None = None) -> Path:
    return resolve_install(override)[0]


def _model_id(path: Path) -> str | None:
    if not path.name.startswith("strata-") or not path.name.endswith(".json") or \
            path.name.endswith(".shared-settings.json"):
        return None
    value = path.name[len("strata-"):-len(".json")]
    return value if MODEL_ID.fullmatch(value) else None


def _paths(directory: Path) -> list[tuple[str, Path]]:
    try:
        entries = [(name, path) for path in directory.iterdir() if (name := _model_id(path)) is not None]
    except OSError:
        raise ProfileError("cannot read installed model directory", 5) from None
    if len(entries) > MAX_CONFIGS:
        raise ProfileError("more than 128 model configs need inspection", 5)
    return sorted(entries, key=lambda item: item[0])


def _read(path: Path) -> tuple[bytes, dict]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        if stat.S_ISLNK(path.lstat().st_mode):
            raise ProfileError("run config must not be a symlink", 5)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size > MAX_CONFIG_BYTES:
                raise ProfileError("run config must be a regular file under 1 MiB", 5)
            raw = stream.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ProfileError("run config exceeds 1 MiB", 5)
        value = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, ProfileError):
            raise
        raise ProfileError("run config is unreadable or invalid JSON", 5) from None
    if not isinstance(value, dict) or not isinstance(value.get("exe"), str) or not value["exe"] or \
            not isinstance(value.get("tokenizer"), str) or not value["tokenizer"] or \
            not isinstance(value.get("args"), list) or \
            not all(isinstance(arg, str) for arg in value["args"]):
        raise ProfileError("run config lacks engine, tokenizer or string arguments", 5)
    return raw, value


def _short(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return "".join(char if char.isprintable() and char not in "\x1b\x7f" else " " for char in value)[:120]


def _arg(args: list[str], flag: str) -> str | None:
    try:
        index = args.index(flag)
        return args[index + 1] if index + 1 < len(args) else None
    except ValueError:
        return None


def context_flags(arch) -> tuple[str, ...]:
    """The flags a run config of this engine spells its context with, in the order they are tried (each engine spells
    it its own way).  The Qwen4-35B-A3B engine (`qwen4exp_q4_lite`) takes it three ways:
    `--max-ctx` (the .strata tiers, qwen4_family.STRATA_BUILD_FLAGS), `--max-context` (the GGUF builds and the main route)
    and `--ctx`; it was read as `--ctx` only, so the app saw no context for any of them and its Load model ran the whole
    setup again (W1-14: a re-run that also fetched a newer engine).  The ONE table of both readers (this file and
    tools/strata_mcp.py)."""
    if arch == "hy4-flash":
        return ("--context",)
    if arch == "ling32":
        return ("--ctx",)
    if arch == "nemochonk":
        return ("--ctx", "--max-context")          # both engines write --ctx (ncx for our packs, the PR #10138 engine for GGUF); --max-context is what an earlier build of this lane wrote
    if arch == "muse-glimmer":
        return ("--ctx", "--max-context", "--capacity")
    if arch == "qwen4exp_q4_lite":
        return ("--max-ctx", "--max-context", "--ctx")
    return ("--max-context",)


def context_word(cfg: dict, args=None) -> str | None:
    """The context a run config names, as the word in its args (None when it names none)."""
    args = args if args is not None else cfg.get("args")
    args = [str(x) for x in args] if isinstance(args, list) else []
    for flag in context_flags(cfg.get("arch")):
        word = _arg(args, flag)
        if word is not None:
            return word
    return None


def _missing_parts(report: dict) -> list[dict]:
    """The required parts a model's run config names that are not there: {"part": the component, "file": its file or folder name,
    "status": "missing" | "invalid"}. The app names them so a person is not told only that "some files are missing" (#3478)."""
    found = []
    for item in report.get("components", []):
        if item.get("required") and item.get("status") in ("missing", "invalid"):
            where = item.get("path")
            found.append({"part": _short(item.get("name")), "file": _short(os.path.basename(str(where).rstrip("/\\"))) if where else None,
                          "status": item["status"]})
    return found[:12]


def _summary(model_id: str, path: Path, raw: bytes, cfg: dict, report: dict) -> dict:
    context = str(cfg.get("max_context")) if cfg.get("arch") == "qwen38_dense" else context_word(cfg, cfg["args"])
    context_tokens = int(context) if isinstance(context, str) and 1 <= len(context) <= 8 and \
        context.isascii() and context.isdecimal() and 1 <= int(context) <= 16_777_216 else None
    backend = cfg.get("backend")
    row = {"id": model_id, "name": _short(cfg.get("model_name")) or model_id,
           "source_config": str(path), "source_sha256": hashlib.sha256(raw).hexdigest(),
           "backend": _short(backend) if backend is not None else None,
           "context_tokens": context_tokens,
           "component_status": "present" if report["ok"] else "missing_or_invalid",
           "issue_codes": [item.get("code") for item in report["issues"]][:32],
           "missing": _missing_parts(report),
           "execution_compatibility": "unverified"}
    custom = custom_models.summary_fields(cfg)
    if custom:                                          # a custom build: the person's own name for it, and what it is run as
        row.update(custom)
        row["name"] = custom["display_name"]
        row["alias"] = _short(cfg.get("model_name"))
    return row


def _inspect_one(model_id: str, path: Path) -> tuple[dict, dict]:
    raw, cfg = _read(path)
    try:
        report = inspect_components(path)
        after, _ = _read(path)
    except (OSError, ValueError):
        raise ProfileError("run config changed or became invalid during inspection", 6) from None
    if after != raw:
        raise ProfileError("run config changed during inspection; retry", 6)
    return _summary(model_id, path, raw, cfg, report), report


def list_installed(override: str | None = None) -> dict:
    directory, source = resolve_install(override)
    places = all_installs(override)
    models = []
    for place, place_source in places:
        try:
            entries = _paths(place) if place.is_dir() else []
        except ProfileError as exc:
            models.append({"id": place.name, "install_dir": str(place), "component_status": "invalid", "error": str(exc),
                           "execution_compatibility": "unverified"})
            continue
        for model_id, path in entries:
            if any(m.get("id") == model_id for m in models):
                continue                                   # the same model in a later place: the main one wins
            try:
                summary, _ = _inspect_one(model_id, path)
            except ProfileError as exc:
                summary = {"id": model_id, "source_config": str(path), "component_status": "invalid",
                           "error": str(exc), "execution_compatibility": "unverified"}
            summary["install_dir"] = str(place)
            summary["install_dir_source"] = place_source
            models.append(summary)
    return {"scope": "local_run_configs", "install_dir": str(directory), "install_dir_source": source,
            "install_dirs": [str(p) for p, _ in places],
            "models": models,
            "model_count": len(models), "discovery_limit": MAX_CONFIGS}


def inspect(model_id: str, override: str | None = None) -> dict:
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise ProfileError("model ID must be a setup config name without a path")
    directory, path = None, None
    for place, _src in all_installs(override):
        try:
            choices = dict(_paths(place)) if place.is_dir() else {}
        except ProfileError:
            continue
        if model_id in choices:
            directory, path = place, choices[model_id]
            break
    if path is None:
        raise ProfileError(f"model {model_id!r} is not configured in this installation", 5)
    summary, report = _inspect_one(model_id, path)
    return {"scope": "local_run_config", "install_dir": str(directory), "model": summary,
            "components": report}


def _gguf_header(path: Path) -> dict:
    """The first bytes of one model file (a link to it is followed: Hugging Face cache snapshots and Ollama blobs are links)."""
    real = real_model_file(path)
    try:
        descriptor = os.open(real, os.O_RDONLY)
        with os.fdopen(descriptor, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size < 8:
                raise ProfileError("GGUF shard is not a nonempty regular file", 5)
            header = stream.read(8)
    except OSError:
        raise ProfileError("GGUF shard is unreadable", 5) from None
    if header[:4] != b"GGUF":
        raise ProfileError("file does not begin with a GGUF header", 5)
    version = int.from_bytes(header[4:8], "little")
    if version not in (2, 3):
        raise ProfileError("GGUF header version is not recognized", 5)
    return {"name": path.name, "path": str(path), "bytes": details.st_size,
            "gguf_version": version}


def _candidate_selection(shards: list[Path]) -> dict | None:
    fingerprint_file = ROOT / "data" / "gguf_fingerprints.json"
    try:
        if fingerprint_file.stat().st_size > 128 * 1024:
            raise ProfileError("model fingerprint catalog exceeds 128 KiB", 5)
        catalog = json.loads(fingerprint_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise ProfileError("model fingerprint catalog is unavailable", 5) from None
    names = {item.name for item in shards}
    core = {n for n in names if not _is_ple_table_path(n)}          # a separately published n-gram table is a helper, not part of the set
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        expected = row.get("files") if isinstance(row, dict) else None
        if isinstance(expected, list) and expected and (names == {Path(name).name for name in expected}
                                                        or core == {Path(name).name for name in expected}):
            family, model = selection.split("/", 1)
            expected_experts = row.get("expert_bytes")
            return {"family": family, "model": model, "basis": "known_shard_names_only",
                    "expected_expert_types": sorted(expected_experts) if isinstance(expected_experts, dict) else [],
                    "expected_tensor_count": row.get("tensors") if type(row.get("tensors")) is int else None,
                    "setup_args_hint": ["--family", family, "--model", model,
                                        "--gguf-dir", str(shards[0].parent)]}
    return None


def _candidate_by_header(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    """A file set whose NAME setup does not know (renamed, or downloaded elsewhere) but whose header is exactly a known one: the same tensor
    count, the same payload size and the same expert formats as a row of the fingerprint table."""
    try:
        catalog = json.loads((ROOT / "data" / "gguf_fingerprints.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        if not isinstance(row, dict) or row.get("tensors") != tensors or row.get("bytes") != payload:
            continue
        expected = row.get("expert_bytes")
        if not isinstance(expected, dict) or set(expected) != experts:
            continue
        family, model = selection.split("/", 1)
        return {"family": family, "model": model, "basis": "header_size_and_tensors",
                "expected_expert_types": sorted(expected), "expected_tensor_count": tensors,
                "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}
    return None


def _swift_quant_hint(shards: list[Path]) -> str | None:
    """Only explicit, supported Swift quant names are selection hints."""
    if not any(re.search(r"(?:^|[-_.])swift(?:[-_.]|$)", p.name, re.I) for p in shards):
        return None
    return next((q for q in ("IQ2_XS", "IQ3_XXS", "IQ3_S")
                 if f"swift/{q}" in SUPPORTED_SELECTIONS and
                 any(re.search(r"(?:^|[-_.])" + re.escape(q) + r"(?:[-_.]|$)", p.name, re.I)
                     for p in shards)), None)


_QWEN4_HEADERS = {
    "UD-Q4_K_XL": (912, 36_228_357_632, frozenset({"Q4_K", "Q5_K", "Q6_K"})),  # Unsloth 85a51187 / 252c8a4e, both shard headers
    "UD-IQ4_XS": (912, 32_025_533_952, frozenset({"IQ4_XS", "Q4_K", "Q5_K"})),  # Unsloth 252c8a4e, both shard headers
}


def _qwen4_published_gguf(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    """Recognize a pinned Qwen4 pair by its names, sizes and validated header layout, not by checksum."""
    from strata_control import qwen4_family
    if len(shards) != 2:
        return None
    model = qwen4_family.build_of_gguf_file(shards[0].name)
    header = _QWEN4_HEADERS.get(model)
    if header is None or (tensors, payload, frozenset(experts)) != header:
        return None
    files = qwen4_family.gguf_files(model)
    shard1_name, shard1_size = files["shard1"][:2]
    # files["shard2"][0] is the shared XL PLE name; derive the split shard 2 name from shard 1.
    shard2_name = shard1_name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    try:
        actual = [(p.name, p.stat().st_size) for p in shards]
    except OSError:
        return None
    # build_of_gguf_file also maps the trunk view to model, so require the exact shard 1 name.
    if actual != [(shard1_name, shard1_size), (shard2_name, files["shard2"][1])]:
        return None
    return {
        "family": qwen4_family.FAMILY,
        "model": model,
        "basis": "header_size_and_tensors",
        "expected_expert_types": sorted(header[2]),
        "expected_tensor_count": header[0],
        "setup_args_hint": ["--family", qwen4_family.FAMILY, "--model", model, "--gguf-dir", str(shards[0].parent)],
    }


def _qwen36_candidate(shards: list[Path], issues: list[str], notes: list[str]) -> dict | None:
    """A qwen35moe file set (#5869): every tensor's type checked against what the Qwen3.6 engine's loader takes (strata_control/q36_types.py);
    any tensor it would refuse makes the set unsupported (the existing words), otherwise family qwen36 at the size setup installs it as.
    An Ornith-1.5-35B file runs on the same engine path, so it is read as family ornith with its own sizes (strata_control/ornith_types.py)."""
    from strata_control import gguf_preflight, q36_types, ornith_types
    types: dict[str, int] = {}
    try:
        for item in shards:
            types.update(gguf_preflight.tensor_types(item))
    except ProfileError as exc:
        issues.append(f"{shards[0].name}: {exc}")
        return None
    if q36_types.problems(types) or len(shards) != 1:      # the engine reads one GGUF file
        issues.append("unsupported_or_missing_architecture")
        return None
    # the family by the file's own name first: Ornith's files are the same architecture under their own names and sizes
    is_ornith = str(shards[0].name).lower().startswith("ornith-1.5-35b")
    table = ornith_types if is_ornith else q36_types
    family = table.FAMILY
    model, published = table.size_for(shards[0].name, types)
    if not published:
        notes.append(f"These files are not exactly a build Strata has tested; they have the layout of {family} "
                     f"{model}, so Strata uses them as that model. Check a few answers before you rely on them.")
    from tools.gguf_reader import GGML_TYPES
    experts = sorted({GGML_TYPES.get(t, str(t)) for n, t in types.items() if n.endswith("_exps.weight")})
    return {"family": family, "model": model, "basis": "qwen35moe_engine_types" if not published else "published_file_name",
            "expected_expert_types": experts, "expected_tensor_count": len(types),
            "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}


def _inkling_build_for_bytes(total_bytes: int, name: str = "") -> str:
    """Map a local Inkling-2-Mini .strata or .gguf file size/name to the closest catalog build."""
    low = str(name or "").lower()
    if "sq-20" in low or "sq_20" in low or "sqv2-20" in low or "sqv2_20" in low:       # (0.2.23's file is Inkling-2-Mini-SQv2-20.strata)
        return "SQ-20"
    if "sq-15" in low or "sq_15" in low:
        return "SQ-15"
    if "sq-10" in low or "sq_10" in low:
        return "SQ-10"
    from strata_control import inkling_family, inkling_fit
    unbound = inkling_family.unbound_build_for_file(name)
    if unbound:
        return unbound
    cyber = inkling_family.cyber_build_for_file(name)
    if cyber:
        return cyber
    for b in inkling_fit.GGUF_ORDER:                    # every GGUF build the engine reads: the offered ones and the quants that are no longer offered
        if b.lower() in low:
            return b
    if total_bytes >= 17_000_000_000:
        return "SQ-20"
    if total_bytes >= 12_000_000_000:
        return "SQ-15"
    return "SQ-10"


def _inkling_candidate(shards: list[Path], total_bytes: int, observed_experts: set[str],
                       observed_tensor_count: int, model_dir: Path, notes: list[str]) -> dict:
    """An Inkling-2-Mini GGUF file set (both unsloth `inkling2` and ggml-org `inkling2_loop`)."""
    build = _inkling_build_for_bytes(total_bytes, shards[0].name)
    sidecar = model_dir / "dflash2.safetensors"
    if sidecar.is_file():
        notes.append("Found the Inkling-2-Mini DFlash 2 drafter (dflash2.safetensors) beside the model; Strata will use it.")
    elif any(p.is_file() and (p.name.lower().startswith("dspark") and p.name.lower().endswith(".gguf") or p.name.lower() == "mtp.safetensors")
             for p in model_dir.iterdir()):
        notes.append("Found an older DSpark drafter file beside the model; Strata 0.2.23 does not use it. Its one drafter is DFlash 2 (dflash2.safetensors); without that file the model runs with no drafter.")
    vision_strata = next((model_dir / n for n in ("Inkling-2-Mini-Vision-v2.strata", "Inkling-2-Mini-Vision.strata") if (model_dir / n).is_file()), None)
    if vision_strata is not None:
        notes.append(f"Found {vision_strata.name} beside the model; pictures will work.")
    target = str(shards[0]) if len(shards) == 1 else str(model_dir)
    return {"family": "inkling-2-mini", "model": build, "basis": "inkling2_gguf",
            "expected_expert_types": sorted(observed_experts),
            "expected_tensor_count": observed_tensor_count,
            "setup_args_hint": ["--family", "inkling-2-mini", "--model", build, "--gguf-dir", target]}


def _strata_header(path: Path) -> dict:
    """Validate the 8-byte STRATA v1.1 header of one local .strata model file."""
    real = real_model_file(path)
    try:
        descriptor = os.open(real, os.O_RDONLY)
        with os.fdopen(descriptor, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size < 32:
                raise ProfileError("STRATA file is not a nonempty regular file", 5)
            head = stream.read(len(STRATA_MAGIC))
    except OSError:
        raise ProfileError("STRATA file is unreadable", 5) from None
    if head != STRATA_MAGIC:
        raise ProfileError("file does not begin with a STRATA v1.1 header", 5)
    return {"name": path.name, "path": str(path), "bytes": details.st_size, "strata_version": 1}


def _list_strata(folder: Path) -> tuple[list[Path], list[str]]:
    """(primary .strata model files, companion vision .strata names) in one folder."""
    models: list[Path] = []
    visions: list[str] = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                low = entry.name.lower()
                if not low.endswith(".strata"):
                    continue
                try:
                    is_file = entry.is_file() or entry.is_symlink()
                except OSError:
                    is_file = False
                if not is_file:
                    continue
                if "vision" in low or "engram" in low:
                    if "vision" in low:
                        visions.append(entry.name)
                    continue
                if low.startswith("qwen4-35b-a3b-") and "-mtp" in low:
                    continue                                 # Qwen4-35B-A3B's MTP sidecar is a companion of the model beside it, not a second model
                if low.startswith("nemochonk-nano-95b-a7b-") and "-dmtp5" in low:
                    continue                                 # NemoChonk's DMTP5 drafter shard is a companion too
                models.append(Path(entry.path))
    except OSError:
        raise ProfileError("cannot inspect model directory", 5) from None
    return sorted(models, key=lambda p: p.name), sorted(visions)


def _strata_build_for(family: str, total_bytes: int, name: str) -> str:
    """The closest published build of a .strata file of this family: by a size word in its name (sq-64 ...), else by size."""
    if family == "ling-3.2-air":
        return "SQ-96"                                   # the one build
    if family == "nemochonk":
        from strata_control import nemochonk_family
        return nemochonk_family.build_of_file(name) or min(nemochonk_family.OFFICIAL_BUILDS, key=lambda b: abs(nemochonk_family.FILES[nemochonk_family.MODEL_FILES[b]][0] - total_bytes))
    if family == "qwen4-35b-a3b":
        from strata_control import qwen4_family, qwen4_fit
        return qwen4_family.build_of_file(name) or min(qwen4_fit.BUILD_BYTES, key=lambda b: abs(qwen4_fit.BUILD_BYTES[b] - total_bytes))
    if family == "hy4-flash":
        from strata_control import hy4_fit
        low = str(name or "").lower().replace("_", "-")
        for build in hy4_fit.BUILDS:
            if build.lower() in low:
                return build
        return min(hy4_fit.BUILDS, key=lambda b: abs(float(hy4_fit.BUILDS[b]["file_gb"]) * 1e9 - total_bytes))
    return _inkling_build_for_bytes(total_bytes, name)


def _official_strata(family: str, name: str, total_bytes: int) -> bool:
    """A file Strata published: its exact name and its exact byte size (setup's own table). Anything else is a custom build."""
    if family == "ling-3.2-air":
        from strata_control import ling32_family
        return ling32_family.size_of(name) == total_bytes
    if family == "nemochonk":
        from strata_control import nemochonk_family
        return nemochonk_family.size_of(name) == total_bytes
    if family == "qwen4-35b-a3b":
        from strata_control import qwen4_family
        return qwen4_family.size_matches(name, total_bytes)          # the current pin or the earlier v2 file of Compact / Balanced
    if family == "hy4-flash":
        from strata_control import hy4_family
        return hy4_family.size_of(name) == total_bytes
    from strata_control import inkling_family
    row = getattr(inkling_family, "ALL_FILES", {}).get(name)
    return bool(row) and row[0] == total_bytes


def _official_inkling_gguf(name: str, total_bytes: int) -> bool:
    from strata_control import inkling_family
    row = getattr(inkling_family, "ALL_FILES", {}).get(name)
    return bool(row) and row[0] == total_bytes


def _custom_candidate_info(candidate: dict | None, *, official: bool, suggestion: str, kind: str) -> None:
    """Say on the candidate whether this is a custom build (files of a family Strata runs that Strata did not publish: a fine-tune, a merge, another
    maker's quantization) and what to call it. The family and size in `candidate` stay what Strata runs the files as (`base_family`, `base_model`)."""
    if candidate is None:
        return
    custom = not official
    candidate.update({"custom": custom, "base_family": candidate["family"], "base_model": candidate["model"],
                      "family_title": custom_models.DISPLAY_FAMILY.get(candidate["family"], candidate["family"]),
                      "suggested_label": custom_models.clean_label(suggestion, "Custom build"), "file_kind": kind})


def _strata_label(path: Path, info: dict) -> str:
    stem = re.sub(r"(?i)\.strata\Z", "", path.name)
    return info.get("name") or stem


def _plan_import_strata(path: Path, is_dir: bool) -> dict:
    """Inspect a local .strata model file (Inkling-2-Mini or HY-4 Flash, any file name) or a folder holding .strata files. The family comes from the file's own
    manifest (Section 0: `arch` / `model_type`; both header layouts, the 4 KiB one at 0x10 and the 16 KiB-aligned one at 0x20), never from the file name alone."""
    notes: list[str] = []
    issues: list[str] = []
    folder_holds: list[dict] = []
    if is_dir:
        shards, visions = _list_strata(path)
        if not shards:
            raise ProfileError("no GGUF or .strata model files found at the model import path", 5)
        if len(shards) > 1:
            issues.append("multiple_model_groups")
            for p in shards:
                fam = None
                try:
                    fam = strata_manifest.inspect(p)["family"]
                except (ValueError, OSError):
                    pass
                size = p.stat().st_size
                folder_holds.append({"file": p.name, "files": 1, "folder": str(path), "family": fam,
                                     "model": _strata_build_for(fam, size, p.name) if fam else None})
        model_dir = path
    else:
        if "vision" in path.name.lower():
            raise ProfileError("this is a picture reader shard, not a model. Choose the model's own "
                               ".strata or .gguf file; Strata finds the reader next to it", 5)
        shards = [path]
        model_dir = path.parent
        visions = [c.name for c in model_dir.iterdir()
                   if c.is_file() and c.name.lower().endswith(".strata") and "vision" in c.name.lower()][:4]
    files: list[dict] = []
    for item in shards:
        try:
            files.append(_strata_header(item))
        except ProfileError as exc:
            issues.append(f"{item.name}: {exc}")
    total_bytes = sum(f["bytes"] for f in files)
    family: str | None = None
    identity: dict = {}
    if files and not issues and len(shards) == 1:
        try:
            identity = strata_manifest.inspect(shards[0])
            family = identity["family"]
            if family is None:
                issues.append("unsupported_or_missing_architecture")
            elif identity["guessed"]:
                notes.append(f"Strata could not unpack the description inside {shards[0].name} on this computer, so it took the model type from the file's "
                             f"name or size: {custom_models.DISPLAY_FAMILY[family]}. If that is wrong, the engine will say so when it loads.")
        except (ValueError, OSError) as exc:
            issues.append(f"{shards[0].name}: {exc}")
    candidate = None
    arch = None
    if family and not issues:
        build = _strata_build_for(family, total_bytes, shards[0].name)
        arch = {"inkling-2-mini": "inkling2_loop", "ling-3.2-air": "ling32", "qwen4-35b-a3b": "qwen4exp_q4_lite", "nemochonk": "nemochonk"}.get(family, "hy4flash")
        basis = {"inkling-2-mini": "inkling2_strata", "ling-3.2-air": "ling32_strata", "qwen4-35b-a3b": "qwen4_strata", "nemochonk": "nemochonk_strata"}.get(family, "hy4_strata")
        candidate = {"family": family, "model": build, "basis": basis, "expected_expert_types": [], "expected_tensor_count": None,
                     "setup_args_hint": ["--family", family, "--model", build, "--gguf-dir", str(shards[0])]}
        _custom_candidate_info(candidate, official=_official_strata(family, shards[0].name, total_bytes),
                               suggestion=_strata_label(shards[0], identity), kind="strata")
    title = custom_models.DISPLAY_FAMILY.get(family or "", "the model")
    messages = list(notes)
    if folder_holds:
        names = [f"{h['family']} {h['model']} ({h['file']})" if h.get("model") else h["file"] for h in folder_holds[:8]]
        messages.append(f"The folder holds {len(folder_holds)} models: " + "; ".join(names) +
                        ". Choose the folder of the one you want, or type the path of its .strata or .gguf file.")
    if any(i == "unsupported_or_missing_architecture" for i in issues):
        messages.append(UNSUPPORTED_MODEL_TYPE)
    elif visions and family:
        messages.append(f"{visions[0]} is the picture reader shard for {title}; pictures will work.")
    return {"source": str(path), "model_dir": str(model_dir), "scope": "local_gguf_candidate", "files": files,
            "file_count": len(files), "total_bytes": total_bytes, "file_kind": "strata",
            "custom": bool(candidate and candidate.get("custom")),
            "metadata": {"architecture": arch, "tokenizer_model": "gpt2", "tokenizer_tokens_present": True,
                         "tokenizer_merges_present": True, "strata_layout": identity.get("layout"),
                         "manifest_read": identity.get("manifest_read", False)} if arch else None,
            "candidate_selection": candidate,
            "plain_issues": list(dict.fromkeys(plain_issue(i) for i in issues)),
            "observed_expert_types": [], "observed_tensor_count": 0,
            "ignored_auxiliary_files": sorted(visions),
            "projectors": [{"name": v, "status": "ok", "pinned": True,
                            "plain": f"{v} is the picture reader shard for {title}; pictures will work."} for v in visions] if family else [],
            "messages": messages, "already_set_up": _already_set_up(shards, candidate),
            "reads_pictures": bool(visions) and not issues,
            "folder_holds": folder_holds, "missing_shards": [],
            "file_set_status": "plausible" if not issues and candidate is not None else "invalid_or_incomplete",
            "issues": issues, "adoption_status": "requires_architecture_quantization_tokenizer_and_engine_checks",
            "execution_compatibility": "unverified", "would_write": False,
            "notes": ["Local .strata file inspected read-only; no model is adopted or copied by this preview"]}


def known_set_by_header(first_shard: Any) -> str | None:
    """``family/model`` (``qwen/IQ3_S``, ``unsloth/UD-Q4_K_XL``) of the file set that starts at ``first_shard`` when its header is EXACTLY one row of data/gguf_fingerprints.json: the same tensor count,
    the same payload size and the same expert formats over every shard (the other shards are found beside the first by their ``-00001-of-0000N`` names). Never the layout guess of
    ``_candidate_by_layout``. None: no exact match, a shard missing, or a file that cannot be read."""
    try:
        path = Path(first_shard)
        match = SHARD.match(path.name)
        if match:
            total = int(match.group(3))
            if not 1 <= total <= MAX_IMPORT_SHARDS:
                return None
            shards = [path.with_name(f"{match.group(1)}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
            if not all(p.is_file() for p in shards):
                return None
        else:
            shards = [path]
        tensors = payload = 0
        experts: set[str] = set()
        for number, item in enumerate(shards):
            inspected = inspect_metadata(item)
            # the first shard names the architecture; a later shard of a split set (llama.cpp's gguf-split, Strata's own IQ3_S) carries tensors only: no architecture is no objection, another one is
            if inspected["architecture"] != "qwen4exp" and (number == 0 or inspected["architecture"] is not None):
                return None
            experts.update(inspected["expert_tensor_types"])
            tensors += inspected["tensor_count_scanned"]
            payload += int(inspected.get("payload_bytes_required") or 0)
        found = _candidate_by_header(shards, tensors, payload, experts)
        return f"{found['family']}/{found['model']}" if found else None
    except Exception:                         # noqa: BLE001 - a file that cannot be judged is not matched
        return None


def _candidate_by_layout(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    """A qwen4exp file set that is no build Strata has tested (a fine-tune, a K-quant mix from another maker) but has the layout of one
    (#3651 #3777): the closest row by expert formats, then by size. Strata uses the files as that model and says so; it never refuses a
    working file for not being on the list (recommend, never force)."""
    try:
        catalog = json.loads((ROOT / "data" / "gguf_fingerprints.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    best = None
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        if not isinstance(row, dict) or row.get("tensors") != tensors or not isinstance(row.get("expert_bytes"), dict):
            continue
        have = set(row["expert_bytes"])
        union = have | experts
        score = (len(have & experts) / len(union)) if union else 0.0
        key = (-score, abs(int(row.get("bytes") or 0) - payload), selection)
        if score > 0 and (best is None or key < best[0]):
            best = (key, selection, have)
    if best is None:
        return None
    family, model = best[1].split("/", 1)
    return {"family": family, "model": model, "basis": "same_layout_other_build",
            "expected_expert_types": sorted(best[2] | experts), "expected_tensor_count": tensors,
            "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}


def _already_set_up(shards: list[Path], candidate: dict | None) -> dict | None:
    """Is this model already installed (a run config of any known install names the file) and what was prepared beside it (pack, draft
    layer, picture reader)? Read-only; None when the file set is not one Strata knows."""
    if not shards or candidate is None:
        return None
    first = shards[0]
    cfg = discovery.run_config_for(first, discovery.places(here=ROOT))
    beside = discovery.prepared_beside(first, discovery.remembered_data_dirs())     # the data folder in use too: a model folder outside it must not hide the draft layer setup wrote there
    if cfg is None and not any(beside.get(k) for k in ("pack", "mtp", "mmproj")):
        return {"config": None, "data_dir": str(beside["data_dir"]) if beside.get("data_dir") else None, "pack": None, "mtp": None, "mmproj": None}
    return {"config": str(cfg) if cfg else None, **{k: (str(v) if v else None) for k, v in beside.items()}}


#: the one sentence for a Hy4-Flash GGUF on a computer where the Hy4 GGUF engine does not exist (it is in the NVIDIA CUDA engines only)
HY4_GGUF_NEEDS_NVIDIA = "Hy4-Flash GGUF needs an NVIDIA GPU in this release"


def hy4_gguf_runs_here() -> bool:
    """Whether the Hy4-Flash GGUF engine can run on this computer: it is built into the NVIDIA (CUDA) engines only, so the computer's engine
    family must be CUDA. The family is read the way the engine choice reads it (display adapters, nvidia-smi, STRATA_ENGINE_BACKEND); a
    computer that cannot say is treated as not having it, because a candidate the installer then refuses is worse than a clear reason."""
    return hy4_gguf.runs_here()


ISSUE_WORDS = {
    "not_on_this_mac": "Unsloth's UD-IQ1_M set doesn't run on a Mac yet; the UD-IQ1_S, 2.00 and 2.25 sets do",
    "not_on_this_spark": "Unsloth's 1-bit DeepSeek sets were not tested on a DGX Spark yet; the 2.00 and 2.25 sets were",
    "multiple_model_groups": "the folder holds more than one model",
    "incomplete_or_invalid_shard_set": "some parts of the model are missing",
    "unrecognized_or_unsupported_model_variant": "this is not a model size Strata knows",
    "unsupported_or_missing_architecture": "this model type is not supported by the Strata engine (add it as a Custom model API with llama-server instead)",
    "unsupported_or_incomplete_tokenizer_metadata": "the file has no usable tokenizer",
    "missing_or_unexpected_expert_quantization": "its quantization is not one Strata knows",
    "hy4_flash_gguf_needs_nvidia": HY4_GGUF_NEEDS_NVIDIA,
    "hy4_flash_gguf_needs_cuda13": hy4_flash.NO_GGUF_CUDA12,
    "nemochonk_gguf_unsupported": nemochonk_family.GGUF_UNSUPPORTED_WORDS,
}
# the checker's own sentences about one file, in words
_REASON_WORDS = (
    ("not a nonempty regular file", "the file is empty or is not a file"),
    ("unreadable", "the file cannot be read (is it open in another program, or on a drive that is gone?)"),
    ("could not be read", "the file cannot be read (is it open in another program, or on a drive that is gone?)"),
    ("is missing", "the file is not there"),
    ("link to a file that is not there", "this is a shortcut to a file that is not there any more"),
    ("does not begin with a gguf header", "this is not a GGUF model file"),
    ("does not begin with a strata", "this is not a .strata model file"),
    ("strata header is not valid", "the .strata file's header is damaged or cut short (a download or copy that did not finish)"),
    ("strata manifest", "the description inside this .strata file cannot be read"),
    ("header version", "this GGUF is from a format Strata does not read"),
    ("requires gguf v3", "this GGUF is in an old format (version 2); Strata reads version 3"),
    ("metadata is truncated", "the file is cut short (a download or copy that did not finish)"),
    ("payload is shorter", "the file is shorter than its own header says (a download or copy that did not finish)"),
    ("exceeds the bounded inspection limit", "its header is larger than Strata reads"),
    ("too large to inspect", "its header is larger than Strata reads"),
    ("unsupported encoding or shape", "it stores weights in a format Strata does not read"),
    ("unsupported array type", "its header uses a type Strata does not read"),
    ("unsupported value type", "its header uses a type Strata does not read"),
    ("byte ranges overlap", "its header is damaged"),
    ("unsupported_architecture", "this model type is not supported by the Strata engine (add it as a Custom model API with llama-server instead)"),
    ("symlink", "this is a shortcut (symbolic link) that cannot be followed"),
)


def _not_here(model: str) -> str | None:
    from strata_control import dsv41_fit
    return dsv41_fit.not_here(model)


def plain_issue(code: str) -> str:
    """One problem from the GGUF preview, in words, with the file's name when it is about one file
    (`file.gguf: GGUF shard is not a nonempty regular file`)."""
    code = str(code)
    if code in ISSUE_WORDS:
        return ISSUE_WORDS[code]
    name, sep, reason = code.partition(": ")
    if not (sep and name.lower().endswith((".gguf", ".strata"))):
        name, reason = "", code
    low = reason.lower()
    words = next((w for key, w in _REASON_WORDS if key in low), reason.replace("_", " "))
    return f"{name}: {words}" if name else words


def missing_words(missing: list | None) -> str:
    """"x-00002-of-00002.gguf is missing" for the shards of a split model that are not in the folder (#3478); "" when none are known."""
    names = [str(n) for n in missing or []]
    if not names:
        return ""
    if len(names) == 1:
        return f"{names[0]} is missing"
    if len(names) == 2:
        return f"{names[0]} and {names[1]} are missing"
    return f"{names[0]}, {names[1]} and {len(names) - 2} more files are missing"


def problem_words(issues: list, limit: int = 3, missing: list | None = None) -> str:
    """The problems of a file set as ONE sentence part, each said once: the same reason for several files names the files together
    ("a.gguf and b.gguf: the file is cut short"), a reason that was already given is not given again, and a long list is cut with a count.
    A folder that holds several models does not also say "not a size Strata knows"."""
    codes = [str(x) for x in issues or []]
    named = missing_words(missing)
    if named:                                                # the generic "some parts are missing" is replaced by the files
        codes = [x for x in codes if x != "incomplete_or_invalid_shard_set"]
    if "multiple_model_groups" in codes:
        codes = [x for x in codes if x != "unrecognized_or_unsupported_model_variant"]
    by_reason: dict[str, list[str]] = {}
    for code in codes:
        words = plain_issue(code)
        name, sep, reason = words.partition(": ")
        if sep and name.lower().endswith((".gguf", ".strata")):
            by_reason.setdefault(reason, []).append(name)
        else:
            by_reason.setdefault(words, [])
    parts = [named] if named else []
    for reason, names in by_reason.items():
        if not names:
            parts.append(reason)
        elif len(names) <= 2:
            parts.append(f"{' and '.join(names)}: {reason}")
        else:
            parts.append(f"{names[0]}, {names[1]} and {len(names) - 2} more files: {reason}")
    if len(parts) > limit:
        parts = parts[:limit] + [f"and {len(parts) - limit} more problem" + ("s" if len(parts) - limit > 1 else "")]
    return "; ".join(parts)


UNSUPPORTED_MODEL_TYPE = ("This model type isn't supported by the Strata engine. "
                          "Add it as a Custom model API (llama-server) instead.")
# The picture readers Strata ships a pinned copy of (setup downloads and checks one of these next to the model).
# (name, size in bytes) as setup.py pins them: setup would delete a file of that name with another size, so only an exact
# match is called "the official one".
PINNED_PROJECTORS = {"mmproj-qwen3.8-flash-next-bf16.gguf": 907543008, "mmproj-f16.gguf": 899283584}
OUR_PROJECTOR_TYPES = {"qwen3vl_merger"}


def _assess_projector(path: Path) -> dict:
    """What a picture-reader file (mmproj*.gguf) next to a model is, in words; never blocks the import."""
    try:
        size = path.stat().st_size
    except OSError:
        size = -1
    pinned_size = PINNED_PROJECTORS.get(path.name.lower())
    is_pinned = pinned_size is not None and abs(pinned_size - size) <= 4096
    row = {"name": path.name, "status": "unreadable", "pinned": is_pinned}
    try:
        info = inspect_metadata(path)
    except ProfileError:
        row["plain"] = f"{path.name} could not be read as a picture reader, so it is not used."
        return row
    row["architecture"], row["projector_type"] = info["architecture"], info.get("projector_type")
    if info["architecture"] != "clip":
        row["status"] = "not_a_projector"
        row["plain"] = f"{path.name} is not a picture reader (mmproj) file, so it is not used."
    elif info.get("projector_type") not in OUR_PROJECTOR_TYPES:
        row["status"] = "unsupported"
        row["plain"] = (f"{path.name} reads pictures for a different kind of model. "
                        "Strata cannot use it; add that model as a Custom model API (llama-server) instead.")
    elif row["pinned"]:
        row["status"] = "ok"
        row["plain"] = f"{path.name} is the picture reader Strata uses for this model family; pictures will work."
    else:
        row["status"] = "other_name"
        row["plain"] = (f"{path.name} is a picture reader of the right kind but not the file Strata checks; "
                        "Strata uses the official one (mmproj-Qwen3.8-Flash-Next-BF16.gguf) and "
                        "downloads it when it is not in the folder.")
    return row


MAX_LISTED = 5000            # .gguf files looked at in one folder (the checker reads headers of the chosen set only)
MAX_TREE_DIRS = 300          # folders looked into when the picked folder holds no GGUF itself
TREE_DEPTH = 3
SKIP_DIRS = frozenset({"packs", "mtp", "engine", "node_modules", "windows", "program files", "program files (x86)",
                       "$recycle.bin", "system volume information", "appdata"})


DRAFT_LAYER = re.compile(r"mtp[-_][a-z0-9_.-]*\.gguf")
INKLING_AUX_GGUF = re.compile(r"(?:dspark|imatrix)[a-z0-9_.-]*\.gguf")
#: Qwen4-35B-A3B's PLE (per-layer embeddings) tables (Qwen4-35B-A3B-PLE-Q4.gguf / -Q8_0.gguf) are companions of a .strata build, never a model of their own
PLE_TABLE = re.compile(r"qwen4-35b-a3b-ple-[a-z0-9_.-]*\.gguf")


def _list_gguf(folder: Path) -> tuple[list[Path], list[str], bool]:
    """(model files, picture-reader file names, cut) of one folder. A link to a file counts (it is followed when read); a name that
    only ends in .gguf but is a folder does not."""
    shards: list[Path] = []
    readers: list[str] = []
    cut = False
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                low = entry.name.lower()
                if not low.endswith(".gguf"):
                    continue
                try:
                    is_file = entry.is_file() or entry.is_symlink()
                except OSError:
                    is_file = False
                if not is_file:
                    continue
                if low.startswith("mmproj"):
                    readers.append(entry.name)
                    continue
                if DRAFT_LAYER.fullmatch(low) or INKLING_AUX_GGUF.fullmatch(low) or PLE_TABLE.fullmatch(low):
                    continue                          # Strata's own draft layer (mtp-q2_0.gguf) or Inkling dspark/imatrix is not a second model (#4693)
                if len(shards) >= MAX_LISTED:
                    cut = True
                    break
                shards.append(Path(entry.path))
    except OSError:
        raise ProfileError("cannot inspect GGUF directory", 5) from None
    return shards, readers, cut


def _folders_with_models(root: Path) -> list[Path]:
    """The folders under `root` (a Strata data folder, a whole Hugging Face repository, a drive's model folder) that hold model files,
    breadth first, `TREE_DEPTH` levels deep. A folder with models is not searched further."""
    found: list[Path] = []
    seen: set[str] = set()
    queue = [(root, 0)]
    while queue and len(seen) < MAX_TREE_DIRS:
        folder, depth = queue.pop(0)
        try:
            key = os.path.normcase(os.path.realpath(folder))
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        try:
            with os.scandir(folder) as scan:
                entries = sorted(scan, key=lambda e: e.name.lower())
        except OSError:
            continue
        if any((e.name.lower().endswith(".gguf") and not e.name.lower().startswith("mmproj")
                and not DRAFT_LAYER.fullmatch(e.name.lower()) and not INKLING_AUX_GGUF.fullmatch(e.name.lower()) and not PLE_TABLE.fullmatch(e.name.lower()))
               or (e.name.lower().endswith(".strata") and "vision" not in e.name.lower() and "engram" not in e.name.lower())
               for e in entries):
            found.append(folder)
            continue
        if depth >= TREE_DEPTH:
            continue
        for e in entries:
            try:
                if e.is_dir() and not e.name.startswith(".") and e.name.lower() not in SKIP_DIRS:
                    queue.append((Path(e.path), depth + 1))
            except OSError:
                continue
    return found


def existing_model_folder(root: Path, family: str, model: str, *, managed: Path | None = None) -> Path | None:
    """Reuse one validated local set before setup downloads another copy.

    Only the selected data folder is searched, with the importer's existing
    depth/directory bounds. The canonical download folder keeps its pinned hash
    verification and partial-download recovery. Ambiguous sets require a file
    choice instead of silently picking a different fine-tune.
    """
    matches: list[Path] = []
    inspected = 0
    wanted = (family.casefold(), model.casefold())
    for folder in _folders_with_models(root):
        if managed and folder.resolve() == managed.resolve():
            continue
        shards, _, _ = _list_gguf(folder)
        for members in _split_groups(shards).values():
            inspected += 1
            if inspected > 32:
                raise ProfileError("Too many local model sets to choose automatically. Use a local GGUF and select its file.")
            try:
                preview = plan_import(str(sorted(members)[0]))
            except ProfileError:
                continue
            choice = preview.get("candidate_selection") or {}
            if (str(choice.get("family", "")).casefold(), str(choice.get("model", "")).casefold()) != wanted:
                continue
            if preview.get("file_set_status") != "plausible":
                raise ProfileError("Existing model files need attention. Use a local GGUF to check their missing or invalid parts; no new copy was downloaded.")
            candidate = Path(preview.get("model_dir") or folder)
            if candidate not in matches:
                matches.append(candidate)
    if len(matches) > 1:
        raise ProfileError("More than one matching model is already on this computer. Use a local GGUF to choose its file; no new copy was downloaded.")
    return matches[0] if matches else None


def _split_groups(shards: list[Path]) -> dict:
    """Model files by set: (name before -0000i-of-0000N, N) -> files. A file with no shard number is a set of its own, except
    the model's own prepared trunk view (never a set) and a separately published per-layer n-gram table (a helper of the set
    beside it)."""
    groups: dict = {}
    helpers: list[Path] = []
    for item in shards:
        if _is_prepared_view(item):
            continue                                              # the same model, sliced: never a set of its own
        if _is_ple_table(item):
            helpers.append(item)
            continue
        match = SHARD.fullmatch(item.name)
        key = (match.group(1), int(match.group(3))) if match else (item.name, 1)
        groups.setdefault(key, []).append(item)
    if helpers and groups:
        target = max(groups.values(), key=lambda members: sum(q.stat().st_size for q in members if q.exists()))
        target.extend(sorted(helpers, key=lambda item: item.name))
    elif helpers:
        for item in helpers:
            groups.setdefault((item.name, 1), []).append(item)
    return groups


def _is_ple_table(path: Path) -> bool:
    """True for a GGUF that holds ONLY the per-layer n-gram table: it has per_layer_token_embd.weight and no blk.* layers.
    Qwen4 publishers ship that table as a file of its own next to shard 1 (Unsloth's engram/ names, ISTA's -ngram-Q8_0),
    and PLE_TABLE's name rule misses those names, so the content decides. The engine reads the file with --ple-gguf; it is
    a helper, never a second model."""
    if not _is_ple_table_path(path.name):                          # cheap name test first: no header read for other models
        return False
    try:
        from strata_control import gguf_preflight
        names = list(gguf_preflight.tensor_types(path))
    except Exception:                                             # noqa: BLE001 - an unreadable file is judged by the ordinary checks
        return False
    if not names or any(n.startswith("blk.") or n.startswith("block.") for n in names):
        return False
    return any(n.startswith("per_layer_token_embd") for n in names)


_PINNED_PLE_NAMES: set | None = None


def _is_ple_table_path(name: str) -> bool:
    """The cheap name-only half of _is_ple_table: enough for the name-set comparison, which must not open every file. It accepts
    the name patterns the publishers use and every PLE file name the builds pin (a build may pin another family's file name
    for the same table, which is why the pins are part of the test)."""
    global _PINNED_PLE_NAMES
    low = name.lower()
    if PLE_TABLE.fullmatch(low) is not None or "-ngram-" in low or "engram" in low:
        return True
    if _PINNED_PLE_NAMES is None:
        names: set = set()
        try:
            from strata_control import qwen4_family as _q4
            for build in _q4.GGUF_BUILDS:
                try:
                    names.update(n.rsplit("/", 1)[-1].lower() for n, _s, _h in _q4.gguf_ple_files_of(build))
                except Exception:                                 # noqa: BLE001 - a build without ple pins contributes nothing
                    continue
        except Exception:                                         # noqa: BLE001
            names = set()
        _PINNED_PLE_NAMES = names
    return low in _PINNED_PLE_NAMES


def _shard_slots_covered(total: int, found: set, tables: int) -> set:
    """Which shard slots a set really covers. A separately published n-gram table stands in for ONE missing slot, and only in
    the shape every pinned Qwen4 build has: two shards, shard 1 present, shard 2 replaced by the table. Any other gap stays a
    gap, so an incomplete set is still refused."""
    if total == 2 and found == {1} and tables >= 1:
        return {1, 2}
    return set(found)


def _is_prepared_view(path: Path) -> bool:
    """True for the model's own prepared trunk view, which setup writes INTO the model folder: exactly `trunk40.gguf` or
    `trunk40-<quant>.gguf` (qwen4_family.gguf_trunk_view). It is the same model, sliced; counted as a file of its own it makes
    the folder look like it holds two models. Any other file named like it is left alone."""
    name = path.name.lower()
    if name == "trunk40.gguf":
        return True
    try:
        from strata_control import qwen4_family as _q4
        return any(name == _q4.gguf_trunk_view(build).lower() for build in _q4.GGUF_BUILDS)
    except Exception:                                             # noqa: BLE001 - no family table: only the plain name counts
        return False


def _known(members: list[Path]) -> dict | None:
    try:
        return _candidate_selection(sorted(members, key=lambda item: item.name))
    except ProfileError:
        return None


def _holds(groups_by_place: list) -> list[dict]:
    """What a folder (or several) holds, set by set, for the message that asks the person to point at one."""
    rows = []
    for place, members_by_key in groups_by_place:
        for key in sorted(members_by_key):
            members = sorted(members_by_key[key], key=lambda item: item.name)
            sel = _known(members)
            rows.append({"file": members[0].name, "files": len(members), "folder": str(place),
                         "family": sel["family"] if sel else None, "model": sel["model"] if sel else None})
    return rows


def absolute(picked: str) -> str:
    """The picked path as an absolute path, links left alone (a snapshot file in the Hugging Face cache keeps its model name)."""
    return os.path.abspath(os.path.expanduser(str(picked)))


def import_target(picked: str, plan: dict) -> str:
    """What to hand on as the person's model files: the file when they picked a file (a folder of several sizes needs the name), else the
    folder the model files are really in (they may have picked the folder above it)."""
    picked = absolute(picked)
    try:
        if Path(picked).is_file():
            return picked
    except OSError:
        pass
    return plan.get("model_dir") or picked


def own_path_problem(picked: str) -> tuple[str, str] | None:
    """(what is wrong, what to do) when the path a person gave for their own model files is not there or holds no model file, in plain
    words; None when there is something to look at. Said before anything is installed or downloaded, with the path the person typed."""
    path = Path(absolute(picked))
    kind = "file" if path.name.lower().endswith(".gguf") else "folder"
    try:
        if not path.exists():
            if path.is_symlink():
                return (f"This {kind} is a shortcut to something that is not there any more: {path}.",
                        "Point it at the real folder, or at the .gguf file itself. Nothing was downloaded or changed.")
            return (f"This {kind} does not exist: {path}.",
                    "Check the spelling, and that the drive or folder is connected (in Docker or a virtual machine it has to be shared with it). "
                    "Nothing was downloaded or changed.")
        if path.is_dir():
            has_files = any(entry.name.lower().endswith(".gguf") for entry in os.scandir(path))
            if not has_files and not _folders_with_models(path):
                return (f"There are no .gguf model files in {path}, nor in the folders inside it.",
                        "Point it at the folder that holds the model's .gguf files (names like ...-00001-of-00002.gguf), or at one of the files. "
                        "Nothing was downloaded or changed.")
    except OSError:
        return None
    return None


def _dsv41_files(folder: Path) -> dict[str, int]:
    """{name: bytes} of the .gguf files in one folder (a link to a file is followed)."""
    found: dict[str, int] = {}
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if not entry.name.lower().endswith(".gguf"):
                    continue
                try:
                    found[entry.name] = entry.stat().st_size
                except OSError:
                    continue
    except OSError:
        pass
    return found


NEMOCHONK_ARCH = "nemochonk"
MUSE_GLIMMER_ARCH = "muse-glimmer"
#: Quantization types natively implemented in Strata's `engine/include/strata/quant/types.hpp` & `dequant.cpp`.
STRATA_NATIVE_QUANT_TYPES = frozenset({
    "F32", "F16", "BF16",
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
    "TQ1_0", "TQ2_0", "MXFP4", "NVFP4", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0",
})


def _unified_has_family(family: str) -> bool:
    try:
        from strata_control import engine_component as ec
        main = ec.resolve(full=False)
        return bool(ec.family_args(main.exe, family))
    except Exception:                                   # noqa: BLE001
        return False


def nemochonk_files(path: Path) -> list[Path]:
    """The NemoChonk GGUF files at `path` (one file, or a folder with them), recognised by the first file's header
    (general.architecture nemochonk, gguf_preflight.inspect_metadata): [] for another model or a file that cannot be read.
    The Strata engine runs them (its main dispatches NemoChonk; setup.py NEMOCHONK_FAMILIES)."""
    p = Path(path).expanduser()
    files = sorted(p.glob("*.gguf")) if p.is_dir() else ([p] if p.is_file() and p.suffix.lower() == ".gguf" else [])
    files = [f for f in files if not f.name.lower().startswith(("mmproj", "dspark", "dflash"))]
    if not files:
        return []
    try:
        if inspect_metadata(files[0]).get("architecture") != NEMOCHONK_ARCH:
            return []
    except Exception:                                   # noqa: BLE001 - a file that cannot be judged is not matched
        return []
    return files


def muse_glimmer_files(path: Path) -> list[Path]:
    """The Muse-Glimmer 1.5 30B GGUF files at `path` (one file, or a folder with them), recognised by the first
    file's header (general.architecture muse-glimmer, gguf_preflight.inspect_metadata): [] for another model or a
    file that cannot be read."""
    p = Path(path).expanduser()
    files = sorted(p.glob("*.gguf")) if p.is_dir() else ([p] if p.is_file() and p.suffix.lower() == ".gguf" else [])
    files = [f for f in files if not f.name.lower().startswith(("mmproj", "dspark", "dflash"))]
    if not files:
        return []
    try:
        if inspect_metadata(files[0]).get("architecture") != MUSE_GLIMMER_ARCH:
            return []
    except Exception:                                   # noqa: BLE001 - a file that cannot be judged is not matched
        return []
    return files


def _dsv41_split_root(path: Path, picked: Path | None) -> tuple[Path, Path, Path | None, list[Path]] | None:
    """Locate a splitter-split DeepSeek-V4.1 layout (`dsv41_split_gguf.py`):
    returns `(root, trunk, meta, engrams)` when a `dsv41-trunk.gguf` split set is present
    at `path` (a split file, `split/`/`rebuild-src/`/`engram/`, or the parent model folder)."""
    base = path.parent if picked is not None else path
    if base.name.lower() in ("split", "rebuild-src", "engram"):
        candidates = [base.parent, base]
    else:
        candidates = [base, base.parent]
    seen_roots: list[Path] = []
    for cand in candidates:
        if cand in seen_roots or not cand.is_dir():
            continue
        seen_roots.append(cand)
        trunk = next((p for p in (cand / "split" / "dsv41-trunk.gguf",
                                  cand / "rebuild-src" / "dsv41-trunk.gguf",
                                  cand / "dsv41-trunk.gguf") if p.is_file()), None)
        if trunk is None:
            continue
        meta = next((p for p in (
            cand / "rebuild-src" / "00001-of-00007.gguf",
            cand / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf",
            *sorted(cand.glob("*-00001-of-00007.gguf")),
        ) if p.is_file()), None)
        engram_candidates = [
            cand / "engram" / "dsv41-engram-main.gguf",
            cand / "engram" / "dsv41-engram.gguf",
            cand / "dsv41-engram-main.gguf",
            cand / "dsv41-engram.gguf",
            cand / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf",
        ]
        engrams: list[Path] = []
        seen_phys: set[tuple[int, int]] = set()
        for ep in engram_candidates:
            if not ep.is_file():
                continue
            try:
                st = ep.stat()
                phys = (int(st.st_dev), int(st.st_ino))
            except OSError:
                continue
            if phys not in seen_phys:
                seen_phys.add(phys)
                engrams.append(ep)
        if picked is not None:
            # Verify the picked file belongs to this split set (matching by physical inode for hardlinks).
            member_files = [trunk, *([meta] if meta else []), *engrams]
            try:
                pst = picked.stat()
                pphys = (int(pst.st_dev), int(pst.st_ino))
            except OSError:
                pphys = None
            matched = False
            for mf in member_files:
                try:
                    mst = mf.stat()
                    if (int(mst.st_dev), int(mst.st_ino)) == pphys or mf.resolve() == picked.resolve():
                        matched = True
                        break
                except OSError:
                    continue
            if not matched:
                continue
        return cand, trunk, meta, engrams
    return None


def _dsv41_split_plan(path: Path, details) -> dict | None:
    """Preview a DeepSeek-V4.1-Flash model set produced by `dsv41_split_gguf.py` (trunk + engram + meta shard)."""
    from strata_control import dsv41_sets
    picked = path if stat.S_ISREG(details.st_mode) else None
    if picked is not None and not picked.name.lower().endswith(".gguf"):
        return None
    found = _dsv41_split_root(path, picked)
    if found is None:
        return None
    root, trunk, meta, engrams = found
    # Verify trunk is a genuine GGUF v3 file (header check only; handles dsv41_split_gguf's dflash arch quirk).
    try:
        meta_info = gguf_preflight.inspect_metadata(trunk)
    except ProfileError:
        return None
    if meta_info.get("split_role") not in ("trunk", None) and trunk.name.lower() != "dsv41-trunk.gguf":
        return None
    model = "IQ2_XXS-1214"
    issues: list[str] = []
    messages: list[str] = []
    candidate: dict | None = {
        "family": dsv41_sets.FAMILY,
        "model": model,
        "basis": "dsv41_split_gguf",
        "expected_expert_types": [],
        "expected_tensor_count": meta_info.get("tensor_count_scanned"),
        "setup_args_hint": ["--family", dsv41_sets.FAMILY, "--model", model, "--gguf-dir", str(root)],
    }
    line = _not_here(model)
    if line:
        issues.append("not_on_this_mac" if sys.platform == "darwin" else "not_on_this_spark")
        candidate = None
        messages.append(line)
    else:
        messages.append(
            f"This is a splitter-split DeepSeek-V4.1-Flash set ({model}): {trunk.name}"
            + (f", {len(engrams)} Engram file(s)" if engrams else "")
            + (f", and metadata shard {meta.name}." if meta else ".")
        )
    # Detect an existing ready pack (e.g. hakua-ds4-local-c25) beside the split files.
    ready_pack = None
    try:
        for child in sorted(root.iterdir()):
            if (child.is_dir() and child.name.lower().startswith(("hakua-ds4", "maya-ds4", "strata-ds4"))
                    and (child / "ds4.txt").is_file() and (child / "tensors.txt").is_file()):
                ready_pack = child
                break
    except OSError:
        pass
    if ready_pack is not None:
        messages.append(f"Ready pack found beside the split files: {ready_pack.name}.")
    members = [f for f in (meta, trunk, *engrams) if f is not None]
    files = [{"name": f.name, "path": str(f), "bytes": f.stat().st_size, "gguf_version": 3} for f in members]
    already = {"data_dir": str(root), "pack": str(ready_pack)} if ready_pack is not None else None
    return {
        "source": str(path),
        "model_dir": str(root),
        "scope": "local_gguf_candidate",
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "file_kind": "gguf",
        "metadata": meta_info,
        "candidate_selection": candidate,
        "plain_issues": [plain_issue(i) for i in issues],
        "observed_expert_types": sorted((meta_info.get("expert_tensor_types") or {}).keys()),
        "observed_tensor_count": int(meta_info.get("tensor_count_scanned") or 0),
        "ignored_auxiliary_files": [],
        "projectors": [],
        "messages": messages,
        "already_set_up": already,
        "reads_pictures": False,
        "folder_holds": [],
        "missing_shards": [],
        "file_set_status": "plausible" if not issues else "invalid_or_incomplete",
        "issues": issues,
        "adoption_status": "requires_engine_checks",
        "execution_compatibility": "unverified",
        "would_write": False,
        "notes": [
            "Recognized from splitter-split DeepSeek-V4.1-Flash layout (dsv41-trunk.gguf + Engram/metadata)",
            "No model is adopted or copied by this preview",
        ],
    }


def _dsv41_plan(path: Path, details) -> dict | None:
    """The preview of a folder (or one file) of an official DeepSeek-V4.1-Flash set: the ISTA-DAS 1.75 / 2.00 / 2.25 shards, under their
    official names or the first release's, with or without the n-gram table (Engram). Recognised from the pinned names and sizes
    (strata_control/dsv41_sets.py); None when nothing here is a DeepSeek file, so every other preview is exactly what it was."""
    from strata_control import dsv41_sets
    picked = path if stat.S_ISREG(details.st_mode) else None
    if picked is not None and not picked.name.lower().endswith(".gguf"):
        return None
    if dsv41_sets.tables() is None:
        # Packaged Control may not load setup.py tables; splitter layouts still must preview.
        return _dsv41_split_plan(path, details)
    places = [path.parent] if picked is not None else [path]
    found: list[tuple[Path, dict]] = []
    for place in places:
        for row in dsv41_sets.match(_dsv41_files(place)):
            if picked is None or picked.name in row["present"] or picked.name == row["engram"]:
                found.append((place, row))
    if not found and picked is None:
        try:
            for place in _folders_with_models(path)[:8]:
                for row in dsv41_sets.match(_dsv41_files(place)):
                    found.append((place, row))
        except OSError:
            pass
    if not found:
        return _dsv41_split_plan(path, details)
    complete = [(place, row) for place, row in found if row["complete"]]
    if not complete:
        split_plan = _dsv41_split_plan(path, details)
        if split_plan is not None:
            return split_plan
    issues: list[str] = []
    messages: list[str] = []
    folder_holds: list[dict] = []
    missing_shards: list[str] = []
    candidate = None
    place, row = (complete[0] if complete else found[0])
    if len(complete) > 1:
        issues.append("multiple_model_groups")
        folder_holds = [{"file": r["present"][0], "files": len(r["present"]), "folder": str(p), "family": dsv41_sets.FAMILY, "model": r["model"]}
                        for p, r in complete]
        names = [f"DeepSeek-V4.1-Flash {r['label']} ({r['present'][0]})" for _p, r in complete]
        messages.append(f"The folder holds {len(complete)} DeepSeek sets: " + "; ".join(names) +
                        ". Choose the .gguf file of the one you want.")
    elif not complete:
        issues.append("incomplete_or_invalid_shard_set")
        missing_shards = list(row["missing"]) + list(row["wrong_size"])
    else:
        candidate = {"family": dsv41_sets.FAMILY, "model": row["model"], "basis": "known_names_and_sizes", "expected_expert_types": [],
                     "expected_tensor_count": None,
                     "setup_args_hint": ["--family", dsv41_sets.FAMILY, "--model", row["model"], "--gguf-dir", str(place)]}
        line = _not_here(row["model"])
        if line:       # recommend, never force: say what does work and stop before anything is copied or packed (Mac: no Metal IQ1_S kernel; DGX Spark: never run)
            issues.append("not_on_this_mac" if sys.platform == "darwin" else "not_on_this_spark")
            candidate = None
            messages.append(line)
        messages.append(f"This is DeepSeek-V4.1-Flash, {row['label']}: all {len(row['present'])} model files are here"
                        + (", and the n-gram table." if row["engram"] else "."))
        if not row["engram"]:
            messages.append("The n-gram table (111 GB) is not in this folder: setup downloads it, or put engram-IQ4_NL.gguf beside the model files.")
        if row["legacy"]:
            messages.append("These are the file names of the first release; Strata uses them as they are.")
        if row.get("layout") == "six":
            messages.append("These are ISTA-DASLab's six-shard files of 27 October 2026 (the Engram is the sixth part); Strata uses them as they are.")
        if row.get("newer_first"):
            messages.append("The first part is the version ISTA-DASLab re-published on 26 October 2026 (a larger chat template); Strata uses it as it is.")
        messages.append("Strata checks the files once when it sets them up (about 5 minutes on a fast drive); nothing is copied or downloaded for them.")
    sizes = _dsv41_files(place)
    wanted = list(row["present"]) + ([row["engram"]] if row["engram"] else [])
    files = [{"name": n, "path": str(place / n), "bytes": sizes.get(n, 0), "gguf_version": None} for n in sorted(wanted)]
    shards = [place / n for n in sorted(row["present"])]
    already = None
    if candidate is not None and shards:
        try:
            already = _already_set_up(shards, candidate)
        except Exception:                               # noqa: BLE001 - only a convenience for the screen
            already = None
    return {"source": str(path), "model_dir": str(place), "scope": "local_gguf_candidate", "files": files, "file_count": len(files),
            "total_bytes": sum(item["bytes"] for item in files), "metadata": None, "candidate_selection": candidate,
            "plain_issues": list(dict.fromkeys((missing_words(missing_shards) if (i == "incomplete_or_invalid_shard_set" and missing_shards)
                                                else plain_issue(i)) for i in issues)),
            "observed_expert_types": [], "observed_tensor_count": 0, "ignored_auxiliary_files": [], "projectors": [], "messages": messages,
            "already_set_up": already, "reads_pictures": False, "folder_holds": folder_holds, "missing_shards": missing_shards,
            "file_set_status": "plausible" if not issues else "invalid_or_incomplete", "issues": issues,
            "adoption_status": "requires_name_size_sha256_and_engine_checks", "execution_compatibility": "unverified", "would_write": False,
            "notes": ["The names and sizes are the pinned ones of the official sets; setup checks every SHA-256 once before it adopts them",
                      "No model is adopted or copied by this preview"]}


def plan_import(raw_path: str) -> dict:
    """Inspect a local candidate without copying, parsing tensors or adopting it.

    The picked path can be a .gguf file (any shard of a split set), the folder with the files, or a folder above it (a Strata data
    folder, a whole Hugging Face repository): the folder with the model is looked for, and when a folder holds several models
    the one Strata knows is used if it is the only one; with two it says which and asks for the file. The result's `model_dir`
    is the folder to hand to setup (--gguf-dir). Links to files and folders are followed."""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        raise ProfileError("model import path must be absolute")
    try:
        details = path.stat()
    except OSError:
        raise ProfileError("model import path does not exist (or is a link to something that is gone)", 5) from None
    # Splitter trunk sets must win before generic GGUF arch checks (dflash is not a supported_architecture).
    split_deepseek = _dsv41_split_plan(path, details)
    if split_deepseek is not None:
        return split_deepseek
    official_deepseek = _dsv41_plan(path, details)         # ISTA-DAS sets under their official or first-release names
    if official_deepseek is not None:
        return official_deepseek
    # The installed ncx component accepts packs only. An explicit or unified integrated engine with
    # compiled `nemochonk` support can preview any Strata-quantized NemoChonk GGUF for the local path.
    nemo = None
    if os.environ.get(nemochonk_family.EXE_ENV, "").strip():
        selected = nemochonk_family.local_engine()
        if selected and selected.name.lower() in ("strata", "strata.exe"):
            nemo = nemochonk_files(path)
    elif _unified_has_family("nemochonk"):
        nemo = nemochonk_files(path)
    if nemo:
        nemo_meta = None
        nemo_obs: list[str] = []
        nemo_tc = 0
        try:
            nemo_meta = inspect_metadata(nemo[0])
            nemo_obs = sorted((nemo_meta.get("expert_tensor_types") or {}).keys())
            nemo_tc = int(nemo_meta.get("tensor_count_scanned") or 0)
        except Exception:                               # noqa: BLE001
            pass
        return {"source": str(path), "model_dir": str(nemo[0].parent), "scope": "local_gguf_candidate",
                "files": [{"name": f.name, "path": str(f), "bytes": f.stat().st_size, "gguf_version": 3} for f in nemo],
                "file_count": len(nemo), "total_bytes": sum(f.stat().st_size for f in nemo), "metadata": nemo_meta,
                "candidate_selection": {"family": "nemochonk", "model": "local", "basis": "nemochonk_gguf", "expected_expert_types": nemo_obs,
                                        "expected_tensor_count": nemo_tc or None, "launch_only": True,
                                        "family_title": nemochonk_family.TITLE},
                "plain_issues": [], "observed_expert_types": nemo_obs, "observed_tensor_count": nemo_tc, "ignored_auxiliary_files": [], "projectors": [],
                "messages": ["NemoChonk GGUF recognized for Strata's integrated native nemochonk engine. Start from the terminal with `strata launch` or `--family nemochonk`."],
                "already_set_up": None, "reads_pictures": False, "folder_holds": [], "missing_shards": [],
                "file_set_status": "plausible", "issues": [], "adoption_status": "requires_engine_checks", "execution_compatibility": "unverified",
                "would_write": False, "notes": ["The sizes are read from your files; no model is adopted or copied by this preview"]}
    muse = muse_glimmer_files(path)
    if muse:
        from strata_control import glimmer_family
        target_file = muse[0]
        muse_meta = None
        muse_qtypes: dict[str, int] = {}
        muse_experts: list[str] = []
        muse_tc = 0
        try:
            muse_meta = inspect_metadata(target_file)
            muse_qtypes = dict(muse_meta.get("tensor_types") or {})
            muse_experts = sorted((muse_meta.get("expert_tensor_types") or {}).keys())
            muse_tc = int(muse_meta.get("tensor_count_scanned") or 0)
        except Exception:                               # noqa: BLE001
            pass
        build = glimmer_family.infer_local_build(target_file, muse_qtypes)
        exact_pin = glimmer_family.build_of_file(target_file)
        is_moe4 = bool(muse_experts)
        official = bool(exact_pin and not is_moe4)
        unsupported_q = sorted(set(muse_qtypes) - glimmer_family.SUPPORTED_WEIGHT_QTYPES - STRATA_NATIVE_QUANT_TYPES)
        muse_issues = ["missing_or_unexpected_expert_quantization"] if unsupported_q else []
        vis_sidecar = glimmer_family.mmproj_sidecar(target_file)
        muse_msgs = []
        if is_moe4:
            muse_msgs.append("Muse-Glimmer 1.5 30B MoE-4 GGUF detected: served natively with Strata's strata-muse-glimmer engine.")
        elif not official:
            muse_msgs.append(f"Muse-Glimmer 1.5 30B custom/quantized GGUF detected ({', '.join(sorted(muse_qtypes)) or build}): served natively with Strata's strata-glimmer engine.")
        if unsupported_q:
            muse_msgs.append(f"Unsupported tensor quantization types for native Muse-Glimmer: {', '.join(unsupported_q)}.")
        stem = SHARD.sub(lambda m: m.group(1) + ".gguf", target_file.name)
        suggestion = gguf_preflight.general_name(target_file) or re.sub(r"(?i)\.gguf\Z", "", stem)
        cand = {"family": glimmer_family.FAMILY, "model": build, "basis": "glimmer_gguf",
                "expected_expert_types": muse_experts, "expected_tensor_count": muse_tc or None,
                "moe4": is_moe4,
                "setup_args_hint": ["--family", glimmer_family.FAMILY, "--model", build, "--gguf-dir", str(target_file)]}
        _custom_candidate_info(cand, official=official, kind="gguf", suggestion=suggestion)
        return {"source": str(path), "model_dir": str(target_file.parent), "scope": "local_gguf_candidate",
                "files": [{"name": f.name, "path": str(f), "bytes": f.stat().st_size, "gguf_version": 3} for f in muse],
                "file_count": len(muse), "total_bytes": sum(f.stat().st_size for f in muse), "file_kind": "gguf",
                "custom": bool(cand.get("custom")), "metadata": muse_meta,
                "candidate_selection": cand,
                "plain_issues": [plain_issue(i) for i in muse_issues], "observed_expert_types": muse_experts,
                "observed_tensor_count": muse_tc, "ignored_auxiliary_files": [], "projectors": [],
                "messages": muse_msgs, "already_set_up": None, "reads_pictures": vis_sidecar is not None,
                "folder_holds": [], "missing_shards": [],
                "file_set_status": "plausible" if not muse_issues else "invalid_or_incomplete", "issues": muse_issues,
                "adoption_status": "requires_engine_checks", "execution_compatibility": "unverified",
                "would_write": False, "notes": ["The sizes are read from your files; no model is adopted or copied by this preview"]}
    notes: list[str] = []
    folder_holds: list[dict] = []
    issues: list[str] = []
    missing_shards: list[str] = []
    if stat.S_ISDIR(details.st_mode):
        shards, ignored_auxiliary, cut = _list_gguf(path)
        if cut:
            notes.append(f"This folder holds more than {MAX_LISTED} GGUF files; only the first {MAX_LISTED} were looked at.")
        if not shards:
            strata_here, _ = _list_strata(path)
            if strata_here:
                return _plan_import_strata(path, is_dir=True)
            places = _folders_with_models(path)
            if not places:
                raise ProfileError("no GGUF files found at the model import path (or in the folders inside it)", 5)
            if all(not _list_gguf(place)[0] for place in places):
                if len(places) == 1:
                    return _plan_import_strata(places[0], is_dir=True)
            scanned = [(place, *_list_gguf(place)[:2]) for place in places if _list_gguf(place)[0]]
            if not scanned:
                return _plan_import_strata(places[0], is_dir=True)
            usable = [(place, files, readers, members) for place, files, readers in scanned
                      for _key, members in sorted(_split_groups(files).items(), key=lambda kv: kv[0]) if _known(members)]
            if len(usable) == 1:
                place, shards, ignored_auxiliary, members = usable[0]
                notes.append(f"The model files are in {place}.")
            else:
                place, shards, ignored_auxiliary = scanned[0]
                if len(usable) > 1 or len(scanned) > 1:
                    issues.append("multiple_model_groups")
                    folder_holds = _holds([(p, _split_groups(f)) for p, f, _r in scanned])
                else:
                    notes.append(f"The model files are in {place}.")
    elif stat.S_ISREG(details.st_mode) and path.name.lower().endswith(".strata"):
        return _plan_import_strata(path, is_dir=False)
    elif stat.S_ISREG(details.st_mode) and path.name.lower().endswith(".gguf"):
        ignored_auxiliary = []
        try:                       # the picture reader that sits next to a chosen model file
            ignored_auxiliary = [c.name for c in path.parent.iterdir()
                                 if c.name.lower().startswith("mmproj") and c.name.lower().endswith(".gguf")][:8]
        except OSError:
            pass
        if path.name.lower().startswith(("dspark", "imatrix")):
            raise ProfileError("this is a model companion file; choose the primary model GGUF", 5)
        if path.name.lower().startswith("mmproj"):
            raise ProfileError("this is a picture reader (mmproj), not a model. Choose the model's own "
                               ".gguf file; Strata finds the reader next to it", 5)
        if PLE_TABLE.fullmatch(path.name.lower()):
            raise ProfileError("this is the per-layer embeddings (PLE) table of a Qwen4-35B-A3B build, not a model. Choose the model's own "
                               ".strata or .gguf file; Strata finds the table next to it", 5)
        if INKLING_AUX_GGUF.fullmatch(path.name.lower()) or DRAFT_LAYER.fullmatch(path.name.lower()):
            raise ProfileError("this is a drafter or calibration file, not a model. Choose the model's own "
                               ".gguf file; Strata finds helper files next to it", 5)
        match = SHARD.fullmatch(path.name)
        if match:
            total = int(match.group(3))
            if not 1 <= total <= MAX_IMPORT_SHARDS:
                raise ProfileError("GGUF shard count must be in 1..128", 5)
            shards = []
            missing_slots = []
            for i in range(1, total + 1):
                cand = path.with_name(f"{match.group(1)}-{i:05d}-of-{total:05d}.gguf")
                if cand.exists():
                    shards.append(cand)
                else:
                    missing_slots.append(cand)
            if missing_slots:
                try:
                    standalone_tables = sorted(
                        (
                            c for c in path.parent.iterdir()
                            if c.is_file() and c.suffix.lower() == ".gguf"
                            and not SHARD.fullmatch(c.name)
                            and _is_ple_table(c)
                        ),
                        key=lambda item: item.name,
                    )
                except OSError:
                    standalone_tables = []
                used_tables = standalone_tables[:len(missing_slots)]
                shards.extend(used_tables)
                shards.extend(missing_slots[len(used_tables):])
        else:
            shards = [path]
    else:
        raise ProfileError("model import needs a .strata or .gguf file or directory", 5)
    if not shards:
        raise ProfileError("no GGUF files found at the model import path", 5)

    def _member_sort_key(item: Path) -> tuple[int, int, str]:
        m = SHARD.fullmatch(item.name)
        role_rank = 1 if (item.exists() and _is_ple_table(item)) else 0
        shard_idx = int(m.group(2)) if m else 0
        return (role_rank, shard_idx, item.name)

    shards.sort(key=_member_sort_key)
    groups = _split_groups(shards)
    if len(groups) != 1 and "multiple_model_groups" not in issues:
        known_sets = [key for key, members in groups.items() if _known(members)]
        if len(known_sets) == 1:
            # one set in the folder is a model Strata knows: use it and say what else is there
            keep = known_sets[0]
            others = sorted(sorted(m, key=_member_sort_key)[0].name for k, m in groups.items() if k != keep)
            shards = sorted(groups[keep], key=_member_sort_key)
            notes.append("The folder also holds " + ", ".join(others[:6]) + (" and more" if len(others) > 6 else "") +
                         f"; Strata uses {shards[0].name} and leaves the others alone.")
            groups = {keep: shards}
        else:
            issues.append("multiple_model_groups")
            folder_holds = _holds([(shards[0].parent, groups)])
    if len(groups) == 1 and "multiple_model_groups" not in issues:
        (_, total), members = next(iter(groups.items()))
        shards = sorted(members, key=_member_sort_key)
        found = {int(m.group(2)) for m in (SHARD.fullmatch(item.name) for item in members) if m} or {1}
        # Reject duplicate physical files occupying multiple shard slots (symlink/hardlink aliasing).
        seen_phys: dict[tuple[int, int], str] = {}
        for item in shards:
            if not item.exists():
                continue
            try:
                st = item.stat()
            except OSError:
                continue
            phys = (int(st.st_dev), int(st.st_ino))
            if phys in seen_phys and seen_phys[phys] != item.name:
                issues.append(f"duplicate_physical_shard:{seen_phys[phys]}={item.name}")
            else:
                seen_phys[phys] = item.name
        # A separately published n-gram table stands in for the numbered slot it replaces: shard 1 declares two files,
        # and the second is the table under a name that carries no -0000i-of-0000N at all.
        tables = sum(1 for item in members if not SHARD.fullmatch(item.name) and _is_ple_table(item))
        covered = _shard_slots_covered(total, found, tables)
        if total > MAX_IMPORT_SHARDS or covered != set(range(1, total + 1)):
            issues.append("incomplete_or_invalid_shard_set")
            sample = next((SHARD.fullmatch(item.name) for item in members if SHARD.fullmatch(item.name)), None)
            if sample and total <= MAX_IMPORT_SHARDS:        # #3478: name the files that are not there
                missing_shards = [f"{sample.group(1)}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1) if i not in found]
    files = []
    for item in shards:
        if missing_shards and not item.exists():
            continue                                         # a shard that is named only to be reported missing has no header to read
        try:
            files.append(_gguf_header(item))
        except ProfileError as exc:
            issues.append(f"{item.name}: {exc}")
    metadata = None
    observed_experts: set[str] = set()
    observed_tensor_count = 0
    observed_payload = 0
    if files and not issues:
        for item in shards:
            try:
                inspected = inspect_metadata(item)
            except ProfileError as exc:
                issues.append(f"{item.name}: {exc}")
                continue
            if metadata is None:
                metadata = inspected
            observed_experts.update(inspected["expert_tensor_types"])
            observed_tensor_count += inspected["tensor_count_scanned"]
            observed_payload += int(inspected.get("payload_bytes_required") or 0)
            if inspected["architecture"] is not None and inspected["architecture"] not in SUPPORTED_ARCHITECTURES:
                issues.append(f"{item.name}: unsupported_architecture")
    if metadata is not None:
        arch = metadata["architecture"]
        if arch not in SUPPORTED_ARCHITECTURES:
            issues.append("unsupported_or_missing_architecture")
        if arch in INKLING_ARCHS:
            if metadata["tokenizer_model"] not in ("gpt2", "bpe", "tiktoken", None) or (
                    metadata["tokenizer_model"] in ("gpt2", "bpe", "tiktoken") and not metadata["tokenizer_tokens_present"]):
                issues.append("unsupported_or_incomplete_tokenizer_metadata")
        elif metadata["tokenizer_model"] != "gpt2" or not metadata["tokenizer_tokens_present"] or \
                not metadata["tokenizer_merges_present"]:
            if arch in ("qwen4exp", "nemochonk"):
                issues.append("unsupported_or_incomplete_tokenizer_metadata")
    total_bytes = sum(item["bytes"] for item in files)
    model_dir = shards[0].parent
    is_inkling = metadata is not None and metadata["architecture"] in INKLING_ARCHS
    if is_inkling:
        projectors = []
        for vname in ("Inkling-2-Mini-Vision-v2.strata", "Inkling-2-Mini-Vision.strata"):          # 0.2.23's file, 0.2.22's file (the same weights)
            if (model_dir / vname).is_file():
                projectors.append({"name": vname, "status": "ok", "pinned": True,
                                   "plain": f"{vname} is the picture reader shard for Inkling-2-Mini; pictures will work."})
                break
        for n in sorted(ignored_auxiliary)[:8]:
            projectors.append({"name": n, "status": "ok", "pinned": False,
                               "plain": f"{n} is a picture reader next to Inkling-2-Mini; pictures will work."})
    else:
        projectors = [_assess_projector(model_dir / n) for n in sorted(ignored_auxiliary)[:8]]
    messages = list(notes)
    if folder_holds:
        several = len({h.get("folder") for h in folder_holds}) > 1
        names = [(f"{h['family']} {h['model']}" if h.get("model") else h["file"]) + (f" in {h['folder']}" if several else f" ({h['file']})")
                 for h in folder_holds[:8]]
        messages.append(f"The folder holds {len(folder_holds)} models: " + "; ".join(names) + (" and more" if len(folder_holds) > 8 else "") +
                        ". Choose the folder of the one you want, or type the path of its .gguf file.")
    if any(i.endswith("unsupported_architecture") or i == "unsupported_or_missing_architecture" for i in issues):
        messages.append(UNSUPPORTED_MODEL_TYPE)
    elif projectors:
        messages.extend(p["plain"] for p in projectors)
    if is_inkling and not issues:
        candidate = _inkling_candidate(shards, total_bytes, observed_experts, observed_tensor_count, model_dir, messages)
    elif metadata is not None and metadata["architecture"] == "qwen35moe":
        candidate = _qwen36_candidate(shards, issues, messages) if not issues else None
    else:
        candidate = _candidate_selection(shards)
    native_pq2 = False
    if metadata and metadata["architecture"] in INKLING_ARCHS and observed_experts == {"PQ2_0"} and len(shards) == 1:
        from strata_control.inkling_pq2 import inspect_model
        try:
            inspect_model(shards[0])
        except (OSError, ValueError) as exc:
            issues.append(str(exc))
        else:
            native_pq2 = True
            candidate = dict(family="inkling-2-mini", model="PQ2_0", basis="inkling_pq2_hadamard",
                             expected_expert_types=["PQ2_0"], expected_tensor_count=observed_tensor_count,
                             setup_args_hint=["--family", "inkling-2-mini", "--model-path", str(shards[0])])
    dense = metadata is not None and metadata.get("architecture") == "qwen35"
    if dense:
        from strata_control.qwen38_dense import preview
        candidate, reason = preview(metadata, len(shards))
        if reason:
            issues.append(reason)
        else:
            label = "Qwen3.8-27B" if (candidate or {}).get("geometry") != "q38-9b" else "Qwen3.5/3.8 dense 9B"
            messages.append(f"Plausible {label} native model. Native tensor admission and answer quality remain unverified. Original weights stay in place; MTP is off.")
    if metadata is not None and metadata["architecture"] == "nemochonk":
        if shards and nemochonk_family.is_gsqrco_path(shards[0]):
            gsq_b = nemochonk_family.build_of_file(shards[0]) or nemochonk_family.GSQRCO_SMARTEST_BUILD
            candidate = {"family": "nemochonk", "model": gsq_b, "basis": "nemochonk_gguf"}
        else:
            # #10327: community/Unsloth .gguf files use unsupported quant types; official ISTA-DASLab GSQ-RCO GGUFs and .strata packs are supported.
            candidate = None
            issues.append("nemochonk_gguf_unsupported")
            messages.append(nemochonk_family.gguf_unsupported_words(shards[0] if shards else None))
    if metadata is not None and metadata["architecture"] == "hy_v4_flash":
        candidate = None
        if observed_experts and observed_experts <= {"Q4_K", "Q6_K", "Q8_0", "BF16"} and "Q4_K" in observed_experts:
            candidate = {"family": "hy4-flash", "model": "Q4_K_M", "expected_expert_types": ["Q4_K", "Q6_K", "Q8_0", "BF16"]}
        # An ADDITIONAL build, not a relaxation: which expert quantizations are accepted is a claim about
        # which engine implements them, and the IQ2 experts are implemented by the Metal engine only. Naming
        # IQ2_XXS positively keeps this from widening the Q4_K-family case, which a bare subset test would.
        elif (sys.platform == "darwin" and observed_experts
              and observed_experts <= {"Q4_K", "IQ2_XXS", "BF16"} and "IQ2_XXS" in observed_experts):
            candidate = {"family": "hy4-flash", "model": "IQ2_AH", "expected_expert_types": ["Q4_K", "IQ2_XXS", "BF16"]}
        if candidate is not None and not hy4_gguf_runs_here():
            # The Hy4 GGUF engine is in the NVIDIA builds only: no candidate the installer would refuse, one plain reason instead.
            candidate = None
            issues.append("hy4_flash_gguf_needs_nvidia")
            messages.append(HY4_GGUF_NEEDS_NVIDIA + ".")
        elif candidate is not None and hy4_flash.cuda12_without_gguf():
            # An NVIDIA computer whose installed engine is the cuda12 package: that engine is built without the Hy4 GGUF engine, the CUDA 13 one has it.
            candidate = None
            issues.append("hy4_flash_gguf_needs_cuda13")
            messages.append(hy4_flash.NO_GGUF_CUDA12 + ".")
        elif candidate is not None:
            # On NVIDIA the files are fine, but this release starts them from the terminal only (the app has no install or load path for them yet).
            candidate["launch_only"] = True
            messages.append(f'Hy4-Flash GGUF runs from the terminal in this release: strata launch --family hy4-flash --model-path "{shards[0]}"')
    if candidate is None and metadata is not None and not issues and metadata["architecture"] == "qwen4exp":
        candidate = _qwen4_published_gguf(shards, observed_tensor_count, observed_payload, observed_experts)
        if candidate is None:
            # A file set that is exactly one of the builds the install flow pins, adopted from a folder the person downloaded it
            # into (shard 1 by name and size): the pins are the source of truth, not a second fingerprint table.
            try:
                from strata_control import qwen4_family as _q4
                build = _q4.build_for_shard1(shards[0].name, shards[0].stat().st_size if shards[0].exists() else None)
            except Exception:                                         # noqa: BLE001
                build = None
            if build and build not in _QWEN4_HEADERS:
                candidate = {"family": _q4.FAMILY, "model": build, "basis": "published_file_name",
                             "expected_expert_types": sorted(observed_experts) if observed_experts else None,
                             "expected_tensor_count": observed_tensor_count}
        if candidate is None:
            candidate = _candidate_by_header(shards, observed_tensor_count, observed_payload, observed_experts)
    if candidate is None and not dense and not issues:
        candidate = _candidate_by_layout(shards, observed_tensor_count, observed_payload, observed_experts)
        if candidate is not None:
            messages.append(f"These files are not exactly a build Strata has tested; they have the layout of {candidate['family']} "
                            f"{candidate['model']}, so Strata uses them as that model. Check a few answers before you rely on them.")
    # A known layout is stronger evidence than a generic architecture descriptor.
    if candidate is None and metadata is not None and not issues:
        arch = metadata.get("architecture")
        if arch in ("dsv41", "deepseek", "deepseek2", "deepseek41"):
            candidate = {
                "family": "deepseek41",
                "model": "IST-DAS-2.00bpw",
                "basis": "deepseek_v4_1_descriptor",
                "expected_expert_types": list(observed_experts),
                "expected_tensor_count": observed_tensor_count,
                "setup_args_hint": ["--family", "deepseek41", "--model", "IST-DAS-2.00bpw", "--gguf-dir", str(shards[0].parent)],
            }
        elif arch == "qwen4exp":
            dims = metadata.get("dense_dimensions") or {}
            quant = next((q for q in ("Q4_K_M", "Q3_K_M", "IQ4_XS", "Q5_K_M", "Q6_K", "Q8_0", "BF16")
                          if any(re.search(r"(?:^|[-_.])" + re.escape(q) + r"(?:[-_.]|$)", p.name, re.I)
                                 for p in shards)), None)
            if dims.get("block_count") in (40, 41) and dims.get("expert_count") == 256:
                # A previously split file can still carry the original 41-layer metadata.
                # Setup writes only to the managed data root and checks its source stamp.
                from strata_control.qwen4_family import needs_trunk_view
                needs_split = needs_trunk_view(gguf_preflight.tensor_types(shards[0]))
                candidate = {
                    "family": "qwen4exp_q4_lite",
                    "model": quant or "Q4_K_M",
                    "basis": "qwen4exp_q4_lite_dense_descriptor" if needs_split else "qwen4exp_q4_lite_trunk40_descriptor",
                    "expected_expert_types": list(observed_experts),
                    "expected_tensor_count": observed_tensor_count,
                    "needs_split": needs_split,
                    "split_source": str(shards[0]) if needs_split else None,
                    "native_path": None if needs_split else str(shards[0]),
                    "setup_args_hint": ["--family", "qwen4exp_q4_lite", "--model", quant or "Q4_K_M",
                                        "--gguf-dir", str(shards[0])],
                }
            elif (quant := _swift_quant_hint(shards)) is not None:
                # A name supplies a preview hint, never a compatibility verdict.
                candidate = {
                    "family": "swift", "model": quant, "basis": "qwen4exp_descriptor",
                    "expected_expert_types": list(observed_experts),
                    "expected_tensor_count": observed_tensor_count,
                    "setup_args_hint": ["--family", "swift", "--model", quant, "--gguf-dir", str(shards[0].parent)],
                }
        elif arch in ("qwen35moe",):
            candidate = {
                "family": "qwen36",
                "model": "UD-Q4_K_XL",
                "basis": "qwen35moe_descriptor",
                "expected_expert_types": list(observed_experts),
                "expected_tensor_count": observed_tensor_count,
                "setup_args_hint": ["--family", "qwen36", "--model", "UD-Q4_K_XL", "--gguf-dir", str(shards[0].parent)],
            }
        elif arch in ("qwen2", "qwen") and any("flash" in p.name.lower() or "swift" in p.name.lower() for p in shards):
            is_swift = any("swift" in p.name.lower() for p in shards)
            fam = "swift" if is_swift else "qwen"
            mod = "IQ2_XS"
            for q_name in ("IQ2_XS", "IQ3_XXS", "IQ3_S", "Q2_0", "Q2_K", "Q4_K", "Q8_0"):
                if any(q_name.lower() in p.name.lower() for p in shards):
                    mod = q_name
                    break
            candidate = {
                "family": fam,
                "model": mod,
                "basis": "qwen4exp_descriptor",
                "expected_expert_types": list(observed_experts),
                "expected_tensor_count": observed_tensor_count,
                "setup_args_hint": ["--family", fam, "--model", mod, "--gguf-dir", str(shards[0].parent)],
            }
    # Prism tensor encodings are not native Q2_0, even under a known shard name.
    # Leave them to the app's local llama-server path instead of preparing an
    # unrelated Flash-Next pack (which also reports the wrong disk requirement).
    local_runtime = "PrismML" if not native_pq2 and metadata is not None and {"PQ2_0", "PTQ1_0"} & metadata.get("tensor_types", {}).keys() else None
    if local_runtime and not (candidate and candidate.get("family") == "qwen38_dense"):
        candidate = None
        messages.append(
            "These model files run on Strata’s PrismML engine (bundled with the app). "
            "Use Load with Strata — no native Qwen Q2_0 pack preparation is needed."
        )
    # Pure-native Universal GGUF fallback: any generative Transformer/MoE/QSA/Mamba-2 GGUF
    # whose tensor types are all supported by Strata's native C11+CUDA13.5 quant layer
    # (including arbitrary mixed quantization / GSQ-RCO) runs on `strata-universal`.
    if candidate is None and metadata is not None and not local_runtime and "multiple_model_groups" not in issues:
        from strata_control import universal_family
        u_arch = metadata.get("architecture")
        u_qtypes = dict(metadata.get("tensor_types") or {})
        u_unsupported = sorted(set(u_qtypes) - universal_family.SUPPORTED_QUANT_TYPES)
        if u_arch in universal_family.UNIVERSAL_ARCHITECTURES and not u_unsupported:
            issues = [i for i in issues if not i.endswith("unsupported_architecture") and i != "unsupported_or_missing_architecture"]
            messages = [m for m in messages if m != UNSUPPORTED_MODEL_TYPE]
            u_build = universal_family.infer_local_build(shards[0], u_qtypes)
            candidate = {
                "family": universal_family.FAMILY,
                "model": u_build,
                "basis": "universal_gguf",
                "architecture": u_arch,
                "expected_expert_types": sorted(observed_experts) if observed_experts else [],
                "expected_tensor_count": observed_tensor_count,
                "setup_args_hint": ["--family", universal_family.FAMILY, "--model", u_build, "--gguf-dir", str(shards[0])],
            }
            qsummary = ", ".join(sorted(u_qtypes)) or u_build
            messages.append(
                f"Universal native GGUF ({u_arch}, quant: {qsummary}): runs natively on Strata's pure-native "
                f"C11/CUDA13.5 universal runner (strata-universal)."
            )
    if "multiple_model_groups" in issues:
        candidate = None                                  # nothing is chosen for the person
    if candidate is None and not {"multiple_model_groups", "incomplete_or_invalid_shard_set", "hy4_flash_gguf_needs_nvidia", "hy4_flash_gguf_needs_cuda13", "nemochonk_gguf_unsupported"} & set(issues):
        issues.append("unrecognized_or_unsupported_model_variant")
    elif candidate is not None and metadata is not None and candidate.get("basis") not in ("inkling2_gguf", "nemochonk_gguf", "glimmer_gguf", "universal_gguf"):
        expected = set(candidate["expected_expert_types"] or ())
        if (expected or candidate.get("basis") == "published_file_name") and (not observed_experts or observed_experts - expected):
            # Allow any quantization variant of a supported Strata family when every observed expert tensor type
            # is implemented by Strata's native quant layer (`STRATA_NATIVE_QUANT_TYPES`), marking it as custom.
            if (observed_experts and observed_experts <= STRATA_NATIVE_QUANT_TYPES
                    and candidate.get("basis") != "published_file_name"):
                candidate["expected_expert_types"] = sorted(observed_experts)
                candidate["custom"] = True
                messages.append(f"Custom quantization ({', '.join(sorted(observed_experts))}) for {candidate['family']}: supported by Strata's native quant layer.")
            else:
                issues.append("missing_or_unexpected_expert_quantization")
    if candidate is not None:
        basis = candidate.get("basis")
        official = basis in ("known_shard_names_only", "header_size_and_tensors", "published_file_name") or \
            (basis == "inkling2_gguf" and len(shards) == 1 and _official_inkling_gguf(shards[0].name, total_bytes))
        stem = SHARD.sub(lambda m: m.group(1) + ".gguf", shards[0].name)
        _custom_candidate_info(candidate, official=official, kind="gguf",
                               suggestion=gguf_preflight.general_name(shards[0]) or re.sub(r"(?i)\.gguf\Z", "", stem))
    return {"source": str(path), "model_dir": str(model_dir), "scope": "local_gguf_candidate", "files": files,
            "file_count": len(files), "total_bytes": total_bytes, "file_kind": "gguf",
            "custom": bool(candidate and candidate.get("custom")),
            "metadata": metadata, "candidate_selection": candidate, "local_runtime": local_runtime,
            "plain_issues": list(dict.fromkeys((missing_words(missing_shards) if (i == "incomplete_or_invalid_shard_set" and missing_shards) else plain_issue(i)) for i in issues)),
            "observed_expert_types": sorted(observed_experts),
            "observed_tensor_count": observed_tensor_count,
            "ignored_auxiliary_files": sorted(ignored_auxiliary),
            "projectors": projectors, "messages": messages, "already_set_up": _already_set_up(shards, candidate),
            "reads_pictures": any(p["status"] in ("ok", "other_name") for p in projectors) and
            not any(i.endswith("unsupported_architecture") for i in issues),
            "folder_holds": folder_holds, "missing_shards": missing_shards,
            "file_set_status": "plausible" if not issues else "invalid_or_incomplete",
            "issues": issues, "adoption_status": "requires_architecture_quantization_tokenizer_and_engine_checks",
            "execution_compatibility": "unverified", "would_write": False,
            "notes": ["A known shard name is only a selection hint; it does not prove provenance or file integrity",
                      "Tensor directory, model-pack, engine version and hardware checks remain before adoption",
                      "No model is adopted or copied by this preview"]}
