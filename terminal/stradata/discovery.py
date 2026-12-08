"""The models folder: every file classified by what is inside it, then grouped into model sets.

THE RULE: a file is what its header says, not what its name says.  A Qwen4 `.strata` pack is a model whatever it is
called (Qwen4-35B-A3B-Ultra.strata, Qwen4-35B-A3B-Ultra-abliterated.strata, my-finetune.strata), a GGUF with one
per-layer-embedding tensor is a PLE table, a GGUF with the clip architecture is a picture reader (mmproj).  Strata's own
lists match files by their published names and sizes, so a renamed pack was found while its PLE table was not; here the
two are paired by family and folder.

Layout (both work, and can be mixed):

    models/
      Qwen4-35B-A3B-Ultra-abliterated/          one sub-folder per model (recommended)
        Qwen4-35B-A3B-Ultra-abliterated.strata
        Qwen4-35B-A3B-PLE-Q8_0.gguf
        Qwen4-35B-A3B-MTP.strata                (optional: the draft layer, faster decoding)
        Qwen4-35B-A3B-Vision.strata             (optional: picture reading)
        tokenizer/tokenizer.json ...            (optional: downloaded when missing)
      Qwen4-35B-A3B-PLE-Q8_0.gguf               a companion in the models folder itself is shared by every sub-folder

A companion is looked for in the model's folder, then in the folder above it, then in Strata's own download folder.
Nothing in the person's folders is ever moved, renamed or changed.
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from stradata import gguf as G
from stradata import paths
from stradata import strata_file as S

MODEL_EXTENSIONS = (".strata", ".gguf", ".safetensors")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "config.json",
                   "special_tokens_map.json", "preprocessor_config.json")
TOKENIZER_SUBDIRS = ("", "tokenizer", "tokenizer-compat", "tokenizer-hf")
MAX_DEPTH = 3
MAX_FILES_PER_FOLDER = 400
QWEN4 = "qwen4-35b-a3b"
FLASH_NEXT = "qwen3.8-flash-next"

#: what each family needs and which Strata program runs it
FAMILIES = {
    QWEN4: {"title": "Qwen4-35B-A3B", "engine_strata": "strata-q4-lite", "needs_ple": True},
}
#: GGUF architectures and the family they belong to
GGUF_FAMILIES = {"qwen4exp": QWEN4}

PLE_PREFERENCE = ("Q8", "Q5", "Q4", "IQ4")             # best first: the planner takes the first one the RAM holds
MMPROJ_PREFERENCE = ("f32", "bf16", "f16", "q8")


@dataclass
class FileEntry:
    path: Path
    size: int
    kind: str                     # strata | gguf | safetensors
    role: str                     # model | ple | mmproj | vision | mtp | loop | other
    family: str | None = None
    tier: str | None = None
    arch: str | None = None
    quant: str | None = None
    shard: tuple | None = None    # (number from 1, count) of a split GGUF
    error: str | None = None
    facts: dict = field(default_factory=dict)        # the header's summary (gguf.GgufInfo.summary / strata_file.StrataInfo.summary)
    chat_templates: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    context_length: int | None = None

    @property
    def name(self) -> str:
        return self.path.name


@dataclass
class ModelSet:
    id: str
    name: str
    folder: Path
    format: str                   # strata | gguf
    family: str | None
    tier: str | None
    main: FileEntry
    shards: list = field(default_factory=list)
    ple: FileEntry | None = None
    ple_options: list = field(default_factory=list)
    mmproj: FileEntry | None = None
    mmproj_options: list = field(default_factory=list)
    vision: FileEntry | None = None
    mtp: FileEntry | None = None
    loop: FileEntry | None = None
    tokenizer: dict = field(default_factory=dict)    # file name -> path
    missing: list = field(default_factory=list)       # what it cannot start without, in words
    downloadable: list = field(default_factory=list)  # (file name, role, size or None) a download can bring
    notes: list = field(default_factory=list)
    supported: bool = True
    reason: str = ""

    @property
    def files(self) -> list:
        out = [*(self.shards or [self.main])]
        for f in (self.ple, self.mmproj, self.vision, self.mtp, self.loop):
            if f is not None:
                out.append(f)
        return out

    @property
    def model_bytes(self) -> int:
        return sum(f.size for f in (self.shards or [self.main]))

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def vision_source(self) -> str | None:
        if self.format == "strata":
            return "Vision.strata" if self.vision is not None else None
        return "mmproj" if self.mmproj is not None else None

    @property
    def has_vision_files(self) -> bool:
        return self.vision_source is not None

    @property
    def context_max(self) -> int | None:
        return self.main.context_length

    @property
    def title(self) -> str:
        fam = FAMILIES.get(self.family or "", {}).get("title")
        return f"{fam} {self.tier}" if fam and self.tier else (fam or self.name)

    def can_start(self) -> bool:
        return self.supported and not self.missing


# ------------------------------------------------------------------------------------------------ classifying one file
_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def _cache_file() -> Path:
    return paths.data_home() / "scan-cache.json"


def _load_disk_cache() -> None:
    try:
        data = json.loads(_cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(data, dict) and data.get("version") == 3:
        with _CACHE_LOCK:
            for key, row in (data.get("files") or {}).items():
                _CACHE.setdefault(key, row)


def _save_disk_cache() -> None:
    with _CACHE_LOCK:
        rows = dict(list(_CACHE.items())[-3000:])
    try:
        paths.ensure(_cache_file().parent)
        tmp = _cache_file().with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 3, "files": rows}), encoding="utf-8")
        os.replace(tmp, _cache_file())
    except OSError:
        pass


def _key(path: Path, st) -> str:
    return f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"


def _ple_kind(name: str, quant: str | None) -> str:
    low = name.lower()
    for k in ("q8", "q5", "q4", "iq4", "bf16", "f16"):
        if k in re.split(r"[^a-z0-9]+", low) or f"-{k}" in low or f"_{k}" in low:
            return k.upper()
    return (quant or "").upper() or "?"


def classify(path: Path) -> FileEntry:
    """One file, by content (cached by path, size and modification time)."""
    p = Path(path)
    st = p.stat()
    key = _key(p, st)
    with _CACHE_LOCK:
        row = _CACHE.get(key)
    if row is not None:
        return _entry_from_row(p, row)
    low = p.name.lower()
    entry = FileEntry(path=p, size=st.st_size, kind=low.rsplit(".", 1)[-1], role="other")
    if low.endswith(".gguf"):
        info, err = G.safe_read(p)
        if info is None:
            entry.error = err
        else:
            entry.role = info.role()
            entry.arch = info.arch or None
            entry.quant = info.file_type
            entry.facts = info.summary()
            entry.chat_templates = info.chat_templates
            entry.sampling = info.sampling()
            entry.context_length = info.context_length
            entry.family = GGUF_FAMILIES.get(entry.arch or "")
            if entry.arch == "qwen4exp" and info.role() == "model" and info.arch_key("embedding_length") not in (None, 2048):
                entry.family = FLASH_NEXT                          # Qwen3.8-Flash-Next is a qwen4exp GGUF too; Qwen4-35B-A3B's hidden size is 2048
            split = info.split
            if split is None and (parts := G.shard_name_parts(p.name)):
                split = (parts[1] - 1, parts[2]) if parts[2] > 1 else None
            if split is not None:
                entry.shard = (split[0] + 1, split[1])
                if entry.role == "ple":                    # the n-gram table published as shard 2 of a split model
                    entry.shard = None
            if entry.role == "ple":
                entry.quant = _ple_kind(p.name, entry.quant)
                entry.family = entry.family or (QWEN4 if "qwen4" in low else None)
            if entry.role == "mmproj":
                entry.facts["projector"] = info.projector_type
    elif low.endswith(".strata"):
        info = S.read(p)
        if not info.ok:
            entry.error = info.error
        else:
            entry.role = info.role
            entry.family = info.family
            entry.tier = info.tier if info.role == "model" else None
            entry.arch = info.arch or info.model_type
            entry.facts = info.summary()
            entry.context_length = info.context_length
            if info.error:
                entry.facts["note"] = info.error
    elif low.endswith(".safetensors"):
        entry.role = "loop" if "loop" in low else "other"
        entry.family = QWEN4 if "qwen4" in low else None
    with _CACHE_LOCK:
        _CACHE[key] = _row_from_entry(entry)
    return entry


def _row_from_entry(e: FileEntry) -> dict:
    return {"kind": e.kind, "role": e.role, "family": e.family, "tier": e.tier, "arch": e.arch, "quant": e.quant,
            "shard": list(e.shard) if e.shard else None, "error": e.error, "facts": e.facts, "chat_templates": e.chat_templates,
            "sampling": e.sampling, "context_length": e.context_length}


def _entry_from_row(p: Path, row: dict) -> FileEntry:
    st = p.stat()
    return FileEntry(path=p, size=st.st_size, kind=row.get("kind") or "", role=row.get("role") or "other", family=row.get("family"),
                     tier=row.get("tier"), arch=row.get("arch"), quant=row.get("quant"), shard=tuple(row["shard"]) if row.get("shard") else None,
                     error=row.get("error"), facts=row.get("facts") or {}, chat_templates=row.get("chat_templates") or {},
                     sampling=row.get("sampling") or {}, context_length=row.get("context_length"))


# ------------------------------------------------------------------------------------------------ walking the folders
def _model_files(folder: Path) -> list[Path]:
    out = []
    try:
        with os.scandir(folder) as it:
            for e in it:
                low = e.name.lower()
                if e.name.startswith(".") or not low.endswith(MODEL_EXTENSIONS) or low.endswith((".part", ".bad", ".tmp")):
                    continue
                try:
                    if e.is_file():
                        out.append(Path(e.path))
                except OSError:
                    continue
                if len(out) >= MAX_FILES_PER_FOLDER:
                    break
    except OSError:
        return []
    return sorted(out, key=lambda q: q.name.lower())


def _subfolders(folder: Path) -> list[Path]:
    out = []
    try:
        with os.scandir(folder) as it:
            for e in it:
                if e.name.startswith(".") or e.name.lower() in ("tokenizer", "tokenizer-compat", "tokenizer-hf", "__pycache__", "metal", "packs"):
                    continue
                try:
                    if e.is_dir():
                        out.append(Path(e.path))
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(out, key=lambda q: q.name.lower())


def walk(root: Path, depth: int = MAX_DEPTH):
    """(folder, its model files) for the root and every folder below it, to `depth` levels."""
    root = Path(root)
    if not root.is_dir():
        return
    stack = [(root, 0)]
    seen = set()
    while stack:
        folder, level = stack.pop(0)
        try:
            real = folder.resolve()
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        yield folder, _model_files(folder)
        if level < depth:
            stack.extend((sub, level + 1) for sub in _subfolders(folder))


def find_tokenizer(folders) -> dict:
    """{file name: path} of the Hugging Face tokenizer files in the first folder that has tokenizer.json, else whatever small files were found."""
    found: dict = {}
    for folder in folders:
        for sub in TOKENIZER_SUBDIRS:
            d = Path(folder) / sub if sub else Path(folder)
            if not d.is_dir():
                continue
            here = {n: d / n for n in TOKENIZER_FILES if (d / n).is_file()}
            if "tokenizer.json" in here:
                return {**{k: v for k, v in found.items() if k not in here}, **here}
            for n, p in here.items():
                found.setdefault(n, p)
    return found


# ------------------------------------------------------------------------------------------------ grouping
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"


def _pick(options: list, preference: tuple, key) -> FileEntry | None:
    if not options:
        return None
    def rank(e):
        word = (key(e) or "").lower()
        for i, pref in enumerate(preference):
            if pref.lower() in word:
                return i
        return len(preference)
    return sorted(options, key=lambda e: (rank(e), e.name.lower()))[0]


def _companions(entries: list, family: str | None) -> dict:
    """The companion files among `entries` that fit a model of `family`."""
    def fits(e):
        return e.family in (None, family) or family is None
    return {
        "ple": [e for e in entries if e.role == "ple" and fits(e)],
        "mmproj": [e for e in entries if e.role == "mmproj"],
        "vision": [e for e in entries if e.role == "vision" and e.kind == "strata" and fits(e)],
        "mtp": [e for e in entries if e.role == "mtp" and fits(e)],
        "loop": [e for e in entries if e.role == "loop" and fits(e)],
    }


@dataclass
class ScanResult:
    roots: list
    models: list
    problems: list
    files_seen: int = 0

    def by_id(self, model_id: str) -> ModelSet | None:
        return next((m for m in self.models if m.id == model_id), None)


def scan(roots, *, extra_companion_dirs=(), use_disk_cache: bool = True) -> ScanResult:
    """Every model set under `roots` (a folder or a list of folders)."""
    if isinstance(roots, (str, Path)):
        roots = [roots]
    roots = [Path(r) for r in roots]
    if use_disk_cache and not _CACHE:
        _load_disk_cache()
    problems: list[str] = []
    models: list[ModelSet] = []
    classified: dict[Path, list] = {}
    seen_files = 0
    for root in roots:
        if not root.is_dir():
            continue
        for folder, files in walk(root):
            entries = []
            for p in files:
                try:
                    entries.append(classify(p))
                except OSError as exc:
                    problems.append(f"{p}: cannot be read ({exc})")
            seen_files += len(entries)
            classified[folder] = entries
    if use_disk_cache:
        _save_disk_cache()
    extra_entries = []
    for d in extra_companion_dirs:
        d = Path(d)
        if d.is_dir() and d not in classified:
            for p in _model_files(d):
                try:
                    extra_entries.append(classify(p))
                except OSError:
                    continue
    names_used: dict[str, int] = {}
    for folder, entries in classified.items():
        mains = [e for e in entries if e.role == "model" and not e.error]
        if not mains:
            continue
        # split GGUF files: one set per base name
        groups: dict[str, list] = {}
        singles = []
        for e in mains:
            parts = G.shard_name_parts(e.name) if e.kind == "gguf" else None
            if parts and parts[2] > 1:
                groups.setdefault(parts[0], []).append(e)
            else:
                singles.append(e)
        units = [[e] for e in singles] + [sorted(g, key=lambda x: x.name) for g in groups.values()]
        parent_entries = classified.get(folder.parent, [])
        for unit in units:
            main = unit[0]
            family = main.family
            here = _companions(entries, family)
            up = _companions(parent_entries, family) if folder.parent in classified else {k: [] for k in here}
            ext = _companions(extra_entries, family)
            def first(role):
                return here[role] or up[role] or ext[role]
            stem = main.path.stem
            if len(unit) > 1:
                stem = G.shard_name_parts(main.name)[0]
            mid = stem
            names_used[mid] = names_used.get(mid, 0) + 1
            if names_used[mid] > 1:
                mid = f"{stem}@{folder.name}"
            ms = ModelSet(id=mid, name=stem, folder=folder, format=main.kind, family=family, tier=main.tier, main=main,
                          shards=unit if len(unit) > 1 else [])
            ms.ple_options = first("ple")
            ms.ple = _pick(ms.ple_options, PLE_PREFERENCE, lambda e: e.quant or e.name)
            ms.mmproj_options = first("mmproj")
            ms.mmproj = _pick(ms.mmproj_options, MMPROJ_PREFERENCE, lambda e: e.name)
            ms.vision = (first("vision") or [None])[0]
            ms.mtp = (first("mtp") or [None])[0]
            ms.loop = (first("loop") or [None])[0]
            ms.tokenizer = find_tokenizer([folder, folder.parent, *extra_companion_dirs])
            _judge(ms)
            models.append(ms)
    models.sort(key=lambda m: (not m.can_start(), m.name.lower()))
    return ScanResult(roots=roots, models=models, problems=problems, files_seen=seen_files)


def _judge(ms: ModelSet) -> None:
    """What the set still needs, and whether Stradata can start it."""
    if ms.shards:
        counts = {e.shard[1] for e in ms.shards if e.shard}
        count = max(counts) if counts else len(ms.shards)
        have = {e.shard[0] for e in ms.shards if e.shard}
        gone = [n for n in range(1, count + 1) if n not in have]
        if gone:
            ms.missing.append(f"parts {', '.join(map(str, gone))} of {count} of the split model")
    if ms.format == "strata":
        if ms.family == QWEN4:
            if ms.ple is None:
                ms.missing.append("the PLE table (Qwen4-35B-A3B-PLE-Q8_0.gguf or -PLE-Q4.gguf) next to the model")
                ms.downloadable.append(("Qwen4-35B-A3B-PLE-Q8_0.gguf", "ple", 21_760_423_792))
            if "tokenizer.json" not in ms.tokenizer:
                ms.missing.append("the tokenizer (tokenizer.json, 13 MB): press d to download it")
                ms.downloadable.append(("tokenizer/tokenizer.json", "tokenizer", 13_305_274))
            if ms.mtp is None:
                ms.notes.append("No draft layer (Qwen4-35B-A3B-MTP.strata, 375 MB): decoding is slower without it. Press d to download it.")
                ms.downloadable.append(("Qwen4-35B-A3B-MTP.strata", "mtp", 375_226_368))
            if ms.vision is None:
                hint = " An mmproj GGUF is here, but the .strata engine reads pictures only from Vision.strata." if ms.mmproj else ""
                ms.notes.append("No picture reader (Qwen4-35B-A3B-Vision.strata, 893 MB): text only." + hint + " Press d to download it.")
                ms.downloadable.append(("Qwen4-35B-A3B-Vision.strata", "vision", 893_190_144))
            if ms.tier is None:
                ms.notes.append("The pack's tier (Compact / Balanced / Ultra) was not found in its manifest, name or size; it is treated as Ultra for the memory plan.")
        else:
            ms.supported = False
            fam = ms.family or "an unknown model family"
            ms.reason = (f"{fam}: Stradata runs Qwen4-35B-A3B .strata packs. Start this one with `strata launch --model-path \"{ms.main.path}\"`."
                         if ms.family else "This .strata file's model family could not be read (its manifest needs the zstandard module).")
    elif ms.format == "gguf":
        if ms.family == FLASH_NEXT:
            ms.supported = False
            ms.reason = f"Qwen3.8-Flash-Next runs on Strata's main engine: start it with `strata launch --model-path \"{ms.folder}\"`."
        elif ms.family == QWEN4:
            ms.supported = False
            ms.reason = ("A Qwen4-35B-A3B GGUF build is prepared for the engine once (a trunk view, a pack and the draft layer, several GB): "
                         f"run `strata launch --family qwen4-35b-a3b --model-path \"{ms.folder}\"` one time; Stradata lists the result after that.")
        else:
            ms.supported = False
            arch = ms.main.arch or "unknown"
            ms.reason = (f"GGUF architecture '{arch}': Strata's engines are built for specific models (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, "
                         "Inkling-2-Mini, Ling-3.2-Air, Hy4-Flash) and do not run other architectures.")
