"""Scan the model files a person already has: what they are, whether they are the published files, what is missing and where it would go.

Given a folder or one file, `scan()` says by CONTENT which model build(s) it holds: it reads each file's header (GGUF metadata and tensor names, the
.strata manifest) and matches the exact size, and with `verify="sha"` the SHA-256, against the pinned tables (strata_control/qwen4_family.py,
hy4_gguf / ling32_family / inkling_family, and setup.py's OWN_PATH_FAMILIES and REPO_PINS). A renamed file is still found. Companion files (the PLE
table, the MTP / draft layer, the picture reader, the Loop adapter) are told apart by role and are never taken for the model.

THE RULE: this module never moves, renames, writes, repairs or deletes a user's file. A SHA mismatch is reported and the file is left as it is. It
writes only its own cache (the hashes it computed, in Strata's state folder, keyed by path + size + modification time).

The answer (all plain JSON, schema_version 1):
  files   every model-like file found: name, path, bytes, role, family, build, format, verified ("yes" | "size" | "not_pinned" | "mismatch"), note
  builds  one row per build that has its model file here: family, model, state ("complete" | "partial"), can_start, the files, `missing` (what is
          needed and not here: name, bytes, role, source, to), `optional_missing`, download_gb, `prepared` (derived files an install would write)
  write_to  the folder a download of the missing files would go to (the folder the person's own files are in, unless `dest` says another)
  writes_nothing  true: nothing in the person's folder was changed
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import sys
import time
from pathlib import Path
from typing import Callable

SCHEMA = 1
EXTENSIONS = (".gguf", ".strata", ".safetensors")
MAX_FILES = 5000
SHARD = re.compile(r"^(?P<base>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.I)
KNOWN_ARCHS = {"qwen4exp", "qwen35moe", "hy_v4_flash", "inkling2", "inkling2_loop", "qwen3vl_moe", "qwen3moe", "bailing_moe_v3", "muse-glimmer", "nemochonk"}
PLE_TENSOR = re.compile(r"per_layer_token_embd|ple_embd|ngram", re.I)
MTP_TENSOR = re.compile(r"(^|\.)mtp\.|nextn|eh_proj", re.I)

V2_NOTE = "This is the earlier v2 file. It works as it is; a v3 file is available."
ROLE_WORDS = {"model": "model", "shard1": "model, part 1", "shard2": "per-layer embeddings (PLE), part 2", "ple": "per-layer embeddings (PLE)", "mtp": "draft layer (MTP)",
              "mmproj": "picture reader", "vision": "picture reader", "loop": "Loop adapter", "other": "other file"}


# ------------------------------------------------------------------------------------------------ headers (bounded, read only)
def _read_gguf(path: Path) -> dict:
    """The identity of one GGUF file from its header: architecture, name, file type, split index and count, tensor count and the interesting tensor
    names. Only the header is read (never the weights); bounded like gguf_preflight."""
    from strata_control.gguf_preflight import _Reader, MAX_METADATA_KEYS, MAX_TENSORS
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        r = _Reader(stream, size)
        if r.take(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, tensors, keys = r.u32(), r.u64(), r.u64()
        if version not in (2, 3):
            raise ValueError("an unknown GGUF version")
        if tensors > MAX_TENSORS or keys > MAX_METADATA_KEYS:
            raise ValueError("a GGUF header that is too large to read")
        want_str = {"general.architecture", "general.name", "general.basename", "clip.projector_type"}
        want_int = {"general.file_type", "split.no", "split.count", "split.tensors.count"}
        sizes = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
        meta: dict = {}
        for _ in range(keys):
            key = r.string(capture=True)
            kind = r.u32()
            if kind == 8:
                value = r.string(capture=key in want_str)
                if key in want_str:
                    meta[key] = value
            elif kind in sizes and key in want_int:
                n = struct.calcsize(sizes[kind])
                meta[key] = struct.unpack(sizes[kind], r.take(n))[0]
            else:
                r.value(kind)
        names: list[str] = []
        for i in range(tensors):
            name = r.string(capture=True) or ""
            dims = r.u32()
            r.skip(8 * dims + 4 + 8)
            if i < 6 or PLE_TENSOR.search(name) or MTP_TENSOR.search(name):
                if len(names) < 40:
                    names.append(name)
    arch = meta.get("general.architecture")
    return {"format": "gguf", "version": version, "arch": arch, "name": meta.get("general.name") or meta.get("general.basename"),
            "file_type": meta.get("general.file_type"), "split_no": meta.get("split.no"), "split_count": meta.get("split.count"),
            "split_tensors_count": meta.get("split.tensors.count"),
            "projector": meta.get("clip.projector_type"), "tensors": int(tensors), "tensor_names": names}


def _read_strata(path: Path) -> dict:
    """A .strata file's identity: its manifest says the family when it can be read here (no weights are read)."""
    with open(path, "rb") as stream:
        if stream.read(6) != b"STRATA":
            raise ValueError("not a .strata file")
    out: dict = {"format": "strata", "manifest": False}
    try:
        from strata_control import strata_manifest
        manifest = strata_manifest.read_manifest(path)
        out["manifest"] = True
        out["arch"] = manifest.get("arch")
        out["family"] = strata_manifest.family_of_manifest(manifest)
    except Exception:                                     # noqa: BLE001 - a manifest that cannot be read here: size and name decide
        pass
    return out


def _read_safetensors(path: Path) -> dict:
    with open(path, "rb") as stream:
        n = struct.unpack("<Q", stream.read(8))[0]
        if not 2 <= n <= 64 * 1024 * 1024:
            raise ValueError("not a safetensors file")
        head = json.loads(stream.read(n).decode("utf-8"))
    meta = head.get("__metadata__") if isinstance(head, dict) else None
    return {"format": "safetensors", "format_tag": (meta or {}).get("format") if isinstance(meta, dict) else None}


def identity(path: Path) -> dict:
    """What the file says about itself (read only). {"error": text} when it cannot be read as the kind its extension claims."""
    low = path.name.lower()
    try:
        if low.endswith(".gguf"):
            return _read_gguf(path)
        if low.endswith(".strata"):
            return _read_strata(path)
        return _read_safetensors(path)
    except (OSError, ValueError, struct.error, UnicodeError, json.JSONDecodeError) as exc:
        return {"format": low.rsplit(".", 1)[-1], "error": str(exc) or exc.__class__.__name__}
    except Exception as exc:                              # noqa: BLE001 - ProfileError of the bounded reader and the like
        return {"format": low.rsplit(".", 1)[-1], "error": str(exc) or exc.__class__.__name__}


def role_from_content(ident: dict, name: str) -> str:
    """The role of a file by what is in it (the name only breaks a tie): a picture reader has the clip architecture, a PLE table is a file of one
    per-layer-embedding tensor, a draft layer has MTP tensors, a model has a model architecture."""
    low = name.lower()
    fmt = ident.get("format")
    if ident.get("error"):
        return "other"
    if fmt == "safetensors":
        return "loop" if "loop" in low else "other"
    if fmt == "gguf":
        arch = (ident.get("arch") or "").lower()
        names = ident.get("tensor_names") or []
        if arch == "clip" or ident.get("projector") or low.startswith("mmproj"):
            return "mmproj"
        if ident.get("tensors", 0) <= 3 and names and all(PLE_TENSOR.search(n) for n in names):
            return "ple"
        if (arch in ("hy_v4_next_dfly", "hy_v4_flash_dfly21") or "dfly" in arch
                or low.startswith("dfly") or "-dfly" in low or "_dfly" in low):
            return "mtp"
        if ident.get("tensors", 0) and ident.get("tensors", 0) <= 64 and any(MTP_TENSOR.search(n) for n in names) or arch.endswith("mtp") or arch in ("dflash", "dflash2") or low.startswith(("mtp", "dflash")):
            return "mtp"
        if arch in KNOWN_ARCHS or ident.get("tensors", 0) == 0 or ident.get("split_count"):
            return "model"
        if "ple" in re.split(r"[-_.]", low) and ident.get("tensors", 0) <= 3:
            return "ple"
        return "model" if arch else "other"
    if fmt == "strata":
        if "vision" in low:
            return "vision"
        if re.search(r"(^|[-_.])mtp([-_.]|$)", low):
            return "mtp"
        return "model"
    return "other"


# ------------------------------------------------------------------------------------------------ the pinned tables
def _load_setup():
    """setup.py as a module (its tables only: nothing of its install path runs), or None."""
    cached = getattr(_load_setup, "_mod", False)
    if cached is not False:
        return cached
    mod = None
    try:
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        spec = importlib.util.spec_from_file_location("strata_setup_for_scan", root / "setup.py")
        loaded = importlib.util.module_from_spec(spec)
        real = sys.stdout
        sys.stdout = sys.stderr
        try:
            spec.loader.exec_module(loaded)
        finally:
            sys.stdout = real
        mod = loaded if hasattr(loaded, "REPO_PINS") else None
    except Exception:                                     # noqa: BLE001 - the family tables below still work
        mod = None
    _load_setup._mod = mod
    return mod


def _repo_of(url) -> str:
    """The owner/repository part of a model download address (the host is not named here: only setup.py opens model hosts)."""
    m = re.search(r"/([^/]+/[^/]+)/resolve/", str(url or ""))
    return m.group(1) if m else ""


def _pin(name, size, sha, family, model, role, optional=False, source="", group="", alt_shas=()):
    return {"name": name, "size": int(size) if size else None, "sha": sha, "alt_shas": tuple(alt_shas), "family": family, "model": model, "role": role, "optional": optional,
            "source": source, "group": group}


def build_sets(setup=None) -> list[dict]:
    """Every build Strata publishes (or knows files for) as a set of slots: {family, model, title, slots: [{role, pins, optional}]}. A slot is
    filled by a file that matches one of its pins; `any_of` slots (the PLE table: Q4 or Q8) take any of their pins."""
    sets: list[dict] = []
    try:
        from strata_control import qwen4_family as q4
        fam = q4.FAMILY
        for build in q4.BUILDS:
            pins = lambda n, role, opt=False: _pin(n, q4.FILES[n][0], q4.FILES[n][1], fam, build, role, opt, "Strata Qwen4-35B-A3B files", alt_shas=q4.FILES_EARLIER.get(n, ()))
            sets.append({"family": fam, "model": build, "title": f"Qwen4-35B-A3B {build}", "slots": [
                {"role": "model", "pins": [pins(q4.MODEL_FILES[build], "model")] + ([{**_pin(q4.MODEL_FILES[build], q4.FILES_V2[q4.MODEL_FILES[build]][0], q4.FILES_V2[q4.MODEL_FILES[build]][1], fam, build, "model", False, "Strata Qwen4-35B-A3B files (v2)"), "generation": "v2"}]
                                                                                              if q4.MODEL_FILES[build] in q4.FILES_V2 else []), "optional": False},       # the earlier v2 Compact / Balanced is a published file too: complete, verified, with an update note
                {"role": "ple", "pins": [pins(q4.PLE_FILES[k], "ple") for k in q4.PLE_KINDS], "optional": False},
                {"role": "vision", "pins": [pins(q4.VISION_FILE, "vision", True)], "optional": True},
                {"role": "mtp", "pins": [pins(q4.MTP_FILE, "mtp", True)], "optional": True},
                {"role": "loop", "pins": [pins(q4.LOOP_FILE, "loop", True)], "optional": True}],
                "prepared": []})
        for build in q4.GGUF_BUILDS:
            if q4.gsq_hidden(build):                      # a GSQ-RCO build not offered here (the 0.2.28 app, an old engine): a scan never reports a set the install then refuses
                continue
            files = q4.gguf_files(build)
            src = f"Hugging Face {q4.gguf_source(build)[0]}"
            def gp(role, opt=False, _f=files, _b=build, _s=src):
                n, size, sha = _f[role]
                return _pin(n, size, sha, fam, _b, role, opt, _s, alt_shas=q4.gguf_earlier_shas(_b, role))
            quant = q4.GGUF_QUANTS[build]
            # C4 (#10943): accept all three shared PLE tables (IQ4_NL, Q5_1, Q8_0) for EVERY Qwen4 GGUF build,
            # including GSQ-RCO rows (the engine reads all three; the first pin remains the default download).
            ple_pins = [gp("shard2")] + [_pin(n, size, sha, fam, build, "shard2", False, src) for n, size, sha in q4.gguf_ple_files_of(build)[1:]]
            have = {p["name"] for p in ple_pins}
            ple_pins += [_pin(v[0], v[1], v[2], fam, build, "shard2", False, src) for v in q4.GGUF_PLE_SHARDS.values() if v[0] not in have]
            shard1_pins = [gp("shard1")]
            seen_s1 = {(files["shard1"][0], files["shard1"][1])}
            alt_s1 = q4.gguf_shard1_pins(build)[1:]
            for alt_name, alt_size, alt_sha in alt_s1:
                if (alt_name, alt_size) in seen_s1:
                    continue
                seen_s1.add((alt_name, alt_size))
                same_size_alts = tuple(s for _n, sz, s in alt_s1 if sz == alt_size and s != alt_sha)
                shard1_pins.append(_pin(alt_name, alt_size, alt_sha, fam, build, "shard1", False, src, alt_shas=same_size_alts))
            sets.append({"family": fam, "model": build, "title": f"Qwen4-35B-A3B {build}", "slots": [
                {"role": "shard1", "pins": shard1_pins, "optional": False},
                {"role": "shard2", "pins": ple_pins, "optional": False},
                # the picture reader: the pinned Unsloth file, or the kquants' own copy (the same tensors under another header: qwen4_family.KQ_MMPROJ_ALT), never downloaded
                # GGUF_MMPROJ_F16_ALT skips name fallback because the shared F16 name alone belongs to other families too
                {"role": "mmproj", "pins": [
                    gp("mmproj", True),
                    _pin(*q4.KQ_MMPROJ_ALT, fam, build, "mmproj", True, f"Hugging Face {q4.KQ_REPO}"),
                    {**_pin(*q4.GGUF_MMPROJ_F16_ALT, fam, build, "mmproj", True, f"Hugging Face {q4.GGUF_REPO}"), "no_name_fallback": True},
                ], "optional": True},
                {"role": "mtp", "pins": [gp("mtp", True)], "optional": True, "built": True}],
                "prepared": [{"what": "model view for the engine", "name": q4.gguf_trunk_view(build), "bytes": int(quant.get("trunk_view") or 0)},
                             {"what": "expert table", "name": q4.GGUF_PROFILE_FILE, "bytes": 81_944}]})
    except Exception:                                     # noqa: BLE001
        pass
    for modname, fam_attr in (("hy4_gguf", "FAMILY"), ("ling32_family", "FAMILY"), ("inkling_family", "FAMILY"), ("nemochonk_family", "FAMILY"), ("glimmer_family", "FAMILY")):
        try:
            mod = __import__(f"strata_control.{modname}", fromlist=["x"])
            fam = getattr(mod, fam_attr, None) or modname
            if modname == "hy4_gguf":
                from strata_control import hy4_family
                fam = hy4_family.FAMILY
                builds = list(mod.ALL_ORDER)
                names_of = lambda b: mod.files_of(b, True, dfly=True)
            elif modname == "ling32_family":
                builds = [mod.BUILD]
                names_of = lambda b: mod.files_of(b)
            elif modname == "nemochonk_family":
                builds = list(mod.ALL_BUILDS)
                names_of = lambda b: mod.files_of(b, True, True)
            elif modname == "glimmer_family":
                builds = list(mod.ALL_BUILDS)
                names_of = lambda b: mod.files_of(b, True, True)
            else:
                builds = [b for b in mod.BUILD_ABOUT if mod.is_offered(b)] or list(mod.BUILD_ABOUT)
                names_of = lambda b: mod.files_of(b, True)
            for b in builds:
                slots = []
                for n in names_of(b):
                    size = mod.size_of(n)
                    low = n.lower()
                    role = "vision" if ("vision" in low or "mmproj" in low) else "mtp" if (re.search(r"[-_.]d?mtp5?[-_.]", low) or low.startswith("dflash-") or "dfly" in low) else "model"
                    sha = (mod.pin_of(n)[1] if mod.pin_of(n) else None) if hasattr(mod, "pin_of") else mod.sha256_of(n)
                    src_label = (f"Hugging Face {mod.repo_of_file(n)}" if modname == "hy4_gguf" else
                        (f"Hugging Face {mod.build_repo(b)[0]}" if role == "model" else f"Hugging Face {mod.gsq_repo()}") if modname == "glimmer_family" else (
                        f"Hugging Face {mod.CHIPS_REPO}" if (modname == "nemochonk_family" and role == "model" and mod.is_chips_build(b)) else "Strata files"
                    ))
                    if modname == "glimmer_family" and role != "model":
                        companions = mod.MMPROJ_FILES if role == "vision" else mod.DFLASH_FILES
                        slot_pins = []
                        for cn in (n, *(x for x in companions if x != n)):
                            pinfo = mod.pin_of(cn)
                            if pinfo is None:
                                continue
                            csrc = f"Hugging Face {mod.gsq_repo()}" if cn in mod.GSQ_FILES else (
                                f"Hugging Face {mod.UNSLOTH_REPO}" if cn in mod.UNSLOTH_FILES else f"Hugging Face {mod.COMPANION_REPO}"
                            )
                            slot_pins.append(_pin(cn, pinfo[0], pinfo[1], fam, b, role, True, csrc, alt_shas=mod.COMPANION_ALT_SHAS.get(cn, ())))
                        slots.append({"role": role, "optional": True, "pins": slot_pins})
                    else:
                        slots.append({"role": role, "optional": role != "model",
                                      "pins": [_pin(n, size, sha, fam, b, role, role != "model", src_label)]})
                if slots:
                    prepared = []
                    if modname == "nemochonk_family":         # the tokenizer folder (tekken.json for the engine, tokenizer.json + chat_template.jinja for serve): beside the pack, else setup fetches it (pinned)
                        prepared = [{"what": "tokenizer files (fetched when tokenizer/ is not beside the model)", "name": mod.TOKENIZER_DIR + "/",
                                     "bytes": sum(int((mod.TOKENIZER_FILES.get(n) or (0,))[0] or 0) for n in mod.TOKENIZER_NEEDED)}]
                    sets.append({"family": fam, "model": b, "title": f"{fam} {b}", "slots": slots, "prepared": prepared})
        except Exception:                                 # noqa: BLE001
            continue
    setup = setup if setup is not None else _load_setup()
    own = getattr(setup, "OWN_PATH_FAMILIES", None) or {}
    for key, d in own.items():
        try:
            table = d.get("sha256") or {}
            for q in (d.get("models") or {}):
                name = d["file"].format(q=q)
                if name not in table:
                    continue
                slots = [{"role": "model", "optional": False, "pins": [_pin(name, table[name][0], table[name][1], key, q, "model", False, "Hugging Face " + _repo_of(d.get("hf")))]}]
                if d.get("mmproj") in table:
                    m = d["mmproj"]
                    slots.append({"role": "mmproj", "optional": True, "pins": [_pin(m, table[m][0], table[m][1], key, q, "mmproj", True, "Hugging Face")]})
                sets.append({"family": key, "model": q, "title": f"{d.get('title', key)} {q}", "slots": slots, "prepared": []})
        except Exception:                                 # noqa: BLE001
            continue
    return sets


def _generic_pins(setup) -> list[dict]:
    """Single files that setup pins by repository (Flash-Next's shards, the picture readers): used to name a split set whose own build row is not above."""
    out = []
    for repo, files in (getattr(setup, "REPO_PINS", None) or {}).items():
        for name, pin in files.items():
            try:
                out.append(_pin(name, pin[0], pin[1], repo, None, "mmproj" if name.lower().startswith("mmproj") else "model", False, "Hugging Face " + repo))
            except (TypeError, IndexError):
                continue
    return out


class Registry:
    def __init__(self, setup=None):
        self.sets = build_sets(setup)
        self.pins: list[dict] = [p for s in self.sets for sl in s["slots"] for p in sl["pins"]]
        self.generic = _generic_pins(setup if setup is not None else _load_setup())
        self.by_size: dict[int, list[dict]] = {}
        self.by_name: dict[str, list[dict]] = {}
        self.by_sha: dict[str, list[dict]] = {}
        for p in self.pins + self.generic:
            if p["size"]:
                self.by_size.setdefault(p["size"], []).append(p)
            if not p.get("no_name_fallback"):
                self.by_name.setdefault(p["name"].lower(), []).append(p)
            for h in (p.get("sha"), p.get("sha256"), *(p.get("alt_shas") or ())):
                if h:
                    self.by_sha.setdefault(str(h).lower(), []).append(p)

    def match_by_hash(self, sha256: str) -> dict | None:
        """C3 (#8719/#9416): recognize a renamed official file strictly by its full SHA-256."""
        needle = str(sha256 or "").strip().lower()
        if not needle:
            return None
        by_sha = getattr(self, "by_sha", None)
        if by_sha is None:
            by_sha = {}
            for p in getattr(self, "pins", ()) + getattr(self, "generic", ()):
                for h in (p.get("sha"), p.get("sha256"), *(p.get("alt_shas") or ())):
                    if h:
                        by_sha.setdefault(str(h).lower(), []).append(p)
            self.by_sha = by_sha
        hits = by_sha.get(needle) or []
        return hits[0] if hits else None

    def match(self, name: str, size: int, role_hint: str, *, sha256: str | None = None) -> tuple[dict | None, str]:
        """(the pin a file is, how it was found). C3 (#8719/#9416): full SHA-256 wins first (recognizing renamed
        files and distinguishing fine-tunes that share a size with an official file), then exact size, then name."""
        if sha256:
            by_h = self.match_by_hash(sha256)
            if by_h is not None:
                return by_h, "sha256"
        cands = self.by_size.get(size) or []
        if cands:
            same = [p for p in cands if p["name"].lower() == name.lower()]
            if same:
                return same[0], "name+size"
            fitting = [p for p in cands if p["role"] == role_hint or (role_hint == "model" and p["role"] in ("model", "shard1"))]
            return (fitting or cands)[0], "size+header"
        named = self.by_name.get(name.lower())
        if named:
            return named[0], "name_only"
        return None, ""


# ------------------------------------------------------------------------------------------------ hashing and the cache of results
def state_folder() -> Path:
    from strata_control import paths
    return paths.state_base() / "scan"


def _key(path: Path, st) -> str:
    return f"{os.path.normcase(os.path.abspath(path))}|{st.st_size}|{st.st_mtime_ns}"


def _cache_read() -> dict:
    try:
        data = json.loads((state_folder() / "hashes.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _cache_write(cache: dict) -> None:
    try:
        from strata_control import atomic
        folder = state_folder()
        folder.mkdir(parents=True, exist_ok=True)
        if len(cache) > 4000:
            cache = dict(list(cache.items())[-2000:])
        atomic.write_text(folder / "hashes.json", json.dumps(cache))
    except OSError:
        pass                                              # a cache that cannot be written only costs a re-hash


def sha256_of(path: Path, progress: Callable[[int, int], None] | None = None, chunk: int = 8 << 20) -> str:
    """SHA-256 of a file, read only. `progress(done, total)` about twice a second."""
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    last = 0.0
    with open(path, "rb", buffering=0) as stream:
        while True:
            block = stream.read(chunk)
            if not block:
                break
            h.update(block)
            done += len(block)
            now = time.monotonic()
            if progress and now - last >= 0.5:
                last = now
                progress(done, total)
    if progress:
        progress(total, total)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ finding the files
def _list(folder: Path) -> list[Path]:
    out: list[Path] = []
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                low = e.name.lower()
                if not low.endswith(EXTENSIONS) or low.endswith((".part", ".bad")):
                    continue
                try:
                    if e.is_file() or e.is_symlink():
                        out.append(Path(e.path))
                except OSError:
                    continue
                if len(out) >= MAX_FILES:
                    break
    except OSError:
        pass
    return sorted(out, key=lambda p: p.name.lower())


def _places(path: Path) -> tuple[Path, list[Path], list[Path]]:
    """(folder, files in it, other folders with model files below it) for the path the person picked."""
    if path.is_file():
        return path.parent, _list(path.parent), []
    files = _list(path)
    if files:
        return path, files, []
    below: list[Path] = []
    try:
        from strata_control import models
        below = [p for p in models._folders_with_models(path) if p != path]
    except Exception:                                     # noqa: BLE001
        pass
    if len(below) == 1:
        return below[0], _list(below[0]), []
    return path, [], below


# ------------------------------------------------------------------------------------------------ the scan
def _gb(n: int | None) -> float:
    return round((n or 0) / 1e9, 2)


def scan(path, verify: str = "size", dest: str | None = None, *, setup=None, on_progress: Callable[[dict], None] | None = None,
         wants: dict | None = None, registry: Registry | None = None) -> dict:
    """Scan `path` (a folder, or one file). verify: "none" (headers only), "size" (default: the size is matched to the pin; a hash an earlier scan
    computed for the same file is used), "sha" (every matched file is hashed and compared; `on_progress` gets {"event": "verify", name, done_bytes,
    total_bytes}). `dest`: where files that are missing would be downloaded (default: the folder the files are in). `wants`: {"vision": bool, "mtp":
    bool, "loop": bool} for the optional files that count as missing (default: pictures and the draft layer, not Loop). Nothing is written."""
    wants = {"vision": True, "mtp": True, "loop": False, **(wants or {})}
    raw = Path(os.path.abspath(os.path.expanduser(str(path))))
    result = {"schema_version": SCHEMA, "ok": True, "path": str(raw), "kind": "file" if raw.is_file() else "folder", "writes_nothing": True,
              "files": [], "builds": [], "other": [], "problems": [], "choices": [], "write_to": None, "verify": verify}
    if not raw.exists():
        result.update(ok=False, problems=[f"This {'file' if raw.suffix else 'folder'} does not exist: {raw}"])
        return result
    folder, files, below = _places(raw)
    result["folder"] = str(folder)
    if not files:
        if below:
            result["choices"] = [str(p) for p in below[:40]]
            result["problems"].append("This folder holds several folders with model files. Choose one of them.")
        else:
            result["ok"] = False
            result["problems"].append(f"No model files (.gguf or .strata) in {folder}.")
        return result
    setup = setup if setup is not None else _load_setup()
    reg = registry or Registry(setup)
    cache = _cache_read()
    dirty = False
    rows: list[dict] = []
    for p in files:
        try:
            st = p.stat()
        except OSError:
            continue
        ident = identity(p)
        role = role_from_content(ident, p.name)
        key = _key(p, st)
        kept = cache.get(key)
        pin, how = reg.match(p.name, st.st_size, role)
        if verify == "sha" and pin is None and not ident.get("error"):
            if kept is None:
                kept = sha256_of(p, (lambda d, t, n=p.name: on_progress({"event": "verify", "name": n, "done_bytes": d, "total_bytes": t})) if on_progress else None)
                cache[key] = kept
                dirty = True
            by_h = reg.match_by_hash(kept)
            if by_h is not None:
                pin, how = by_h, "sha256"
        row = {"name": p.name, "path": str(p), "bytes": st.st_size, "role": role, "format": ident.get("format"), "arch": ident.get("arch"),
               "quant": ident.get("file_type"), "split": ({"no": ident["split_no"], "count": ident["split_count"]} if ident.get("split_count") else None),
               "family": None, "build": None, "verified": "not_pinned", "matched_by": None, "note": "", "pinned_name": None}
        if ident.get("error"):
            row.update(role="other", note=f"Cannot be read as a {ident.get('format')} file ({ident['error']}).", verified="not_pinned")
            result["problems"].append(f"{p.name}: cannot be read ({ident['error']}). The file is not changed.")
        if pin is not None:
            row.update(family=pin["family"], build=pin["model"] if pin["role"] in ("model", "shard1") else None, pinned_name=pin["name"], matched_by=how)
            if ident.get("error") is None and pin["role"] not in ("model", "shard1") and row["role"] in ("model", "other"):
                row["role"] = pin["role"]
            elif ident.get("error") is None and pin["role"] in ("model", "shard1", "shard2") and row["role"] in ("other",):
                row["role"] = pin["role"]
            if st.st_size != pin["size"]:
                row.update(verified="mismatch", note=f"{p.name} is {st.st_size:,} bytes; the published file is {pin['size']:,}. Your file is not changed.")
            else:
                if pin.get("generation") == "v2":
                    row["note"] = V2_NOTE
                    row["update"] = "v3"
                if verify == "sha" and pin["sha"]:
                    if kept is None:
                        kept = sha256_of(p, (lambda d, t, n=p.name: on_progress({"event": "verify", "name": n, "done_bytes": d, "total_bytes": t})) if on_progress else None)
                        cache[key] = kept
                        dirty = True
                if kept is not None and pin["sha"]:
                    if kept in (pin["sha"], *pin.get("alt_shas", ())):
                        row["verified"] = "yes"
                    else:
                        alt_pin = reg.match_by_hash(kept)
                        if alt_pin is not None:
                            pin = alt_pin
                            row.update(family=pin["family"], build=pin["model"] if pin["role"] in ("model", "shard1") else None,
                                       pinned_name=pin["name"], matched_by="sha256", verified="yes", note="")
                        else:
                            row.update(verified="mismatch", note=f"{p.name} is not the published file (its checksum differs). It may be another version or a fine-tune. Your file is not changed.")
                elif pin["sha"] is None and verify != "none":
                    row["verified"] = "size"
                else:
                    row["verified"] = "size" if verify != "none" else "not_pinned"
        rows.append(row)
    if dirty:
        _cache_write(cache)
    by_pin: dict[tuple, dict] = {}
    for r in rows:
        if r["pinned_name"]:
            by_pin.setdefault((r["family"], r["pinned_name"].lower()), r)
    write_to = Path(dest).expanduser() if dest else folder
    result["write_to"] = str(write_to)
    used: set[str] = set()
    builds: list[dict] = []
    for s in reg.sets:
        slots_found = []
        primary_found = False
        for slot in s["slots"]:
            hit = None
            for pin in slot["pins"]:
                r = by_pin.get((pin["family"], pin["name"].lower()))
                if r is not None:
                    hit = (pin, r)
                    break
            slots_found.append((slot, hit))
            if hit and not slot["optional"] and slot["role"] in ("model", "shard1"):
                primary_found = True
        if not primary_found:
            continue
        if raw.is_file() and not any(h is not None and os.path.normcase(h[1]["path"]) == os.path.normcase(str(raw)) for _s, h in slots_found):
            continue                                       # a picked file: only the builds that file belongs to
        missing, optional_missing, have = [], [], []
        for slot, hit in slots_found:
            if hit:
                have.append({"role": slot["role"], "name": hit[1]["name"], "path": hit[1]["path"], "bytes": hit[1]["bytes"], "verified": hit[1]["verified"]})
                used.add(hit[1]["path"])
                continue
            pin = slot["pins"][0]
            if slot.get("built"):
                continue                                   # the draft layer of a GGUF build is built at install, not a file to download
            entry = {"name": pin["name"], "bytes": pin["size"], "sha256": pin["sha"], "role": slot["role"], "source": pin["source"],
                     "to": str(write_to / pin["name"]), "key": f"{pin['family']}|{s['model']}|{slot['role']}|{pin['name']}"}
            if pin.get("alt_shas"):
                entry["alt_sha256"] = list(pin["alt_shas"])
            if slot["optional"] and not wants.get({"vision": "vision", "mmproj": "vision", "mtp": "mtp", "loop": "loop"}.get(slot["role"], ""), False):
                optional_missing.append({**entry, "optional": True})
            else:
                missing.append({**entry, "optional": slot["optional"]})
        prepared = [{**x, "to": "Strata's folder for prepared files"} for x in s.get("prepared", [])]
        builds.append({"family": s["family"], "model": s["model"], "title": s["title"], "state": "complete" if not missing else "partial",
                       "can_start": not any(not m["optional"] for m in missing), "files": have, "missing": missing, "optional_missing": optional_missing,
                       "download_gb": _gb(sum(m["bytes"] or 0 for m in missing)), "prepared": prepared})
    # (before the "other" list below: a PLE file that is shard N of a split set is part of that set, not a stray companion)
    generic = _generic_sets(rows, reg, write_to, used, setup) if not builds else []
    builds += generic
    for r in rows:
        if r["path"] in used:
            continue
        if r["role"] in ("ple", "mtp", "mmproj", "vision", "loop"):
            r["note"] = r["note"] or f"A {ROLE_WORDS.get(r['role'], r['role'])} file, not a model."
        result["other"].append(r["path"])
    if not builds:
        guess = _unpinned_models(rows, result["problems"], picked_file=raw if raw.is_file() else None)
        builds += guess
        if guess:
            guess_used = {f["path"] for b in guess for f in b.get("files") or ()}
            result["other"] = [p for p in result["other"] if p not in guess_used]
    result["files"] = rows
    result["builds"] = builds
    if not builds:
        models_here = [r for r in rows if r["role"] == "model"]
        if models_here:
            result["problems"].append("Strata does not know this model, or its files are a different build than any Strata publishes. Check the file's source.")
        else:
            result["problems"].append("These are companion files (per-layer embeddings (PLE), draft layer or picture reader), not a model. Add the model file to the folder.")
    for b in builds:
        for f in b["files"]:
            if f["verified"] == "mismatch":
                result["problems"].append(f"{f['name']}: not the published file. Your file is not changed.")
    result["use"] = _use(builds, folder)
    return result


def _generic_catalog_choice(setup, members: list[dict], count: int) -> tuple[str, str] | None:
    """Resolve repository pins to the catalog choice accepted by the installer."""
    first = members[0]
    choose = getattr(setup, "gguf_choice", None)
    choice = choose(first["pinned_name"]) if choose and first.get("pinned_name") else None
    if not choice:
        return None
    family, model = choice
    cfg = setup.FAMILIES[family]
    repo = _repo_of(setup.model_hf(cfg, model))
    if count != setup.model_shards(cfg, model):
        return None
    if all(r["family"] == repo and r["pinned_name"] == setup.model_file(cfg, model, int(SHARD.match(r["name"])["no"]))
           for r in members):
        return choice
    return None


def _generic_sets(rows: list[dict], reg: Registry, write_to: Path, used: set, setup) -> list[dict]:
    """Split GGUF sets Strata pins file by file (Flash-Next and the like): the set is the shards that share a base name; a shard that is not here is
    listed with its pinned size when setup pins it."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        m = SHARD.match(r["name"])
        if m and r["role"] == "model":
            groups.setdefault(f"{m.group('base')}|{int(m.group('count'))}", []).append(r)
    # A shard of a split set can hold only the per-layer table (Flash-Next, Qwen4: shard 2), so its role by content is "ple". Its name and its own header
    # (split.count, split.no counted from 0) say it is shard N of this set; it then counts as that shard. A PLE file alone never makes a set.
    for r in rows:
        m = SHARD.match(r["name"])
        if not m or r["role"] != "ple":
            continue
        count, no = int(m.group("count")), int(m.group("no"))
        key = f"{m.group('base')}|{count}"
        split = r.get("split") or {}
        if key in groups and split.get("count") == count and split.get("no") == no - 1:
            groups[key].append(r)
    out = []
    for key, members in groups.items():
        base, count = key.split("|")
        count = int(count)
        members.sort(key=lambda r: int(SHARD.match(r["name"]).group("no")))
        have_no = {int(SHARD.match(r["name"]).group("no")) for r in members}
        first = members[0]
        family, model = first.get("family") or "", first.get("build") or base
        if "/" in family:
            family, model = _generic_catalog_choice(setup, members, count) or ("", model)
        mismatch = any(r["verified"] == "mismatch" for r in members)
        pins = {p["name"].lower(): p for p in reg.generic}
        missing = []
        for i in range(1, count + 1):
            if i in have_no:
                continue
            name = f"{base}-{i:05d}-of-{count:05d}.gguf"
            pin = None if mismatch else pins.get(name.lower())
            missing.append({"name": name, "bytes": pin["size"] if pin else None, "role": "model", "optional": False,
                            "source": pin["source"] if pin else "", "to": str(write_to / name), "key": f"generic|{name}"})
        # A non-catalog set uses Control's own-files import plan instead of Start (#8363).
        own_set = mismatch or not family or any(r["role"] == "ple" for r in members)
        build = {"family": family, "model": model, "title": base, "state": "complete" if not missing else "partial",
                 "can_start": not missing and not own_set,
                 "files": [{"role": "ple" if r["role"] == "ple" else "model", "name": r["name"], "path": r["path"], "bytes": r["bytes"], "verified": r["verified"]} for r in members],
                 "missing": missing, "optional_missing": [], "download_gb": _gb(sum(m["bytes"] or 0 for m in missing)), "prepared": []}
        if own_set and not missing:
            build["custom"] = True
        out.append(build)
        used.update(r["path"] for r in members)
    return out


def _unpinned_models(rows: list[dict], problems: list[str] | None = None,
                     picked_file: Path | None = None) -> list[dict]:
    """A model file Strata has no pin for (a fine-tune, another maker's quantization, or local Hy4.1 GSQ-RCO
    single-file trunks paired with `ngram.gguf`): the family it has the layout of, when Control's own checker can tell."""
    out = []
    models_here = [r for r in rows if r["role"] == "model" and r["format"] == "gguf"]
    if not models_here:
        return out
    # Local / own-file Hy4.1-Flash GGUF trunks (including GSQ-RCO `2.25.gguf`/`2.75.gguf`/`3.0.gguf`/`3.5.gguf`
    # or any user-supplied `hy_v4_flash` GGUF) paired with a separate Engram GGUF (`ngram.gguf` in BF16, IQ4_NL, etc.)
    # + optional DFly drafter (`dfly-Q8_0.gguf` / `dfly-BF16.gguf`) + Vision (`mmproj-Hy4.1-flash-bf16.gguf`).
    hy4_models = [r for r in models_here if (r.get("arch") or "").lower() == "hy_v4_flash"]
    if picked_file is not None and hy4_models:
        picked_norm = os.path.normcase(str(picked_file))
        hy4_models = [r for r in hy4_models if os.path.normcase(r["path"]) == picked_norm] or hy4_models
    if hy4_models:
        try:
            from strata_control import hy4_gguf, models as _models
            ple_rows = [x for x in rows if x["role"] in ("ple", "shard2")]
            mtp_rows = [x for x in rows if x["role"] == "mtp"]
            mmproj_rows = [x for x in rows if x["role"] in ("mmproj", "vision")]
            valid_engram_row = None
            hy40_rejected_msg = None
            for pr in ple_rows:
                try:
                    hy4_gguf.verify_engram_gguf(pr["path"])
                    valid_engram_row = pr
                    break
                except ValueError as exc:
                    if "Hy4.0" in str(exc):
                        pr["verified"] = "mismatch"
                        pr["note"] = str(exc)
                        hy40_rejected_msg = str(exc)
            if hy40_rejected_msg and problems is not None and hy40_rejected_msg not in problems:
                problems.append(hy40_rejected_msg)
            for r in hy4_models:
                plan = _models.plan_import(r["path"])
                sel = plan.get("candidate_selection")
                if not sel or sel.get("family") != "hy4-flash":
                    if plan.get("issues") and "hy40_engram_rejected" in plan["issues"]:
                        for msg in plan.get("messages") or ():
                            if "Hy4.0" in msg and problems is not None and msg not in problems:
                                problems.append(msg)
                    continue
                files_list = [{"role": "model", "name": r["name"], "path": r["path"], "bytes": r["bytes"], "verified": r["verified"]}]
                if valid_engram_row is not None:
                    files_list.append({"role": "engram", "name": valid_engram_row["name"], "path": valid_engram_row["path"],
                                       "bytes": valid_engram_row["bytes"], "verified": valid_engram_row["verified"]})
                elif sel.get("engram_path"):
                    ep = Path(sel["engram_path"])
                    if ep.is_file():
                        files_list.append({"role": "engram", "name": ep.name, "path": str(ep), "bytes": ep.stat().st_size, "verified": "not_pinned"})
                default_mtp_rows = [m for m in mtp_rows if hy4_gguf.is_default_dfly_candidate(m["path"])]
                if default_mtp_rows:
                    d0 = default_mtp_rows[0]
                    files_list.append({"role": "mtp", "name": d0["name"], "path": d0["path"], "bytes": d0["bytes"], "verified": d0["verified"]})
                if mmproj_rows:
                    v0 = mmproj_rows[0]
                    files_list.append({"role": "mmproj", "name": v0["name"], "path": v0["path"], "bytes": v0["bytes"], "verified": v0["verified"]})
                can_start = not plan.get("issues") and hy40_rejected_msg is None
                out.append({
                    "family": "hy4-flash",
                    "model": sel["model"],
                    "title": f"Tencent Hy4.1-Flash {sel['model']}",
                    "state": "complete" if can_start else "partial",
                    "can_start": can_start,
                    "custom": True,
                    **({"gsq_rco": True} if sel.get("gsq_rco") else {}),
                    "files": files_list,
                    "missing": [],
                    "optional_missing": [],
                    "download_gb": 0.0,
                    "prepared": [],
                })
            if out:
                return out
        except Exception:                                 # noqa: BLE001
            pass
    try:
        from strata_control import models
        plan = models.plan_import(models_here[0]["path"])
        sel = plan.get("candidate_selection")
        if sel and not plan.get("issues"):
            files_list = [{"role": "model", "name": r["name"], "path": r["path"], "bytes": r["bytes"], "verified": "not_pinned"} for r in models_here]
            if sel["family"] == "glimmer":
                for r in rows:
                    if r["role"] in ("mtp", "mmproj", "vision"):
                        files_list.append({"role": r["role"], "name": r["name"], "path": r["path"], "bytes": r["bytes"], "verified": r["verified"]})
            out.append({"family": sel["family"], "model": sel["model"], "title": f"{sel.get('family_title') or sel['family']} {sel['model']}", "state": "complete",
                        "can_start": True, "custom": True,
                        "files": files_list,
                        "missing": [], "optional_missing": [], "download_gb": 0.0, "prepared": []})
    except Exception:                                     # noqa: BLE001
        pass
    if not out:
        # C3 (#9416/#9232/#9817/#11171): recognize custom Qwen4-35B-A3B fine-tunes and single-file 912-tensor bundles
        # (and 911/882-tensor variants) by header validation before copying. Never route qwen35moe (#11492) or
        # 512-expert Flash-Next (#11873) here.
        try:
            from strata_control import gguf_preflight as _gp, qwen4_family as q4
            for r in models_here:
                if (r.get("arch") or "").lower() != "qwen4exp":
                    continue
                geom = _gp.arch_geometry(Path(r["path"]))
                if geom.get("expert_count") == 512 or (geom.get("block_count") is not None and geom["block_count"] >= 48):
                    continue
                hdr = q4.validate_gguf_header_before_copy(Path(r["path"]))
                if not hdr.get("ok"):
                    r["note"] = hdr.get("error") or r.get("note") or ""
                    continue
                single = bool(hdr.get("single_file_bundle"))
                files_list = [{"role": "shard1", "name": r["name"], "path": r["path"], "bytes": r["bytes"], "verified": "not_pinned"}]
                if single:
                    files_list.append({"role": "shard2", "name": r["name"], "path": r["path"], "bytes": r["bytes"], "verified": "not_pinned"})
                else:
                    ple_here = [x for x in rows if x["role"] in ("ple", "shard2")]
                    if ple_here:
                        p0 = ple_here[0]
                        files_list.append({"role": "shard2", "name": p0["name"], "path": p0["path"], "bytes": p0["bytes"], "verified": p0["verified"]})
                has_ple = any(f["role"] == "shard2" for f in files_list)
                out.append({
                    "family": q4.FAMILY, "model": q4.GGUF_BUILD,
                    "title": f"{q4.TITLE} (custom: {Path(r['name']).stem})",
                    "state": "complete" if has_ple else "partial",
                    "can_start": has_ple, "custom": True,
                    "single_file_bundle": single, "tensor_count": hdr.get("tensor_count"),
                    "files": files_list, "missing": [], "optional_missing": [], "download_gb": 0.0, "prepared": [],
                })
                break
        except Exception:                                 # noqa: BLE001
            pass
    return out


def _use(builds: list[dict], folder: Path) -> dict | None:
    """What to hand to the install to use these files where they are: the first build that has everything it needs, else None."""
    for b in builds:
        if b["can_start"]:
            files = {f["role"]: f["path"] for f in b["files"]}
            return {"family": b["family"], "model": b["model"], "gguf_dir": str(folder), "files": files}
    return None
