"""What a model still needs on this computer, in plain words: the one place the Folder step, the download question and the final summary ask.

A model that is already installed is "already downloaded". What can still be missing are helper files, each with its own size: the
draft layer (MTP, makes answers faster) and the picture reader. Only when the weights themselves are gone does it say the model
is downloaded again. Nothing here reads more than a run config and file existence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from strata_control import discovery
from strata_control.discovery import MMPROJ_GB, MTP_FETCH_GB


@dataclass
class Part:
    kind: str                        # weights | mtp | mmproj
    label: str                       # "the draft layer"
    gb: float


@dataclass
class ModelState:
    installed: bool = False          # a run config for this model exists and names files that are there
    own_files: bool = False          # the person's own model files
    total_gb: float = 0.0            # the whole model (the catalog's figure)
    parts: list[Part] = field(default_factory=list)       # what is missing and would be downloaded
    folder: Path | None = None       # where the model lives now (its data folder), None when not installed
    on_disk_gb: float = 0.0          # weights already in the model's folder (a partial download)
    notes: list[str] = field(default_factory=list)
    update: dict | None = None       # Qwen4-35B-A3B Compact / Balanced still the v2 file: qwen4_family.tier_update (the v3 file is offered; v2 stays valid and runs)

    @property
    def remaining_gb(self) -> float:
        return sum(p.gb for p in self.parts)

    @property
    def only_helpers(self) -> bool:
        return bool(self.parts) and all(p.kind != "weights" for p in self.parts)

    def _names(self) -> str:
        names = [f"{p.label} ({p.gb:.1f} GB)" for p in self.parts]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def headline(self) -> str:
        """One plain sentence for the size line of the Folder step."""
        if self.own_files:
            if not self.parts:
                return "Your model files are used where they are. The model itself needs no download."
            return f"Your model files are used where they are. Strata still needs to fetch {self._names()}."
        if self.installed and not self.parts:
            return f"Already downloaded ({self.total_gb:.0f} GB on this computer). The model needs nothing more."
        if self.installed and self.only_helpers:
            first = self.parts[0]
            if len(self.parts) == 1:
                return f"The model is already downloaded ({self.total_gb:.0f} GB). Only {first.label} is missing ({first.gb:.1f} GB)."
            return f"The model is already downloaded ({self.total_gb:.0f} GB). Only {self._names()} are missing."
        if self.installed:
            return (f"The model's files are no longer all on this computer. About {self.remaining_gb:.0f} GB would be downloaded "
                    f"({self._names()}).")
        if self.on_disk_gb >= 1:
            return (f"{self.on_disk_gb:.0f} GB of the model is already in the folder. About {self.remaining_gb:.0f} GB left to download "
                    f"(the whole model is {self.total_gb:.0f} GB).")
        return f"Not downloaded yet: about {self.remaining_gb:.0f} GB to download."

    def question(self) -> tuple[str, str]:
        """(title, text) for the "Download?" pop-up before a start that needs a download."""
        gb = self.remaining_gb
        if self.only_helpers:
            return (f"Download {self._names()}?",
                    "The model itself is already on this computer and is not downloaded again. Strata needs this extra file to start "
                    "with the choices you made; an interrupted download continues where it stopped.")
        return (f"Download about {gb:.0f} GB?",
                f"This model is not on this computer yet. Strata will download about {gb:.0f} GB now; "
                "an interrupted download continues where it stopped.")


#: The families whose setup also fetches the draft layer and the picture reader after the model (setup.py steps 5 and 6). NVFP4 packs bring
#: theirs inside the download, Qwen3.6 has its own engine path.
HELPER_FAMILIES = ("qwen", "swift", "coder", "unsloth", "gyro")


def resolved_drafting(drafting: str | None, family: str | None, *, model_name: str | None = None, args: list | None = None,
                      vram_mib: float | None = None, engine_backend: str | None = None) -> str:
    """The drafter a choice means for this family on this computer: ``dflash2`` | ``mtp`` | ``off`` (strata_control/drafting.py: Auto is DFlash2 where the engine
    has it). ``model_name`` / ``args`` / ``vram_mib``: the model's set and the card signals the start's decision reads (runner.auto_signals; the 12 GB card with
    IQ3_S is the MTP). Never raises; an unknown computer is the MTP."""
    try:
        from strata_control import drafting as _d
        backend, archs = _d.hardware_for(engine_backend)   # #5109: the config's card family (runner.auto_signals), else detect_hardware()
        return _d.choice_of(drafting, family=family, backend=backend, archs=archs, model_name=model_name, args=args, vram_mib=vram_mib)
    except Exception:                                        # noqa: BLE001
        return "mtp"


def drafting_for_family(choice: str | None, family: str | None) -> str | None:
    """The Drafting choice to keep when the model changes to `family`: DFlash2/MTP/Off belong to Qwen3.8-Flash-Next (qwen, gyro, unsloth);
    native .strata models (Inkling-2-Mini, Hy4-Flash) keep 'off' or 'auto'; any other model (Coder, Swift, NVFP4) goes back to Auto (None)."""
    if family in ("inkling-2-mini", "hy4-flash", "ling-3.2-air", "nemochonk", "qwen4-35b-a3b", "glimmer"):
        return choice if choice in ("auto", "off") else None
    from strata_control import drafting as _d
    return choice if (not family or family in _d.SUPPORTED_FAMILIES + _d.NAMED_ONLY_FAMILIES) else None


def drafting_to_save(key: str, saved: object) -> str | None:
    """What the Drafting step writes into the launch settings for the row the person chose. Auto stays "nobody chose" (None: a saved preset writes nothing), except when the
    model's own settings file already holds another choice (the app's Models screen writes its Drafting choice there and a launch starts from that file): then Auto is
    written as "auto", so it overrides the older choice instead of silently running it."""
    if key != "auto":
        return key
    from strata_control import drafting as _d
    return "auto" if saved is not None and _d.normalize(saved) != "auto" else None


def layer_off_without_choice(base: dict | None) -> bool:
    """The model's installed config has its draft layer off ("mtp": false: setup's --mtp off from a Drafting Off launch, or the app's Draft layer switch) and holds
    no Drafting choice: the engine starts without a drafter, so the Drafting step shows Off; a drafter picked there is saved (runner.layer_back)."""
    return isinstance(base, dict) and base.get("drafting") is None and base.get("mtp") is False


def mtp_choice(mtp: str | None, drafting: str | None = None) -> str | None:
    """The draft-layer choice for what to fetch: off when the person said --mtp off, or the drafter is off or DFlash2 (``drafting`` is the resolved drafter,
    resolved_drafting(); nothing then uses the layer, so a new install does not download it), else as chosen."""
    if str(drafting or "").strip().lower() in ("off", "dflash2"):
        return "off"
    return mtp


def mmproj_name(catalog, family: str | None) -> str:
    if family == "hy4-flash":
        from strata_control import hy4_family
        return hy4_family.VISION_FILE
    if family == "inkling-2-mini":
        from strata_control import inkling_family
        return inkling_family.VISION_FILE
    if family == "ling-3.2-air":
        from strata_control import ling32_family
        return ling32_family.VISION_FILE
    if family == "qwen4-35b-a3b":
        from strata_control import qwen4_family
        return qwen4_family.VISION_FILE
    if family == "nemochonk":
        from strata_control import nemochonk_family
        return nemochonk_family.VISION_FILE
    if family == "glimmer":
        from strata_control import glimmer_family
        return glimmer_family.VISION_FILE
    try:
        _m, families, _c, _s = catalog.tables()
        name = (families.get(family or "") or {}).get("mmproj")
        if name:
            return str(name)
        mod = catalog.strata.setup_module()
        if mod is not None and getattr(mod, "MMPROJ", None):
            return str(mod.MMPROJ)
    except Exception:                                        # noqa: BLE001
        pass
    return "mmproj-Qwen3.8-Flash-Next-BF16.gguf"


def assess(catalog, family: str | None, model: str | None, *, vision: str = "off", model_path: str | None = None,
           data_dir: str | Path | None = None, config: Path | None = None, desc: dict | None = None, rows: list | None = None,
           mtp: str | None = None, drafting: str | None = None, use_installed: bool = True, custom_id: str | None = None, loop: str | None = None, ple: str | None = None, backend: str | None = None) -> ModelState:
    """The state of `family model` for these choices. `config` / `desc` are the installed run config and its description (looked up when
    not given)."""
    st = ModelState()
    mtp = mtp_choice(mtp, drafting)
    if family == "qwen4-35b-a3b":                            # a .strata build: the engine takes no MTP yet (qwen4_family.mtp_ready), so no sidecar is a part of it
        from strata_control import qwen4_family as _q4
        if model in _q4.BUILDS and not _q4.mtp_ready(model, backend):
            mtp = "off"
    pool = (rows if rows is not None else catalog.rows()) if (family and model) else []
    row = (next((r for r in pool if custom_id and getattr(r, "custom", False) and r.id == custom_id), None)
           or next((r for r in pool if r.family == family and r.model == model and not getattr(r, "custom", False)), None))
    st.total_gb = float(row.download_gb) if row else 0.0
    wants_pictures = vision not in ("off", "no") and (row is None or row.images)
    data = Path(data_dir) if data_dir else None
    if model_path:
        st.own_files = True
        if family in ("hy4-flash", "inkling-2-mini", "ling-3.2-air", "nemochonk", "qwen4-35b-a3b", "glimmer"):
            from strata_control import glimmer_family, hy4_family, inkling_family, ling32_family, nemochonk_family, qwen4_family
            fam_mod = inkling_family if family == "inkling-2-mini" else ling32_family if family == "ling-3.2-air" else nemochonk_family if family == "nemochonk" else qwen4_family if family == "qwen4-35b-a3b" else glimmer_family if family == "glimmer" else hy4_family
            p = Path(model_path)
            own_dir = p if p.is_dir() else p.parent
            if family == "qwen4-35b-a3b" and qwen4_family.is_gguf_build(model) and wants_pictures:
                name, size, _ = qwen4_family.gguf_files(model)["mmproj"]
                cache_folder = qwen4_family.gguf_reader_folder(data or Path(catalog.data_dir()), own_dir, Path(name).name)
                cached = [cache_folder / Path(name).name] if cache_folder else []
                reader, parent = qwen4_family.gguf_local_reader(own_dir, model)
                own_reader = reader is not None
                if parent:
                    st.notes.append("The picture reader beside the model folder will be checked before use; if it differs from the pinned file, Strata will download the reader.")
                cache_reader = any(f.is_file() and f.stat().st_size == size and not f.with_name(f.name + ".part").exists() for f in cached)
                if not (own_reader or cache_reader):
                    if cache_folder is None:
                        st.notes.append("Pictures are off: the data folder is inside your model folder, so the picture reader cannot be downloaded there. Choose another --data-dir or put the reader beside the model files.")
                    else:
                        st.parts.append(Part("mmproj", "the picture reader", round(size / 1e9, 2)))
            elif wants_pictures and not reader_present(catalog, family, [data, *data_places(catalog, data)], own=own_dir):
                vis_bytes = fam_mod.size_of(fam_mod.VISION_FILE) if family == "glimmer" else fam_mod.FILES[fam_mod.VISION_FILE][0]
                st.parts.append(Part("mmproj", "the picture reader", round((vis_bytes or 0) / 1e9, 2)))
            if family == "nemochonk":
                tok = nemochonk_tokenizer_part(own_dir, [data, *data_places(catalog, data)])
                if tok is not None:
                    st.parts.append(tok)
            if family == "qwen4-35b-a3b" and model:
                strata_dirs = [Path(d) / "models" / qwen4_family.FAMILY for d in data_places(catalog, data) if d]
                full = qwen4_ple_part(model, ple, [own_dir, *strata_dirs])
                if full is not None:
                    st.parts.append(full)
                elif qwen4_family.is_gguf_build(model) and qwen4_family.gguf_ple_choice(model, ple) == "default" and not qwen4_family.ple_have_own(model, [own_dir, *strata_dirs])("shard2"):
                    # the standard table missing from the person's folder: setup downloads it into Strata's folder (the same rule as the chosen one)
                    st.parts.append(Part("ple", "the standard word table", round(qwen4_family.gguf_files(model)["shard2"][1] / 1e9, 1)))
            return st
        first = _first_gguf(Path(model_path))
        beside = discovery.prepared_beside(first, data_places(catalog, data)) if first else {}     # the model folder's own layout, then --data-dir and the remembered folder (where setup writes the draft layer)
        st.folder = beside.get("data_dir")
        if beside.get("pack") is not None and beside.get("mtp") is None and mtp != "off":
            st.parts.append(Part("mtp", "the draft layer", MTP_FETCH_GB))
        if wants_pictures and beside.get("pack") is not None and \
                not reader_present(catalog, family, [st.folder, *data_places(catalog, data)], own=first.parent if first else None):
            st.parts.append(Part("mmproj", "the picture reader", MMPROJ_GB))
        return st
    if config is None and family and model and use_installed:          # (False: the installed copy is in another data folder than the one this launch uses)
        config = catalog.installed_config(catalog.tag_of(family, model, custom_id))
    cfg = None
    if config is not None:
        try:
            import json
            cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            cfg = None
    if cfg is not None:
        fp = discovery.footprint(cfg, Path(config))
        st.installed = True
        st.folder = fp.data_dir
        if family == "qwen4-35b-a3b":
            from strata_control import qwen4_update
            st.update = qwen4_update.update_for_config(cfg)             # the v2 Compact / Balanced is a whole install: the v3 update is offered (the mark of the Folder step and the models screen)
        gone = [m for m in fp.missing() if m.kind == "weights"]
        if family == "qwen4-35b-a3b" and model:
            from strata_control import qwen4_family as _q4f
            args = [str(x) for x in (cfg.get("args") or [])]
            in_use = [Path(args[i + 1]).parent for i, x in enumerate(args[:-1]) if x == "--ple-gguf"]          # the table the config starts with
            ple_dirs = [*{w.parent for w in fp.weights}, *in_use, cfg.get("own_gguf_dir")]
            # #10702: if the user switched `--ple` and removed the old PLE table while the newly requested PLE table IS on disk, do not report the whole model as missing.
            if gone and ple and _q4f.is_gguf_build(model):
                old_ple = next((Path(args[i + 1]) for i, x in enumerate(args[:-1]) if x == "--ple-gguf"), None)
                if old_ple is not None and all(m.path == old_ple for m in gone):
                    need_new = qwen4_ple_part(model, ple, ple_dirs, check_default=(str(ple).strip().lower() == "default"))
                    if need_new is None:
                        gone = []
            if not gone:
                switching_default = str(ple or "").strip().lower() == "default" and str(cfg.get(_q4f.PLE_CHOICE_KEY) or "").strip().lower() == "bf16"
                full = qwen4_ple_part(model, ple, ple_dirs, check_default=switching_default)
                if full is not None:
                    st.parts.append(full)
        if gone:
            st.installed = False
            st.parts.append(Part("weights", "the model", max(st.total_gb, 0.0)))
            return st
        v_gb = MMPROJ_GB
        if family == "hy4-flash":
            from strata_control import hy4_family
            v_gb = round(hy4_family.FILES[hy4_family.VISION_FILE][0] / 1e9, 2)
        elif family == "inkling-2-mini":
            from strata_control import inkling_family
            v_gb = round(inkling_family.FILES[inkling_family.VISION_FILE][0] / 1e9, 2)
        elif family == "nemochonk":
            from strata_control import nemochonk_family
            v_gb = round(nemochonk_family.FILES[nemochonk_family.VISION_FILE][0] / 1e9, 2)
        elif family == "glimmer":
            from strata_control import glimmer_family
            v_gb = round((glimmer_family.size_of(glimmer_family.VISION_FILE) or 0) / 1e9, 2)
        for m in fp.missing():
            if m.kind == "mtp" and mtp != "off":
                st.parts.append(Part("mtp", "the draft layer", MTP_FETCH_GB))
            elif m.kind == "mmproj" and wants_pictures:
                st.parts.append(Part("mmproj", "the picture reader", v_gb))
        if family == "qwen4-35b-a3b" and mtp == "on" and _q4.is_main_converted_config(cfg):
            runtime = cfg.get(_q4.MTP_CONFIG_KEY)
            if not runtime or _q4.mtp_files_missing(runtime, main=True):
                model_file = _q4.model_arg(cfg["args"])
                folder = Path(model_file).parent
                sources = [folder.parent.parent] if folder.parent.name == _q4.MAIN_SUBDIR else []
                if not _q4.find_mtp(model_file, sources) and not any(p.kind == "mtp" for p in st.parts):
                    st.parts.append(Part("mtp", "the draft layer", _q4.size_of(_q4.MTP_FILE) / 1e9))
        images = (desc or {}).get("images") if desc is not None else ("cpu" if fp.mmproj else "off")
        if wants_pictures and (images in (None, "off")) and not any(p.kind == "mmproj" for p in st.parts):
            if family in ("hy4-flash", "inkling-2-mini", "ling-3.2-air", "nemochonk", "qwen4-35b-a3b", "glimmer"):
                own_dir = fp.weights[0].parent if fp.weights else None
                if not reader_present(catalog, family, [st.folder, *data_places(catalog, data)], own=own_dir):
                    st.parts.append(Part("mmproj", "the picture reader", v_gb))
            else:
                base = st.folder / "models" if st.folder else data
                have = (base / mmproj_name(catalog, family)) if base else None
                if have is None or not have.exists():
                    st.parts.append(Part("mmproj", "the picture reader", MMPROJ_GB))
        if family == "qwen4-35b-a3b" and loop == "on" and backend and model:
            # The installed config names no Loop adapter, so setup fetches it when this launch runs #10126's check. The plan has to say so
            # (report on #10047): the missing Loop file is a download the plan left out, and the cache check (find_file) counts here too.
            from strata_control import qwen4_family as q4
            if q4.loop_ready(model, backend) and q4.find_file(q4.LOOP_FILE, q4.model_arg(cfg.get("args"))) is None:
                st.parts.append(Part("loop", "the Loop file", round(q4.size_of(q4.LOOP_FILE) / 1e9, 2)))
        return st
    # not installed: whatever of the weights is in the model's folder counts
    if family and model:
        base = data or Path(catalog.data_dir())
        folder = catalog.model_folder(base, family, model)
        if family == "deepseek41":
            from strata_control import dsv41_family
            canon = dsv41_family.resolve_build(model) or model
            want_files = list(dsv41_family.shards_of(canon))
            want_files.append(dsv41_family.ENGRAM_IQ4_FILE)
            if mtp != "off":
                want_files.append(dsv41_family.DSPARK_FILE)
            got_b, miss_b = 0, 0
            for n in want_files:
                expected = dsv41_family.size_of(n) or 0
                p = folder / n
                part = folder / (n + ".part")
                try:
                    if p.is_file():
                        got_b += min(p.stat().st_size, expected) if expected else p.stat().st_size
                        if expected and p.stat().st_size < expected:
                            miss_b += max(0, expected - p.stat().st_size)
                    elif part.is_file():
                        sz = part.stat().st_size
                        got_b += min(sz, expected) if expected else sz
                        miss_b += max(0, expected - sz)
                    else:
                        miss_b += expected
                except OSError:
                    miss_b += expected
            v_size = dsv41_family.size_of(dsv41_family.MMPROJ_FILE) or 0
            v_have = False
            if wants_pictures:
                vp = folder / dsv41_family.MMPROJ_FILE
                vpart = folder / (dsv41_family.MMPROJ_FILE + ".part")
                try:
                    if vp.is_file():
                        v_have = True
                        got_b += min(vp.stat().st_size, v_size) if v_size else vp.stat().st_size
                    elif vpart.is_file():
                        got_b += min(vpart.stat().st_size, v_size)
                except OSError:
                    pass
            st.on_disk_gb = got_b / 1e9
            if miss_b > 0:
                v_rem = 0 if (not wants_pictures or v_have) else max(0, v_size - ((folder / (dsv41_family.MMPROJ_FILE + ".part")).stat().st_size if (folder / (dsv41_family.MMPROJ_FILE + ".part")).is_file() else 0))
                st.parts.append(Part("weights", "the model", round((miss_b + v_rem) / 1e9, 1)))
            elif wants_pictures and not v_have:
                st.parts.append(Part("mmproj", "the picture reader", round(v_size / 1e9, 2)))
            return st
        if family == "glimmer":
            from strata_control import glimmer_family
            canon = glimmer_family.resolve_build(model) or model
            want_files = list(glimmer_family.files_of(canon, vision=False, dflash=mtp != "off"))
            got_b, miss_b = 0, 0
            for n in want_files:
                expected = glimmer_family.size_of(n) or 0
                p = folder / n
                part = folder / (n + ".part")
                try:
                    if p.is_file():
                        got_b += min(p.stat().st_size, expected) if expected else p.stat().st_size
                    elif part.is_file():
                        sz = part.stat().st_size
                        got_b += min(sz, expected) if expected else sz
                        miss_b += max(0, expected - sz)
                    else:
                        miss_b += expected
                except OSError:
                    miss_b += expected
            v_size = glimmer_family.size_of(glimmer_family.MMPROJ_FILE) or 0
            v_have = (folder / glimmer_family.MMPROJ_FILE).is_file()
            if wants_pictures and v_have:
                got_b += v_size
            st.on_disk_gb = got_b / 1e9
            if miss_b > 0:
                st.parts.append(Part("weights", "the model", round((miss_b + (0 if (not wants_pictures or v_have) else v_size)) / 1e9, 1)))
            elif wants_pictures and not v_have:
                st.parts.append(Part("mmproj", "the picture reader", round(v_size / 1e9, 2)))
            return st
        if family in ("hy4-flash", "inkling-2-mini", "ling-3.2-air", "nemochonk", "qwen4-35b-a3b"):
            from strata_control import hy4_family, hy4_gguf, inkling_family, ling32_family, nemochonk_family, qwen4_family
            if family == "hy4-flash" and hy4_gguf.is_build(model):
                canon = hy4_gguf.canonical(model) or model
                shards = hy4_gguf.shard_names(canon)
                have_local = hy4_gguf.local_files(folder, canon)
                got_b, miss_b = 0, 0
                for n in shards:
                    expected = hy4_gguf.size_of(n) or 0
                    if n in have_local:
                        got_b += expected
                    else:
                        part = folder / (n + ".part")
                        try:
                            if part.is_file():
                                got_b += min(part.stat().st_size, expected)
                                miss_b += max(0, expected - part.stat().st_size)
                            else:
                                miss_b += expected
                        except OSError:
                            miss_b += expected
                v_size = hy4_gguf.VISION_BYTES
                v_have = hy4_gguf.VISION_FILE in have_local
                if wants_pictures and v_have:
                    got_b += v_size
                st.on_disk_gb = got_b / 1e9
                if miss_b > 0:
                    st.parts.append(Part("weights", "the model", round(miss_b / 1e9, 1)))
                elif wants_pictures and not v_have and hy4_gguf.companion_sources():
                    st.parts.append(Part("mmproj", "the picture reader", round(v_size / 1e9, 2)))
                return st
            fam_mod = inkling_family if family == "inkling-2-mini" else ling32_family if family == "ling-3.2-air" else nemochonk_family if family == "nemochonk" else qwen4_family if family == "qwen4-35b-a3b" else hy4_family
            if family == "qwen4-35b-a3b" and fam_mod.is_gguf_build(model):      # a GGUF build (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS): Unsloth's file, in two shards (shard 2 holds the PLE table), the MTP gguf, the picture reader
                from strata_control import qwen4_fit
                gfiles = fam_mod.gguf_files(model)
                disk_ple = next((r for r in ("shard2", fam_mod.gguf_ple_role(model, "bf16")) if (folder / gfiles[r][0]).is_file()), "shard2")
                def _q4_role_bytes(role_name: str) -> tuple[int, int]:
                    fname, exp = gfiles[role_name][0].rsplit("/", 1)[-1], int(gfiles[role_name][1])
                    p = folder / fname
                    part = folder / (fname + ".part")
                    try:
                        if p.is_file():
                            return (min(p.stat().st_size, exp), 0)
                        if part.is_file():
                            sz = part.stat().st_size
                            return (min(sz, exp), max(0, exp - sz))
                    except OSError:
                        pass
                    return (0, exp)
                got_q4 = sum(_q4_role_bytes(r)[0] for r in ("shard1", disk_ple))
                st.on_disk_gb = got_q4 / 1e9
                # The shared table's size belongs to that file alone. Setup fetches shard 1 and the selected table.
                roles = ("shard1", "shard2") if fam_mod.gguf_ple_role(model, ple) == "shard2" else ("shard1",)
                missing = sum(_q4_role_bytes(r)[1] for r in roles)
                if missing:
                    st.parts.append(Part("weights", "the model", round(missing / 1e9, 1)))
                full = qwen4_ple_part(model, ple, [folder])
                if full is not None:
                    st.parts.append(full)
                if mtp != "off":
                    if str(backend or "").lower() == "metal":                          # a Mac drafts with Qwen's separate draft layer file (MTP.strata), downloaded unless it is here already
                        if fam_mod.find_file(fam_mod.MTP_FILE, None, [folder, base / "models" / fam_mod.FAMILY]) is None and not (folder / "mtp" / "rt").is_dir():
                            st.parts.append(Part("mtp", "the draft layer", round(fam_mod.size_of(fam_mod.MTP_FILE) / 1e9, 2)))
                    elif qwen4_fit.gguf_mtp_fetch_bytes(model) and not (folder / fam_mod.gguf_mtp_rt_name(model) / "dense.bin").is_file():      # what is downloaded: Qwen's draft-layer
                        st.parts.append(Part("mtp", "the draft layer", round(qwen4_fit.gguf_mtp_fetch_bytes(model) / 1e9, 2)))      # tensors; a build whose draft layer is in its file: nothing
                if wants_pictures and not (folder / fam_mod.GGUF_FILES["mmproj"][0]).is_file():
                    st.parts.append(Part("mmproj", "the picture reader", round(qwen4_fit.GGUF_MMPROJ_BYTES / 1e9, 2)))
                if loop == "on" and fam_mod.loop_ready(model, backend) and not (folder / fam_mod.LOOP_FILE).is_file():
                    st.parts.append(Part("loop", "the Loop file", round(fam_mod.size_of(fam_mod.LOOP_FILE) / 1e9, 2)))
                return st
            weight_names = (fam_mod.files_of(model, False, mtp=mtp != "off", ple=str(ple).upper() if ple else None, loop=loop == "on" and fam_mod.loop_ready(model, backend)) if family == "qwen4-35b-a3b"
                            else fam_mod.files_of(model, False))
            all_f = getattr(fam_mod, "ALL_FILES", None)
            fam_files = all_f if isinstance(all_f, dict) else fam_mod.FILES
            got_weights = 0
            missing_weights = 0
            for n in weight_names:
                expected = fam_files[n][0]
                p = folder / n
                part = folder / (n + ".part")
                try:
                    if p.is_file() and not part.exists() and family == "qwen4-35b-a3b" and fam_mod.generation_of(n, p.stat().st_size) == fam_mod.TIER_V2_NAME:
                        got_weights += p.stat().st_size          # the earlier v2 Compact / Balanced: a whole, valid install (offered the v3 update, never called missing)
                        st.update = fam_mod.tier_update(folder, fam_mod.build_of_file(n))
                    elif p.is_file() and p.stat().st_size == expected and not part.exists():
                        got_weights += expected
                    elif part.is_file():
                        got_weights += min(part.stat().st_size, expected)
                        missing_weights += max(0, expected - part.stat().st_size)
                    else:
                        missing_weights += expected
                except OSError:
                    missing_weights += expected
            v_size = fam_mod.FILES[fam_mod.VISION_FILE][0]
            v_have = False
            if wants_pictures:
                vp = folder / fam_mod.VISION_FILE
                vpart = folder / (fam_mod.VISION_FILE + ".part")
                try:
                    if vp.is_file() and vp.stat().st_size == v_size and not vpart.exists():
                        v_have = True
                        got_weights += v_size
                except OSError:
                    pass
            st.on_disk_gb = got_weights / 1e9
            if missing_weights > 0:
                rem = missing_weights + (0 if (not wants_pictures or v_have) else v_size)
                st.parts.append(Part("weights", "the model", rem / 1e9))
            elif wants_pictures and not v_have:
                st.parts.append(Part("mmproj", "the picture reader", round(v_size / 1e9, 2)))
            return st
        got = 0
        try:
            done_names = {f.name for f in folder.glob("*.gguf") if not f.name.lower().startswith("mmproj")}
            got = sum((folder / n).stat().st_size for n in done_names)
            for p in folder.glob("*.gguf.part"):
                base_name = p.name[:-5]
                if not base_name.lower().startswith("mmproj") and base_name not in done_names:
                    got += p.stat().st_size
        except OSError:
            pass
        st.on_disk_gb = got / 1e9
        st.parts.append(Part("weights", "the model", max(st.total_gb - st.on_disk_gb, 0.0)))
        if family in HELPER_FAMILIES:
            # setup fetches the draft layer and the picture reader after the model, so the question and the disk check count them too
            if mtp != "off" and not _is_file(base / "mtp" / "rt" / "experts.bin"):
                st.parts.append(Part("mtp", "the draft layer", MTP_FETCH_GB))
            if wants_pictures and not reader_present(catalog, family, [base, *data_places(catalog, None)]):     # setup's rule: the pinned name, here or in a folder it reuses
                st.parts.append(Part("mmproj", "the picture reader", MMPROJ_GB))
    return st


def qwen4_ple_part(model, ple, dirs, *, check_default: bool = False) -> "Part | None":
    """The chosen word table (PLE: BF16, or standard when switching back to `default` with `check_default=True`, #10702)
    as a Download item when missing from `dirs` (or their `ngram/` subfolder). None when already present or not needed."""
    from strata_control import qwen4_family
    if not qwen4_family.is_gguf_build(model):
        return None
    choice = qwen4_family.gguf_ple_choice(model, ple)
    if choice == "bf16":
        role, label = qwen4_family.gguf_ple_role(model, "bf16"), "the full-precision word table"
    elif check_default and choice == "default":
        role, label = "shard2", "the standard word table"
    else:
        return None
    name, size = qwen4_family.gguf_files(model)[role][:2]
    name = name.rsplit("/", 1)[-1]
    for d in dirs:
        if not d:
            continue
        for f in (Path(d) / name, Path(d) / "ngram" / name):
            try:
                if f.is_file() and f.stat().st_size == size:
                    return None
            except OSError:
                pass
    return Part("ple", label, round(size / 1e9, 1))


def _is_file(path: Path) -> bool:
    """Path.is_file() that says no, not PermissionError, for a file below a folder this account may not read (0.2.17: it stopped the Save screen's repaint)."""
    try:
        return path.is_file()
    except OSError:
        return False


def data_places(catalog, data: Path | None) -> list[Path]:
    """The data folders besides the model folder's own layout that may already hold the draft layer: the one the launch names (--data-dir), then the one every command agrees on."""
    out: list[Path] = [data] if data else []
    try:
        default = catalog.data_dir()
        if default and not any(os.path.normcase(str(default)) == os.path.normcase(str(d)) for d in out):
            out.append(Path(default))
    except Exception:                                        # noqa: BLE001 - a question asked early is never a reason to stop
        pass
    return out


def mmproj_size(catalog, family: str | None, name: str) -> int | None:
    """The pinned size of the family's picture reader (setup's fam["mmproj_sha256"] or ISTA_FILES), None when setup does not pin one."""
    try:
        _m, families, _c, _s = catalog.tables()
        pin = (families.get(family or "") or {}).get("mmproj_sha256")
        if not pin:
            mod = catalog.strata.setup_module()
            pin = (getattr(mod, "ISTA_FILES", None) or {}).get(name) if mod is not None else None
        return int(pin[0]) if pin else None
    except Exception:                                        # noqa: BLE001
        return None


def nemochonk_tokenizer_part(own_dir: Path | None, data_folders) -> Part | None:
    """The NemoChonk tokenizer folder for a pack in the person's own folder (--model-path): None when tokenizer/ is complete beside the pack or in Strata's own <data>/models/nemochonk (where setup
    fetches it); else the part setup downloads (pinned, ~56 MB).  Live 0.2.35: the plan never listed it and the engine stopped with "the model's tokenizer is missing"."""
    from strata_control import nemochonk_family as nf
    places = ([own_dir / "x"] if own_dir else []) + [Path(d) / "models" / nf.FAMILY / "x" for d in (data_folders or []) if d]
    if any(nf.tokenizer_dir_of(p) is not None for p in places):
        return None
    size = sum(int((nf.TOKENIZER_FILES.get(n) or (0,))[0] or 0) for n in nf.TOKENIZER_NEEDED)
    return Part("tokenizer", "the tokenizer files", round(size / 1e9, 2))


def reader_present(catalog, family: str | None, data_folders, own: Path | None = None) -> bool:
    """Whether setup will find the picture reader without a download - setup's own rule (setup.py step 5 and mmproj_beside), not any
    mmproj*.gguf: the family's pinned file name in a data folder's models/ (the one in use, or a folder setup reuses), or with the person's own
    files in their folder (by name), or in the folder above it or that folder's models/ (by name, at the pinned size). Or, when there is no pinned
    file, a verified Unsloth mmproj-F16.gguf (setup.accepted_alt_reader: the same function the start uses)."""
    if family == "hy4-flash":
        from strata_control import hy4_family
        size = hy4_family.FILES[hy4_family.VISION_FILE][0]
        places = [Path(b) / sub / "hy4-flash" / hy4_family.VISION_FILE for b in data_folders if b for sub in ("models", "Models")]
        if own is not None:
            places.insert(0, Path(own) / hy4_family.VISION_FILE)
        for f in places:
            try:
                if f.is_file() and f.stat().st_size == size and not f.with_name(f.name + ".part").exists():
                    return True
            except OSError:
                pass
        return False
    if family == "inkling-2-mini":                          # 0.2.23's Vision file, or 0.2.22's (the same weights): either one is a reader
        from strata_control import inkling_family
        return any(_reader_present_named(catalog, family, data_folders, own, n) for n in inkling_family.VISION_FILES)
    return _reader_present_named(catalog, family, data_folders, own, mmproj_name(catalog, family))


def _reader_present_named(catalog, family: str | None, data_folders, own: Path | None, name: str) -> bool:
    for base in data_folders:
        if not base:
            continue
        for sub in ("models", "Models"):
            try:
                if (Path(base) / sub / name).is_file():
                    return True
            except OSError:
                pass
    if own is not None:
        own = Path(own)
        try:
            if (own / name).is_file():
                return True
            size = mmproj_size(catalog, family, name)
            for r in (own.parent, own.parent / "models"):
                f = r / name
                if f.is_file() and (size is None or f.stat().st_size == size):
                    return True
        except OSError:
            pass
        try:                                                 # the same file under another name in their folder (0.2.17: setup.own_reader_by_content, by size and SHA-256)
            mod = catalog.strata.setup_module()
            _m, families, _c, _s = catalog.tables()
            pin = (families.get(family or "") or {}).get("mmproj_sha256") or (getattr(mod, "ISTA_FILES", None) or {}).get(name)
            if mod is not None and pin and mod.own_reader_by_content(own, name, pin[0], pin[1], start=False) is not None:
                return True
        except Exception:                                    # noqa: BLE001 - the plan must not fail on this
            pass
    try:                                                     # no pinned file: a verified Unsloth mmproj-F16.gguf the person already has counts, as in setup
        mod = catalog.strata.setup_module()
        alt = (getattr(mod, "ALT_READERS", None) or {}).get(name) if mod is not None else None
        if alt is None:
            return False
        places = [Path(b) / sub / alt[0] for b in data_folders if b for sub in ("models", "Models")]
        if own is not None:
            places += [Path(own) / alt[0], Path(own).parent / alt[0], Path(own).parent / "models" / alt[0]]
        return mod.accepted_alt_reader(name, places, start=False) is not None      # (the plan hashes without writing a mark and says nothing)
    except Exception:                                        # noqa: BLE001 - the plan must not fail on this
        return False


def _first_gguf(path: Path) -> Path | None:
    try:
        if path.is_file():
            return path
        found = sorted(p for p in path.glob("*.gguf") if not p.name.lower().startswith("mmproj"))
        return found[0] if found else None
    except OSError:
        return None
