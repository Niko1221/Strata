"""Write a run config from model files that are already prepared, for graphics cards the installer (setup.py) does not set up.

setup.py's Linux paths know NVIDIA (CUDA) and AMD (HIP); an Intel Arc card goes to a different, container-based setup (`--backend sycl`, docs/INTEL_ARC.md)
that this Terminal does not run. When setup says it cannot set this card up, and the model's files AND its prepared pack are already on disk (a box that was
prepared before, "use model files I already have"), the run config is simple enough to write here: the same arguments setup writes for the GSQ-RCO models,
with the engine named as the component (`component:strata-engine`). Nothing is downloaded, prepared or compiled; if a file is missing the person is told which.

Only the GSQ-RCO families (qwen, swift, coder), Gyro (one GGUF with its n-gram table inside), Unsloth's sets and the models of the signed feed (strata_control/feed_models.py:
a qwen4exp model laid out like Unsloth's sets, or a model of its own shape on that shape's engine component) are adopted this way; images stay off.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

SHARD = re.compile(r"^(?P<stem>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$")
FAMILIES = ("qwen", "swift", "coder", "gyro", "unsloth", "inkling-2-mini", "hy4-flash", "ling-3.2-air", "nemochonk", "qwen4-35b-a3b", "glimmer", "deepseek41", "neutrino-2")      # the catalog offers Gyro-S / Gyro-M on an Arc card too (round 8, N11); Unsloth's sets since round 0214; Inkling-2-Mini & Hy4-Flash local .strata/.gguf/.safetensors since 0.2.20
_INKLING_AUX = re.compile(r"^(?:mmproj|dspark|imatrix|mtp[-_]).*\.gguf$", re.I)
UNSUPPORTED = ("no nvidia gpu found", "no amd gpu", "nvidia gpu", "not supported", "cannot be used")


def setup_cannot_handle_this_card(message: str) -> bool:
    low = (message or "").lower()
    return ("no nvidia gpu found" in low or "no amd gpu strata can use" in low or "nvidia-smi did not answer" in low
            or "no mac model installer" in low)


def intel_driver() -> str:
    """The kernel driver of the first Intel graphics card: "i915" (an A-series Arc) or "xe" (a B-series Arc), "" when it cannot be read."""
    import glob
    import os
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        try:
            if Path(card, "vendor").read_text().strip() != "0x8086":
                continue
            return os.path.basename(os.path.realpath(os.path.join(card, "driver")))
        except OSError:
            continue
    return ""


def find_shards(folder: Path) -> list[Path]:
    """The shards of one GGUF set in `folder` (-00001-of-0000N ... -0000N-of-0000N), sorted; [] if the set is incomplete."""
    found: dict[tuple[str, int], dict[int, Path]] = {}
    for p in sorted(Path(folder).glob("*.gguf")):
        m = SHARD.match(p.name)
        if m:
            found.setdefault((m.group("stem"), int(m.group("n"))), {})[int(m.group("i"))] = p
    for (_stem, n), items in found.items():
        if set(items) == set(range(1, n + 1)):
            return [items[i] for i in range(1, n + 1)]
    return []


def find_single(folder: Path) -> list[Path]:
    """The one model file of a Gyro folder (a single GGUF, not a picture reader); [] when there is none or several."""
    files = [p for p in sorted(Path(folder).glob("*.gguf")) if not p.name.lower().startswith("mmproj")]
    return files if len(files) == 1 else []


def _is_safetensors_dir(target: Path) -> bool:
    """True when `target` is a Hugging Face safetensors model directory (config.json + *.safetensors)."""
    return target.is_dir() and (target / "config.json").is_file() and any(
        p.is_file() and p.name.lower() != "mtp.safetensors" for p in target.glob("*.safetensors")
    )


def _ensure_inkling_tokenizer(native: Path, folder: Path, data_dir: Path, src: Path, tokenizer: Path) -> bool:
    """Ensure `tokenizer/vocab.json` exists by extracting from .strata manifest or companion tokenizer files if needed."""
    if (tokenizer / "vocab.json").is_file():
        return True
    try:
        import sys
        tools = str(Path(src) / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import inkling_tokenizer
        from strata_control import inkling_family
        data_ink = Path(data_dir) / "models" / inkling_family.FAMILY
        tok_json = next((d / inkling_family.TOKENIZER_FILE for d in (folder, data_ink) if (d / inkling_family.TOKENIZER_FILE).is_file()), None)
        tmpl = next((d / inkling_family.CHAT_TEMPLATE_FILE for d in (folder, data_ink) if (d / inkling_family.CHAT_TEMPLATE_FILE).is_file()), None)
        if native.is_file() and native.suffix.lower() == ".strata":
            try:
                manifest = inkling_tokenizer.read_manifest(native)
                inkling_tokenizer.convert_manifest(manifest, tokenizer, tokenizer_json_path=tok_json)
                if (tokenizer / "vocab.json").is_file():
                    return True
            except Exception:                                # noqa: BLE001 - fall back to companion tokenizer files
                pass
        if tok_json is not None and tmpl is not None:
            inkling_tokenizer.convert_files(tok_json, tmpl, tokenizer)
            return (tokenizer / "vocab.json").is_file()
    except Exception:                                        # noqa: BLE001 - caller reports missing tokenizer
        return False
    return False


def model_files(folder: Path, family: str, family_def: dict | None = None) -> list[Path]:
    """The model files plan() runs: Gyro's one file; a GGUF set's shards; Inkling-2-Mini's .gguf/.strata/.safetensors; Hy4-Flash's .strata/.safetensors; Neutrino-2's .weights file (a folder or the file itself); a feed model's shards or single GGUF."""
    if family == "gyro":
        return find_single(folder)
    if family == "inkling-2-mini":
        target = Path(folder)
        if target.is_file() and target.suffix.lower() in (".gguf", ".strata"):
            return [target]
        if _is_safetensors_dir(target):
            return [target]
        shards = find_shards(target)
        if shards:
            return shards
        ggufs = [p for p in sorted(target.glob("*.gguf")) if p.is_file() and not _INKLING_AUX.match(p.name)]
        if len(ggufs) == 1:
            return ggufs
        stratas = [p for p in sorted(target.glob("*.strata"))
                   if p.is_file() and "vision" not in p.name.lower() and "engram" not in p.name.lower()]
        return stratas[:1] if len(stratas) == 1 else []
    if family == "neutrino-2":                                # Neutrino-2: the FV51 local files - one .weights file (a folder or the file itself); the sidecars are not models
        from strata_control import neutrino2_family
        target = Path(folder)
        if target.is_file() and target.suffix.lower() == neutrino2_family.WEIGHTS_SUFFIX:
            return [target]
        found = neutrino2_family.weights_in(target)
        return [found] if found is not None else []
    if family == "nemochonk":                                # NemoChonk-Nano-95B-A7B: one of the packs (the DMTP5 and Vision shards are not models), a community GGUF, or the original safetensors folder
        from strata_control import nemochonk_family
        target = Path(folder)
        if target.is_file() and not nemochonk_family.is_companion_path(target):
            return [target]
        found = nemochonk_family.local_model_in(target)
        return [found] if found is not None else []
    if family == "glimmer":                                  # Meta Muse-Glimmer 1.5 30B: target GGUF (excluding dflash-/mmproj- companions)
        from strata_control import glimmer_family
        target = Path(folder)
        found = glimmer_family.local_model_in(target)
        return [found] if found is not None else []
    if family == "deepseek41":                               # DeepSeek-V4.1-Flash-1214: direct GSQ-RCO GGUF (excluding engram/dspark/mmproj companions)
        from strata_control import dsv41_family
        target = Path(folder)
        found = dsv41_family.local_model_in(target)
        return [found] if found is not None else []
    if family == "ling-3.2-air":                             # Ling-3.2-Air: the one .strata (the Vision shard is not a model)
        target = Path(folder)
        if target.is_file() and target.suffix.lower() == ".strata":
            return [target]
        stratas = [p for p in sorted(target.glob("*.strata")) if p.is_file() and "vision" not in p.name.lower()]
        return stratas[:1] if len(stratas) == 1 else []
    if family == "qwen4-35b-a3b":                            # Qwen4-35B-A3B: the one build's .strata (the sidecar and the Vision shard are not models)
        from strata_control import qwen4_family
        target = Path(folder)
        if target.is_file() and target.suffix.lower() == ".strata":
            return [target]
        stratas = [p for p in sorted(target.glob("*.strata")) if p.is_file() and p.name in qwen4_family.MODEL_FILES.values()]
        return stratas[:1] if len(stratas) == 1 else []
    if family == "hy4-flash":
        target = Path(folder)
        if target.is_file() and target.suffix.lower() == ".strata":
            return [target]
        if _is_safetensors_dir(target):
            return [target]
        stratas = [p for p in sorted(target.glob("*.strata"))
                   if p.is_file() and "vision" not in p.name.lower() and "engram" not in p.name.lower()]
        return stratas[:1] if len(stratas) == 1 else []
    return find_shards(folder) or (find_single(folder) if (family_def or {}).get("feed") else [])


def _is_qwen4_gguf(model) -> bool:
    from strata_control import qwen4_family
    return qwen4_family.is_gguf_build(model)


def _qwen4_metal_plan(folder: Path, build: str, model_name: str, context: int, kv: str | None, log: Path, src: Path, data_dir: Path, ple: str | None, backend: str | None, loop: str | None = None) -> tuple[dict | None, list[str]]:
    """(config, problems) for a .strata tier on a Mac: the files the Mac install made under <models>/qwen4-35b-a3b/metal/<tier>/ (the converted GGUF, the pack, the neutral profile, the MTP runtime when
    there is one), the PLE table beside the .strata, the engine arguments of qwen4_family.metal_engine_args, the environment the recipe wants.  No pictures; Loop only when asked (`loop` "on") and its file is there."""
    from strata_control import qwen4_family
    paths = qwen4_family.metal_paths(folder, build)
    places = [folder, Path(data_dir) / "models" / qwen4_family.FAMILY]
    problems: list[str] = []
    for key, what in (("gguf", "the converted model"), ("profile", "the expert profile")):
        if not paths[key].is_file():
            problems.append(f"{paths[key].name} ({what}) is not in {paths['dir']}: setup makes it from the .strata file")
    if not (paths["pack"] / "native_experts.txt").is_file():
        problems.append(f"the pack {paths['pack']} is not made yet: setup makes it from the converted model")
    tokenizer = paths["pack"] / "tokenizer"
    if not any((tokenizer / n).is_file() for n in ("vocab.json", "tokenizer.json", "tiktoken.model")):
        problems.append(f"the tokenizer {tokenizer} is missing")
    ple_kind = "Q8" if str(ple or "").upper() == "Q8" else "Q4"
    ple_path = next((p for p in (qwen4_family.find_file(qwen4_family.PLE_FILES[k], None, places) for k in ((ple_kind, "Q4") if ple_kind == "Q8" else ("Q4", "Q8"))) if p is not None), None)
    if ple_path is None:
        problems.append(f"the PLE table ({qwen4_family.PLE_FILES['Q4']}) is not beside the model in {folder}")
    if problems:
        return None, problems
    loop_path = qwen4_family.find_file(qwen4_family.LOOP_FILE, paths["gguf"], places) if loop == "on" and qwen4_family.loop_ready(build, "metal") else None
    cfg = {"exe": qwen4_family.exe_reference(build, backend), "args": qwen4_family.metal_engine_args(paths, ple_path, context, False, loop_path, build), "cwd": str(src), "tokenizer": str(tokenizer),
           "model_name": model_name, "arch": qwen4_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080, "drafting": "off", "backend": "metal",
           "env": dict(qwen4_family.METAL_ENV), **qwen4_family.effort_keys(qwen4_family.DEFAULT_EFFORT)}
    if (paths["mtp_rt"] / "dense.bin").is_file() or paths["mtp_gguf"].is_file():                 # the drafter (Auto / On / Off decide at the start; serve adds --mtp <rt>)
        cfg[qwen4_family.MTP_CONFIG_KEY] = str(paths["mtp_rt"])
        cfg[qwen4_family.MTP_MODE_KEY] = qwen4_family.DEFAULT_MTP_MODE
        cfg[qwen4_family.MTP_SPEC_CONFIG_KEY] = int(qwen4_family.METAL_SPEC_ARGS[1])
    if loop_path is not None:
        cfg[qwen4_family.LOOP_CONFIG_KEY] = str(loop_path)
        cfg[qwen4_family.LOOP_DIRECT_CONFIG_KEY] = True                    # the server bypasses the Loop for Effort Off itself (never an engine flag)
    return cfg, []


def plan(*, family: str, model: str, model_dir: Path, data_dir: Path, src: Path, context: int, kv: str | None, model_name: str, family_def: dict,
         log: Path, backend: str | None, vram_gb: float = 0.0, notes: list | None = None, pack_name: str | None = None,
         drafting: str | None = None, platform: str | None = None, ram_gb: float = 0.0, pin_half: bool | None = None, ple: str | None = None, loop: str | None = None) -> tuple[dict | None, list[str]]:
    """(config, problems): the config to write, or None with plain-words problems (what is missing). `pack_name`: the pack folder under
    packs/ (default the model's name in lower case; Gyro's is its tag, gyro-gyro-s)."""
    problems: list[str] = []
    if family == "inkling-2-mini":
        from strata_cli.launch import settings as S
        from strata_control import inkling_family
        shards = model_files(model_dir, family, family_def)
        if not shards:
            target_dir = Path(model_dir)
            if target_dir.is_dir() and model in inkling_family.inkling_fit.BUILDS:
                cand = inkling_family.model_file_in(target_dir, model)          # the current name, else 0.2.22's (SQ-20)
                if cand is not None:
                    shards = [cand]
        if not shards:
            return None, [f"the Inkling-2-Mini .strata, .gguf or safetensors files are not in {model_dir}"]
        native = shards[0]
        is_st = native.is_dir()
        folder = native if is_st else native.parent
        is_gguf = (not is_st) and native.suffix.lower() == ".gguf"
        tag = (pack_name or (inkling_family.TAG + model)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        if not _ensure_inkling_tokenizer(native, folder, Path(data_dir), Path(src), tokenizer):
            problems.append(f"the tokenizer {tokenizer} is missing")
        if problems:
            return None, problems
        args = ["--native", str(native), "--max-context", str(context)]
        eff_kv, clamped = S.safe_inkling_kv(kv, backend)
        if clamped and notes is not None:
            notes.append(f"Inkling-2-Mini on {backend} does not support --kv {kv}; using --kv {eff_kv} instead.")
        if eff_kv:
            args += ["--kv", eff_kv]
        vision = inkling_family.vision_in(folder, Path(data_dir) / "models" / inkling_family.FAMILY)      # the 0.2.23 file, else 0.2.22's
        if vision is not None:
            args += ["--vision", str(vision)]
        elif notes is not None:                              # 0221 APPTUI: the mmproj*.gguf beside an Unsloth GGUF is llama.cpp's projector; strata-inkling reads its own Vision.strata only
            beside = sorted(p.name for p in folder.glob("mmproj*.gguf") if p.is_file()) if is_gguf else []
            notes.append((f"The {beside[0]} beside the model is llama.cpp's picture projector, which Strata's engine does not read. " if beside
                          else "No picture reader was found beside the model. ")
                         + f"Images will not work until {inkling_family.VISION_FILE} (0.64 GB) is in {folder} or in "
                           f"{Path(data_dir) / 'models' / inkling_family.FAMILY}; `strata launch --vision on` downloads it.")
        # DFlash 2 is the only drafter (0.2.23): it needs dflash2.safetensors beside the model, and without it the model runs with no drafter. No DSpark file is passed.
        sidecar = inkling_family.dflash2_sidecar((native / "model") if is_st else native)
        draft_off = str(drafting or "").strip().lower() == "off"
        if sidecar is None and not draft_off and notes is not None:
            notes.append(f"No {inkling_family.DFLASH2_FILE} beside the model: it runs without a drafter. `strata launch` downloads it for a model Strata installed; for your own files put it next to the model.")
        asked = str(drafting or "").strip().lower()
        # 0.2.32: only the person's Off is written as `--draft off`; a missing dflash2.safetensors is decided at each start (serve/inkling_kind.engine_args), so the drafter
        # comes back once the file is there (a later setup, update or the app's Load fetch), instead of a run config that stays off for good
        mode = "off" if draft_off else (
            "auto" if asked == "auto" else inkling_family.DEFAULT_DRAFTER if asked in ("dflash2", "dspark", "on") else inkling_family.default_drafting(backend))
        if mode == "off":
            args += ["--draft", "off"]
        cfg = {"exe": f"component:{inkling_family.COMPONENT}", "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": inkling_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": mode, "parallel": inkling_family.DEFAULT_PARALLEL}
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "neutrino-2":                                # Neutrino-2: the FV51 local files on the strata-inkling engine (the trunk on the card, the experts in RAM or on the SSD); no download, no drafter, no pictures
        from strata_control import neutrino2_family
        files = model_files(model_dir, family, family_def)
        if not files:
            return None, [f"the Neutrino-2 FV51 files are not in {model_dir}: put the .weights file with its -rotations.f16, -codebooks.f32 and -vocab.bf16 sidecars there (docs/NEUTRINO2.md)"]
        native = files[0]
        folder = native.parent
        missing = neutrino2_family.sidecars_missing(native)
        if missing and notes is not None:
            notes.append("beside " + native.name + " these sidecars are missing: " + ", ".join(missing) + " - the engine runs with its defaults for those")
        tag = (pack_name or (neutrino2_family.TAG + model)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        if not (tokenizer / "vocab.json").is_file() and not (tokenizer / "tokenizer.json").is_file():
            if (folder / "tokenizer.json").is_file():
                tokenizer = folder
            elif notes is not None:
                notes.append("no tokenizer.json beside the model: the engine reads the vocabulary from the -vocab.bf16 sidecar; add tokenizer.json and chat_template.jinja for the chat pack")
        args = ["--native", str(native), "--max-context", str(context)]
        cfg = {"exe": f"component:{neutrino2_family.COMPONENT}", "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": neutrino2_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "off", "parallel": 1, "env": {"STRATA_INK_EXPERIMENTAL_FV51": "1"}}
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "hy4-flash":
        from strata_control import hy4_family
        shards = model_files(model_dir, family, family_def)
        if not shards:
            target_dir = Path(model_dir)
            if target_dir.is_dir() and model in hy4_family.hy4_fit.BUILDS:
                cand = target_dir / hy4_family.build_file(model)
                if cand.is_file():
                    shards = [cand]
        if not shards:
            return None, [f"the Hy4-Flash .strata or safetensors files are not in {model_dir}"]
        native = shards[0]
        is_st = native.is_dir()
        folder = native if is_st else native.parent
        tag = (pack_name or (hy4_family.TAG + model)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        engram = next((c for c in (folder / hy4_family.ENGRAM_FILE,
                                   Path(data_dir) / "models" / hy4_family.FAMILY / hy4_family.ENGRAM_FILE)
                       if c.is_file()), None)
        if not is_st and engram is None:
            problems.append(f"the Hy4-Flash Engram file ({hy4_family.ENGRAM_FILE}) is missing in {folder}")
        if not (tokenizer / "vocab.json").is_file() and not (tokenizer / "tokenizer.json").is_file():
            if is_st and (folder / "tokenizer.json").is_file():
                tokenizer = folder
            else:
                problems.append(f"the tokenizer {tokenizer} is missing")
        if problems:
            return None, problems
        args = ["--native", str(native)]
        if engram is not None:
            args += ["--engram", str(engram)]
        args += ["--max-context", str(context), "--session-reuse", "1"]
        vision = next((c for c in (folder / hy4_family.VISION_FILE,
                                   Path(data_dir) / "models" / hy4_family.FAMILY / hy4_family.VISION_FILE)
                       if c.is_file()), None)
        if vision is not None:
            args += ["--vision", str(vision)]
        draft_off = str(drafting or "").strip().lower() == "off"
        cfg = {"exe": f"component:{hy4_family.COMPONENT}", "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": hy4_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "off" if draft_off else hy4_family.DEFAULT_DRAFTER}
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "nemochonk":
        from strata_control import nemochonk_family, nemochonk_fit
        resolved_model = nemochonk_family.resolve_build(model) or model
        shards = model_files(model_dir, family, family_def)
        if not shards:
            cand = Path(model_dir) / nemochonk_family.build_file(resolved_model if resolved_model in nemochonk_family.ALL_BUILDS else nemochonk_family.DEFAULT_BUILD)
            if cand.is_file():
                shards = [cand]
        if not shards:
            return None, [f"the NemoChonk-Nano-95B-A7B model file is not in {model_dir}"]
        native = shards[0]
        if native.suffix.lower() == ".gguf" and not nemochonk_family.is_gsqrco_path(native):
            return None, [nemochonk_family.gguf_unsupported_words(native)]
        tag = (pack_name or (nemochonk_family.TAG + resolved_model)).lower()
        tokenizer = (nemochonk_family.tokenizer_dir_of(native) or nemochonk_family.tokenizer_dir_of(Path(data_dir) / "models" / nemochonk_family.FAMILY / "x")      # beside the pack, else Strata's own copy (setup fetches it there for a pack in the person's folder)
                     or (Path(data_dir) / "packs" / tag / "tokenizer"))
        if nemochonk_family.is_ncx_model_path(native) and not (tokenizer / "tokenizer.json").is_file():
            problems.append(f"the tokenizer {tokenizer} is missing")
        if problems:
            return None, problems
        build = nemochonk_family.build_of_file(native) or (resolved_model if resolved_model in nemochonk_family.ALL_BUILDS else nemochonk_family.DEFAULT_BUILD)
        dm = nemochonk_family.companion_of(native, nemochonk_family.DMTP5_FILE) or nemochonk_family.companion_of(Path(data_dir) / "models" / nemochonk_family.FAMILY / "x", nemochonk_family.DMTP5_FILE)
        vis = nemochonk_family.companion_of(native, nemochonk_family.VISION_FILE) or nemochonk_family.companion_of(Path(data_dir) / "models" / nemochonk_family.FAMILY / "x", nemochonk_family.VISION_FILE)
        gpus = [{"index": 0, "vram_gb": float(vram_gb or 0.0)}] if vram_gb else []
        mac = str(backend or "").lower() == "metal"                           # the Metal engine: --model PACK --ctx N [--spec-pack DMTP5], no pictures; drafting on by default when the shard is there
        word = str(drafting or "").strip().lower()
        pl = nemochonk_fit.launch_plan(build, gpus, float(ram_gb or 64.0), backend="metal" if mac else "cuda", ctx=context, kv=kv if kv in nemochonk_family.KV_FORMATS else nemochonk_family.DEFAULT_KV, vision=vis is not None,
                                       dmtp5=("on" if word in ("on", "mtp") else "off" if (word == "off" or not mac) else None), dmtp5_path=dm, vision_path=vis)
        serve_tok = nemochonk_family.serve_tokenizer_dir(tokenizer, data_dir=data_dir) if (nemochonk_family.is_ncx_model_path(native) and tokenizer.name == nemochonk_family.TOKENIZER_DIR) else tokenizer
        cfg = {"exe": f"component:{nemochonk_family.COMPONENT}", "args": ["--model", str(native), *pl["args"]], "cwd": str(src), "tokenizer": str(serve_tok),
               "model_name": model_name, "arch": nemochonk_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080, "drafting": "off", "family": nemochonk_family.FAMILY}
        if mac:
            vis = None
        if dm is not None and pl["dmtp5"]:
            cfg[nemochonk_family.DMTP5_CONFIG_KEY] = str(dm)
        if vis is not None:
            cfg[nemochonk_family.VISION_CONFIG_KEY] = str(vis)
            cfg[nemochonk_family.VISION_DEVICE_KEY] = pl.get("vision_device") or "cpu"          # a card under 24 GB reads pictures on the processor (owner rule), 24 GB or more on the card
            cfg[nemochonk_family.VISION_RAM_KEY] = pl.get("vision_ram_gib", 0.0)
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "glimmer":
        from strata_control import glimmer_family, glimmer_fit
        shards = model_files(model_dir, family, family_def)
        if not shards:
            return None, [f"no Muse-Glimmer 1.5 GGUF file found in {model_dir}"]
        native = shards[0]
        build = glimmer_family.build_of_file(native) or glimmer_family.resolve_build(model) or glimmer_family.DEFAULT_BUILD
        tag = (pack_name or (glimmer_family.TAG + build)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        dm = glimmer_family.dflash_sidecar(native, data_dir)
        vis = glimmer_family.mmproj_sidecar(native, data_dir)
        is_uma = str(backend or "").lower() == "metal"
        word = str(drafting or "").strip().lower()
        draft_choice = True if word in ("on", "mtp", "dflash2") else False if word == "off" else None
        args = glimmer_fit.launch_plan(
            native, float(vram_gb or 0.0), float(ram_gb or 32.0), build=build, context=context,
            is_uma=is_uma, draft_path=dm, mmproj_path=vis, draft=draft_choice,
            kv=kv if kv in glimmer_family.KV_FORMATS else None, data_dir=data_dir,
        )
        cfg = {"exe": f"component:{glimmer_family.COMPONENT}", "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": glimmer_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "off", "family": glimmer_family.FAMILY, "sampling": dict(glimmer_family.SAMPLING_DEFAULTS)}
        if dm is not None and "--draft" in args:
            cfg[glimmer_family.DRAFT_CONFIG_KEY] = str(dm)
        if vis is not None and "--mmproj" in args:
            cfg[glimmer_family.VISION_CONFIG_KEY] = str(vis)
            cfg[glimmer_family.VISION_DEVICE_KEY] = glimmer_family.vision_device(vram_gb, unified=is_uma)
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "deepseek41":
        from strata_control import dsv41_family, dsv41_fit
        shards = model_files(model_dir, family, family_def)
        if not shards:
            return None, [f"no DeepSeek-V4.1-Flash-1214 GGUF file found in {model_dir}"]
        native = shards[0]
        build = dsv41_family.build_of_file(native) or dsv41_family.resolve_build(model) or dsv41_family.DEFAULT_BUILD
        tag = (pack_name or (dsv41_family.TAG + build)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        eg, _eg_fmt = dsv41_family.engram_sidecar(native, data_dir)
        ds = dsv41_family.dspark_sidecar(native, data_dir)
        vis = dsv41_family.mmproj_sidecar(native, data_dir)
        is_uma = str(backend or "").lower() == "metal"
        word = str(drafting or "").strip().lower()
        dspark_choice = False if word == "off" else True
        args = dsv41_fit.launch_plan(
            native, float(vram_gb or 0.0), float(ram_gb or 64.0), build=build, context=context,
            is_uma=is_uma, engram_path=eg, dspark_path=ds, mmproj_path=vis, dspark=dspark_choice,
            vision=vis is not None, data_dir=data_dir,
        )
        cfg = {"exe": f"component:{dsv41_family.COMPONENT}", "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": dsv41_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "auto" if dspark_choice else "off", "family": dsv41_family.FAMILY, "sampling": dict(dsv41_family.SAMPLING_DEFAULTS)}
        if eg is not None:
            cfg[dsv41_family.ENGRAM_CONFIG_KEY] = str(eg)
        if ds is not None and dspark_choice:
            cfg[dsv41_family.DSPARK_CONFIG_KEY] = str(ds)
        if vis is not None and "--mmproj" in args:
            cfg[dsv41_family.VISION_CONFIG_KEY] = str(vis)
            cfg[dsv41_family.VISION_DEVICE_KEY] = dsv41_family.vision_device(vram_gb, unified=is_uma)
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "ling-3.2-air":
        from strata_control import ling32_family, ling32_fit
        shards = model_files(model_dir, family, family_def)
        if not shards:
            cand = Path(model_dir) / ling32_family.MODEL_FILE
            if cand.is_file():
                shards = [cand]
        if not shards:
            return None, [f"the Ling-3.2-Air .strata file is not in {model_dir}"]
        native = shards[0]
        tag = (pack_name or (ling32_family.TAG + model)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        if not (tokenizer / "vocab.json").is_file() and not (tokenizer / "tokenizer.json").is_file():
            problems.append(f"the tokenizer {tokenizer} is missing")
        if problems:
            return None, problems
        chunk = ling32_fit.chunk_for(vram_gb or None, backend=backend)
        if ram_gb and vram_gb and backend in (None, "cuda"):         # NVIDIA: the plan decides the chunk like setup does (Windows, 8 GB class, tier C: 256)
            import sys as _sys
            try:
                got = ling32_fit.plan(float(vram_gb), float(ram_gb), ctx=context, backend=backend, card_gib=float(vram_gb), pin_half=(_sys.platform == "win32") if pin_half is None else pin_half)
                chunk = int(got["chunk"])
            except Exception:                                    # noqa: BLE001 - no plan, the card class's chunk
                pass
        flags = ling32_family.ENGINE_FLAGS.get(backend or "cuda", ling32_family.ENGINE_FLAGS["cuda"]) if backend in ("hip", "metal", "sycl") else ling32_family.ENGINE_FLAGS["cuda"]       # the tuned set of the backend (Intel and Metal: none; HIP: --graph)
        args = ["--model", str(native), "--ctx", str(context), "--chunk", str(chunk), *flags]
        cfg = {"exe": f"component:{ling32_family.COMPONENT}", "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": ling32_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "off", "thinking": ling32_family.DEFAULT_THINKING}
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "qwen4-35b-a3b" and _is_qwen4_gguf(model):      # the GGUF builds (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS): Unsloth's file, prepared by setup (the trunk view next to the shards, then the MTP rt folder)
        from strata_control import qwen4_family
        folder = Path(model_dir)
        trunk = folder / qwen4_family.gguf_trunk_view(model)
        shard2 = qwen4_family.gguf_ple_file(model, folder)      # any pinned table of this build that is in the folder, then a header-checked one
        bf16_role = qwen4_family.gguf_ple_role(model, "bf16")
        ple_word = None
        if shard2 is not None and bf16_role != "shard2" and shard2.name == qwen4_family.gguf_files(model)[bf16_role][0]:
            ple_word = "bf16"      # the full-precision table the person chose (a kquants build, GSQ-RCO-IQ3_S): it is the PLE table here
        tag = (pack_name or (qwen4_family.TAG + model)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        if not trunk.is_file():
            problems.append(f"{qwen4_family.gguf_trunk_view(model)} (the prepared view of the model) is not in {folder}: setup writes it from the two Unsloth files")
        if shard2 is None or not shard2.is_file():
            wanted = ", ".join(name for name, _s, _h in qwen4_family.gguf_ple_files_of(model)) or "the n-gram table"
            problems.append(f"{wanted} (it holds the PLE table) is not in {folder}")
        if not any((tokenizer / n).is_file() for n in ("vocab.json", "tokenizer.json", "tiktoken.model")):
            problems.append(f"the tokenizer {tokenizer} is missing")
        if problems:
            return None, problems
        places = [folder, Path(data_dir) / "models" / qwen4_family.FAMILY]
        mmproj = next((p for p in (d / qwen4_family.GGUF_FILES["mmproj"][0] for d in places) if p.is_file()), None)
        mtp_rt = next((p for p in (d / qwen4_family.gguf_mtp_rt_name(model) for d in places) if p.exists()), None)
        pack = Path(data_dir) / 'packs' / tag
        profile = folder / qwen4_family.GGUF_PROFILE_FILE
        try:
            qwen4_family.ensure_gguf_profile(profile, backend=backend)
        except OSError:
            if not profile.is_file():
                profile = None
        # pictures need the strata-vision program of the engine package, which only setup places in the config (its "vision" section): a re-adopted config starts without them
        args = qwen4_family.gguf_engine_args(trunk, shard2, pack=pack if pack.is_dir() else None, profile=profile, mtp_rt=None, vision=None, ctx=context, kv=kv, backend=backend, vram_gb=vram_gb or None, ram_gb=ram_gb or None)
        cfg = {"exe": qwen4_family.exe_reference(model), "args": args, "cwd": str(src), "tokenizer": str(tokenizer),
               "model_name": model_name, "arch": qwen4_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "off", **qwen4_family.effort_keys(qwen4_family.DEFAULT_EFFORT)}
        if qwen4_family.gguf_run_env(model):                 # a GSQ-RCO build's own env (STRATA_SPEC_COST=1), as setup writes it; nothing for an Unsloth build
            cfg["env"] = qwen4_family.gguf_run_env(model)
        if qwen4_family.gguf_ple_options(model):
            cfg[qwen4_family.PLE_CHOICE_KEY] = ple_word or "default"
        if mtp_rt is not None:                               # the sidecar's rt folder is a config key like the other builds' (serve adds `--mtp <rt> --spec 4` at the start)
            cfg[qwen4_family.MTP_CONFIG_KEY] = str(mtp_rt)
            cfg[qwen4_family.MTP_MODE_KEY] = qwen4_family.DEFAULT_MTP_MODE
        loop_path = qwen4_family.find_file(qwen4_family.LOOP_FILE, trunk, places) if loop == "on" and qwen4_family.loop_ready(model, backend) else None
        if loop_path is not None:
            cfg[qwen4_family.LOOP_CONFIG_KEY] = str(loop_path)
            cfg[qwen4_family.LOOP_DIRECT_CONFIG_KEY] = True                    # the server bypasses the Loop for Effort Off itself (never an engine flag)
        if backend:
            cfg["backend"] = backend
        return cfg, []
    if family == "qwen4-35b-a3b":
        from strata_control import qwen4_family, qwen4_fit
        shards = model_files(model_dir, family, family_def)
        if not shards:
            cand = Path(model_dir) / qwen4_family.MODEL_FILES.get(model, "")
            if model in qwen4_family.MODEL_FILES and cand.is_file():
                shards = [cand]
        if not shards:
            return None, [f"the Qwen4-35B-A3B .strata file ({qwen4_family.MODEL_FILES.get(model, 'Qwen4-35B-A3B-<build>.strata')}) is not in {model_dir}"]
        native = shards[0]
        build = qwen4_family.build_of_file(native) or (model if model in qwen4_family.MODEL_FILES else qwen4_family.DEFAULT_BUILD)
        folder = native.parent
        if qwen4_family.uses_metal_converter(build, backend):          # a .strata tier on a Mac: the converted GGUF, the pack and the neutral profile setup made beside the files (strata_control/qwen4_family.py METAL_*)
            return _qwen4_metal_plan(folder, build, model_name, context, kv, log, src, data_dir, ple, backend, loop)
        tag = (pack_name or (qwen4_family.TAG + build)).lower()
        tokenizer = Path(data_dir) / "packs" / tag / "tokenizer"
        if not any((tokenizer / n).is_file() for n in ("vocab.json", "tokenizer.json", "tiktoken.model")):
            problems.append(f"the tokenizer {tokenizer} is missing")
        places = [folder, Path(data_dir) / "models" / qwen4_family.FAMILY]
        ple_kind = "Q8" if str(ple or "").upper() == "Q8" else "Q4"
        ple_path = next((p for p in (qwen4_family.find_file(qwen4_family.PLE_FILES[k], native, places) for k in ((ple_kind, "Q4") if ple_kind == "Q8" else ("Q4", "Q8"))) if p is not None), None)
        if ple_path is None:
            problems.append(f"the PLE table ({qwen4_family.PLE_FILES['Q4']}) is not beside the model in {folder}")
        if problems:
            return None, problems
        vision_path = qwen4_family.find_file(qwen4_family.VISION_FILE, native, places)
        loop_path = qwen4_family.find_file(qwen4_family.LOOP_FILE, native, places) if loop == "on" and qwen4_family.loop_ready(build, backend) else None          # Loop is off unless asked: its file is only looked for when it is on
        if loop == "on" and qwen4_family.loop_ready(build, backend) and loop_path is None and notes is not None:
            notes.append(f"No {qwen4_family.LOOP_FILE} beside the model: it starts without Loop. `strata launch --loop on` downloads it for a model Strata installed.")
        args = qwen4_family.engine_args(native, ple=ple_path, vision=vision_path, ctx=context, kv=kv, backend=backend)             # the sidecar and the Loop file are config keys (serve makes their flags at the start)
        cfg = {"exe": qwen4_family.q4lite_exe_reference(), "args": args, "cwd": str(src), "tokenizer": str(tokenizer),          # the file is a .strata tier: the config is written in the q4-lite shape on every backend, and on NVIDIA / AMD / Intel the move to the main engine converts it right after (runner.move_adopted_tier; one engine, owner 2026-12-14, AMD 2026-12-16)
               "model_name": model_name, "arch": qwen4_family.ARCH, "log": str(log), "lib_dirs": [], "port": 8080,
               "drafting": "off", **qwen4_family.effort_keys(qwen4_family.DEFAULT_EFFORT)}
        mtp_path = qwen4_family.find_mtp(native, places) if qwen4_family.mtp_ready(build) else None      # (a .strata build: the engine takes no MTP yet, so no key)
        if mtp_path is not None:                             # the sidecar is a config key (serve makes the engine flags from it at the start, so Auto / On / Off decide)
            cfg[qwen4_family.MTP_CONFIG_KEY] = str(mtp_path)
            cfg[qwen4_family.MTP_MODE_KEY] = qwen4_family.DEFAULT_MTP_MODE
        if loop_path is not None:
            cfg[qwen4_family.LOOP_CONFIG_KEY] = str(loop_path)
            cfg[qwen4_family.LOOP_DIRECT_CONFIG_KEY] = True                    # the server bypasses the Loop for Effort Off itself (never an engine flag)
        if backend:
            cfg["backend"] = backend
        return cfg, []
    feed = bool((family_def or {}).get("feed"))     # a model of the signed feed (Qwen4 day): the Unsloth layout, its own shape's engine when it has one
    if family not in FAMILIES and not feed:
        # no full stop: the caller joins the problems with "; " and ends the sentence (a "gyro.." came out of the old text, round 8, N11)
        return None, [f"Strata can write the settings itself only for the Qwen3.8-Flash-Next, Swift, Coder, Gyro, Inkling-2-Mini and Hy4-Flash files, not for {family}"]
    shards = model_files(model_dir, family, family_def)
    if not shards:
        problems.append(f"the model file is not in {model_dir}" if family == "gyro" else
                        f"the model files are not all in {model_dir} (every -0000N-of-0000N.gguf shard is needed)")
    pack = Path(data_dir) / "packs" / (pack_name or model.lower())
    if not (pack / "experts.bin").exists() and not (pack / "index.txt").exists():
        problems.append(f"the prepared pack {pack} is missing (this installer cannot prepare it for this graphics card)")
    tokenizer = pack / "tokenizer"
    if not tokenizer.exists():
        problems.append(f"the tokenizer {tokenizer} is missing")
    profile = src / "data" / (family_def.get("profile") or "expert-profile.bin")
    if not profile.exists():
        problems.append(f"the expert profile {profile} is missing")
    if problems:
        return None, problems
    if feed:
        # a model of another shape than the shipped profile's (48 x 512) gets a neutral profile in its pack folder, as setup.py does for it (the owner's line)
        tools = str(Path(src) / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        from gguf_reader import GGUFFile
        from strata_control.setup_config import neutral_profile_if_other_shape
        profile = neutral_profile_if_other_shape(profile, shards[0], pack, GGUFFile, (lambda line: notes.append(line.strip())) if notes is not None else (lambda line: None))
    mtp = Path(data_dir) / "mtp" / "rt"
    args = ["--pack", str(pack), "--native", str(shards[0])]
    if family != "unsloth" and not feed and (len(shards) > 1 or family == "gyro"):            # Gyro's one file holds the n-gram table too
        # Swift's n-gram table is in shard 1 (with layers 0-12), as setup.py finds it by tensor name; the last shard made the
        # engine stop with "per_layer_token_embd.weight is not in ...". The other two-file sets keep it in shard 2.
        args += ["--ple-gguf", str(shards[0] if family == "swift" else shards[-1])]      # (Unsloth's 3-6 shards: the engine finds the n-gram table by its tensor name, as setup.py writes the config; it is shard 2, 3 or the last one by set)
    if backend == "metal":
        # a Mac: the Metal defaults metal/setup_mac.py writes for a model that streams from the SSD (one token per step, no draft layer, the GGUF mapped in place)
        args += ["--expert-profile", str(profile), "--expert-cache", "64", "--prefill", "auto", "--spec", "2", "--suffix-draft", "0",
                 "--max-context", str(context), "--mmap-experts"]
    else:
        win_sycl = backend == "sycl" and str(platform or sys.platform).startswith("win")
        if win_sycl:
            # Windows Intel (QFN-B70's tested flags, literally): --prefill 4096 (auto was not tested on the B70), --spec 2 written here (the sysfs rule of strata_control/intel_spec.py cannot fire on
            # Windows), no --spec-min-p (no draft head to filter, no data), no --mtp, the Coder pack its own profile and every other pack the SYCL one (the shared expert-profile.bin was not used)
            prof = profile if family_def.get("profile") else Path(src) / "data" / "expert-profile-sycl.bin"
            if not prof.exists():
                return None, [f"the expert profile {prof} is missing"]
            from strata_control import intel_app
            args += ["--expert-profile", str(prof), "--expert-cache", "auto", "--prefill", "4096", "--spec", "2"]
            from strata_control import drafting as _drafting
            if not intel_app.QWEN_SYCL_WINDOWS_PACKS.get(str(model), True) and (_drafting.INTEL_PLAIN_BY_DEFAULT or _drafting.normalize(drafting) == "off"):
                args += ["--suffix-draft", "0"]       # IQ2_XS / IQ3_S: plain decode (a 2-token window with the suffix drafter off; the engine needs T >= 2 for a native pack), when it is the default or Off was chosen
        else:
            args += ["--expert-profile", str(profile), "--expert-cache", "auto", "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5"]
        if mtp.exists() and not feed and not win_sycl:                    # the Flash-Next draft layer is not a feed model's own (a feed entry carries no MTP head yet)
            args += ["--mtp", str(mtp)]
        args += ["--max-context", str(context), "--kv", kv or ("int8" if context > 8192 else "fp16")]
        if backend == "sycl":
            # an Intel Arc, as sycl/setup_intel.py writes it: an A-series card on i915 loads the experts into a RAM arena and the CPU computes the misses
            # (--ple-io ram); every other Arc (xe: the B70) streams the experts from the GGUF into VRAM (--stream-experts); both keep a VRAM reserve
            reserve = "1024" if context <= 32768 else "2048"
            if vram_gb:                                  # 0.2.2: a card a few hundred MiB short gets a smaller context / reserve (vram_fit)
                from strata_control import vram_fit
                fr = vram_fit.plan(model, vram_gb, context, kv or "int8", int(reserve), "auto", "intel", title=model, ctx_fixed=True)   # the context was settled by max_context or the person
                if fr.changed:
                    args[args.index("--max-context") + 1] = str(fr.ctx)
                    reserve = str(fr.reserve_mib)
                    if fr.prefill:
                        args[args.index("--prefill") + 1] = fr.prefill
                    if notes is not None:
                        notes.append(fr.line)
            if intel_driver() == "i915":
                args += ["--ple-io", "ram", "--vram-reserve-mib", reserve]
            elif os.environ.get("STRATA_INTEL_RESIDENT_ARENA") == "1":
                args += ["--vram-reserve-mib", reserve]
            else:
                args += ["--stream-experts", "--vram-reserve-mib", reserve]
    exe = "component:strata-engine"
    if feed and family_def.get("shape"):
        from strata_control import shape_engine
        exe = shape_engine.reference(family_def["shape"])          # the engine of the model's shape (strata_control/shape_engine.py), installed beside the Strata engine
    cfg = {"exe": exe, "args": args, "cwd": str(src), "tokenizer": str(tokenizer), "model_name": model_name,
           "log": str(log), "lib_dirs": [], "port": 8080}
    if backend == "metal":
        cfg["env"] = {"STRATA_METAL_STREAM": "1"}
    if feed and family_def.get("shape") and family_def.get("title"):
        cfg["shape_title"] = family_def["title"]                  # the engine's refusal at a start names the model (as setup.py writes it)
    if feed and family_def.get("drafter") == "none":
        cfg["mtp"] = False                                         # the feed says this model has no draft layer: no drafter at any start (as setup_config writes it)
        cfg["drafting"] = "off"
    if backend:
        cfg["backend"] = backend
    return cfg, []


def write(path: Path, cfg: dict) -> None:
    # Adopting the same model again rebuilds its engine settings, but its MCP servers and limits are user settings.
    try:
        old = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, ValueError):
        old = None
    if isinstance(old, dict):
        saved_mcp = {key: old[key] for key in ("mcp_servers", "mcpServers", "mcp") if key in old}
        cfg = {**saved_mcp, **cfg}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
