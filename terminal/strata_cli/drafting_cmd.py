"""``strata drafting plan|fetch``: the DFlash2 drafter file (strata_control/drafting_fetch.py). The app calls it with ``--output jsonl``.

With ``--config`` (a model's run config) and ``--mode`` (the choice, default: the config's own ``drafting``) the command decides what this
model needs: ``needed`` is true only when the choice would use the drafter and its file is not here yet. ``fetch --if-needed`` then downloads
only in that case, so the app can call it before every load without asking twice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from strata_control import acquisition, drafting
from strata_control.discovery import MTP_FETCH_GB


def add_parser(sp) -> None:
    drafting_p = sp.add_parser("drafting", help="the DFlash2 drafter file: what it would download, and fetch it")
    d_sp = drafting_p.add_subparsers(dest="drafting_command", required=True)
    for name, text in (("plan", "say what fetching would download; nothing is changed"),
                       ("fetch", "download the drafter (pinned, checked) and pack it for the engine")):
        one = d_sp.add_parser(name, help=text)
        one.add_argument("--data-dir", metavar="DIR", help="the model data folder (default: the one Strata uses)")
        one.add_argument("--config", metavar="FILE", help="a model's run config: its data folder, model and drafting choice decide what is needed")
        one.add_argument("--family", metavar="NAME", help="the model family when there is no run config yet (qwen, gyro, coder, ...)")
        one.add_argument("--model", metavar="NAME", help="the model (size) when there is no run config yet, with --family: so the plan names the drafter this model will really use and its size")
        if name == "plan":
            one.add_argument("--options", action="store_true", help="also say of each drafter whether it is ready, would be downloaded or cannot be used (with --config)")
        one.add_argument("--mode", choices=drafting.MODES, help="the choice to decide for (default: the run config's own)")
        one.add_argument("--no-split", action="store_true",
                         help="decide without the all-cards split engine, as if it will not take the start (a person's choice; the app asks this only after the draft layer for the split could not be downloaded, so the plan is DFlash2's again)")
        one.add_argument("--engines-unloading", action="store_true",
                         help=argparse.SUPPRESS)
        if name == "fetch":
            one.add_argument("--if-needed", action="store_true", help="download only when the choice would use the drafter and it is not here")
            one.add_argument("--throttle", action="store_true",
                             help="a load the person did not ask the drafter for (the app's plain load, a restart, a tuning run): skip the feed for 12 hours after it had nothing, and say nothing when it cannot be reached")
        one.add_argument("--output", choices=("human", "json", "jsonl"), default="human")
    refresh = d_sp.add_parser("refresh", help="make an installed Qwen4 model's draft layer again when it was built from Qwen's earlier weights (before 2026-12-07); only that layer is fetched")
    refresh.add_argument("--config", metavar="FILE", required=True, help="the model's run config")
    refresh.add_argument("--check", action="store_true", help="only say whether a refresh is needed (and not paused after a failed try); nothing is changed or downloaded")
    refresh.add_argument("--output", choices=("human", "json", "jsonl"), default="human")


#: setup.py's own words for the figures of a download ("MTP draft layer:   0.44 / 1.72 GB (25%)"; the sidecar's "name: 0.12 of 0.38 GB (30%)")
_FIGURES = None


def _figures(line: str):
    """(done, total) in bytes from a download line of setup, else None."""
    global _FIGURES
    if _FIGURES is None:
        import re
        _FIGURES = re.compile(r"(\d+(?:\.\d+)?)\s*(?:/|of)\s*(\d+(?:\.\d+)?)\s*GB\b")
    m = _FIGURES.search(line)
    return (int(float(m.group(1)) * 1e9), int(float(m.group(2)) * 1e9)) if m else None


REFRESH_STEP = "Updating the draft layer to Qwen's new version…"


def _refresh(a) -> int:
    """`strata drafting refresh --config FILE [--check]`: the app's way to bring an installed model's draft layer to Qwen's new weights before it loads the model (the Terminal does the same in `strata launch`).
    --check answers {"refresh": true|false} and touches nothing.  Without it, setup.py --refresh-draft-layer runs (the same code, which keeps the earlier draft layer whenever anything goes wrong or a
    model is loaded) and its lines are passed on: {"event": "progress", "step", "done", "total"} for the downloads, {"event": "line", "text"} for the rest, then one {"event": "result", "refreshed": bool, "note": ...}.
    A failed refresh is not an error here: the result says refreshed false and why; the model still loads with the draft layer it has."""
    import subprocess
    from strata_control import drafter_source
    machine = a.output in ("json", "jsonl")

    def emit(obj: dict) -> None:
        if machine:
            print(json.dumps({"schema_version": 1, **obj}, ensure_ascii=False), flush=True)

    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        emit({"ok": False, "error": {"code": "bad_config", "message": f"The run config could not be read: {e}"}})
        if not machine:
            print(f"strata: {e}", file=sys.stderr)
        return 2
    if a.check:
        need = drafter_source.refresh_needed(cfg)
        emit({"ok": True, "refresh": need})
        if not machine:
            print("refresh needed" if need else "nothing to do")
        return 0
    if not drafter_source.refresh_needed(cfg, now=0.0):
        emit({"ok": True, "event": "result", "refreshed": False, "needed": False, "note": ""})
        if not machine:
            print("The draft layer is up to date (or off): nothing to do.")
        return 0
    root = Path(__file__).resolve().parents[1]
    env = dict(__import__("os").environ)
    env.update(STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(Path(a.config).resolve().parent), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    for k in ("STRATA_NEED_ENGINE", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    env["PYTHONPATH"] = str(root)
    note = ""
    try:
        proc = subprocess.Popen([sys.executable, str(root / "setup.py"), "--refresh-draft-layer", str(a.config)], cwd=str(root), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line.strip():
                continue
            got = _figures(line)
            if got:
                emit({"event": "progress", "step": REFRESH_STEP, "done": got[0], "total": got[1]})
            else:
                emit({"event": "line", "text": line.strip()})
            if line.lstrip().startswith("[!]"):
                note = line.lstrip()[3:].strip()
            if not machine:
                print(line)
        proc.wait()
    except OSError as e:
        emit({"ok": True, "event": "result", "refreshed": False, "needed": True, "note": f"The draft layer could not be updated ({e.strerror or e}): the earlier one is used."})
        return 0
    try:
        done = not drafter_source.refresh_needed(json.loads(Path(a.config).read_text(encoding="utf-8-sig")), now=0.0)
    except (OSError, ValueError):
        done = False
    emit({"ok": True, "event": "result", "refreshed": done, "needed": True, "note": "" if done else (note or "The draft layer could not be updated now: the earlier one is used.")})
    return 0


def _hardware(engine_backend: str | None = None) -> tuple[str | None, list[str]]:
    return drafting.hardware_for(engine_backend)   # #5109: the config's card family on a mixed NVIDIA + AMD computer, else detect_hardware()


def _split_expected(cfg: dict, args: list, unloading: bool = False) -> bool:
    """Would the all-cards split engine take a start of this run config (strata_control/split_engine.expected, asked before the draft layer is on disk)?"""
    try:
        from strata_control import split_engine as SE
        flags = [str(x) for x in args]
        flag = lambda name: next((flags[i + 1] for i, x in enumerate(flags[:-1]) if x == name), None)   # noqa: E731
        gpus = cfg.get("gpu")
        cards = [int(g) for g in gpus] if isinstance(gpus, list) else ([int(gpus)] if isinstance(gpus, int) and not isinstance(gpus, bool) else None)
        probe = None
        if unloading:                                        # memory the app's own engines hold is given back before the new start: the cards count by their size (as Runner.card_probe does)
            import dataclasses
            probe = lambda idx: [dataclasses.replace(c, free_mib=None) for c in SE.probe_cards(idx)]   # noqa: E731
        return SE.expected({"split_engine": cfg.get("split_engine"), "drafting": cfg.get("drafting"), "user_args": cfg.get("user_args"),
                            "replicas": cfg.get("replicas")}, indexes=cards, native=flag("--native"),
                           context=int(flag("--max-context") or SE.TESTED_CONTEXT), kv=flag("--kv"), probe=probe)
    except Exception:                                        # noqa: BLE001 - an early question is never a reason to stop
        return False


def _planned_model_name(a) -> str | None:
    """The run config's model_name for a model that has no run config yet (``--family qwen --model IQ3_S`` -> ``qwen3.8-flash-next-iq3_s``); a full name is taken as it is. None: not known."""
    name = getattr(a, "model", None)
    if not name:
        return None
    if str(name).lower().startswith(drafting.MODEL_PREFIX):
        return str(name)
    try:
        from strata_cli.launch.catalog import Catalog
        cat = Catalog()
        family, model = cat.resolve(str(name), a.family)
        return cat.model_name_of(family, model)
    except Exception:                                        # noqa: BLE001 - an unknown model is only the old, generic plan
        return None


SEVERAL_MODELS = "Several models are set up here. Say which one: strata drafting fetch --model <name>, or --config <file>."


def _installed_dflash2_configs(a) -> list[dict]:
    """A bare ``strata drafting fetch`` (no run config, no model, no family): the installed models DFlash2 is for; [] for any other command line or when none can be read."""
    if a.config or getattr(a, "model", None) or a.family or a.drafting_command != "fetch":
        return []
    try:
        from strata_cli.launch.catalog import Catalog
        out = []
        for c in Catalog().installed_configs():
            if not c.get("path"):
                continue
            if drafting.supported_model(c.get("model_name")):
                out.append(c)
            elif drafting.is_qwen4_model(c.get("model_name")):
                try:
                    raw = json.loads(Path(c["path"]).read_text(encoding="utf-8-sig"))
                    if drafting.normalize(raw.get("drafting")) == "dflash2":
                        out.append(c)
                except (OSError, ValueError):
                    pass
        return out
    except Exception:                                        # noqa: BLE001 - no answer is the generic fetch
        return []


def _only_installed_config(a) -> str | None:
    """A bare ``strata drafting fetch``: the run config of the installed model when exactly one model DFlash2 is for is set up here, so the
    fetch takes the drafter that model would use (the tuned one where it applies) and not the stock one. Several: `run` asks which one (SEVERAL_MODELS); none: None, the fetch is the generic one as before."""
    found = _installed_dflash2_configs(a)
    return str(found[0]["path"]) if len(found) == 1 else None


def _inputs(a) -> dict:
    cfg: dict = {}
    if not a.config:
        a.config = _only_installed_config(a)
    if a.config:
        try:
            cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            cfg = {}
    if a.data_dir:
        data = Path(a.data_dir)
    else:
        data = drafting.data_dir_of(cfg.get("args") or [])
        if data is None:
            from strata_cli.launch.catalog import Catalog
            data = Catalog().data_dir()
    backend, archs = _hardware(cfg.get("backend"))
    args = cfg.get("args") or []
    model_name = cfg.get("model_name") or _planned_model_name(a)
    mode = a.mode if a.mode else cfg.get("drafting")
    if cfg.get("mtp") is False and drafting.normalize(mode) == "auto" and not (getattr(a, "options", False) and a.mode):
        mode = "off"                                         # the Draft layer switch is off and no drafter was chosen since
    elif drafting.normalize(mode) in ("auto", "mtp") and not getattr(a, "no_split", False) and _split_expected({**cfg, "drafting": mode}, args, bool(getattr(a, "engines_unloading", False))):
        a._split = True                                      # the plan says so (the app's Models screen and its load read it); asked with the choice in hand, as the Terminal does
        mode = "mtp"                                         # the all-cards split engine runs the MTP draft layer: the app fetches that, not DFlash2's drafter
    parallel = cfg.get("parallel") if isinstance(cfg.get("parallel"), int) else 0
    env = drafting.merged_env(cfg)
    slot_drafts = False
    if str(backend or "").lower() == "cuda" and drafting.request_count(args, parallel) in drafting.SLOT_DRAFT_REQUESTS:     # (the card is only read for a start that could be in the class)
        sig = _signals(a, {"backend": backend, "archs": archs})
        slot_drafts = drafting.slot_drafts_by_default(mode, backend=backend, archs=archs, vram_mib=sig.get("vram_mib"), args=sig.get("args"), slots=parallel, env=env)   # the drafter is fetched before the start
    is_q4 = drafting.is_qwen4_model(model_name, a.family, args=args, cfg=cfg)
    if is_q4:
        from strata_control import qwen4_family, qwen4_mtp_repair
        if qwen4_mtp_repair.route_of(cfg):
            mtp_here = qwen4_mtp_repair.layer_present(cfg)
        else:                                                # a path in the run config is no proof: the folder may be gone
            layer = cfg.get(qwen4_family.MTP_CONFIG_KEY)
            # a Mac reads a GGUF build's draft layer as the runtime folder plus the converted GGUF beside it, like its tiers
            # (serve/qwen4_kind.py): check it the same way there, not by the CUDA route's `rt/dense.bin` (the picker said
            # "the MTP drafter isn't downloaded yet" for a whole layer and disabled MTP)
            metal = str(backend or "").strip().lower() == "metal"
            mtp_here = (bool(layer) and qwen4_family.mtp_files_missing(layer, gguf=True, metal=metal) is None) if cfg else None
        blocked = drafting.blocked_by(args, slots=parallel, named=drafting.normalize(mode) == "dflash2", backend=backend)
        eng = drafting.installed_qwen4_engine_exe(model_name, backend)
    else:
        mtp_here = drafting.mtp_ready(args) if cfg else None
        blocked = drafting.blocked_by(args, slots=parallel, named=drafting.normalize(mode) == "dflash2", backend=backend, slot_drafts=slot_drafts)
        eng = None
    merged = drafting.merged_args(cfg)
    try:
        from serve.server_parts.engines import gpu_list
        gpus = gpu_list(cfg)
    except (TypeError, ValueError):
        gpus = []
    stages = len(gpus) if len(gpus) > 1 and "--peer-device" not in merged else 1
    return {"mode": mode, "klass": drafting.card_class(archs), "model_name": model_name, "family": a.family, "data_dir": data,
            "backend": backend, "archs": archs, "mtp_here": mtp_here,
            "pack": drafting.custom_pack(cfg), "tap": drafting.custom_tap(cfg),     # the config's own DFlash2 drafter (dflash2.pack / draft_model) and its tap style
            "blocked": blocked, "engine": eng,
            "slots_none": False if is_q4 else drafting.slots_draft_nothing(merged, parallel, env=env),      # (False when the request count is not in the config: today's line)
            "mtp_dropped": False if is_q4 else drafting.batch_mtp_dropped(merged, parallel, stages, env=env)}


def _signals(a, want: dict) -> dict:
    """The arguments and the one card's memory drafting.tuned_applies reads (as the server reads them for the start); {} when there is no run config to read them from."""
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}
        args = [str(x) for x in cfg.get("args") or []]
        if cfg.get("user_args"):
            from strata_control import user_args
            args = user_args.merge(args, cfg["user_args"])
        return {"args": args, "vram_mib": drafting.card_vram_mib(cfg, want["backend"], want["archs"])}
    except Exception:                                        # noqa: BLE001 - no signal: the tuned drafter is not offered
        return {"args": [], "vram_mib": None}


def _qwen4_mtp_repair(a, sig: dict) -> bool:
    """Does this Qwen4 run config need its missing draft layer repaired at the Load (strata_control/qwen4_mtp_repair.needed)?  Never raises."""
    try:
        from strata_control import qwen4_mtp_repair
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else None
        vram = sig.get("vram_mib")
        if getattr(a, "mode", None) == "mtp" and cfg and qwen4_mtp_repair.route_of(cfg):      # asked for by name: also when Auto would not use it
            return not qwen4_mtp_repair.own_files(cfg) and not qwen4_mtp_repair.layer_present(cfg)
        return qwen4_mtp_repair.needed(cfg, vram_gib=(float(vram) / 1024.0) if vram else None)
    except Exception:                                        # noqa: BLE001 - an early question is never a reason to stop
        return False


def _qwen4_mtp_gb(a=None) -> float:
    """What the repair downloads: 0 when the pinned file is already on the disk (only the run config's keys are written), else the pinned file's size."""
    from strata_control import qwen4_mtp_repair
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a is not None and a.config else None
    except Exception:                                        # noqa: BLE001
        cfg = None
    return round(qwen4_mtp_repair.download_gb(cfg) if cfg is not None else qwen4_mtp_repair.mtp_gb(), 2)


HY4_DRAFTING_LINE ="Tencent Hy4-Flash has its DFly2 drafter built into the model file; no separate drafter download is needed."
INKLING_DRAFTING_LINE = ("Inkling-2-Mini's drafter is DFlash 2: dflash2.safetensors (0.55 GB) beside the model file. Setup and update download it; without it the model runs "
                             "with no drafter. This command downloads nothing for Inkling-2-Mini.")


def _is_inkling_drafting(a) -> bool:
    from serve import inkling_kind
    fam = (getattr(a, "family", None) or "").strip().lower()
    if fam == "inkling-2-mini":
        return True
    model = getattr(a, "model", None)
    if model:
        low = str(model).strip().lower()
        if low.startswith("inkling-2-mini") or low in ("sq-10", "sq-15", "sq-20"):
            return True
    try:
        from strata_cli.launch.catalog import Catalog
        for p in Catalog().strata.configs():
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            if model and str(cfg.get("model_name") or "").lower() == str(model).strip().lower() and inkling_kind.is_inkling(cfg):
                return True
    except Exception:
        pass
    return False


def _inkling_missing_drafter(a) -> tuple[Path, int] | None:
    """0.2.32: (the model's folder, the file's size) when the run config (--config) is Strata's own Inkling-2-Mini install whose DFlash 2 file (dflash2.safetensors) is not beside
    the model and drafting was not turned off; None otherwise.  The person's own folder (a model outside Strata's models/inkling-2-mini folder) is never written to."""
    from serve import inkling_kind
    from strata_control import inkling_family
    if not getattr(a, "config", None):
        return None
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not inkling_kind.is_inkling(cfg):
        return None
    raw = cfg.get("drafting")
    if raw is False or str(raw or "").strip().lower() in ("off", "none", "false", "0") or str(getattr(a, "mode", None) or "").lower() == "off":
        return None
    model = inkling_kind.model_of(cfg)
    if not model or inkling_family.dflash2_sidecar(model) is not None:
        return None
    folder = Path(model).parent                                                                # where dflash2_sidecar looks: beside the model
    strata_own = any(p.name == inkling_family.FAMILY and p.parent.name == "models" for p in (folder, *folder.parents))
    if not strata_own:
        return None
    return folder, int(inkling_family.size_of(inkling_family.DFLASH2_FILE))


def _inkling_fetch_drafter(a, missing: tuple[Path, int], machine: bool) -> int:
    """Fetch the DFlash 2 file beside Strata's own Inkling install (setup's own fetch: pinned size and SHA-256; a failed fetch leaves nothing behind and is not an error)."""
    import argparse
    from strata_cli.launch.catalog import Catalog
    folder, size = missing
    S = Catalog().strata.setup_module()
    try:
        got = S.inkling_fetch_dflash2(argparse.Namespace(gguf_dir=None), folder, False)
    except SystemExit:
        got = None
    ok = got is not None
    msg = (f"Downloaded the DFlash 2 drafter ({size / 1e9:.2f} GB) beside the model: the next start uses it." if ok
           else "The DFlash 2 drafter could not be downloaded; the model runs without a drafter. The next Load tries again.")
    if machine:
        print(json.dumps({"schema_version": 1, "ok": ok, "event": "result", "pack": str(got) if ok else None, "skipped": False, "message": msg}, ensure_ascii=False))
    else:
        print(msg)
    return 0 if ok else 1


def _is_hy4_drafting(a) -> bool:
    from serve import hy4_kind
    fam = str(getattr(a, "family", "") or "").strip().lower()
    if fam == "hy4-flash":
        return True
    model = str(getattr(a, "model", "") or "").strip()
    if model:
        low = model.lower()
        if low.startswith("hy4-flash") or low in ("sq-32", "sq-64", "sq-96", "sq-128"):
            return True
        try:
            from strata_cli.launch.catalog import Catalog
            if Catalog().resolve(model, a.family)[0] == "hy4-flash":
                return True
        except Exception:                                    # noqa: BLE001
            pass
    if a.config:
        try:
            cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
            if hy4_kind.is_hy4(cfg):
                return True
        except (OSError, ValueError):
            pass
    if not a.config and not model and not fam:
        try:
            from strata_cli.launch.catalog import Catalog
            cfgs = [c for c in Catalog().installed_configs() if c.get("path")]
            if cfgs and all(str(c.get("model_name") or "").lower().startswith("hy4-flash") for c in cfgs):
                return True
        except Exception:                                    # noqa: BLE001
            pass
    return False


def _options(a, want: dict, sig: dict, result: dict, qwen4: bool) -> list[dict]:
    """Each drafter for the app's picker: ready, to download, or unavailable with the reason. Reads only: no feed, no download, no change."""
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    slots, args = cfg.get("parallel") or 0, sig.get("args") or []
    mtp, mtp_gb = want["mtp_here"] is True, MTP_FETCH_GB
    can_prepare = not (cfg.get("custom") or cfg.get("own_gguf_dir"))
    if qwen4:
        from strata_control import qwen4_mtp_repair as repair
        if repair.route_of(cfg):
            mtp, mtp_gb = repair.layer_present(cfg), round(repair.download_gb(cfg), 2)
            can_prepare = can_prepare and not repair.own_files(cfg)
        else:
            can_prepare = False                              # a GGUF build has no separate layer to download
    rows = []
    for mode in ("mtp", "dflash2"):
        params = dict(want, mode=mode, mtp_here=mtp)
        if mode == "dflash2":
            params["blocked"] = drafting.blocked_by(args, slots=slots, named=True, backend=want["backend"])
        decision = drafting.decide(**params, **sig)
        if decision.drafter == mode:
            rows.append({"id": mode, "state": "ready"})
            continue
        if mode == "mtp":
            missing = not mtp and can_prepare and drafting.decide(**dict(params, mtp_here=True), **sig).drafter == mode
            gb = mtp_gb
        else:
            missing = (not params["blocked"] and not params["slots_none"] and result["serves"]
                       and (drafting.needs_pack(**params, **sig) or drafting.needs_tuned(**params, **sig)))
            gb = result.get("gb")
        rows.append({"id": mode, "state": "download", "gb": gb} if missing else
                    {"id": mode, "state": "unavailable", "reason": decision.note or "Unavailable with this model and its current run settings."})
    return rows


def run(a) -> int:
    from strata_control import drafting_fetch      # here, not at the top: it pulls in the network code, which a started engine's command line must not load
    machine = a.output in ("json", "jsonl")
    if a.drafting_command == "refresh":
        return _refresh(a)
    if _is_hy4_drafting(a) or _is_inkling_drafting(a):
        is_ink = _is_inkling_drafting(a)
        line = INKLING_DRAFTING_LINE if is_ink else HY4_DRAFTING_LINE
        drafter_id = "dflash2" if is_ink else "dfly2"
        ink_missing = _inkling_missing_drafter(a) if is_ink else None        # (folder, bytes): Strata's own Inkling install whose dflash2.safetensors is not there
        if is_ink and ink_missing is not None and a.drafting_command != "plan":
            return _inkling_fetch_drafter(a, ink_missing, machine)
        if a.drafting_command == "plan":
            if machine:
                ink_gb = round(ink_missing[1] / 1e9, 2) if ink_missing is not None else 0.0
                print(json.dumps({"schema_version": 1, "ok": True, "needed": ink_missing is not None, "tuned_needed": False, "mtp_here": False,
                                  "mtp_needed": False, "mtp_gb": 0.0, "serves": False, "ready": ink_missing is None, "gb": ink_gb,
                                  "drafter": drafter_id, "choice": "off" if getattr(a, "mode", None) == "off" else "auto",
                                  "split": False, "note": "", "line": line, "text": line,
                                  "support": "none", "support_line": line}, ensure_ascii=False))
            else:
                print(line)
            return 0
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": None, "skipped": True,
                              "message": line}, ensure_ascii=False))
        else:
            print(line)
        return 0
    if len(_installed_dflash2_configs(a)) > 1:               # which model's drafter? the generic fetch would take the stock one for a set that has a tuned one
        if machine:
            print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": "which_model", "message": SEVERAL_MODELS}}, ensure_ascii=False))
        else:
            print(f"strata: {SEVERAL_MODELS}", file=sys.stderr)
        return 2
    want = _inputs(a)
    folder = want["data_dir"]
    sig = _signals(a, want)
    is_q4 = drafting.is_qwen4_model(want["model_name"], want["family"], args=sig.get("args"))
    needed = drafting.needs_pack(**want, **sig) or drafting.needs_tuned(**want, **sig)       # (the tuned drafter is a download of its own, where the set and the card use it)
    tuned_needed = drafting.needs_tuned(**want, **sig)
    q4_repair = _qwen4_mtp_repair(a, sig) if is_q4 else False      # 0.2.32: a main-route tier whose draft layer is missing while Auto means the MTP here (strata_control/qwen4_mtp_repair.py)
    mtp_needed = q4_repair if is_q4 else (
        drafting.needs_mtp(**want, **sig) or (not needed and want["mtp_here"] is False and drafting.normalize(want["mode"]) != "off"
                                              and not drafting.intel_plain(want["backend"], want["model_name"])
                                              and drafting.decide(**want, **sig).drafter == "off")
    )   # the start's safety net (runner.fetch_missing_drafter): never no drafter unless Off was chosen
    if a.drafting_command == "plan":
        decision = drafting.decide(**want, **sig)
        if is_q4:
            support = drafting.qwen4_hardware_support(want["backend"], want["archs"], want["model_name"], engine=want.get("engine"))
            plan_exe = want.get("engine")
        else:
            support = drafting.hardware_support(want["backend"], want["archs"], want["model_name"])
            plan_exe = drafting.installed_engine_exe(want["backend"])
        # serves: this computer's engine can run DFlash2 (the build has the code and the card is one it is made for); the app offers the choice only then
        result = {**drafting_fetch.plan(folder, plan_exe, model_name=want["model_name"], backend=want["backend"], archs=want["archs"], **sig), "needed": needed, "tuned_needed": tuned_needed, "mtp_here": want["mtp_here"], "mtp_needed": mtp_needed, "mtp_gb": (_qwen4_mtp_gb(a) if q4_repair else MTP_FETCH_GB) if mtp_needed else 0.0, "mtp_repair": q4_repair,
                  "serves": drafting.ENGINE_SERVES_DFLASH2 and support.can_run, "drafter": decision.drafter,
                  "choice": drafting.choice_of(want["mode"], model_name=want["model_name"], family=want["family"], backend=want["backend"], archs=want["archs"], engine=want.get("engine"), **sig),
                  "split": bool(getattr(a, "_split", False)), "note": decision.note, "line": drafting.summary_line(decision), "support": support.level, "support_line": support.line}
        if getattr(a, "options", False) and a.config:
            result["options"] = _options(a, want, sig, result, is_q4)
        if result["split"]:                                # the Terminal's words for the same plan (runner.drafting_plan_line)
            from strata_control import split_engine as SE
            result["line"] = SE.split_plan_line(result["mtp_gb"] or None)
        if (a.config or a.mode or a.model) and not needed:           # asked about a model: nothing to download unless the choice uses the drafter
            result["gb"] = 0.0
            if not result["ready"]:                       # (MTP, off, a model DFlash2 is not for): the size of a drafter nobody fetches is not quoted
                result["text"] = "Nothing to download."
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, **result}, ensure_ascii=False))
        else:
            print(result["text"] if needed or not decision.note else result["line"])
        return 0
    if getattr(a, "if_needed", False) and not needed:
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": None, "skipped": True}, ensure_ascii=False))
        else:
            print("Nothing to download.")
        return 0

    def show(step: str, done: int, total: int) -> None:
        if a.output == "jsonl":
            print(json.dumps({"event": "progress", "step": step, "done": done, "total": total}, ensure_ascii=False), flush=True)
        elif not machine and total:
            # S4: the ready line of a drafter that was already here is reported as 1 of 1 byte: no figures, not "0.00 of 0.00 GB"
            print(f"\r{step} {done / 1e9:.2f} of {total / 1e9:.2f} GB" if total > 1 else f"\r{step}", end="", flush=True)

    try:
        out = drafting_fetch.ensure_for(folder, model_name=want["model_name"], backend=want["backend"], progress=show, archs=want["archs"],
                                        throttle=bool(getattr(a, "throttle", False)), **sig)
        if out is None and getattr(a, "throttle", False):    # a load the person did not ask the drafter for: the feed was not reachable (or asked a short while ago): the model starts as it is, nothing is said
            if machine:
                print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": None, "skipped": True}, ensure_ascii=False))
            else:
                print("Nothing to download.")
            return 0
        if out is None:                                    # (a set with a tuned drafter, and nothing answered: an explicit fetch says so)
            offline = drafting_fetch.OfflineError("There is no internet connection, so the DFlash2 drafter can't be downloaded now.")
            offline.files_note = drafting_fetch.offline_files_note(folder, tuned=drafting.tuned_applies(want["backend"], want["model_name"], want["archs"], **sig),
                                                                  variant=drafting.tuned_variant(want["backend"], want["model_name"]), qwen4=is_q4)
            raise offline
    except (drafting_fetch.DraftingError, acquisition.AcquisitionRefused) as exc:
        note = getattr(exc, "files_note", "")                # D1: the exact file(s) to copy in by hand, when offline
        if machine:
            print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": "drafting_failed", "message": str(exc), **({"help": note} if note else {})}}, ensure_ascii=False))
        else:
            print(f"\nstrata: {exc}" + (f" {note}" if note else ""), file=sys.stderr)
        return 5
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": str(out)}, ensure_ascii=False))
    else:
        print(f"\nThe DFlash2 drafter is ready: {out}")
    return 0
