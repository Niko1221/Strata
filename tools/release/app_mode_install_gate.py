#!/usr/bin/env python3
"""Release gate: the desktop app's model install and load must work for every family, source and backend profile with the app's own settings.

Why: 0.2.26 shipped with Qwen4 installs that stopped in the app only ("images are not available ... use vision=no"; "python.exe -I is missing or out of date": the app's install mode
(setup.CONTROL, STRATA_CONTROL_INSTALL=1) lets setup.run() start one thing only, a bundled tool of tools/, and the draft-layer step passed `-I -B` first), and Qwen4 UD-IQ4_XS / UD-IQ3_XXS
installs could not be loaded ("refers to missing files").  Every one of those passed all unit tests, because the unit tests replace setup.run() and never run the app's guard.
This gate runs the real code in CONTROL mode; nothing is downloaded, installed or started, and nothing outside a temporary folder is written.

    python tools/release/app_mode_install_gate.py [--root terminal] [--skip-tests] [--json FILE]

Stages (each prints one line per finding, `ok` or `FAIL`):
  control-mode    setup.CONTROL is true
  run-sites       every run() call of setup.py is a bundled tool (argv = sys.executable + a path in tools/), the engine's --export-tokenizer, or listed in NOT_APP_RUN_SITES
                  with the reason it cannot run in the app (a new call that is neither fails the gate)
  recorder        the argv the REAL code builds (setup.run replaced by a recorder: every Qwen4 GGUF quant's draft-layer chain and trunk/pack preparation, the Mac tools in a Control-shaped
                  folder, the tokenizer export of every engine program) goes through the ORIGINAL setup.run() app guard
  plans           strata_mcp install_plan for every family x size x backend profile (NVIDIA 24 / 8 GB, AMD, Mac) with the settings the app sends (pictures yes/no/gpu/cpu, every Context
                  memory word, drafting, Loop, effort, low-RAM mode, tier, context): the schema, the plan and setup's own argument parser (the plan's arguments are parsed by setup.main's parser)
  config-ready    a Qwen4 GGUF install's run config is "ready" for the app with only the files of ITS quant on disk
  own-folders     a folder of the person's own Unsloth files (each quant's own names) is accepted by setup
  install-tests   the install tests of every family run with each replaced setup.run() wrapped by the original guard (tools/release/app_guard_plugin.py); skipped with --skip-tests
Prints APP-MODE-INSTALL-GATE-OK, or APP-MODE-INSTALL-GATE-FAILED (n) and exits 1.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

#: run() calls of setup.py that need not pass the app's guard, by the function they are in: each can only run outside the app's install mode (the app has no pip, no compiler, no git, no package manager)
NOT_APP_RUN_SITES = {
    "pip_install": "returns first in CONTROL mode (the app ships its hash-locked packages)",
    "rocm_root": "pip wheels of AMD's ROCm: the app's engine is a component, never built or fetched by setup",
    "install_build_tools": "compiler and package-manager installs of a source build; never reached in CONTROL mode",
    "cmake_build": "the engine's CMake build (`--build`), refused for CONTROL by setup",
    "build_shape_engine": "compiles a shape engine from source; the app fetches it as a component",
    "pull_onto_new_history": "git steps of `strata update` in a source checkout",
}
#: refusals the install-tests stage may see that are test artefacts, not app paths: (error, first three words of the argv)
ALLOWED_TEST_REFUSALS = {
    ("AcquisitionRefused", "cmake --build build"): "a CMake build test (cmake_build): not an app path",
    ("AcquisitionRefused", "cmake -G Ninja"): "a CMake build test (cmake_build): not an app path",
    ("AcquisitionRefused", "python.exe -m pip"): "pip_install tests: it returns first in CONTROL mode",
    ("AcquisitionRefused", "python -m pip"): "pip_install tests: it returns first in CONTROL mode",
    ("AcquisitionRefused", "python.exe metal_repack.py --shard1"): "the Mac tools of a test run from a source checkout, where engine_src() is engine/ (stage `recorder` checks them in a Control-shaped folder)",
    ("AcquisitionRefused", "python metal_repack.py --shard1"): "the Mac tools of a test run from a source checkout (stage `recorder` checks them in a Control-shaped folder)",
    ("AcquisitionRefused", "python.exe stream_experts.py --gguf"): "the Mac tools of a test run from a source checkout (stage `recorder` checks them in a Control-shaped folder)",
    ("AcquisitionRefused", "python stream_experts.py --gguf"): "the Mac tools of a test run from a source checkout (stage `recorder` checks them in a Control-shaped folder)",
}
#: the install tests the install-tests stage runs under the guard (relative to terminal/)
INSTALL_TESTS = ("tools/test_setup_qwen4.py", "tools/test_setup_qwen4_mac.py", "tools/test_setup_ling32.py", "tools/test_setup_hy4.py", "tools/test_setup_qwen36.py",
                 "tools/test_setup_ownfiles.py", "tools/test_setup_unsloth.py", "tools/test_setup_gyro.py", "tools/test_setup_nvfp4.py", "tools/test_setup_mac.py",
                 "tests/terminal/test_inkling_gguf_import.py", "tests/terminal/test_inkling_unsloth_4gb.py", "tests/terminal/test_inkling_vision_optional.py",
                 "tests/terminal/test_intel_prepare.py", "tests/terminal/test_custom_models_0223.py")
#: a ToolError the plan may raise for what a machine cannot do (never for a setting): matched against the message
LEGIT_PLAN_REFUSALS = {
    "mac-64gb": (r"does not fit this Mac",),
    "intel-arc-16gb": (r"Intel Arc", r"Arc card", r"Coming in a later version"),     # NemoChonk (0.2.35): the model table does not offer it on an Arc card where no engine row ships (Linux); the plan says so in these words
}
#: families an Intel Arc plan must succeed for (the Arc engines of this release: strata_control/intel_app.py); a plan for each of them has to exist on the Arc profile
INTEL_ARC_FAMILIES = ("ling-3.2-air", "inkling-2-mini", "glimmer")

#: machines: what strata_mcp's hardware probe answers (an RTX 4090 box, a small NVIDIA box, an RX 7800 XT box, a 64 GB Mac)
PROFILES = {
    "nvidia-24gb": {"ram_gb": 64.0, "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia", "arch": "89"}], "cpu": {"avx2": True}},
    "nvidia-8gb": {"ram_gb": 32.0, "gpus": [{"index": 0, "name": "RTX 3060 Ti", "vram_gb": 8.0, "usable": True, "vendor": "nvidia", "arch": "86"}], "cpu": {"avx2": True}},
    "amd-16gb": {"ram_gb": 64.0, "gpus": [{"index": 0, "name": "RX 7800 XT", "vram_gb": 16.0, "usable": True, "vendor": "amd", "arch": "gfx1101"}], "cpu": {"avx2": True}},
    "mac-64gb": {"ram_gb": 64.0, "mac": True, "gpus": [], "cpu": {}},
    # an Intel Arc card (the SYCL engine: Ling-3.2-Air, Inkling-2-Mini and the Qwen3.8-Flash-Next IQ1_M / IQ2_XS / IQ3_S sizes; where the route is not offered the plan says so in plain words, see LEGIT_PLAN_REFUSALS)
    "intel-arc-16gb": {"ram_gb": 64.0, "gpus": [{"index": 0, "name": "Intel(R) Arc(TM) A770 Graphics", "vram_gb": 16.0, "usable": True, "vendor": "intel", "arch": "alchemist"}], "cpu": {"avx2": True}},
}

FINDINGS: list = []          # (stage, ok, message)


def line(stage: str, ok: bool, msg: str, quiet_ok: bool = False) -> None:
    """One finding.  A repeated finding is counted, not printed twice.  Printed to the real stdout (the stages silence setup's own output)."""
    if any(s == stage and m == msg and o == ok for s, o, m in FINDINGS):
        return
    FINDINGS.append((stage, ok, msg))
    if ok and quiet_ok:
        return
    print(("ok   " if ok else "FAIL ") + f"{stage}: {msg}", file=sys.__stdout__, flush=True)


def stage_failed(stage: str) -> bool:
    return any(s == stage and not ok for s, ok, _m in FINDINGS)


def pin_environment(scratch: Path) -> None:
    """Nothing of this run reads or writes the person's folders: every home is a temporary one, and setup is imported in the app's install mode."""
    home = scratch / "home"
    for sub in ("", "AppData/Roaming", "AppData/Local", ".config", ".local/share", ".cache"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    env = {"HOME": home, "USERPROFILE": home, "APPDATA": home / "AppData/Roaming", "LOCALAPPDATA": home / "AppData/Local", "STRATA_HOME": home / "strata",
           "XDG_CONFIG_HOME": home / ".config", "XDG_DATA_HOME": home / ".local/share", "XDG_CACHE_HOME": home / ".cache"}
    for k, v in env.items():
        os.environ[k] = str(v)
    os.environ["STRATA_CONTROL_INSTALL"] = "1"            # the app's install mode: read by setup.py at import
    os.environ.pop("STRATA_NO_ACQUIRE", None)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True


# ------------------------------------------------------------------------------------------------ stage: run sites (static)

def classify_run_sites(source: str) -> list:
    """[(line, function, verdict, text)] for every call `run(<argv>, ...)` of a setup.py source: verdict "bundled" (sys.executable + a path), "export" (an engine program's --export-tokenizer),
    "listed" (its function is in NOT_APP_RUN_SITES), "dynamic" (an argv built elsewhere: checked by the recorder) or "bad" (a flag of Python before the script, -m, or a program the app does not run)."""
    tree = ast.parse(source)
    parent = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}

    def function_of(node) -> str:
        while node in parent:
            node = parent[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return "<module>"

    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run" and node.args):
            continue
        fn, text = function_of(node), (ast.get_source_segment(source, node.args[0]) or "")[:90].replace("\n", " ")
        argv = node.args[0]
        if fn in NOT_APP_RUN_SITES:
            verdict = "listed"
        elif isinstance(argv, ast.List) and len(argv.elts) >= 2:
            first, second = (ast.get_source_segment(source, e) or "" for e in argv.elts[:2])
            flag = isinstance(argv.elts[1], ast.Constant) and isinstance(argv.elts[1].value, str) and argv.elts[1].value.startswith("-")
            if first == "sys.executable":
                verdict = "bad" if flag else "bundled"           # `python -I -B tool.py`, `python -m pip`: the app's guard looks at argv[1] only
            elif isinstance(argv.elts[1], ast.Constant) and argv.elts[1].value == "--export-tokenizer":
                verdict = "export"
            else:
                verdict = "bad"
        else:
            verdict = "dynamic"
        out.append((node.lineno, fn, verdict, text))
    return out


def stage_run_sites(S) -> None:
    sites = classify_run_sites(Path(S.__file__).read_text(encoding="utf-8"))
    counts: dict = {}
    for lineno, fn, verdict, text in sites:
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict == "bad":
            line("run-sites", False, f"setup.py:{lineno} in {fn}(): run({text} ...) is not a bundled tool; in the app it raises AcquisitionRefused. "
                                      f"Run [sys.executable, <tools/ script>, ...] or list the function in NOT_APP_RUN_SITES with the reason it cannot run in the app")
    for fn in NOT_APP_RUN_SITES:
        if not any(s[1] == fn for s in sites):
            line("run-sites", False, f"NOT_APP_RUN_SITES lists {fn}() but setup.py has no run() call in it any more: remove the entry")
    line("run-sites", True, "%d run() calls: %s" % (len(sites), ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))))


# ------------------------------------------------------------------------------------------------ stage: recorder

class Guard:
    """The ORIGINAL setup.run() with CONTROL true and subprocess stubbed: what the app's install does with an argv."""

    def __init__(self, S):
        self.S, self.orig_run = S, S.run

    def check(self, argv, stage: str, shown_note: str = "") -> bool:
        argv = [str(c) for c in argv]
        S = self.S
        shown = " ".join([Path(argv[0]).name] + [Path(x).name if (os.sep in x or "/" in x) else x for x in argv[1:4]])
        try:
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(S.subprocess, "run", return_value=subprocess.CompletedProcess(argv, 0)):
                self.orig_run(argv, quiet=True)
            return True
        except S.acquisition.AcquisitionRefused as e:
            line(stage, False, f"the app's install refuses `{shown} ...`{shown_note}: {str(e)[:110]}")
        except BaseException as e:  # noqa: BLE001
            line(stage, False, f"`{shown} ...`{shown_note} raised {type(e).__name__}: {str(e)[:110]}")
        return False


def stage_recorder(S) -> None:
    from strata_control import qwen4_family
    guard = Guard(S)
    recorded: list = []
    quiet = contextlib.redirect_stdout(io.StringIO())

    def recorder(cmd, *a, **k):
        recorded.append(([str(c) for c in cmd], k))
        return subprocess.CompletedProcess([str(c) for c in cmd], 0)

    with tempfile.TemporaryDirectory(prefix="gate-rec-") as tmp, quiet:
        tmp = Path(tmp)
        with mock.patch.object(S, "run", recorder):
            for build in qwen4_family.GGUF_BUILDS:
                folder = tmp / build
                folder.mkdir()
                shard1 = folder / "shard-1.gguf"
                shard1.write_bytes(b"x")
                before = len(recorded)
                in_file = qwen4_family.gguf_mtp_in_file(build)          # a GSQ-RCO build's draft layer is inside its model file: one step (tools/qwen4_mtp_rt.py), not the three of the BF16 chain
                drafter = (lambda: S.qwen4_gguf_file_mtp_rt(folder, build, shard1)) if in_file else (lambda: S.qwen4_gguf_mtp_rt(folder))
                for what, fn in (("qwen4_gguf_mtp_rt", drafter), ("qwen4_gguf_prepare", lambda: S.qwen4_gguf_prepare(folder, shard1, folder / "pack", build))):
                    n0 = len(recorded)
                    try:
                        fn()
                    except BaseException as e:  # noqa: BLE001
                        print(f"RECORD-NOTE {what} {build} stopped: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
                    if len(recorded) - n0 < (1 if in_file and what == "qwen4_gguf_mtp_rt" else 2):
                        line("recorder", False, f"{what}({build}) recorded {len(recorded) - n0} step(s): the gate cannot see what that install runs")
                if len(recorded) - before < (3 if in_file else 5):
                    line("recorder", False, f"the {build} install recorded {len(recorded) - before} preparation step(s), expected the draft-layer chain ({1 if in_file else 3}) and the trunk view and pack (2)")
            recorded_tokenizer = _record_tokenizer_exports(S, tmp, recorder)
    ok_steps = sum(1 for argv, _k in recorded if guard.check(argv, "recorder"))
    if ok_steps == len(recorded):
        line("recorder", True, f"all {len(recorded)} recorded install steps pass the app guard")
    # the engine programs' --export-tokenizer: the guard names the programs by file name; the families' own program names must be among them
    for fam_mod, label in (("hy4_family", "Hy4-Flash"), ("ling32_family", "Ling-3.2-Air"), ("inkling_family", "Inkling-2-Mini"), ("glimmer_family", "Meta Muse-Glimmer 1.5")):
        mod = __import__("strata_control." + fam_mod, fromlist=["EXE"])
        guard.check([str(Path(tempfile.gettempdir()) / mod.EXE), "--export-tokenizer", "model.strata", "out"], "recorder", f" ({label} program {mod.EXE})")
    if not recorded_tokenizer:
        print("RECORD-NOTE: no tokenizer export was recorded from the real functions (the program names are checked above)", file=sys.stderr)
    _mac_tools_in_a_control_folder(S, guard)


def _record_tokenizer_exports(S, tmp: Path, recorder) -> int:
    """Call the three *_tokenizer_dir helpers with an engine program and no companion files; whatever they run is recorded."""
    from strata_control import hy4_family, inkling_family, ling32_family
    got = 0
    for label, call in (
        ("hy4", lambda eng, model, out: S.hy4_tokenizer_dir(model, out, eng, a=None, folder=model.parent, own=True, data=model.parent)),
        ("ling32", lambda eng, model, out: S.ling32_tokenizer_dir(model, out, eng, model.parent)),
        ("inkling", lambda eng, model, out: S.inkling_tokenizer_dir(argparse.Namespace(), model, model.parent, out, eng, True, data=model.parent)),
    ):
        d = tmp / ("tok-" + label)
        d.mkdir()
        model = d / "model.strata"
        model.write_bytes(b"STRATA\x00\x01")
        eng = d / {"hy4": hy4_family.EXE, "ling32": ling32_family.EXE, "inkling": inkling_family.EXE}[label]
        eng.write_bytes(b"exe")
        try:
            with mock.patch.object(S, "download", side_effect=SystemExit(1)):
                call(eng, model, d / "pack" / "tokenizer")
            got += 1
        except BaseException:  # noqa: BLE001 - the recorder holds whatever ran before it stopped
            got += 1
    return got


def _mac_tools_in_a_control_folder(S, guard: Guard) -> None:
    """The Mac install runs metal/tools/*.py of the app's Control folder: with ROOT being that folder (no engine/ beside it) the guard must let them through."""
    with tempfile.TemporaryDirectory(prefix="gate-ctl-") as tmp:
        root = Path(tmp) / "Control"
        for sub in ("tools", "metal/tools"):
            (root / sub).mkdir(parents=True)
        names = {"metal/tools": ("metal_repack.py", "stream_experts.py"), "tools": ("iq_pack.py", "mtp_fetch.py", "mtp_pack.py", "mtp_rt.py", "strata_tokenizer.py", "qwen4_split_gguf.py")}
        for sub, files in names.items():
            for f in files:
                (root / sub / f).write_text("# stand-in", encoding="utf-8")
        with mock.patch.object(S, "ROOT", root):
            tools_dir = S.mac_tools_dir()
            for sub, files in names.items():
                for f in files:
                    path = (tools_dir / f) if sub == "metal/tools" else (root / "tools" / f)
                    guard.check([sys.executable, str(path), "--check"], "recorder", " (a Control-shaped folder)")


# ------------------------------------------------------------------------------------------------ stage: plans

def app_settings(family: str, md: dict, qwen4_family) -> dict:
    """Every setting the app can send for a model, by name: the value lists of the Models screen (app/host NativeModels.tsx, native-control.mjs installArgs)."""
    is_q4 = bool(md.get("qwen4"))
    is_glimmer = bool(md.get("glimmer"))
    if is_q4:
        kv = sorted({w for words in qwen4_family.KV_CHOICES.values() for w in words})
    elif is_glimmer:
        from strata_control import glimmer_family
        kv = list(glimmer_family.KV_FORMATS)
    else:
        kv = ["int8", "fp16", "q4_0", "k8v4"]
    effort = ["off", "low", "high", "xhigh"] if is_q4 else (["low", "medium", "high", "xhigh"] if is_glimmer else [])
    return {"vision": ["yes", "no", "gpu", "cpu"], "kv": kv, "mtp": ["on", "off"], "drafter": ["mtp", "dflash2"], "low_ram": ["auto", "resident", "mmap"],
            "context": [8192, 65536, 131072, 262144, 524288, 1048576], "backend": ["auto"], "tier": ["A", "B", "C"] if md.get("ling32") else [],
            "loop": ["on", "off"] if is_q4 else [], "effort": effort, "ple": ["q4", "q8"] if is_q4 else []}


class _Parsed(Exception):
    def __init__(self, ns):
        self.ns = ns


def setup_parses(S, args: list) -> str | None:
    """None when setup.main()'s own argument parser takes `args` (the plan's arguments), else the parser's complaint.  main() runs up to its parse_args() and stops there."""
    import argparse as ap_mod
    original = ap_mod.ArgumentParser.parse_args

    def parse(self, a=None, namespace=None):
        raise _Parsed(original(self, a, namespace))
    err = io.StringIO()
    saved = sys.argv
    sys.argv = ["setup.py", *[str(x) for x in args]]
    try:
        with mock.patch.object(ap_mod.ArgumentParser, "parse_args", parse), contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            S.main()
        return "setup.main() returned before it parsed the arguments"
    except _Parsed:
        return None
    except SystemExit as e:
        return (err.getvalue().strip().splitlines() or [f"exit {e.code}"])[-1][:200]
    finally:
        sys.argv = saved


# Independent release expectations: an omitted size must fail the gate, too.
MAC_DS_OFFERED = ("IST-DAS-2.00bpw", "IST-DAS-2.25bpw", "UD-IQ1_S", "UD-IQ1_M", "ISTA-DAS-Coder")
MAC_DS_UNAVAILABLE = ("IQ2_XXS-1214", "IST-DAS-1.75bpw", "UD-Q8_K_XL")


def _check_mac_deepseek(s, hw, models, families, reader):
    """Check the advertised sizes and reader before exercising both sides of the install boundary."""
    if "deepseek41" not in families or set(s.sizes_of(models, "deepseek41")) != set(MAC_DS_OFFERED + MAC_DS_UNAVAILABLE):
        line("plans", False, f"Mac DeepSeek ({reader}): the release size inventory changed")
    rows = [row for row in s.model_table(hw) if row["family"] == "deepseek41"]
    if len(rows) != 1 or rows[0].get("available") is False:
        line("plans", False, f"Mac DeepSeek ({reader}): missing, duplicated or unavailable family")
        return
    sizes = rows[0].get("sizes", [])
    if sorted(row["model"] for row in sizes) != sorted(MAC_DS_OFFERED):
        line("plans", False, f"Mac DeepSeek ({reader}): unexpected advertised sizes {[row['model'] for row in sizes]}")
    pictures = reader != "text"
    for row in sizes:
        if row.get("images") is not pictures or row.get("images_reader") != ("none" if reader == "text" else "gpu"):
            line("plans", False, f"Mac DeepSeek ({reader}): incorrect reader for {row['model']}")


def stage_plans(S, root: Path) -> None:
    import strata_mcp as M
    from strata_control import dsv41_engine, qwen4_family
    refusals_seen: dict = {}
    planned: set = set()
    failed: dict = {}
    plans = parsed = 0
    mac_plans = mac_refusals = 0
    profiles = [(name, hw, "text" if name == "mac-64gb" else None) for name, hw in PROFILES.items()]
    profiles.extend(("mac-64gb", PROFILES["mac-64gb"], state) for state in ("vision", "missing"))
    for pname, hw, reader in profiles:
        with tempfile.TemporaryDirectory(prefix="gate-plan-") as tmp, contextlib.ExitStack() as stack:
            s = M.Strata(Path(tmp), root)
            t = M.Tools(s)
            if reader:
                # Test the real marker probe with tiny fixtures, independent of the build host's installed engine.
                probe = Path(tmp) / "metal-marker.bin"
                if reader != "missing":
                    probe.write_bytes(b"STRATA_DS4_METAL_VISION_V1" if reader == "vision" else b"text only")
                stack.enter_context(mock.patch.object(s, "dsv41_engine_exe", return_value=None if reader == "missing" else probe))
            with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=5000.0), contextlib.redirect_stdout(io.StringIO()):
                models, families, contexts, _src = s.tables()
                schema = next(d for d in t.defs() if d["name"] == "strata_install")["inputSchema"]
                if reader:
                    _check_mac_deepseek(s, hw, models, families, reader)
                for family in families:
                    mac_ds = bool(reader) and family == "deepseek41"
                    if reader in ("vision", "missing") and not mac_ds:
                        continue  # all other families were already exercised on this same Mac
                    for model in s.sizes_of(models, family):
                        md = s.own_size(family, model) or models.get(model) or {}
                        dims = app_settings(family, md, qwen4_family)
                        app_default = {"vision": "yes", "kv": "int8", "low_ram": "auto", "context": 131072}
                        cases = [("nothing chosen", {}), ("the app's defaults", dict(app_default))]
                        for dim, values in dims.items():
                            cases += [(f"{dim}={v}", {**app_default, dim: v}) for v in values]
                        if md.get("qwen4"):
                            cases += [("pictures yes, MTP off, kv fp16", {**app_default, "mtp": "off", "kv": "fp16"})]
                        if mac_ds and reader == "text" and model in MAC_DS_OFFERED:
                            # Keep every original request as a negative control and also plan the text-only settings.
                            cases += [(f"text / {label}", {**a, "vision": "no"}) for label, a in cases
                                      if a.get("vision") == "yes" and not label.startswith("vision=")]
                        for label, args in cases:
                            if pname == "mac-64gb" and ("kv" in label or "low_ram" in label or "backend" in label or "drafter" in label):
                                continue                              # the Mac's plan drops these (setup says so); the app does not offer them there
                            refusal = None
                            if mac_ds:
                                label = f"{reader} / {label}"
                                if model in MAC_DS_UNAVAILABLE:
                                    refusal = f"{model} is not offered on a Mac: DeepSeek runs there as " + " or ".join(MAC_DS_OFFERED)
                                elif reader == "text" and args.get("vision") in ("yes", "gpu", "cpu"):
                                    refusal = dsv41_engine.MAC_TEXT_LINE + " Use vision=no."
                            schema_ok = False
                            try:
                                call = {"family": family, "model": model, **args}
                                M.check_schema(schema, dict(call))
                                schema_ok = True
                                plan, argv = t.install_plan(call["family"], call["model"], call.get("context"), call.get("vision"), call.get("kv"), call.get("gpu"), None, call.get("backend"),
                                                            call.get("low_ram"), None, None, None, call.get("drafter"), call.get("mtp"), None, call.get("tier"), call.get("ple"), call.get("effort"),
                                                            call.get("loop"))
                                if refusal:
                                    failed.setdefault((family, model, "unexpectedly accepted unsupported Mac request"), []).append(label)
                                elif mac_ds:
                                    expected = "no" if reader == "text" else args.get("vision", "yes")
                                    words = [argv[i + 1] for i, word in enumerate(argv) if word == "--vision"]
                                    if plan.get("images") != expected or words != [expected]:
                                        failed.setdefault((family, model, f"expected --vision {expected} in plan and argv"), []).append(label)
                                    mac_plans += 1
                                plans += 1
                                planned.add((pname, family))
                            except M.ToolError as e:
                                if schema_ok and ((mac_ds and refusal is not None and str(e) == refusal) or
                                                  (not mac_ds and any(re.search(p, str(e)) for p in LEGIT_PLAN_REFUSALS.get(pname, ())))):
                                    if mac_ds:
                                        mac_refusals += 1
                                    refusals_seen[str(e)[:70]] = refusals_seen.get(str(e)[:70], 0) + 1
                                    continue
                                failed.setdefault((family, model, f"ToolError: {str(e)[:150]}"), []).append(f"{pname} / {label}")
                                continue
                            except Exception as e:  # noqa: BLE001
                                failed.setdefault((family, model, f"{type(e).__name__}: {str(e)[:150]}"), []).append(f"{pname} / {label}")
                                continue
                            problem = setup_parses(S, argv)
                            parsed += 1
                            if problem:
                                failed.setdefault((family, model, f"setup does not take the plan's arguments: {problem}"), []).append(f"{pname} / {label}: {' '.join(argv[:14])}")
    # Each offered size: 11 text-only and 2 x 14 picture-capable requests, plus 12 refusals.
    # Each unavailable size: all 14 requests refused in all three reader states.
    line("plans", mac_plans >= 195 and mac_refusals >= 186,
         f"Mac DeepSeek: {mac_plans} supported plans, {mac_refusals} expected refusals across three reader states")
    for family in INTEL_ARC_FAMILIES:
        if ("intel-arc-16gb", family) not in planned:
            line("plans", False, f"intel-arc-16gb / {family}: no size could be planned on an Intel Arc card (the app's Arc route is gone or refuses everything)")
    grouped: dict = {}
    for (family, model, text), cases in sorted(failed.items()):
        grouped.setdefault((family, text), []).append((model, cases))
    for (family, text), rows in sorted(grouped.items()):
        n = sum(len(c) for _m, c in rows)
        line("plans", False, f"{family} ({', '.join(m for m, _c in rows[:4])}{', ...' if len(rows) > 4 else ''}): {text}   [{n} case(s), e.g. {rows[0][1][0]}]")
    if not stage_failed("plans"):
        line("plans", True, f"{plans} plans over {len(PROFILES)} machines raised nothing, {parsed} argument lists parsed by setup; {sum(refusals_seen.values())} refusals for what a machine cannot do")


# ------------------------------------------------------------------------------------------------ stage: config-ready, own-folders

def stage_config_ready(S, root: Path) -> None:
    import strata_mcp as M
    from strata_control import qwen4_family as Q
    for build in Q.GGUF_BUILDS:
        with tempfile.TemporaryDirectory(prefix="gate-cfg-") as tmp:
            tmp = Path(tmp)
            folder, state = tmp / "models", tmp / "state"
            folder.mkdir()
            state.mkdir()
            files = Q.gguf_files(build)
            shard2 = folder / files["shard2"][0].rsplit("/", 1)[-1]
            trunk = folder / Q.gguf_trunk_view(build)
            pack = tmp / "packs" / "pack"
            profile = folder / Q.GGUF_PROFILE_FILE
            for f in (folder / files["shard1"][0].rsplit("/", 1)[-1], shard2, trunk, profile):          # what ONE quant's install leaves: its own first shard, the shared PLE shard (named for Q4_K_XL), its trunk view
                f.write_bytes(b"x")
            pack.mkdir(parents=True)
            args = Q.gguf_engine_args(trunk, shard2, pack=pack, profile=profile, ctx=131072)
            cfg = {"exe": sys.executable, "args": args, "port": 8080, "model_name": Q.model_key(build), "arch": Q.ARCH}
            (state / f"strata-{Q.model_key(build)}.json").write_text(json.dumps(cfg), encoding="utf-8")
            s = M.Strata(state, root)
            desc = s.describe_config(s.configs()[0])
            if desc["ready"]:
                line("config-ready", True, f"{build}: the install's run config is ready with only its own files", quiet_ok=True)
            else:
                line("config-ready", False, f"{build}: the app calls the installed model not ready ({', '.join(Path(m).name for m in desc['missing_files'])}): it cannot be loaded")
    if not stage_failed("config-ready"):
        line("config-ready", True, f"{len(Q.GGUF_BUILDS)} Qwen4 GGUF quants: the run config of each is ready with only its own files")


def stage_own_folders(S) -> None:
    from strata_control import qwen4_family as Q
    def _no_download(*a, **k):
        raise SystemExit("unexpected download in stage_own_folders")
    quiet = dict(say=lambda *a, **k: None, ok=lambda *a, **k: None, warn=lambda *a, **k: None, verify_sha256=lambda *a, **k: None, download=_no_download)
    for build in Q.GGUF_BUILDS:
        with tempfile.TemporaryDirectory(prefix="gate-own-") as tmp:
            folder = Path(tmp)
            (folder / Q.gguf_files(build)["shard1"][0]).write_bytes(b"x")
            shard2_name = Q.gguf_files(build)["shard2"][0].rsplit("/", 1)[-1] if build in Q.ATOMIC_BUILDS else f"Qwen4-35B-A3B-{build}-00002-of-00002.gguf"
            (folder / shard2_name).write_bytes(b"x")        # Unsloth's / AtomicChat's folder of that quant: shard 2 under its own-folder name
            a = argparse.Namespace(gguf_dir=str(folder), models_dir=None)
            for role in ("shard1", "shard2"):
                try:
                    with mock.patch.multiple(S, **quiet), contextlib.redirect_stdout(io.StringIO()):
                        S.qwen4_gguf_fetch(a, role, folder, True, build)
                except SystemExit:
                    line("own-folders", False, f"{build}: setup stops on the person's own Unsloth folder (its {role} is there under Unsloth's own name)")
                except Exception as e:  # noqa: BLE001
                    line("own-folders", False, f"{build} {role}: {type(e).__name__}: {str(e)[:120]}")
    if not stage_failed("own-folders"):
        line("own-folders", True, "own Unsloth folders of every Qwen4 quant are accepted")


# ------------------------------------------------------------------------------------------------ stage: install tests under the guard

def stage_install_tests(root: Path, scratch: Path) -> None:
    out = scratch / "guard-audit.json"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]), STRATA_GUARD_AUDIT_OUT=str(out), PYTHONDONTWRITEBYTECODE="1")
    env.pop("STRATA_CONTROL_INSTALL", None)                      # the tests import setup in their own mode: the plugin switches CONTROL on around each guard check
    tests = [t for t in INSTALL_TESTS if (root / t).exists()]
    cmd = [sys.executable, "-B", "-m", "pytest", "-p", "app_guard_plugin", "-p", "no:cacheprovider", "-q", "--no-header", *tests]
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, errors="replace", timeout=1500)
    if not out.exists():
        line("install-tests", False, "the guard audit wrote no result: " + " | ".join((r.stdout + r.stderr).strip().splitlines()[-3:])[:300])
        return
    data = json.loads(out.read_text(encoding="utf-8"))
    bad = 0
    for row in data["refused"]:
        key = (row["error"], row["argv"])
        if key in ALLOWED_TEST_REFUSALS:
            continue
        bad += 1
        line("install-tests", False, f"the app's install refuses `{row['argv']} ...` ({row['error']}) in {row['count']} install test(s), e.g. {row['tests'][0]}")
    if not bad:
        line("install-tests", True, f"{data['checked_argv']} install steps of {len(tests)} test files went through the app guard; {len(data['refused'])} refusals, all listed non-app ones")


# ------------------------------------------------------------------------------------------------ main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(REPO / "terminal"), help="the folder that holds setup.py, tools/, strata_control/, data/ (the Control's root, or terminal/ of a checkout)")
    ap.add_argument("--skip-tests", action="store_true", help="leave out the install-tests stage (about 2 minutes)")
    ap.add_argument("--json", help="write the findings to this file")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    with tempfile.TemporaryDirectory(prefix="strata-app-gate-") as scratch:
        scratch = Path(scratch)
        pin_environment(scratch)
        sys.path.insert(0, str(root / "tools"))
        sys.path.insert(0, str(root))
        try:
            import setup as S  # noqa: E402
        except Exception as e:  # noqa: BLE001
            line("control-mode", False, f"setup.py cannot be imported from {root}: {type(e).__name__}: {e}")
            return report(a)
        line("control-mode", S.CONTROL is True, "setup.CONTROL is true (STRATA_CONTROL_INSTALL=1): the app's install mode")
        stages = [("run-sites", lambda: stage_run_sites(S)), ("recorder", lambda: stage_recorder(S)), ("plans", lambda: stage_plans(S, root)),
                  ("config-ready", lambda: stage_config_ready(S, root)), ("own-folders", lambda: stage_own_folders(S))]
        if not a.skip_tests:
            stages.append(("install-tests", lambda: stage_install_tests(root, scratch)))
        for name, fn in stages:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - a stage that cannot run is a failure, never a silent pass
                import traceback
                line(name, False, f"the stage could not run: {type(e).__name__}: {e}")
                traceback.print_exc()
        return report(a)


def report(a) -> int:
    bad = sum(1 for _s, ok, _m in FINDINGS if not ok)
    if a.json:
        Path(a.json).write_text(json.dumps([{"stage": s, "ok": ok, "message": m} for s, ok, m in FINDINGS], indent=1), encoding="utf-8")
    print("APP-MODE-INSTALL-GATE-OK" if not bad else f"APP-MODE-INSTALL-GATE-FAILED ({bad})", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
