"""The `stradata` command.

    stradata ui                  the in-terminal app (also: stradata with no command)
    stradata models              the models in the models folder, what each has and needs
    stradata plan [MODEL]        how a model would run on this machine (cards, memory, engine arguments); nothing starts
    stradata start [MODEL]       serve a model in the background (the last one, or the only one, when none is named)
    stradata serve [MODEL]       the same in the foreground: the server's lines are shown, Ctrl+C stops it
    stradata stop                stop the model being served
    stradata status              what is being served, at which address, and how fast
    stradata install-engine      install or update the engine for this machine's cards (Strata's signed release feed)
    stradata fetch MODEL         download a model's missing companion files (tokenizer, draft layer, picture reader)
    stradata system              this machine's cards, processor and memory
    stradata paths               where the settings, logs and models are
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from stradata import TITLE, __version__


def _settings():
    from stradata import settings
    s = settings.load()
    for problem in s.problems:
        print(f"stradata: {problem}", file=sys.stderr)
    return s


def _scan(s):
    from stradata import discovery, paths
    roots = [s.models_dir()]
    extra = []
    if s.get("scan_strata_models"):
        sm = paths.strata_models_dir()
        roots.append(sm)
        extra.append(sm / "qwen4-35b-a3b")
    return discovery.scan(roots, extra_companion_dirs=extra)


def _pick(result, s, name: str | None):
    if name:
        exact = result.by_id(name)
        if exact:
            return exact
        low = name.lower()
        hits = [m for m in result.models if low in m.id.lower() or low in str(m.main.path).lower()]
        if len(hits) == 1:
            return hits[0]
        raise SystemExit(f"stradata: {'no model' if not hits else 'several models'} match '{name}'. `stradata models` lists them.")
    last = s.state.get("last_model")
    if last and result.by_id(last):
        return result.by_id(last)
    ready = [m for m in result.models if m.can_start()]
    if len(ready) == 1:
        return ready[0]
    raise SystemExit("stradata: name the model (`stradata models` lists them).")


def cmd_models(a) -> int:
    from stradata import paths
    s = _settings()
    r = _scan(s)
    if a.json:
        print(json.dumps([{"id": m.id, "format": m.format, "family": m.family, "tier": m.tier, "can_start": m.can_start(), "vision": m.has_vision_files,
                           "files": [str(f.path) for f in m.files], "missing": m.missing, "notes": m.notes, "reason": m.reason} for m in r.models], indent=1))
        return 0
    print(f"Models folder: {paths.shown(s.models_dir())}")
    if not r.models:
        print("  No models found. Put each model in its own folder there, for example:")
        print("    ~/stradata/models/Qwen4-35B-A3B-Ultra-abliterated/Qwen4-35B-A3B-Ultra-abliterated.strata")
        print("    ~/stradata/models/Qwen4-35B-A3B-Ultra-abliterated/Qwen4-35B-A3B-PLE-Q8_0.gguf")
        return 0
    for m in r.models:
        mark = "ready" if m.can_start() else ("missing files" if m.supported else "not supported")
        vision = " [vision]" if m.has_vision_files else ""
        print(f"  {m.id}{vision}  ({m.format}, {m.model_bytes / 1e9:.1f} GB, {mark})")
        for f in m.files:
            print(f"      {f.role:7} {f.name}" + (f" ({f.quant})" if f.quant else ""))
        for x in m.missing:
            print(f"      MISSING {x}")
        if m.reason:
            print(f"      {m.reason}")
    return 0


def _plan(a, s=None):
    from stradata import engine as E, hardware as H, planner as P
    s = s or _settings()
    r = _scan(s)
    ms = _pick(r, s, a.model)
    hw = H.detect()
    eng = E.find(hw.backend if hw.backend in ("hip", "cuda") else None)
    return s, ms, hw, eng, P.plan(ms, hw, eng, s.effective(ms.id))


def cmd_plan(a) -> int:
    s, ms, hw, eng, pl = _plan(a)
    print(f"{ms.id}: {pl.headline()}")
    print(f"  engine: {eng.label}")
    for cp in pl.card_plans:
        parts = ", ".join(f"{k} {v:.1f}" for k, v in cp.bar() if v > 0.05)
        print(f"  {cp.gpu.short} ({cp.free_gib:.1f} GiB free): {parts} GiB; experts on the card {cp.experts_frac:.0%}")
    if pl.ram:
        print(f"  RAM: experts {pl.ram['experts_pinned_gib']:.1f} + PLE table {pl.ram['ple_gib']:.1f} + system {pl.ram['system_gib']:.1f} "
              f"= {pl.ram['need_gib']:.1f} of {pl.ram['total_gib']:.1f} GiB")
    print(f"  sampling ({pl.sampling_view.get('source')}): thinking {pl.sampling_view.get('thinking')}, no thinking {pl.sampling_view.get('instruct')}")
    print("  engine arguments: " + " ".join(pl.args))
    for c, extra in pl.replica_args.items():
        print(f"    replica on GPU{c}: " + " ".join(extra))
    for w in pl.errors:
        print(f"  ERROR {w}")
    for w in pl.warnings:
        print(f"  warning: {w}")
    for w in pl.notes:
        print(f"  note: {w}")
    return 0 if pl.ok else 1


def _endpoint_lines(state) -> list[str]:
    from stradata import hardware as H
    port = state.get("port") or 8080
    host = state.get("host") or "0.0.0.0"
    out = [f"http://127.0.0.1:{port}/v1"]
    if host in ("0.0.0.0", "::", ""):
        out += [f"http://{ip}:{port}/v1" for ip in H.lan_addresses()]
    return out


def cmd_start(a, foreground: bool = False) -> int:
    from stradata import session, supervisor
    if supervisor.running():
        print("stradata: a model is already being served (stradata status; stradata stop)", file=sys.stderr)
        return 1
    s, ms, hw, eng, pl = _plan(a)
    try:
        prep = session.prepare(ms, hw, eng, s.effective(ms.id))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"stradata: {ms.id} cannot start: {exc}", file=sys.stderr)
        return 1
    s.remember("last_model", ms.id)
    s.save()
    state = session.start(prep)
    print(f"{TITLE}: loading {ms.id} — {prep.plan.headline()}")
    print(f"  run config: {prep.config_path}\n  server log: {state['server_log']}")
    if not foreground and not a.wait:
        print("  The endpoint answers once the model is loaded: " + ", ".join(_endpoint_lines(state)))
        return 0
    return _follow(state, until_ready=not foreground)


def _follow(state, until_ready: bool) -> int:
    from stradata import session, supervisor
    prog = session.Progress()
    followers = [("server", supervisor.LogFollower(state["server_log"]))]
    followers += [(p.name, supervisor.LogFollower(p)) for p in session.engine_logs(state)]
    try:
        while True:
            for name, f in followers:
                for line in f.read():
                    prog.feed(name, line)
                    if name == "server" or not until_ready:
                        print(line)
            if prog.ready and until_ready:
                print("Ready: " + ", ".join(_endpoint_lines(state)))
                return 0
            if not supervisor.alive(state["pid"]):
                print("stradata: the server ended" + (f": {prog.errors[-1]}" if prog.errors else "") + f" (log: {state['server_log']})", file=sys.stderr)
                return 1
            time.sleep(0.3)
    except KeyboardInterrupt:
        if not until_ready:
            print("\nstopping ...")
            supervisor.stop()
        return 130


def cmd_serve(a) -> int:
    a.wait = True
    code = cmd_start(a, foreground=True)
    return code


def cmd_stop(a) -> int:
    from stradata import supervisor
    if not supervisor.running():
        print("Nothing is being served.")
        return 0
    print("Stopping the server ...")
    ok = supervisor.stop()
    print("Stopped." if ok else "The server did not stop; see the log.")
    return 0 if ok else 1


def cmd_status(a) -> int:
    from stradata import client, supervisor
    st = supervisor.running()
    if not st:
        print("Nothing is being served. Start a model: stradata ui (or stradata start MODEL)")
        return 3
    c = client.Client(st.get("port") or 8080, st.get("api_key") or "")
    h = c.health()
    up = time.time() - float(st.get("started_at") or time.time())
    print(f"{st.get('model_name')}: {'serving' if h else 'loading'} for {int(up // 60)} min {int(up % 60)} s ({st.get('summary', '')})")
    for line in _endpoint_lines(st):
        print(f"  {line}")
    if h:
        stat = c.status() or {}
        print(f"  context {h.get('max_context')}, pictures {'on' if h.get('images') else 'off'}, "
              f"{'busy: ' + str(stat.get('phase')) if stat.get('busy') else 'idle'}"
              + (f", {stat.get('tokens_per_s')} tok/s" if stat.get("tokens_per_s") else ""))
    return 0


def cmd_install_engine(a) -> int:
    from stradata import engine as E, settings
    s = settings.load()
    info = E.install(s.get("feed") or None, emit=print, progress=lambda pct: print(f"\r  {pct}%", end="", flush=True))
    print()
    print(f"Engine: {info.label}" if info.found else f"No engine: {info.problem}")
    return 0 if info.found else 1


def cmd_fetch(a) -> int:
    from stradata import fetch
    s = _settings()
    ms = _pick(_scan(s), s, a.model)
    if not ms.downloadable:
        print(f"{ms.id}: nothing to download.")
        return 0
    for rel, role, size in ms.downloadable:
        if role == "ple" and not a.ple:
            print(f"  skipping the PLE table ({size / 1e9:.1f} GB); add --ple to download it")
            continue
        fetch.fetch_companion(rel, ms.folder, progress=lambda d, t: print(f"\r  {rel}: {d / 1e6:,.0f} / {(t or 0) / 1e6:,.0f} MB", end="", flush=True))
        print()
    return 0


def cmd_system(a) -> int:
    from stradata import engine as E, hardware as H
    hw = H.detect()
    print(f"{hw.system_name} ({hw.kernel}){', ' + hw.desktop if hw.desktop else ''}, host {hw.hostname}")
    print(f"CPU: {hw.cpu.name}, {hw.cpu.cores} cores / {hw.cpu.threads} threads{', AVX2' if hw.cpu.avx2 else ''}{', AVX-512' if hw.cpu.avx512 else ''}")
    lock = "unlimited" if hw.memory.memlock_limit is None else f"{hw.memory.memlock_limit / (1 << 20):.0f} MiB"
    print(f"RAM: {hw.memory.total_gib:.1f} GiB ({hw.memory.available / (1 << 30):.1f} free), memlock limit {lock}")
    for g in hw.gpus:
        print(f"GPU{g.index}: {g.name} {g.arch or ''} {g.vram_total_gib:.1f} GiB, {g.link or 'link ?'}{', drives a screen' if g.display else ''}"
              f"{', integrated' if g.integrated else ''}{', power ' + g.perf_level if g.perf_level else ''}")
    if not hw.gpus:
        print("No graphics card was found.")
    print(f"Engine build needed: {hw.backend}; installed: {E.find(hw.backend if hw.backend in ('hip', 'cuda') else None).label}")
    for n in hw.notes:
        print(f"note: {n}")
    return 0


def cmd_paths(a) -> int:
    from stradata import paths, settings
    s = settings.load()
    print(f"settings: {paths.settings_file()}\ndata:     {paths.data_home()}\nlogs:     {paths.logs_dir()}\nmodels:   {s.models_dir()}")
    return 0


def cmd_ui(a) -> int:
    try:
        from stradata.tui.app import run
    except ImportError as exc:
        print(f"stradata: the in-terminal app needs the 'textual' package ({exc}). The Strata Terminal ships it; "
              f"else: {sys.executable} -m pip install textual", file=sys.stderr)
        return 5
    return run()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stradata", description=f"{TITLE} {__version__}: load models from a folder and serve them on this machine's graphics cards.")
    ap.add_argument("--version", action="version", version=f"stradata {__version__}")
    sp = ap.add_subparsers(dest="cmd")
    sp.add_parser("ui", help="the in-terminal app (default)")
    m = sp.add_parser("models", help="the models in the models folder")
    m.add_argument("--json", action="store_true")
    for name, helptext in (("plan", "how a model would run here"), ("start", "serve a model in the background"), ("serve", "serve a model in the foreground")):
        p = sp.add_parser(name, help=helptext)
        p.add_argument("model", nargs="?")
        if name == "start":
            p.add_argument("--wait", action="store_true", help="wait until the model is loaded")
    sp.add_parser("stop", help="stop the model being served")
    sp.add_parser("status", help="what is being served")
    sp.add_parser("install-engine", help="install or update the engine")
    f = sp.add_parser("fetch", help="download a model's missing companion files")
    f.add_argument("model", nargs="?")
    f.add_argument("--ple", action="store_true", help="also the PLE table (21.8 GB) when it is missing")
    sp.add_parser("system", help="this machine's cards, processor and memory")
    sp.add_parser("paths", help="where the files are")
    a = ap.parse_args(argv)
    handlers = {"models": cmd_models, "plan": cmd_plan, "start": cmd_start, "serve": cmd_serve, "stop": cmd_stop, "status": cmd_status,
                "install-engine": cmd_install_engine, "fetch": cmd_fetch, "system": cmd_system, "paths": cmd_paths, "ui": cmd_ui, None: cmd_ui}
    if getattr(a, "cmd", None) in ("start",) and not hasattr(a, "wait"):
        a.wait = False
    return handlers[a.cmd](a)
