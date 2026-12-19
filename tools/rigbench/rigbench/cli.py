"""Command line: rigbench init | check | run | report | compare | list | ui"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from . import __version__, config, report, runner


def ints(text: str) -> list[int]:
    out = []
    for p in text.split(","):
        p = p.strip().lower()
        if p:
            out.append(int(float(p[:-1]) * 1024) if p.endswith("k") else int(p))
    return out


def build_settings(a) -> dict:
    s = {"thinking": a.thinking, "request_timeout": a.timeout}
    if a.quick:
        s["speed"] = {"prompt_lengths": [512, 4096], "repeats": 1, "gen_tokens": 128}
        s["concurrency"] = {"levels": [1, 4], "gen_tokens": 128}
        s["needle"] = {"lengths": [4096], "depths": [0.5]}
    s.setdefault("speed", {})
    s.setdefault("concurrency", {})
    s.setdefault("needle", {})
    s["capability"] = {"allow_code_exec": a.allow_code_exec, "max_tokens": a.cap_tokens}
    if a.lengths:
        s["speed"]["prompt_lengths"] = ints(a.lengths)
    if a.repeats:
        s["speed"]["repeats"] = a.repeats
    if a.gen:
        s["speed"]["gen_tokens"] = s["concurrency"]["gen_tokens"] = a.gen
    if a.levels:
        s["concurrency"]["levels"] = ints(a.levels)
    if a.needle_lengths:
        s["needle"]["lengths"] = ints(a.needle_lengths)
    if a.max_context:
        s["max_context"] = a.max_context
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rigbench", description="Benchmark and test an LLM server over SSH.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", type=Path, help=f"settings file (default {config.CONFIG})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="write an example settings file to edit")
    for name in ("check", "run"):
        p = sub.add_parser(name, help="test the connection" if name == "check" else "run benchmarks")
        p.add_argument("--profile", "-p")
        p.add_argument("--server", "-s")
    r = sub.choices["run"]
    r.add_argument("--suites", default=",".join(runner.DEFAULT_SUITES),
                   help=f"comma list from {','.join(runner.ALL_SUITES)} (default: %(default)s)")
    r.add_argument("--label", default="", help="a name for this run, e.g. 'qwen q2 tp2'")
    r.add_argument("--start", action="store_true", help="start the server with its 'start' command first")
    r.add_argument("--stop-after", action="store_true", help="stop the server with its 'stop' command at the end")
    r.add_argument("--model", help="model id to request (default: the first the server lists)")
    r.add_argument("--model-file", help="a model from the library (see: rigbench models); copied to the server if "
                                        "needed and passed to the start command as {model}")
    r.add_argument("--quick", action="store_true", help="a short run (a few minutes) to try the setup")
    r.add_argument("--lengths", help="speed: prompt lengths, e.g. 512,2k,8k,32k")
    r.add_argument("--repeats", type=int, help="speed: runs per length (default 3)")
    r.add_argument("--gen", type=int, help="new tokens per speed/parallel request (default 256)")
    r.add_argument("--levels", help="parallel requests to try, e.g. 1,2,4,8,16")
    r.add_argument("--needle-lengths", help="recall: prompt lengths, e.g. 4k,16k,64k")
    r.add_argument("--max-context", type=int, help="skip prompts longer than this (if the server does not say)")
    r.add_argument("--thinking", choices=["default", "on", "off"], default="default",
                   help="send enable_thinking to the chat template (Qwen-style models)")
    r.add_argument("--cap-tokens", type=int, default=4096, help="capability: new tokens per answer (default 4096)")
    r.add_argument("--allow-code-exec", action="store_true",
                   help="capability: run the model's code on THIS computer in a separate Python with a 10 s limit")
    r.add_argument("--timeout", type=float, default=900, help="seconds per request (default 900)")
    r.add_argument("--open", action="store_true", help="open the report when done")
    p = sub.add_parser("report", help="rebuild the report of a run folder")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("compare", help="one page comparing several runs")
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("-o", "--output", type=Path)
    sub.add_parser("list", help="list saved runs")
    p = sub.add_parser("models", help="the model library: list, scan folders, copy a model to the server")
    p.add_argument("action", choices=["list", "scan", "copy"])
    p.add_argument("model_id", nargs="?")
    p.add_argument("--profile", "-p")
    sub.add_parser("app", help="open the desktop app (needs: pip install pywebview keyring)")
    p = sub.add_parser("ui", help="open the app in the browser")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "init":
        path = a.config or config.CONFIG
        if Path(path).exists():
            print(f"{path} already exists; edit it.")
        else:
            config.save(config.EXAMPLE, path)
            print(f"wrote {path}\nEdit 'ssh.host' (and 'user') and the server commands, then: rigbench check")
        return 0
    cfg = config.load(a.config)
    if a.cmd == "check":
        res = runner.check(cfg, a.profile, a.server)
        return 0 if res.get("ssh") else 1
    if a.cmd == "run":
        wanted = [x.strip() for x in a.suites.split(",") if x.strip()]
        bad = [x for x in wanted if x not in runner.ALL_SUITES]
        if bad:
            ap.error(f"unknown suite(s): {', '.join(bad)}")
        out = runner.run(cfg, a.profile, a.server, wanted, build_settings(a), a.label, a.start, a.stop_after, a.model,
                         model_id=a.model_file)
        if a.open:
            webbrowser.open((out / "report.html").as_uri())
        run = json.loads((out / "run.json").read_text(encoding="utf-8"))
        return 1 if run.get("errors") else 0
    if a.cmd == "report":
        report.write(a.folder)
        print(a.folder / "report.html")
        return 0
    if a.cmd == "compare":
        out = a.output or (config.runs_dir(cfg) / "compare.html")
        print(report.compare(a.folders, out))
        return 0
    if a.cmd == "list":
        for d in sorted(config.runs_dir(cfg).iterdir()):
            if (d / "run.json").exists():
                h = report.headline(json.loads((d / "run.json").read_text(encoding="utf-8")))
                print(f"{d.name:<50} decode {h.get('decode_short')}  capability {h.get('capability')}")
        return 0
    if a.cmd == "models":
        from . import models
        _, prof = config.profile(cfg, a.profile)
        if a.action == "scan":
            for src in prof.get("model_sources") or []:
                res = models.scan(cfg, prof, src)
                print(f"{src['name']}: {len(res['models'])} models" + (f" ({res['error']})" if res["error"] else ""))
        elif a.action == "copy":
            if not a.model_id:
                ap.error("give a model id from: rigbench models list")
            print(runner.prepare_model(cfg, prof, a.model_id)[1])
        else:
            lib = models.library(prof)
            there = models.on_server(cfg, prof, lib) if lib else {}
            for m in lib:
                print(f"{m['id']}  {m['name']:<48} {m['format']:<12} {m['size'] / 2**30:7.1f} GiB  "
                      f"{'on server' if m['id'] in there else m['source']}")
        return 0
    if a.cmd == "app":
        from . import desktop
        return desktop.main(["--config", str(a.config)] if a.config else [])
    if a.cmd == "ui":
        from . import ui
        ui.serve(a.config, a.port, open_browser=not a.no_browser)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
