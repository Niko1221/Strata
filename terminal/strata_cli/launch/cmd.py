"""The `strata launch` and `strata connect` commands: the flags, the plain-text (no TUI) run, and the hand-over to the TUI."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from strata_cli.launch import settings as S
from strata_control import qwen4_family
from strata_cli.launch.catalog import pick_row

EXAMPLES = """\
examples:
  strata launch                                    open the guided screens (saved presets, then set up from the beginning)
  strata launch --preset "IQ3_XXS 128K"            start a saved preset (opens the monitor)
  strata launch --model iq3_xxs --context 128k --parallel 4 --vision off --tune quick \\
                --access lan --port 8080 --save-preset "Office" --no-tui
                                                   set everything on the command line, serve, print the address
  strata launch --model-path /data/models/IQ3_XXS --no-tui
                                                   use model files you already have (a folder or one .gguf)
  strata launch --preset Office --set prefill=65536 --set STRATA_PIN_BY_NEED=1 --no-tui
                                                   change one advanced setting for this start
  strata launch --plan --model q2_0                show what would happen, change nothing
  strata launch --list-presets | --delete-preset NAME | --status | --stop [--preset NAME]
  strata connect                                   list the apps Strata can be connected to
  strata connect opencode --write                  write OpenCode's config for the running server (keeps a backup)
"""


PICTURE_WORDS = S.PICTURE_WORDS


def _choice(label: str, options: tuple[str, ...]):
    def convert(value: str) -> str:
        v = str(value).strip().lower()
        if v in options:
            return v
        near = S.closest(v, list(options))
        raise argparse.ArgumentTypeError(
            f"'{value}' is not {label}." + (f" Did you mean '{near}'?" if near else "") + f" Choose one of: {', '.join(options)}.")
    return convert


def _effort(value: str) -> str:
    from strata_control import qwen4_family
    low = str(value or "").strip().lower()
    if low in ("medium", "med"):
        return "medium"
    if low in ("no_think", "no-think", "nothink"):
        return "off"
    if low in ("max", "maximum"):
        return "xhigh"
    got = qwen4_family.effort_of(value)
    if got is None:
        raise argparse.ArgumentTypeError(f"'{value}' is not a thinking effort. Choose one of: {', '.join(qwen4_family.EFFORTS)}, medium.")
    return got


def _kv_resident(value: str) -> int:
    raw = str(value).strip().lower().replace(" ", "").replace("_", "").replace(",", "")
    if raw in ("0", "off", "none"):
        return 0
    try:
        return S.parse_context(raw)
    except ValueError:
        try:
            n = int(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{value}' is not a KV resident cell count. Use 0 (off) or a token count such as 16k, 32k, 32768.") from None
        if n < 0:
            raise argparse.ArgumentTypeError("--kv-resident must be 0 or a positive number of tokens.")
        return n


def _context(value: str) -> int:
    try:
        return S.parse_context(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _port(value: str) -> int:
    try:
        p = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a port number. Use a number from 1 to 65535, for example 8080.") from None
    if not 1 <= p <= 65535:
        raise argparse.ArgumentTypeError(f"port {p} does not exist. Use a number from 1 to 65535, for example 8080.")
    return p


def _tier(value: str) -> str:
    v = str(value).strip()
    word = "auto" if v.lower() == "auto" else v.upper()
    if word in S.TIER_MODES:
        return word
    raise argparse.ArgumentTypeError(f"'{value}' is not a memory tier. Choose one of: {', '.join(S.TIER_MODES)}.")


def _tp(value: str) -> str:
    try:
        return S.normalize_tp(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _positive_float(value: str) -> float:
    try:
        v = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a number of GiB. Write it like 12 or 24.5.") from None
    if not v > 0:
        raise argparse.ArgumentTypeError(f"{value} GiB is not a size. Use a number above 0.")
    return v


DISK_NOTICE_START = "The download is "


def drop_disk_notice_when_nothing_to_download(notes: list, left_gb: float | None) -> list:
    """The settings check works out a model's whole download against the free disk; when the model is already on this computer (nothing left to fetch, the plan says
    "Nothing to download") that line is wrong and is dropped (QA0234 boxia: "Nothing to download" beside "The download is 38 GB and the disk has N GB free")."""
    if left_gb is None or left_gb >= 0.05:
        return notes
    return [n for n in notes if not str(n.text).startswith(DISK_NOTICE_START)]


def _reserve_mib(value: str) -> int:
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("Use a non-negative whole number of MiB, for example 8192.")
    return int(value)


def _disk_free(catalog) -> float | None:
    """Free GB on the drive of the data folder (None when it cannot be told)."""
    try:
        import shutil
        base = Path(catalog.data_dir())
        while not base.exists() and base != base.parent:
            base = base.parent
        return shutil.disk_usage(base).free / 1e9
    except Exception:                                        # noqa: BLE001 - a hint only
        return None


def _vision_tokens(value: str) -> int:
    try:
        tokens = int(value)
        if tokens > 0:
            return tokens
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a positive number of image tokens, for example 1024.")


def _parallel(value: str) -> int:
    try:
        p = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a number of requests. Use 1 to 64, or leave it out to fit your card.") from None
    if not 1 <= p <= 64:
        raise argparse.ArgumentTypeError(f"{p} requests at once is outside what the engine can do. Use 1 to 64.")
    return p


def add_parsers(sp: argparse._SubParsersAction) -> list[argparse.ArgumentParser]:
    p = sp.add_parser(
        "launch", help="guided setup, serve and monitor (the screens), or the same with flags", epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Set up a model, tune it, start serving and watch it, in one place. With no flags it opens the guided screens: "
                    "start from a saved preset or set up from the beginning, one decision per screen. With flags it does the same "
                    "without asking, and opens the monitor (or, with --no-tui, prints the address and returns). "
                    "Presets are shared with the Strata app's profiles and tuning presets.")
    g = p.add_argument_group("what to run")
    g.add_argument("--preset", metavar="NAME", help="start a saved preset (other flags change it for this start)")
    g.add_argument("--model", metavar="NAME", help="the model size, e.g. iq3_xxs, q2_0, ud-q4_k_xl (any case)")
    g.add_argument("--family", metavar="NAME", help="the model family when a size is offered by several (qwen, swift, coder, ...)")
    g.add_argument("--dsv41-package", metavar="FILE", help=argparse.SUPPRESS)        # DeepSeek (no longer run): accepted, answered in plain words
    g.add_argument("--model-path", metavar="PATH", help="use model files you already have: a folder of shards, or one .gguf or .strata file (your own fine-tune, merge or quantization of a model Strata runs)")
    g.add_argument("--custom-label", metavar="NAME", help="with --model-path: the name your own build is listed under (default: the file's own name). It gets a run config of its own; the official build is never replaced and your files are never copied or deleted")
    g.add_argument("--engine-path", metavar="FILE", help="hy4-flash: locally built Strata engine (default: build-local-h20/strata or build/strata)")
    g.add_argument("--pack-path", metavar="DIR", help="hy4-flash: prepared pack (default: pack beside the GGUF); missing packs are prepared locally")
    g.add_argument("--engram", dest="engram_path", metavar="GGUF", help="hy4-flash: separate Engram GGUF file (e.g. ngram.gguf; auto-discovered beside single-file trunks)")
    g.add_argument("--engram-quant", choices=("bf16", "iq4_nl"), help="hy4-flash GSQ-RCO: Engram precision: bf16 (126.7 GB, default) or iq4_nl (35.6 GB / 33.2 GiB, saves ~91 GB)")
    g.add_argument("--expert-vram", type=float, metavar="GiB", help="hy4-flash: resident GPU expert budget")
    g.add_argument("--resident-experts", action=argparse.BooleanOptionalAction, default=None,
                   help="hy4-flash: split trunk experts across GPU and RAM (default: full host preload)")
    g.add_argument("--dfly-model", metavar="GGUF", help="hy4-flash external DFly2.1 Q8_0 draft GGUF (default ON when present beside model)")
    g.add_argument("--draft-tokens", type=int, metavar="N", help="hy4-flash: DFly2.1 / MTP speculative tokens per verify window (1..7)")
    g.add_argument("--data-dir", metavar="DIR", help="where downloaded model files are stored (default: Strata's data folder)")
    g.add_argument("--move-data", action="store_true",
                   help="with --data-dir: move the models you already have into the new folder. Without it nothing is moved: your models stay "
                        "where they are and stay usable, and the new folder gets the new downloads")
    g.add_argument("--context", type=_context, metavar="SIZE", help="how much text it remembers at once: 32k, 64k, 128k, 256k or a number of tokens")
    g.add_argument("--kv-resident", type=_kv_resident, metavar="CELLS", help="tokens of KV cache kept resident in VRAM (0 = off, or e.g. 16k, 32k; auto-engaged on tight VRAM at 128K+)")
    g.add_argument("--kv-grow", action=argparse.BooleanOptionalAction, default=None, help="elastic VMM KV cache growth (--kv-grow / --no-kv-grow) for Qwen4 and NemoChonk")
    g.add_argument("--kv", type=_choice("a memory format", S.KV_MODES), metavar="FORMAT", help="conversation memory format: int8 (default), q4_0 (half the memory), k8v4, fp16 (Inkling-2-Mini: fp16, fp8; CUDA also k8v8, k8v4)")
    g.add_argument("--vision", type=_choice("a picture setting", S.VISION_MODES), metavar="off|on|gpu|cpu",
                   help="let the model read pictures. Default: on when the model can read pictures and the engine has the picture reader. "
                        "'on' picks the reader by your graphics memory (NemoChonk: CPU under 40 GB discrete, GPU on 40 GB+ and unified memory; "
                        "other families: CPU under 24 GB, GPU from 24 GB); gpu / cpu choose one; off turns pictures off")
    g.add_argument("--vision-mode", type=_choice("a picture device", ("cpu", "gpu")), metavar="cpu|gpu",
                   help="choose where the picture encoder runs (cpu or gpu; alias for --vision cpu|gpu so users on 20 GB+ cards can move NemoChonk vision to GPU anytime)")
    g.add_argument("--vision-tokens", type=_vision_tokens, metavar="N",
                   help="maximum image tokens per picture when a separate picture reader is on, e.g. 1024")
    g.add_argument("--parallel", type=_parallel, metavar="N", help="requests answered at the same time, 1 to 64 (Inkling-2-Mini runs up to 64; the Qwen engine keeps 16 on NVIDIA and AMD cards and 8 elsewhere; Hy4-Flash answers one; default: fit to your graphics card; one request at a time with the DFlash2 drafter)")
    g.add_argument("--mtp", type=_choice("a draft layer setting", S.MTP_MODES), metavar="on|off|auto",
                   help="the draft layer that makes answers faster. off starts without it: about 1 GB less graphics memory and less RAM, "
                        "slower answers; use it when the engine stops at start on a small card or a PC with little RAM. Default: on. Ling-3.2-Air and Qwen4-35B-A3B: its MTP sidecar "
                        "(a file in the download set that drafts several tokens per step; the answer is the same; MIT licence) is auto by default: the engine decides at start whether it pays (loaded when the whole model is on the card, never in tier C, in tier B only over a fast link); not on a card of 12 GB or less; on forces it, off starts without it.")
    g.add_argument("--drafting", type=_choice("a drafting setting", (*S.DRAFTING_MODES, "dfly")), metavar="auto|mtp|dflash2|dfly|off",
                   help="which drafter guesses words ahead to make answers faster, one at a time: auto (recommended: DFlash2 for Qwen3.8-Flash-Next where the engine has it, "
                        "else the MTP), mtp, dflash2 (downloads its drafter once, 0.3 to 1.2 GB depending on the model; the size is shown before the download) or off. Hy4-Flash GGUF also accepts dfly with --dfly-model. Auto uses the MTP when several requests run at once; --drafting dflash2 runs with the --parallel count you set. "
                        "If DFlash2 cannot run (on a model it is not for, for example) the MTP is used alone and the start says why")
    g.add_argument("--draft", choices=("on", "off"), metavar="on|off",
                   help="Inkling-2-Mini only: on asks for the DFlash 2 drafter by name, so the engine loads it even where it would leave it out to keep the whole model "
                        "on the card (the start then says nothing about it); off starts without it. Same as --set draft=on. The other models ignore it")
    g.add_argument("--draft-vocab", type=_choice("a draft vocabulary", S.DRAFT_VOCAB_MODES), metavar="cjk|en|cyrillic|fr|latin",
                   help="which tokens the drafter may guess: cjk (the default: with Chinese, Japanese and Korean), en (English and code), "
                        "cyrillic, fr or latin (each with English and code). Without it Strata picks from this computer's languages")
    g.add_argument("--split-engine", type=_choice("a split-engine setting", S.SPLIT_MODES), metavar="auto|on|off",
                   help="NVIDIA, two or more cards: the engine that splits every layer across the cards (faster answers). auto (the default) uses it by itself "
                        "where it is supported and starts the normal layer split everywhere else; on asks for it and says in one line why it cannot run; "
                        "off never uses it. Your choice is saved with the preset")
    g.add_argument("--tp", type=_tp, metavar="auto|on|off|2|1",
                   help="Two identical cards: tensor parallelism across both GPUs (auto = engine decides, on/2 = enable TP=2, off/1 = disable TP). "
                        "Translated to each engine's native --tp syntax and saved with the preset")
    g.add_argument("--thinking", type=_choice("a thinking setting", S.THINKING_MODES), metavar="on|off",
                   help="Ling-3.2-Air, Qwen4-35B-A3B, and Hy4.1-Flash (same as --effort high | off): whether it thinks before it answers. off answers at once; on shows its thinking as reasoning_content first. "
                        "A request can still ask the other way (enable_thinking or reasoning_effort)")
    g.add_argument("--effort", type=_effort, metavar="off|low|high|xhigh",
                   help="Qwen4-35B-A3B, Hy4.1-Flash, NemoChonk, and Muse-Glimmer: how hard it thinks before it answers. high is the default; off (or no_think) answers at once; low/max apply on models whose template supports them. "
                        "--thinking on means high, --thinking off means off. A request can still ask for another level (reasoning_effort)")
    g.add_argument("--loop", type=_choice("a Loop setting", S.LOOP_MODES), metavar="on|off",
                   help="Qwen4-35B-A3B only, Strata's own builds: Loop (2 steps). " + qwen4_family.LOOP_WORDS.replace("%", "%%"))
    g.add_argument("--ple", type=_choice("a PLE table", S.PLE_MODES), metavar="q4|q8|default|bf16",
                   help="Qwen4-35B-A3B only: the PLE n-gram table the model reads beside its weights. Compact / Balanced / Ultra: q4 (11.5 GB) is the default; q8 (21.8 GB) is more exact and is chosen by itself "
                        "when the RAM holds it. The kquants builds and GSQ-RCO-IQ3_S: default (their own table) or bf16 (full precision, 41 GB more download; kept for later runs). "
                        "The build (Compact, Balanced, Ultra) is the model name: --model Balanced")
    g.add_argument("--tier", type=_tier, metavar="auto|A|B|C",
                   help="Ling-3.2-Air only: where its experts live. auto (the default) lets Strata choose from your video memory, RAM and disk; A = all in video memory, "
                        "B = the hot ones in video memory and the rest in RAM, C = the rest read from the SSD (slow)")
    g.add_argument("--vram-budget-gib", type=_positive_float, metavar="N", help="Ling-3.2-Air only: use at most N GiB of the card (default: what is free)")
    g.add_argument("--ram-budget-gib", type=_positive_float, metavar="N", help="Ling-3.2-Air only: let the engine hold at most N GiB of RAM (default: the available RAM less 6 GiB)")
    g.add_argument("--turbo-ssd", action="store_true",
                   help="Ling-3.2-Air tier C only: faster, may change answers. The engine skips a cold expert read from the SSD once the experts in memory cover enough of the "
                        "routing weight. Off unless you ask")
    g.add_argument("--expert-skip", choices=("off", "medium"), metavar="LEVEL",
                   help="Ling-3.2-Air only: medium = faster, slightly less exact (about 1 word in 60 differs): the engine leaves out an expert that carries little of a token's routing weight. "
                        "Offered on every Ling engine except the Mac's. Off unless you ask")
    g.add_argument("--cpu-coexec", type=_parallel, metavar="N", help="Ling-3.2-Air only: N CPU threads work on the experts that are not on the card (answers stay identical; off unless you ask)")
    g.add_argument("--speed", metavar="WORD", help=argparse.SUPPRESS)                # DeepSeek (no longer run): accepted, answered in plain words
    g.add_argument("--full-quality", action="store_true", help=argparse.SUPPRESS)    # DeepSeek (no longer run): accepted, answered in plain words
    g.add_argument("--gpu", metavar="LIST", help="graphics card numbers to use, e.g. 0 or 0,1 (default: the engine's choice). "
                   "With more than one card the engine decides which is the Main card; --gpu-roles (instead of --gpu) sets the roles yourself.")
    g.add_argument("--backend", metavar="nvidia|amd|intel|auto",
                   help="which make of graphics card the engine uses on a PC that has cards of more than one make (default: auto = NVIDIA first, "
                        "then AMD, then Intel). Your choice is remembered for the next launch, update and app; 'auto' forgets it")
    g.add_argument("--gpu-roles", metavar="LIST", help="a role for each graphics card: main, helper or off, e.g. 1=main,0=helper (cards you do not name are off). "
                   "Main does the last steps of every answer; a helper holds part of the model")
    g.add_argument("--tune", type=_choice("a tuning mode", S.TUNE_MODES), metavar="quick|thorough|skip", help="find the fastest settings first (default: skip)")
    g.add_argument("--tune-allow-small", action="store_true", help="let the tuner also try settings that can change answers very slightly")
    g.add_argument("--dspark", metavar="WORD", help=argparse.SUPPRESS)               # DeepSeek (no longer run): accepted, answered in plain words
    g.add_argument("--turbo", action="store_true",
                   help="Inkling-2-Mini on NVIDIA or AMD cards: skip the experts that matter least for a word in the last pass (about 3 percent of the expert reads). "
                        "Faster answers on cards that read the model from RAM or the SSD; answers differ slightly from exact. Off unless you ask. See docs/INKLING_TURBO.md")
    g.add_argument("--turbo-max", action="store_true",
                   help="like --turbo but skips about 16 percent of the expert reads in every pass: faster still, answers differ more (the exact setting is in docs/INKLING_TURBO.md). "
                        "Off unless you ask")
    g.add_argument("--fast-kernels", action="store_true",
                   help="Inkling-2-Mini on a Radeon AI PRO R9700: run the card's whole fast kernel set (Q8 trunk, fast attention, fast MoE, fast unembed screen, fast DFlash 2). "
                        "The faster mode: quicker DFlash 2 decode and quicker prompt reading than the default, answers differ slightly from the default (which keeps the 0.2.23 answers and a memory-safe prompt step: 512 tokens at more than four users or when VRAM is short). Off unless you ask. On any other card the engine says so and nothing changes")
    g.add_argument("--deterministic", action="store_true",
                   help="Qwen models on NVIDIA and AMD cards: the same prompt and settings give the same answer on every run. Every expert that is not on the graphics card "
                        "is computed on the graphics card (a --pcie-frac 1) and the prompt does not use CPU experts (STRATA_PREFILL_CPU_SHARE=0). "
                        "Decode about 3 percent slower with the model mostly cached, no slower with a small expert cache; prompt speed not measured yet. "
                        "Off unless you ask (STRATA_DETERMINISTIC=1)")
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="an advanced engine setting or STRATA_* variable, e.g. prefill=65536 (repeat); unknown names get a warning, not a refusal")
    g.add_argument("--vram-reserve-mib", type=_reserve_mib, metavar="N",
                   help="target MiB of graphics memory to leave free on engines that support a reserve (same as --set vram-reserve-mib=N)")
    g.add_argument("--pool-cores", metavar="LIST",
                   help="experimental: pin the CPU workers to exactly these logical processors, e.g. 2,4,6,8 or 2-14:2 (the numbers Task Manager or "
                        "lscpu show). The default is one worker per physical core, which the engine's start line names; "
                        "two entries on one core are kept with a warning")
    a = p.add_argument_group("who can use it")
    a.add_argument("--access", type=_choice("a way to share Strata", S.ACCESS_KINDS), metavar="local|lan|address|cloudflare|tailscale",
                   help="local: this computer only; lan: your network; address: one address of this computer (see --listen); "
                        "cloudflare: a quick tunnel; tailscale: your tailnet")
    a.add_argument("--listen", metavar="ADDRESS",
                   help="serve on this one address of this computer (a second network card or a VPN) instead of all of them")
    a.add_argument("--port", type=_port, metavar="N", help=f"port (default {S.DEFAULT_PORT})")
    a.add_argument("--api-key", metavar="KEY", help="the key clients must send (made for you when you share beyond this computer)")
    a.add_argument("--api-key-env", metavar="NAME", help="read the key from this environment variable")
    a.add_argument("--new-key", action="store_true", help="make a new API key")
    a.add_argument("--no-api-key", action="store_true", help="share beyond this computer without an API key (a warning is shown, nothing is refused)")
    o = p.add_argument_group("running")
    o.add_argument("--save-preset", metavar="NAME", help="save these choices under this name")
    o.add_argument("--retune", action="store_true",
                   help="with --tune (quick is used when --tune is not given): measure again even when this model was already tuned on this computer "
                        "(by default a stored tuning result is reused and no measuring is done)")
    o.add_argument("--restart", action="store_true",
                   help="when a model is already serving other choices (or holds the port), stop it and start these. Without it the screens ask once "
                        "and --no-tui refuses; --yes alone never restarts. The same choices are never restarted: the running address is printed")
    o.add_argument("--no-tui", action="store_true", help="no screens: serve, print the address and return")
    o.add_argument("--open", action="store_true", help="open the server's web page in your browser once it is serving (nothing opens a browser without this)")
    o.add_argument("--yes", action="store_true", help="do not ask questions (for one: whether to download the model on a computer with no engine yet)")
    o.add_argument("--plan", action="store_true", help="show what would happen and exit; nothing is changed")
    o.add_argument("--feed", metavar="URL|DIR", help="where the signed update feed (engine downloads) is; default: STRATA_UPDATE_FEED or the project's")
    o.add_argument("--output", choices=("human", "json"), default="human")
    m = p.add_argument_group("manage")
    m.add_argument("--list-presets", action="store_true", help="list saved presets")
    m.add_argument("--delete-preset", metavar="NAME", help="delete a saved preset")
    m.add_argument("--status", action="store_true", help="show what this command is serving now")
    m.add_argument("--stop", action="store_true", help="stop what this command started (with --preset NAME: that one)")
    m.add_argument("--show-key", action="store_true", help="print the API key of --preset NAME (or of the running launch); with none of those, the key of a model setup.py set up "
                                                                    "(--model NAME picks one when several have a key)")

    c = sp.add_parser(
        "connect", help="print (or write) the setup for an app that uses the running server", epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Shows the settings file and environment an app needs to talk to the Strata server that `strata launch` started. "
                    "Without a name it lists the apps. With --write it writes the file after asking, keeping a backup of any file it replaces.")
    c.add_argument("harness", nargs="?", help="opencode, codex, claude-code, cline, omp, pi, hermes, openclaw, deepseek-harness")
    c.add_argument("--url", metavar="URL", help="the server address (default: the running launch, else http://127.0.0.1:8080)")
    c.add_argument("--key", metavar="KEY", help="the API key (default: the running launch's)")
    c.add_argument("--key-env", metavar="NAME", help="read the key from this environment variable")
    c.add_argument("--model", metavar="NAME", help="the model name the server reports (default: the running launch's)")
    c.add_argument("--context", type=_context, metavar="SIZE", help="the context the server was started with (default: the running launch's, else 32k)")
    c.add_argument("--preset", metavar="NAME", help="take the address, key and model from this saved preset")
    c.add_argument("--check", action="store_true", help="send one prompt and one tool call to the running server the way this app would, and say if each worked")
    c.add_argument("--write", action="store_true", help="write the file(s), after asking; a replaced file is backed up first")
    c.add_argument("--dry-run", action="store_true", help="with --write: preview what would be written or backed up without changing any file on disk")
    c.add_argument("--if-unchanged", action="store_true",
                   help="with --write: a file that already holds exactly the rendered content is left alone - no write, no backup (reported as unchanged)")
    c.add_argument("--yes", action="store_true", help="do not ask before --write")
    c.add_argument("--show-key", action="store_true", help="print the real key instead of a masked one")
    c.add_argument("--output", choices=("human", "json"), default="human")
    return [p, c]


def unknown_option_message(command: str, extras: list[str], parser: argparse.ArgumentParser) -> str:
    """A plain sentence for flags the parser did not know, with the closest real one."""
    sub = None
    for action in parser._actions:                              # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction):      # noqa: SLF001
            sub = action.choices.get(command)
    known = sorted({o for act in (sub._actions if sub else []) for o in act.option_strings if o.startswith("--")})   # noqa: SLF001
    lines = []
    for bad in extras:
        if not bad.startswith("-"):
            lines.append(f"'{bad}' was not expected here.")
            continue
        name = bad.split("=", 1)[0]
        near = S.closest(name, known)
        lines.append(f"'{name}' is not a strata {command} option." + (f" Did you mean '{near}'?" if near else ""))
    return " ".join(lines) + f" See: strata {command} --help"


# ------------------------------------------------------------------------------------------------ settings from flags

def _gpus(text: str | None) -> list[int] | None:
    if not text:
        return None
    try:
        return [int(x) for x in str(text).replace(" ", "").split(",") if x != ""]
    except ValueError:
        raise ValueError(f"'{text}' is not a list of graphics card numbers. Use 0 or 0,1.") from None


def settings_from_args(a: argparse.Namespace, catalog=None) -> tuple[S.LaunchSettings, list[str]]:
    """The preset (if named) with the flags on top; model names resolved against the catalog. Returns (settings, warnings)."""
    from strata_cli.launch import store
    notices: list[str] = []
    s = store.load(a.preset) if a.preset else S.LaunchSettings()
    if a.preset and s.family == "hy4-flash" and getattr(a, "resident_experts", None) is not None:
        s.extra.pop("--expert-host", None)
    if a.preset and getattr(a, "dfly_model", None):
        s.mtp = s.drafting = None
        if not s.dfly_model:
            s.draft_tokens = None
    elif s.dfly_model and (a.drafting not in (None, "dfly") or (a.mtp == "on" and a.drafting is None)):
        s.dfly_model = s.drafting = s.draft_tokens = s.mtp = None
    for key in ("engine_path", "pack_path", "engram_path", "engram_quant", "expert_vram", "resident_experts", "draft_tokens", "dfly_model", "kv_resident", "kv_grow"):
        value = getattr(a, key, None)
        if value is not None:
            setattr(s, key, value)
    if a.preset:
        s.name = s.name or a.preset
    if a.model_path:
        s.model_path = str(Path(a.model_path).expanduser().absolute())
        if not a.model:
            s.family = s.model = None
            s.custom_id = s.custom_label = None
    from strata_control import retired
    if any(getattr(a, k, None) for k in ("dsv41_package", "speed", "full_quality", "dspark")):
        raise ValueError(retired.NOT_OFFERED)                       # a DeepSeek-only flag (an old script, a saved shortcut): DeepSeek is no longer run
    if retired.is_name(a.family) or (a.model and retired.is_name(a.model) and (not a.family or retired.is_name(a.family))) or (
            not a.model and (retired.is_name(s.family) or retired.is_name(s.model, s.family))):
        raise ValueError(retired.NOT_OFFERED)                       # DeepSeek: typed, or in a saved preset (strata_control/retired.py)
    if a.model:
        if catalog is None:
            raise ValueError("The model list is not available in this Terminal; run it from the full Terminal install.")
        from strata_cli.launch import custom
        found = custom.find(catalog, a.model, family=a.family)      # one of the person's own builds, by its id or the name they gave it
        if found is not None:
            custom.use_installed(s, found)
        else:
            s.family, s.model = catalog.resolve(a.model, a.family)
            s.custom_id = s.custom_label = None
            if not a.model_path:
                s.model_path = None
    if getattr(a, "custom_label", None):
        from strata_cli.launch import custom
        if not s.model_path:
            raise ValueError("--custom-label names your own model files: add --model-path with the .gguf or .strata file (or its folder).")
        s.custom_label = custom.clean_label(a.custom_label) or None
        if not s.custom_label:
            raise ValueError("--custom-label needs a name to list your build under.")
        if a.family and not s.family:
            s.family = a.family
    elif a.family and (s.model or a.family in ("hy4-flash", "nemochonk", "glimmer", "deepseek41", "inkling-2-mini", "ling-3.2-air")):         # auto-recommend build when only --family is passed
        s.family = a.family
        if S.is_hy4_gguf(s) and not s.model:
            from strata_control import hy4_flash
            s.model = hy4_flash.detect_build(s) or (None if s.model_path else "Q4_K_M")
    if a.data_dir:
        from strata_control import folders
        found = folders.problem(a.data_dir)
        if found:
            raise ValueError(folders.words(found))                  # one plain line and a next step, before anything is written (B05)
        s.data_dir = a.data_dir
    if a.context:
        s.context = a.context
    if getattr(a, "vision_mode", None) in ("cpu", "gpu"):
        s.extra["--vision-mode"] = a.vision_mode
    if a.kv:
        s.kv = a.kv
    if a.vision:
        s.vision = a.vision
    if getattr(a, "vision_mode", None) and s.vision not in ("off", "no"):
        s.vision = a.vision_mode
    if a.vision_tokens is not None:
        s.vision_tokens = a.vision_tokens
    if a.parallel:
        s.parallel = a.parallel
    if a.mtp:
        s.mtp = a.mtp
    if a.drafting:
        s.drafting = a.drafting
    if a.draft_vocab:
        s.draft_vocab = a.draft_vocab
    if getattr(a, "split_engine", None):
        s.split_engine = a.split_engine
    if getattr(a, "tp", None):
        s.tp = a.tp
    if getattr(a, "thinking", None):                         # Ling-3.2-Air (strata_control/ling32_family.py): the chat template's thinking switch, serve's default
        s.thinking = a.thinking
    if getattr(a, "effort", None):                           # Qwen4-35B-A3B: the thinking effort (strata_control/qwen4_family.py EFFORTS)
        s.effort = a.effort
    if getattr(a, "loop", None):
        s.loop = a.loop                                              # (whether it counts is decided per build and backend: check_qwen4 says "coming", derive_config leaves it out)
    if getattr(a, "ple", None):                              # Qwen4-35B-A3B (strata_control/qwen4_family.py): the PLE table, q4 or q8
        s.ple = a.ple
    if getattr(a, "tier", None):
        s.tier = a.tier
    if getattr(a, "vram_budget_gib", None) is not None:
        s.vram_budget = a.vram_budget_gib
    if getattr(a, "ram_budget_gib", None) is not None:
        s.ram_budget = a.ram_budget_gib
    if getattr(a, "turbo_ssd", False):
        s.turbo_ssd = True
    if getattr(a, "expert_skip", None):
        s.expert_skip = a.expert_skip
    if getattr(a, "cpu_coexec", None):
        s.extra = {**s.extra, "--cpu-coexec": str(a.cpu_coexec)}
    if a.gpu and getattr(a, "gpu_roles", None):
        raise ValueError("Use --gpu (which cards) or --gpu-roles (a role for each card), not both.")
    if a.gpu:
        s.gpus = _gpus(a.gpu)
        s.gpu_roles = None
    if getattr(a, "gpu_roles", None):
        from strata_control import gpu_roles as GR
        try:
            s.gpu_roles = {str(k): v for k, v in GR.parse_roles(a.gpu_roles).items()}
        except ValueError as e:
            raise ValueError(f"--gpu-roles: {e}") from None
        s.gpus = None
    if a.tune:
        s.tune = a.tune
    if a.tune_allow_small:
        s.tune_allow_small = True
    if a.access:
        s.access = a.access
    if getattr(a, "listen", None):                       # #5917: --listen ADDRESS is the "One address only" way to share
        s.access, s.listen = "address", a.listen.strip()
    elif s.access == "address" and not s.listen:
        from strata_cli.launch import access
        found = access.local_addresses()
        s.listen = found[0] if found else None
    if a.port:
        s.port = a.port
    if a.api_key:
        s.api_key = a.api_key
        s.api_key_env = None
    if a.api_key_env:
        val = os.environ.get(a.api_key_env)
        if not val:
            raise ValueError(f"The environment variable {a.api_key_env} is empty or not set.")
        s.api_key = val
        s.api_key_env = a.api_key_env
    if a.no_api_key:
        if a.api_key or a.api_key_env:
            notices.append(S.Notice("warn", "An API key was given as well as --no-api-key, so the key is kept.", ""))
        else:
            s.api_key, s.api_key_env, s.no_key = None, None, True  # also drops a key a saved preset had
    elif s.api_key or s.api_key_env:
        s.no_key = False
    if a.set:
        from strata_cli.launch import params as P
        pairs = S.settings_from_pairs(a.set)
        known = P.known_flags()
        for key in pairs:
            warning = P.check_name(key, known)
            if warning:
                notices.append(S.Notice("warn", warning, ""))
        s.extra = {**s.extra, **pairs}
        s.set_keys = tuple(dict.fromkeys([*s.set_keys, *pairs]))    # the names --set supplied: the launch checks them against the engine's own flag list (an unknown name is warned and dropped, never fabricated into an engine flag)
    # #11387: refuse --effort medium once the model family is known to be Qwen4 (Muse-Glimmer keeps medium).
    if getattr(s, "effort", None) == "medium" and str(s.family or a.family or "").lower() in ("qwen4-35b-a3b", "qwen4"):
        from strata_control import qwen4_family
        raise ValueError(f"'medium' is not a thinking effort for Qwen4-35B-A3B. Choose one of: {', '.join(qwen4_family.EFFORTS)}.")
    if getattr(a, "vram_reserve_mib", None) is not None:
        s.extra.pop("--vram-reserve-mib", None)
        s.extra["--vram-reserve-mib"] = str(a.vram_reserve_mib)
    if getattr(a, "draft", None):
        s.extra = {**s.extra, "--draft": a.draft}
    if getattr(a, "turbo", False) or getattr(a, "turbo_max", False):
        if a.turbo and a.turbo_max:
            raise ValueError("--turbo and --turbo-max cannot be used together: choose one.")
        word = "turbo-max" if a.turbo_max else "turbo"
        if str(s.extra.get("STRATA_INK_TAIL_SKIP") or "") not in ("", word):
            notices.append(S.Notice("warn", f"--{word} is ignored because STRATA_INK_TAIL_SKIP is set with --set.", "The setting you wrote wins."))
        else:
            s.extra = {**s.extra, "STRATA_INK_TAIL_SKIP": word}
            notices.append(S.Notice("warn", f"--{word} is on: answers differ slightly from exact. It only works for Inkling-2-Mini on NVIDIA and AMD cards.",
                                    "Take the flag away to get exact answers again."))
    if getattr(a, "fast_kernels", False):
        if str(s.extra.get("STRATA_INK_FAST_KERNELS") or "") not in ("", "1"):
            notices.append(S.Notice("warn", "--fast-kernels is ignored because STRATA_INK_FAST_KERNELS is set with --set.", "The setting you wrote wins."))
        else:
            s.extra = {**s.extra, "STRATA_INK_FAST_KERNELS": "1"}
            notices.append(S.Notice("warn", "--fast-kernels is on: answers differ slightly from the default. It only works for Inkling-2-Mini on a Radeon AI PRO R9700.",
                                    "Take the flag away to get the default answers again."))
    if getattr(a, "deterministic", False):
        if str(s.extra.get("STRATA_DETERMINISTIC") or "") not in ("", "1"):
            notices.append(S.Notice("warn", "--deterministic is ignored because STRATA_DETERMINISTIC is set with --set.", "The setting you wrote wins."))
        else:
            s.extra = {**s.extra, "STRATA_DETERMINISTIC": "1"}
            notices.append(S.Notice("warn", "--deterministic is on: every expert that is not on the graphics card is computed on the graphics card and the prompt does not use CPU experts, "
                                            "so the same prompt gives the same answer on every run. Decode is about 3 percent slower with the model mostly cached.",
                                    "Take the flag away for the default speed."))
    if a.pool_cores:
        text = a.pool_cores.replace(" ", "")
        if not re.fullmatch(r"\d+(-\d+(:\d+)?)?(,\d+(-\d+(:\d+)?)?)*", text):
            notices.append(S.Notice("warn", f"'{a.pool_cores}' is not a list of logical processor numbers, so --pool-cores is left out.",
                                    "Write it like 2,4,6,8 or 2-14:2. The CPU workers keep their default placement."))
        else:
            s.extra = {**s.extra, "--pool-cores": text}
    if a.save_preset:
        s.name = a.save_preset
    return s, notices


def _parallel_word(plan: dict, s: S.LaunchSettings) -> str:
    """The plan's parallel word: fit to the card unless a number was given (1 for Hy4-Flash)."""
    if s.family == "hy4-flash":
        return "1"
    return str(s.parallel or "fit to your card")


def _broken_nvidia_note(comp) -> str | None:
    """A PC with an NVIDIA card whose driver does not answer (nvidia-smi fails: a driver and library out of step after an update) and working
    Intel Arc cards: the engine choice says NVIDIA (the card is there), so the launch would try the NVIDIA engine and fail. Say what is wrong and
    the one next step. Warn only."""
    try:
        from strata_control import engine_component as ec
        backend, how = ec.detect_backend()
        if backend != "cuda" or how in ("environment", "saved choice"):
            return None
        if any(str(c.get("vendor")) == "nvidia" for c in comp.gpus) or "cuda" not in ec.gpu_makes_present():
            return None
        arc = [c for c in comp.gpus if str(c.get("vendor")) == "intel"]
        if not arc:
            return None
    except Exception:                                    # noqa: BLE001 - a hint only
        return None
    return ("This PC has an NVIDIA card, but its driver does not answer (nvidia-smi fails), so the NVIDIA engine cannot start. "
            f"The Intel Arc card{'s' if len(arc) > 1 else ''} here work: add --backend intel to use {'them' if len(arc) > 1 else 'it'} "
            "(it is remembered), or repair the NVIDIA driver.")


def apply_defaults(s: S.LaunchSettings, catalog) -> tuple[S.LaunchSettings, list[S.Notice]]:
    """Fill what was left open with the recommendation for this computer, and collect warnings (never errors for a bad fit)."""
    notices: list[S.Notice] = []
    comp = catalog.computer()
    hw = comp.raw
    if S.is_hy4_gguf_local(s):
        from strata_control import hy4_flash
        asked_context = s.context
        hy4_flash.defaults(s, comp, catalog.src)
        if asked_context is None and s.context and s.context < hy4_flash.DEFAULT_CONTEXT:
            notices.append(S.Notice("warn", f"{S.context_label(s.context)} context was chosen, not 128K: 128K and a working expert pool do not fit "
                                            "this card's memory with the Hy4-Flash GGUF engine.",
                                    "A card with more memory takes 128K; --context sets another size."))
    elif not S.is_hy4_gguf(s) and s.drafting == "dfly":
        raise ValueError("--drafting dfly requires --family hy4-flash and --dfly-model GGUF")
    elif not S.is_hy4_gguf(s) and (s.resident_experts or any(getattr(s, k) is not None for k in ("engine_path", "pack_path", "engram_path", "expert_vram", "dfly_model"))):
        raise ValueError("--engine-path, --pack-path, --engram, --expert-vram, --dfly-model and --resident-experts are currently hy4-flash launch options.")
    if s.family == "hy4-flash" and not s.model and not s.model_path:
        from strata_control import hy4_family, hy4_fit, hy4_gguf
        cards = comp.usable_gpus
        unified = bool(hw.get("mac") or any(card.get("unified_gb") or card.get("uma") for card in cards))
        if hy4_family.sources():
            s.model = hy4_fit.recommend(comp.main_vram_gb, comp.ram_gb or 0, unified, s.context,
                                        s.vision not in ("off", "no"))["build"]
        else:
            s.model = hy4_gguf.recommend(comp.ram_gb or 0, comp.main_vram_gb, unified=unified)
    if s.family == "nemochonk" and not s.model and not s.model_path:
        from strata_control import nemochonk_fit
        cards = comp.usable_gpus
        mac = bool(hw.get("mac") or any(card.get("unified_gb") for card in cards))
        unified = bool(mac or any(card.get("uma") for card in cards))
        vrams = [] if unified else [float(card.get("vram_gb") or 0.0) for card in cards if card.get("vram_gb")]
        ram_avail = hw.get("ram_available_gb")
        if ram_avail is None and hw.get("os"):
            try:
                from strata_control import split_engine
                tot, avail = split_engine.ram_gib()
                if avail > 0 and (not comp.ram_gb or abs(float(comp.ram_gb) - tot) <= 2.0):
                    ram_avail = avail
            except Exception:                                    # noqa: BLE001
                ram_avail = None
        s.model = nemochonk_fit.recommend(vrams, comp.ram_gb or 0, unified=unified, mac=mac,
                                          vision=s.vision not in ("off", "no"),
                                          ram_available_gib=ram_avail)
    if s.family == "glimmer" and not s.model and not s.model_path:
        from strata_control import glimmer_fit
        cards = comp.usable_gpus
        is_uma = bool(hw.get("mac") or any(card.get("unified_gb") or card.get("uma") for card in cards))
        s.model = glimmer_fit.recommend(comp.main_vram_gb, comp.ram_gb or 32.0, is_uma=is_uma, gpus=2 if len(cards) >= 2 else 1)
    if s.family == "deepseek41" and not s.model and not s.model_path:
        from strata_control import dsv41_fit
        cards = comp.usable_gpus
        is_uma = bool(hw.get("mac") or any(card.get("unified_gb") or card.get("uma") for card in cards))
        s.model = dsv41_fit.recommend(comp.main_vram_gb, comp.ram_gb or 64.0, is_uma=is_uma, gpus=max(1, len(cards)))
    ink_hw = hw
    if s.family == "inkling-2-mini" and (s.gpus or s.gpu_roles):
        if s.gpu_roles:
            from strata_control import gpu_roles
            role_cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
            by_idx = {int(card.get("index")): card for card in role_cards if card.get("index") is not None}
            named = {int(k): str(v) for k, v in s.gpu_roles.items()}
            missing = [idx for idx in named if idx not in by_idx]
            unusable = [idx for idx, r in named.items() if idx in by_idx and r != "off" and by_idx[idx].get("usable") is False]
            if missing or unusable:
                if missing and not comp.engine_vendor:
                    have_ids = ", ".join(str(idx) for idx in sorted(by_idx)) or "none"
                    bad_ids = ", ".join(str(i) for i in missing)
                    notices.append(S.Notice("error", f"There is no card {bad_ids} that this build of Strata can use.",
                                            f"Cards: {have_ids}."))
                if unusable:
                    bad_ids = ", ".join(str(i) for i in unusable)
                    usable_ids = ", ".join(str(idx) for idx in sorted(by_idx) if by_idx[idx].get("usable") is not False) or "none"
                    notices.append(S.Notice("error", f"Card {bad_ids} cannot be used by this build of Strata.",
                                            f"Usable cards: {usable_ids}."))
                ink_hw = None
            else:
                roles = gpu_roles.normalize({idx: named.get(idx, "off") for idx in by_idx}, role_cards)
                main_cards = [by_idx[i] for i, r in roles.items() if r == "main"]
                helper_cards = [by_idx[i] for i, r in roles.items() if r == "helper"]
                ink_hw = {**hw, "gpus": main_cards + helper_cards}
        else:
            usable_by_idx = {int(card.get("index")): card for card in comp.usable_gpus if card.get("index") is not None}
            missing = [idx for idx in s.gpus if idx not in usable_by_idx]
            if missing:
                have_ids = ", ".join(str(idx) for idx in usable_by_idx) or "none"
                bad_ids = ", ".join(str(i) for i in missing)
                notices.append(S.Notice("error", f"There is no card {bad_ids} that this build of Strata can use.",
                                        f"Cards: {have_ids}."))
                ink_hw = None
            else:
                selected = [usable_by_idx[idx] for idx in dict.fromkeys(s.gpus)]
                ink_hw = {**hw, "gpus": selected}
    if s.family == "inkling-2-mini" and not s.model and not s.model_path and ink_hw is not None:
        from strata_control import inkling_fit
        explicit_cards = bool(s.gpus or s.gpu_roles)
        cards = list(ink_hw.get("gpus") or []) if explicit_cards else comp.usable_gpus
        unified = bool(hw.get("mac") or any(
            card.get("unified_gb") or card.get("uma") or card.get("unified") or card.get("unified_memory")
            for card in cards
        ))
        vram = None if unified else (float(cards[0].get("vram_gb") or 0.0) if cards else (0.0 if explicit_cards else comp.main_vram_gb))
        extra_vram = 0.0 if unified else sum(float(card.get("vram_gb") or 0.0) for card in cards[1:])
        arch = str(cards[0].get("arch") or "") if cards else None
        igpu = bool(cards and (cards[0].get("igpu") or cards[0].get("integrated")))
        s.model = inkling_fit.recommend(
            vram, comp.ram_gb or 0, unified, s.context,
            vision=s.vision not in ("off", "no"),
            igpu=igpu, arch=arch or None, extra_vram_gib=extra_vram,
        )["build"]
    if s.family == "ling-3.2-air" and not s.model and not s.model_path:
        from strata_control import ling32_family
        s.model = ling32_family.BUILD
    if not (s.family and s.model) and not s.model_path and not (s.family == "inkling-2-mini" and ink_hw is None):
        rec = catalog.recommendation(hw)
        if rec.get("model"):
            s.family, s.model = rec["family"], rec["model"]
            notices.append(S.Notice("warn", f"No model was named, so Strata picked {rec['title']} for this computer ({rec['why']}).", ""))
        else:
            notices.append(S.Notice("error", "No model fits this computer by Strata's rules, and none was chosen.",
                                    "Name one with --model (strata launch --help lists them); a bigger one will run slowly."))
    try:
        from strata_control import engine_component as _ec
        _b, _how = _ec.detect_backend()
        if _how == "saved choice":
            notices.append(S.Notice("warn", f"The engine for {_ec.MAKE_NAMES.get(_b, _b)} cards is used (your saved choice). "
                                            "`strata launch --backend auto` goes back to the PC's own choice.", ""))
    except Exception:                                    # noqa: BLE001
        pass
    broken = _broken_nvidia_note(comp)
    if broken:
        notices.append(S.Notice("warn", broken, ""))
    if s.family and s.model:
        if s.family == "inkling-2-mini" and s.model:
            ctx_hw = ink_hw if ink_hw is not None else hw
            explicit_ctx = bool((s.gpus or s.gpu_roles) and ink_hw is not None)
            if s.context is None:       # 128K, or the largest size that fits with one plain line saying so (owner, 2026-12-02)
                dc = catalog.inkling_context(str(s.model), ctx_hw, explicit_gpus=explicit_ctx)
                s.context = dc["context"]
                if dc["note"]:
                    notices.append(S.Notice("warn", dc["note"], ""))
            else:                       # a context named or saved (a preset) is never changed; refused only when it cannot load (nothing that ran in 0.2.24 is refused), else said
                chk = catalog.inkling_context(str(s.model), ctx_hw, int(s.context), explicit_gpus=explicit_ctx)
                if chk["message"]:
                    notices.append(S.Notice("error" if chk["refuse"] else "warn", chk["message"], ""))
        elif s.context is None:
            s.context = catalog.max_context(s.family, s.model, hw)
        from strata_control import gpu_fit as _gf
        _q4 = _gf.strix_q4_stall_note(s.model, comp.gpus)       # REMOVE with the Strix stall fix (gpu_fit.STRIX_Q4_NOTE)
        if _q4:
            notices.append(S.Notice("warn", _q4, ""))
        rows = [r for r in [pick_row(catalog.rows(hw, own=(s.family, s.model) if s.model_path else None), s)] if r is not None]
        if rows:
            r = rows[0]
            if r.verdict == "disk":
                other = catalog.disk_free(s.data_dir) if s.data_dir else None      # --data-dir names another drive: its free space decides
                if other is not None and other >= r.disk_need_gb:
                    r = r.without_disk()
            if r.verdict == "no":
                notices.append(S.Notice("warn", f"{r.title} does not fit this computer.", "It can still start; expect it to be slow or to run out of memory."))
            elif r.verdict == "slower":
                notices.append(S.Notice("warn", f"{r.title}: {r.words}.", ""))
            elif r.verdict == "disk":
                notices.append(S.Notice("warn", f"{r.title}: {r.sentence}.", "It can still start, but the download is likely to stop; free some space first."))
            elif r.verdict == "tight" and s.model_path and "disk space" in r.words:
                pass                                         # the files are already here ("used where they are"): there is no download to make room for
            elif r.verdict == "tight":
                words = r.words[len("tight:"):].strip() if r.words.startswith("tight:") else r.words
                notices.append(S.Notice("warn", f"{r.title} is a tight fit: {words}.", "Close other programs before you start."))
            if s.family != "hy4-flash" and s.vision not in (None, "off") and not r.images:
                notices.append(S.Notice("warn", f"{r.title} cannot read pictures yet, so pictures are off.", ""))
                s.vision = "off"
            if s.vision is None and s.model and catalog.app_pictures_off(s.family, s.model, s.custom_id) is True:
                s.vision = "off"                             # #11697: nobody chose here, and the app's Read pictures box is off
            if s.vision is None:                             # nobody chose: on when the model and the engine can, silently off otherwise
                s.vision = ("on" if r.images else "off") if s.family in ("hy4-flash", "ling-3.2-air", "nemochonk", "glimmer", S.QWEN4_FAMILY) else catalog.picture_default(r.images)
                if s.vision == "off" and r.images and s.family not in ("hy4-flash", "ling-3.2-air", "nemochonk", "glimmer", S.QWEN4_FAMILY) and catalog.reader_state() == "missing":
                    notices.append(S.Notice("warn", "The engine installed here has no picture reader, so pictures are off.",
                                            "Update the engine to read pictures, or add --vision off to silence this."))
        notices += S.check_context(s, max_fit_tokens=None)
    if s.access != "local" and not s.api_key and not s.no_key:
        from strata_cli.launch import access
        kept = access.kept_key(s.name or f"{s.model or 'model'} {S.context_label(s.context)}")
        s.api_key = kept or access.new_key()
        if kept:
            notices.append(S.Notice("warn", "The API key from the earlier launch is kept, so apps that use it keep working.",
                                    "A different one: add --new-key. Show it with: strata launch --show-key"))
        else:
            notices.append(S.Notice("warn", "A new API key was made, because the server is shared beyond this computer.",
                                    "It is saved with the preset; show it with: strata launch --show-key", after_write=True))
    notices += gpu_notices(s, comp)
    notices += S.check_cpu_isa()
    notices += S.check_access(s)
    vram = comp.main_vram_gb or None
    notices += S.check_parallel(s, vram_gb=vram, ram_gb=comp.ram_gb, vendor=comp.engine_vendor, cards=comp.usable_gpus)
    notices += S.check_nemochonk(s, vram_gb=vram, ram_gb=comp.ram_gb, unified=S._cards_unified(comp.gpus, comp.engine_vendor), vendor=comp.engine_vendor, cards=comp.gpus)
    notices += S.check_glimmer(s, vram_gb=vram, ram_gb=comp.ram_gb, unified=bool(comp.usable_gpus and (comp.usable_gpus[0].get("unified_gb") or comp.usable_gpus[0].get("uma"))), vendor=comp.engine_vendor, cards=comp.gpus)
    notices += S.check_ling32(s, vram_gb=vram, ram_gb=comp.ram_gb, disk_free_gb=_disk_free(catalog), vendor=comp.engine_vendor, cards=comp.gpus)
    notices += S.check_qwen4(s, vram_gb=vram, ram_gb=comp.ram_gb, disk_free_gb=_disk_free(catalog), unified=bool(comp.usable_gpus and comp.usable_gpus[0].get("unified_gb")),
                             vendor=comp.engine_vendor, cards=comp.usable_gpus)
    return s, notices


def _host_platform() -> tuple[str, str]:
    """(sys.platform, sysinfo.machine()) of this computer, in one place the tests can replace."""
    from strata_control import sysinfo
    return sys.platform, sysinfo.machine()


def roles_line(s: S.LaunchSettings, catalog) -> str | None:
    """`Main: GPU 2 (--gpu 1) RTX 4070 Ti. Helper: GPU 1 (--gpu 0) RTX 3060.` for the cards this launch names (--gpu-roles, or --gpu: the faster card goes last), else None. "GPU n"
    counts from 1 like the screens; the bracket is the number --gpu takes (the server sets the engine's CUDA_VISIBLE_DEVICES from it, so it is the nvidia-smi number whatever the
    environment says), and a card that CUDA_VISIBLE_DEVICES (AMD: ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES) hides is not listed unless it is named."""
    if not (s.gpu_roles or s.gpus) or catalog is None:
        return None
    try:
        from strata_control import gpu_roles
        comp = catalog.computer()
        keep = {int(g) for g in (s.gpus or [])} | {int(k) for k in (s.gpu_roles or {})}
        cards = gpu_roles.visible_cards(gpu_roles.rows(comp.gpus, comp.engine_vendor), comp.engine_vendor, keep=keep)
        if s.gpu_roles:
            named = {int(k): v for k, v in s.gpu_roles.items()}
            roles = gpu_roles.normalize({int(c.get("index", 0)): named.get(int(c.get("index", 0)), "off") for c in cards}, cards)
        else:
            roles = gpu_roles.from_legacy(list(s.gpus), cards)
        return gpu_roles.describe(roles, cards, card_numbers=True)
    except Exception:                                        # noqa: BLE001 - a summary line must never stop a launch
        return None


def _installed_hip_archs() -> tuple[str, ...] | None:
    """Architectures compiled into the installed Qwen4 or general HIP engine package, or None if unavailable."""
    try:
        from strata_control import engine_component as ec, qwen4_family, shape_engine
        for finder in (lambda: shape_engine.find(qwen4_family.SHAPE, backend="hip", full=False),
                       lambda: ec.resolve(backend="hip", full=False)):
            try:
                found = finder()
                if found and getattr(found, "hip_archs", None):
                    return tuple(found.hip_archs)
            except Exception:                                # noqa: BLE001
                continue
    except Exception:                                        # noqa: BLE001
        pass
    return None


def split_across_card_families(s: S.LaunchSettings, comp) -> "S.Notice | None":
    """An error notice when the cards named for this launch (--gpu with two or more cards, or two or more roles that are on) are AMD cards of different engine families: no single engine
    package has code for both, so the launch is refused before anything is saved, with the best single card offered. None when it is fine (or the cards are not AMD / not known, or the
    Windows / installed multi-arch HIP package covers all chosen cards, #8244)."""
    if str(comp.engine_vendor or "").lower() != "amd":
        return None
    named = {int(i) for i in (s.gpus or [])} | {int(k) for k, v in (s.gpu_roles or {}).items() if v != "off"}
    if len(named) < 2:
        return None
    from strata_control import qwen4_fit
    is_win = str(getattr(comp, "os", "") or "").lower().startswith("win")
    built_archs = None if is_win else _installed_hip_archs()
    words = qwen4_fit.split_refusal_words([c for c in comp.usable_gpus if int(c.get("index", -1)) in named],
                                          built_archs=built_archs, windows=is_win)
    return S.Notice("error", words[0], words[1]) if words else None


def gpu_notices(s: S.LaunchSettings, comp) -> list[S.Notice]:
    """Cards of another make than the engine drives: never offered, never mixed into a split. Said in plain words: a named card of the other
    make is refused with the reason, and a better card of the other make is mentioned once (recommend, never force)."""
    from strata_control import gpu_fit
    out: list[S.Notice] = []
    vendor = comp.engine_vendor
    if s.gpus and vendor:
        mine = {int(g.get("index", -1)) for g in comp.usable_gpus}
        others = [g for g in gpu_fit.for_vendor(comp.gpus, vendor)[1] if gpu_fit.usable_cards([g])[0]]
        for idx in s.gpus:
            if int(idx) in mine:
                continue
            other = next((g for g in others if int(g.get("index", -2)) == int(idx)), None)
            make = gpu_fit.VENDOR_NAME.get(vendor, vendor)
            if other is not None:
                omake = gpu_fit.VENDOR_NAME.get(str(other.get("vendor")), str(other.get("vendor")))
                out.append(S.Notice("error", f"Card {idx} is an {omake} card ({other.get('name')}), and this build of Strata drives {make} cards only. "
                                    f"A model cannot be split across {make} and {omake} cards. {gpu_fit.SECOND_MODEL_SENTENCE}",
                                    f"Name a {make} card (" + ", ".join(str(g.get("index")) for g in comp.usable_gpus) + f"), or install the {omake} "
                                    "build of Strata to use that card."))
    refusal = split_across_card_families(s, comp)
    if refusal is not None:
        out.append(refusal)
    if s.gpu_roles and vendor:
        from strata_control import gpu_roles
        have = {int(c.get("index", -1)): c for c in gpu_roles.rows(comp.gpus, vendor)}
        for k in s.gpu_roles:
            if int(k) not in have:
                out.append(S.Notice("error", f"There is no card {k} that this build of Strata can use.",
                                    "Cards: " + (", ".join(str(i) for i in sorted(have)) or "none") + "."))
        if not any(r != "off" for r in s.gpu_roles.values()) and not out:
            out.append(S.Notice("warn", gpu_roles.NO_CARD_LINE, ""))
    note = comp.other_vendor_note
    if note:
        out.append(S.Notice("warn", note, ""))
    new_card = comp.new_card_note
    if new_card:
        out.append(S.Notice("warn", new_card[0], new_card[1]))
    return out


# ------------------------------------------------------------------------------------------------ plain-text run

def _engine_log_of(config) -> str:
    """Where this launch writes the engine's log (#3656): the config's own "log", printed so a failure can be read without a search."""
    try:
        from strata_cli.launch.runner import read_config
        return str(read_config(Path(config)).get("log") or "")
    except (OSError, ValueError, TypeError):
        return ""


def _say(line: str = "") -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _interrupted_move_notice() -> None:
    """One line when a move of the models folder was left unfinished (never blocks the launch)."""
    try:
        from strata_control import discovery, models_move
        st = models_move.interrupted(discovery.data_dir(Path.home() / "Strata")[0])
    except Exception:
        return
    if st:
        _say("A move of your models was interrupted. Finish it with `strata models move --resume`, or keep them where they are with `strata models move --leave`.")


def _printer(quiet: bool = False):
    """An emit callback that prints readable lines: new text once, progress in steps of 10% when not on a terminal."""
    state = {"last": None, "pct": -10, "stage": None, "key": None}
    isatty = sys.stdout.isatty()

    def emit(ev) -> None:
        if quiet:
            return
        text = ev.text
        if ev.pct is not None and ev.stage in ("model", "engine", "tune"):
            if isatty:
                sys.stdout.write(f"\r  {text}  {ev.pct:.0f}%   " + ("\n" if ev.pct >= 100 else ""))
                sys.stdout.flush()
                return
            key = text.rsplit(":", 1)[0]                     # the sentence without its figure: a new sentence is always shown
            if ev.pct < 100 and ev.pct < state["pct"] + 10 and state["stage"] == ev.stage and key == state["key"]:
                return
            state["pct"], state["key"] = ev.pct, key
        if ev.stage == "start" and ev.text.startswith("Loading the model") and state["stage"] == "start" and not isatty:
            n = int("".join(ch for ch in ev.text.split("…")[-1] if ch.isdigit()) or 0)
            if n % 15:
                return                                       # one line every 15 seconds when nobody is watching a live screen
        if ev.stage != state["stage"] or text != state["last"]:
            marker = {"warn": "[!] ", "error": "[X] "}.get(ev.level, "    ")
            _say(f"{marker}{text}")
        state["last"], state["stage"] = text, ev.stage
    return emit


def _stop_all(name: str | None) -> int:
    from strata_cli.launch import access
    from strata_control import profiles, runtime
    targets = [name] if name else [p["id"] for p in profiles.list_profiles() if p["id"].startswith("launch-")]
    stopped = failed = 0
    for prof in targets:
        prof = prof if prof.startswith("launch-") else "launch-" + S.slug(prof)
        st = runtime.status(prof)
        if st.get("state") in ("ready", "starting", "failed", "stale"):
            r = runtime.stop(prof, timeout=180)
            _say(f"Stopped {prof[7:]}." if r.get("ok") else f"Could not stop {prof[7:]}: {r.get('error') or r.get('state')}.")
            stopped += 1 if r.get("ok") else 0
            failed += 0 if r.get("ok") else 1
        access.stop_tunnel(prof)
    if not stopped and not failed:                           # zero targets only: a failed stop already said so and must not be followed by "nothing"
        _say("Nothing from `strata launch` is running.")
    return 1 if failed else 0                                # any failed stop is a nonzero exit, also when another one succeeded


def no_screens_words(platform: str | None = None) -> str:
    """The sentence for a window that cannot show the screens, in the words of the computer's own system (Git Bash is Windows-only)."""
    platform = platform or ("win32" if os.environ.get("MSYSTEM") else sys.platform)      # (Git Bash and mintty set MSYSTEM: Windows)
    if platform.startswith("win"):
        return ("This window cannot show Strata's screens (Git Bash and similar windows do not pass the keyboard through). "
                "For the screens, open Windows Terminal, PowerShell or cmd, or run `winpty strata launch`. Going on with plain questions.")
    app = "the Terminal app (or iTerm)" if platform == "darwin" else "a normal terminal window"
    return ("This window cannot show Strata's screens (it does not pass the keyboard through, as a script or an editor panel does not). "
            f"For the screens, open {app} and run `strata launch` there. Going on with plain questions.")


def _can_ask() -> bool:
    """A person may be typing although the streams are not a terminal (Git Bash, mintty): a normal Windows or Linux terminal session says so
    through the environment. A pipe from a script or CI does not."""
    if sys.stdin is None or sys.stdin.closed:
        return False
    if os.environ.get("CI") or os.environ.get("STRATA_NO_PROMPT"):
        return False
    try:
        from strata_cli import noinput                       # (0217-PLAT's module; a tree without it asks as before)
    except ImportError:
        return bool(os.environ.get("MSYSTEM") or os.environ.get("TERM_PROGRAM") or os.environ.get("TERM") or os.environ.get("WT_SESSION"))
    if noinput.stdin_is_no_keyboard():                       # `strata launch < /dev/null`: no question that nobody can answer (0.2.17)
        return False
    return bool(os.environ.get("MSYSTEM") or os.environ.get("TERM_PROGRAM") or os.environ.get("TERM") or os.environ.get("WT_SESSION"))


def _ask_yes(title: str, text: str) -> bool:
    """Ask a yes/no question on the terminal. Enter means yes. When nobody can answer (no keyboard), the answer is yes: the person already
    named the model on the command line."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return True
    _say("")
    _say(f"[!] {text}")
    try:
        answer = input("Go on? [Y/n] ").strip().lower()
    except EOFError:
        return True
    return answer in ("", "y", "yes")


def _move_data_choice(a: argparse.Namespace, s: S.LaunchSettings, catalog, machine: bool) -> bool:
    """Whether the models already on this computer move into --data-dir.  Only --move-data or the answer "move" says yes; --yes, --plan,
    --output json and a run with no keyboard keep the old library where it is (it stays usable; the new folder gets new downloads)."""
    if not a.data_dir:
        return False
    if a.move_data:
        return True
    if a.yes or machine or a.plan:
        return False
    from strata_cli.launch import library
    try:
        gb = library.movable_library(catalog.data_dir(), Path(a.data_dir).expanduser())
    except Exception:                                        # noqa: BLE001 - no answer to "where are my models": nothing to ask about
        return False
    if gb <= 0:
        return False
    new = Path(a.data_dir).expanduser()
    if getattr(a, "no_tui", False) or not sys.stdin.isatty():
        # --no-tui and a run without a keyboard never ask (round 8, M): the default that loses nothing, said out loud
        size = f"{gb:.0f} GB" if gb >= 10 else f"{gb:.1f} GB"
        _say(f"Keeping your {size} of models where they are; {new} is used for new downloads. (--move-data moves them instead.)")
        return False
    return library.ask_move(gb, new)


def open_page(url: str) -> bool:
    """Open the server's page in the browser. Only ever called for an explicit --open (or the monitor's b key)."""
    try:
        import webbrowser
        return bool(webbrowser.open(url))
    except Exception:                                        # noqa: BLE001 - no browser here: the address is printed anyway
        return False


def _screens_missing() -> str | None:
    """The Python package the screens need that this install lacks ("rich" / "textual"), None when both are there.  A source install made before
    setup installed them has neither: `strata launch` then goes on in plain lines instead of stopping with a traceback."""
    import importlib.util
    return next((m for m in ("rich", "textual") if importlib.util.find_spec(m) is None), None)


def keep_drafter_choices(a) -> bool:
    """`strata launch --preset NAME --loop off` (or --mtp / --drafting) on a Qwen4 preset: the choice is kept in the preset.  Flags next to --preset change this start only, but the Loop and the draft layer are
    written into the model's run config (their keys), so a preset that went on saying `loop on` brought an Off back at the next start from it (Docker: `docker exec ... launch --loop off`, then `docker restart`,
    APP-QA).  Only these three settings, only for a Qwen4 preset, only the ones given.  Returns True when the preset was changed.  Never raises: keeping it is a convenience."""
    from strata_cli.launch import store
    given = {k: getattr(a, k) for k in ("loop", "mtp", "drafting") if getattr(a, k, None)}
    if not given or not getattr(a, "preset", None):
        return False
    try:
        saved = store.load(a.preset, missing_ok=True)
        if saved is None or saved.family != S.QWEN4_FAMILY:
            return False
        changed = False
        for key, value in given.items():
            if getattr(saved, key, None) != value:
                setattr(saved, key, value)
                changed = True
        if changed:
            store.save(saved, saved.name or a.preset)
        return changed
    except Exception:                                       # noqa: BLE001
        return False


def final_hint_lines(s, preset_saved: bool) -> list[str]:
    """The last lines of a flag launch: how to connect an app and how to stop.  `--preset "<name>"` is suggested only when a preset by that name exists
    (--preset NAME, or --save-preset NAME); otherwise the plain command, and how to keep the settings."""
    if preset_saved:
        return [f"  Connect an app:  strata connect opencode      Stop:  strata launch --stop --preset \"{s.name}\""]
    return ["  Connect an app:  strata connect opencode      Stop:  strata launch --stop",
            "  To keep these settings for next time, add --save-preset NAME."]


def _tui(run, *args, **kw) -> int:
    """Open the screens. An error of the screens themselves ends with a plain sentence and a non-zero exit code, never a traceback and exit 0
    (tester report T02)."""
    try:
        return int(run(*args, **kw) or 0)
    except KeyboardInterrupt:
        raise
    except Exception as e:                                   # noqa: BLE001
        print(f"strata: The launch screens stopped because of an unexpected problem ({type(e).__name__}: {e}), and nothing was started. "
              "Run the same command with --no-tui to see the steps as plain lines.", file=sys.stderr)
        return 1


def running_launches() -> list[dict]:
    """Launch and Strata app profiles whose server is up now: [{name, profile, url, state}]."""
    import urllib.parse
    from strata_cli.launch import access
    from strata_control import profiles, runtime
    out = []
    try:
        listing = profiles.list_profiles()
    except Exception:                                          # noqa: BLE001
        return out
    listing = sorted(listing, key=lambda item: (0 if str(item.get("id", "")).startswith("launch-") else 1, str(item.get("id", ""))))
    for p in listing:
        pid = p["id"]
        if not pid.startswith(("launch-", "app-")):
            continue
        try:
            st = runtime.status(pid)
        except Exception:                                      # noqa: BLE001
            continue
        if st.get("state") not in ("ready", "starting"):
            continue
        prof: dict = {}                                        # bound before the try: a damaged profile gets this row's defaults, never the row before it
        try:
            prof, _rev = profiles.load(pid)
            ov = prof.get("overrides") or {}
        except Exception:                                      # noqa: BLE001
            prof, ov = {}, {}
        cfg: dict = {}
        cfg_path = prof.get("source_config")
        if cfg_path:
            try:
                cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8-sig"))
            except Exception:  # noqa: BLE001 - status never fails on optional config read
                cfg = {}
        api_url = st.get("api_url") if isinstance(st.get("api_url"), str) else None
        parsed = urllib.parse.urlsplit(api_url) if api_url else None
        host = ov.get("host") or cfg.get("host") or (parsed.hostname if parsed and parsed.hostname else "127.0.0.1")
        port = ov.get("port") or (parsed.port if parsed and parsed.port else None) or cfg.get("port") or S.DEFAULT_PORT
        url = api_url if (api_url and host != "0.0.0.0") else access.host_url(host, port)
        name = pid[7:] if pid.startswith("launch-") else pid
        row = {"name": name, "profile": pid, "state": st.get("state"), "port": port,
               "url": url, "host": host, "config": cfg_path}
        if cfg.get("arch") == "hy4-flash":
            try:
                from strata_control import hy4_flash
                row["speed_health"] = hy4_flash.speed_health(cfg, st.get("metrics") or st.get("telemetry"))
            except Exception:  # noqa: BLE001 - status never fails on optional health summary
                pass
        out.append(row)
    return out


def _cfg_context(cfg: dict) -> int | None:
    args = [str(x) for x in cfg.get("args") or []]
    flag = "--context" if cfg.get("arch") == "hy4-flash" else "--max-context"
    if flag in args and args.index(flag) + 1 < len(args):
        try:
            return int(args[args.index(flag) + 1])
        except ValueError:
            return None
    return None


def launch_info(name: str | None = None) -> dict | None:
    """Address, key and model name of a launch that is running (or the named preset), for `connect` and the monitor's Connect view."""
    from strata_cli.launch import access, store
    running = running_launches()
    pick = None
    if name:
        pick = next((r for r in running if r["name"] == S.slug(name) or r["profile"] == name), None)
    elif running:
        pick = running[0]
    cfg = {}
    cfg_path = (pick or {}).get("config")
    if cfg_path:
        try:
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            cfg = {}
    preset = store.load(name, missing_ok=True) if name else None
    if pick is None and preset is None:
        return None
    port = (pick or {}).get("port") or (preset.port if preset else S.DEFAULT_PORT)
    url = (pick or {}).get("url") or f"http://127.0.0.1:{port}"
    urls = access.urls_for(S.LaunchSettings(access="lan", port=port)) if (pick or {}).get("host") == "0.0.0.0" else [url]
    return {"url": url, "urls": urls, "lan_url": urls[1] if len(urls) > 1 else None,
            "key": (cfg.get("api_key") if str(cfg.get("api_key") or "").strip().lower() != "none" else None) or (preset.api_key if preset else None),
            "model": cfg.get("model_name") or "strata", "context": _cfg_context(cfg), "running": bool(pick),
            "name": (pick or {}).get("name") or (preset.name if preset else None),
            "profile": (pick or {}).get("profile"),
            "port": port, "access": preset.access if preset else None}


def setup_config_keys(wanted: str | None = None) -> list[tuple[str, Path, str]]:
    """(model id, config file, API key) for the models setup.py set up (strata-<model>.json in the install folders) that carry a key, #3570.
    `wanted` keeps the model whose id is that name or ends with it (coder-iq1_m for IQ1_M); case does not matter."""
    from strata_control import models
    try:
        listed = models.list_installed().get("models", [])
    except Exception:                                    # noqa: BLE001 - a folder that cannot be read has no key to show
        return []
    found = []
    for entry in listed:
        source = entry.get("source_config")
        if not source:
            continue
        model_id = str(entry.get("id") or Path(source).stem)
        if wanted and not (model_id.lower() == wanted.lower() or model_id.lower().endswith(wanted.lower())):
            continue
        try:
            key = str(json.loads(Path(source).read_text(encoding="utf-8-sig")).get("api_key") or "").strip()
        except (OSError, ValueError, AttributeError):
            continue
        if key and key.lower() != "none":
            found.append((model_id, Path(source), key))
    return found


def run_launch(a: argparse.Namespace) -> int:
    from strata_cli.launch import store
    from strata_cli.launch.catalog import Catalog, CatalogUnavailable
    from strata_cli.launch.runner import LaunchError, Runner
    machine = a.output == "json"

    def fail(text: str, code: int = 2) -> int:
        if machine:
            print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": code, "message": text}}))
        else:
            print(f"strata: {text}", file=sys.stderr)
        return code

    try:
        if a.list_presets:
            items = store.list_presets()
            if machine:
                print(json.dumps({"schema_version": 1, "ok": True, "presets": [i.to_dict(with_key=False) for i in items]}))
            elif not items:
                _say("No saved presets yet. Save one with: strata launch --model ... --save-preset NAME")
            else:
                for i in items:
                    sm = store.summary(i)
                    fam = str(sm.get("family") or i.family or "")
                    is_hy4 = i.family == "hy4-flash"
                    is_native = i.family in ("hy4-flash", "inkling-2-mini")
                    req = "1 request" if is_hy4 else ((str(i.parallel) + ' request' + ('s' if i.parallel != 1 else '')) if i.parallel else 'fit to card')
                    tuned = "built-in" if is_native else (('tuned ' + (i.tuned_at or '')) if i.is_tuned else 'not tuned')
                    _say(f"{i.name:<28} {fam:<18} {sm['model']:<14} {S.context_label(i.context):<6} "
                         f"{req:<14} "
                         f"{tuned:<16} {i.last_used or ''}")
            return 0
        if a.delete_preset:
            store.delete(a.delete_preset)
            _say(f"Deleted the preset '{a.delete_preset}'. Models and tuning results were not touched.")
            return 0
        if a.stop:
            return _stop_all("launch-" + S.slug(a.preset) if a.preset else None)
        if a.status:
            rows = running_launches()
            if machine:
                print(json.dumps({"schema_version": 1, "ok": True, "running": rows}))
            elif not rows:
                _say("Nothing from `strata launch` is running.")
            for r in rows:
                _say(f"{r['name']}: {r['state']} at {r['url']}")
                sh = r.get("speed_health")
                if sh and sh.get("summary"):
                    _say(f"  {sh['summary']}")
            return 0
        if a.show_key:
            info = launch_info(a.preset)
            if info and info.get("key"):
                _say(info["key"])
                return 0
            if not a.preset:
                # not a launch: a model set up by setup.py keeps its key in its own strata-<model>.json (#3570)
                found = setup_config_keys(getattr(a, "model", None))
                if len(found) == 1:
                    _say(found[0][2])
                    if not machine:
                        print(f"(the key of {found[0][0]}, from {found[0][1]})", file=sys.stderr)
                    return 0
                if len(found) > 1:
                    return fail("Several models set up by setup.py have an API key: " + ", ".join(f[0] for f in found) + ". Name one with --model NAME.", 5)
                if getattr(a, "model", None):
                    return fail(f"No model set up by setup.py matches '{a.model}' and has an API key, and no launch is running.", 5)
            return fail("There is no API key for that launch." + ("" if a.preset else " Name a preset with --preset NAME, or a model set up by setup.py with --model NAME."), 5)

        backend_note = None
        if getattr(a, "backend", None):
            from strata_control import engine_component as _ec
            word = str(a.backend).strip().lower()
            if word in ("auto", "default", "none"):
                if not a.plan:
                    _ec.save_backend(None)
                os.environ.pop(_ec.ENV_BACKEND, None)
                backend_note = "The engine make is chosen by the PC again (NVIDIA first, then AMD, then Intel)." if not a.plan else None
            else:
                family = _ec.clean_backend_name(word)
                if not family:
                    return fail(f"'{a.backend}' is not a make of graphics card Strata knows. Use nvidia, amd, intel or auto.", 2)
                os.environ[_ec.ENV_BACKEND] = family          # this launch and everything it starts
                made = _ec.MAKE_NAMES[family]
                if a.plan:
                    backend_note = f"With --backend {word} the engine for {made} cards is used. Nothing is remembered by --plan."
                else:
                    _ec.save_backend(family)
                    backend_note = (f"The engine for {made} cards is used, now and next time. "
                                    "`strata launch --backend auto` goes back to the PC's own choice.")
        try:
            from strata_control import feed_models, intel_app
            if intel_app.engine_is_intel():              # only an Intel PC needs it: the SYCL tier list is the one decision that waits for the feed's engine (the other backends use the release's own default)
                feed_models.keep_feed()                   # read once, kept like the app's update check keeps it
        except Exception:                                 # noqa: BLE001 - the list works without it
            pass
        try:
            catalog = Catalog()
        except CatalogUnavailable as e:
            catalog = None
            if a.model or a.model_path:
                return fail(str(e), 5)
        s, notices = settings_from_args(a, catalog)
        if backend_note:
            notices.append(S.Notice("warn", backend_note, ""))
        if not machine:
            _interrupted_move_notice()
        have_choices = bool(a.preset or a.family or a.model or a.model_path or a.context or a.vision or getattr(a, "vision_mode", None) or a.vision_tokens or a.parallel or a.access or a.tune or a.drafting or a.draft_vocab or
                            getattr(a, "split_engine", None))
        interactive = sys.stdin.isatty() and sys.stdout.isatty() and not a.no_tui and not machine and not a.plan
        plain_questions = False
        no_screens_package = None
        if interactive and _screens_missing():
            no_screens_package = _screens_missing()
            interactive = False
            _say(f"The screens need a Python package this install does not have yet ({no_screens_package}), so Strata goes on in plain lines. "
                 "Run setup again (START-HERE / ./setup.sh) to get the screens.")
        if not have_choices and not interactive and not a.plan:
            if machine or a.no_tui or catalog is None or not _can_ask():     # --no-tui never asks (round 8, M)
                return fail("`strata launch` with no choices opens screens, and this is not a terminal (or --no-tui was given). Name what to start: --preset NAME, or --model NAME "
                            "(strata launch --help has examples; --plan shows what would happen without changing anything).", 2)
            # Git Bash, mintty and some editor panels cannot show the screens although a person is typing: go on in plain lines, and ask first
            plain_questions = True
            if no_screens_package is None:
                _say(no_screens_words())
        if interactive and not have_choices:
            if catalog is None:
                return fail("This Terminal does not carry the model list, so the screens cannot open. Install it again with the one-line installer.", 5)
            from strata_cli.launch import app
            return _tui(app.run_tui, None, catalog=catalog, feed=a.feed, open_page=bool(a.open),
                        retune=bool(getattr(a, "retune", False)),
                        restart=bool(getattr(a, "restart", False)), guided_extra=s.extra)
        if catalog is None:
            return fail("This Terminal does not carry the model list. Install it again with the one-line installer.", 5)
        if getattr(a, "retune", False) and s.tune == "skip":
            s.tune = "quick"
        runner = Runner(s, catalog=catalog, emit=_printer(machine), feed=a.feed, assume_yes=bool(a.yes or machine), confirm=_ask_yes,
                        retune=bool(getattr(a, "retune", False)), restart=bool(getattr(a, "restart", False)))
        try:
            runner.check_own_files()                         # the person's own files: a wrong path is said now, and the files name the model
        except LaunchError as e:
            return fail(f"{e.text}" + (f" {e.next}" if e.next else ""), e.code)
        s, notes = apply_defaults(s, catalog)
        # #11387: also refuse --effort medium when default_settings resolved the family to Qwen4.
        if getattr(s, "effort", None) == "medium" and str(s.family or "").lower() in ("qwen4-35b-a3b", "qwen4"):
            from strata_control import qwen4_family
            return fail(f"'medium' is not a thinking effort for Qwen4-35B-A3B. Choose one of: {', '.join(qwen4_family.EFFORTS)}.", 2)
        notes = [*notices, *notes]                           # what the flags themselves said (a --pool-cores list that could not be read, a key beside --no-api-key)
        held = [n for n in notes if n.after_write]           # "A new API key was made": said when the run config holding it has been written, never in the plan or before a refusal
        notes = [n for n in notes if not n.after_write]
        runner.key_written_notice = held[0].line() if held else None
        errors = [n for n in notes if n.level == "error"]
        if errors:
            return fail(errors[0].line(), 2)
        if a.new_key:
            from strata_cli.launch import access
            s.api_key, s.no_key = access.new_key(), False
        if not s.name:
            s.name = S.unnamed_hy4_gguf_name(s) or f"{s.model or 'model'} {S.context_label(s.context)}"
        move_data = _move_data_choice(a, s, catalog, machine)
        runner.s, runner.move_data = s, move_data
        if a.plan:
            runner.look_up_feed = True                       # the plan asks the signed feed whether the small tuned drafter is listed (it lists the size the launch fetches)
            plan = runner.plan()
            notes = drop_disk_notice_when_nothing_to_download(notes, (plan.get("download") or {}).get("gb"))
            plan["warnings"] = [n.line() for n in notes]
            if machine:
                print(json.dumps({"schema_version": 1, "ok": True, "plan": plan}))
            else:
                _say(f"Plan for '{s.name}':")
                m = plan.get("model") or {}
                size = f", {m['model_gb']:.0f} GB" if m.get("model_gb") else ""
                if s.model_path:
                    _say(f"  model     {m.get('title') or 'your model files'}{size}   (your files in {s.model_path})")
                else:
                    _say(f"  model     {m.get('title') or f'{s.family} {s.model}'}{size}")
                _say(f"  context   {S.context_label(s.context)}    pictures {PICTURE_WORDS.get(s.vision or 'off', s.vision)}    parallel {_parallel_word(plan, s)}")
                _say(f"  download  {(plan.get('download') or {}).get('text', '')}")
                if plan.get("drafting"):
                    _say(f"  drafting  {plan['drafting'].replace('Drafting: ', '', 1)}")
                tune_word = "built-in" if s.family in ("hy4-flash", "inkling-2-mini") else s.tune if s.tune == "skip" or runner.tuning_applies() else "skipped (no tuning settings)"
                _say(f"  tuning    {tune_word}    access {S.ACCESS_WORDS[s.access]}, port {s.port}"
                     + ("    API key on" if s.api_key else ""))
                for n in notes:
                    _say(f"  [!] {n.line()}")
                line = roles_line(s, catalog)
                if line:
                    _say(f"  cards     {line}")
                if plan.get("hy4_flash_runtime"):
                    enabled = [k.removeprefix("STRATA_HY4_FLASH_") for k, v in plan["hy4_flash_runtime"].items() if v == "1"]
                    _say("  hy4-flash " + (", ".join(enabled) if enabled else "legacy execution"))
                _say(f"  same as   {S.flags_text(s)}")
                _say("Nothing was changed.")
            return 0
        try:
            left = sum(float(p.gb) for p in runner.model_state().parts)       # what this start still fetches (0 when the model is all here)
        except Exception:                                                     # noqa: BLE001 - the notice stays when the state cannot be read
            left = None
        notes = drop_disk_notice_when_nothing_to_download(notes, left)
        for n in notes:
            if not machine:
                _say(f"[!] {n.line()}")
        if not machine:
            line = roles_line(s, catalog)
            if line:
                _say(line)
        from strata_cli.launch import access as _access
        fw = _access.firewall_note(s.access)
        if fw and not machine:
            _say(f"[!] {fw}")
        if plain_questions:
            try:
                answer = input("Start it now? Models can be tens of GB to download. [Y/n] ").strip().lower()
            except EOFError:
                return fail("There is nobody to answer. Name what to start: --preset NAME, or --model NAME (strata launch --help has examples).", 2)
            if answer not in ("", "y", "yes"):
                _say("Nothing was changed.")
                return 0
        if interactive and have_choices:
            from strata_cli.launch import app
            return _tui(app.run_tui, s, catalog=catalog, feed=a.feed, auto_run=True, save=bool(a.save_preset), open_page=bool(a.open),
                         move_data=move_data, retune=bool(getattr(a, "retune", False)), restart=bool(getattr(a, "restart", False)))
        try:
            result = runner.run()
        except LaunchError as e:
            if a.save_preset and runner.config_path is not None:
                # the choices were written and may have been tuned (a measuring that takes up to two hours): a start that fails afterwards keeps the
                # launch preset the person asked for, so `strata launch --preset NAME` starts it again without the tuning (#4824)
                try:
                    saved = store.save(s, s.name)
                    if not machine:
                        _say(f"Your choices were saved as the launch preset {saved.name}; start it again with `strata launch --preset {saved.name}`.")
                except Exception:                            # noqa: BLE001 - saving is a convenience; the start error below is the news
                    pass
            return fail(f"{e.text}" + (f" {e.next}" if e.next else ""), e.code)
        if a.save_preset:
            saved = store.save(s, s.name)
            store.touch_used(saved.name)
        elif a.preset:
            store.touch_used(a.preset)                      # flags next to --preset change this start only ...
            keep_drafter_choices(a)                         # ... except Qwen4's Loop and draft layer, which are saved in the run config and so stay in the preset too
        if not result.serving:
            if machine:
                print(json.dumps({"schema_version": 1, "ok": True, "serving": False, "name": s.name, "profile": result.profile,
                                  "engine_problem": result.engine_problem, "message": result.final_text}))
            else:
                _say("")
                _say(result.final_text)
            return 0
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, "name": s.name, "profile": result.profile, "urls": result.urls, "reused": result.reused,
                              "api_key": "set" if result.key else None, "tuned": result.tune_word,
                              "notices": result.notices + [n.line() for n in notes] + ([runner.key_written_notice] if runner.key_written_notice and runner.key_written else [])}))
            return 0
        _say("")
        _say("Already serving these choices; nothing was restarted." if result.reused else "Strata is serving.")
        for u in result.urls:
            label = ("This computer" if "127.0.0.1" in u else "Cloudflare" if "trycloudflare" in u else
                     "Tailscale" if ("ts.net" in u or u.split("//")[1].startswith("100.")) else "Network")
            _say(f"  {label:<14} {u}/v1")
        if result.urls:
            _say(f"  {'Anthropic apps':<14} {result.urls[0]}   (Claude Code: ANTHROPIC_BASE_URL, no /v1 at the end)")
        if result.key:
            from strata_cli.launch import access
            _say(f"  {'API key':<14} {access.mask_key(result.key)}   (show it: strata launch --show-key"
                 + (f" --preset \"{s.name}\")" if (a.preset or a.save_preset) else ")"))
        engine_log = _engine_log_of(result.config)
        if engine_log:
            _say(f"  {'Engine log':<14} {engine_log}   (follow it: strata logs --follow)")
        for n in result.notices:
            _say(f"[!] {n}")
        local = next((u for u in result.urls if "127.0.0.1" in u), result.urls[0] if result.urls else "")
        if a.open and local:
            open_page(local)
        if result.key and os.name == "nt":
            _say(f"  Watch it:    $env:STRATA_API_KEY = strata launch --show-key; strata monitor --url {local} --credential-env STRATA_API_KEY")
        elif result.key:
            _say(f"  Watch it:    STRATA_API_KEY=$(strata launch --show-key) strata monitor --url {local} --credential-env STRATA_API_KEY")
        else:
            _say(f"  Watch it:    strata monitor --url {local}")
        for line in final_hint_lines(s, bool(a.preset or a.save_preset)):
            _say(line)
        return 0
    except store.PresetError as e:
        return fail(str(e), 2)
    except ValueError as e:
        return fail(str(e), 2)
    except KeyboardInterrupt:
        return fail("Stopped.", 130)


# ------------------------------------------------------------------------------------------------ connect

def _connect_write(harness, out, a, machine: bool):
    """Run the --write block for either output mode. Returns (results, exit_code, message);
    message is set only when nothing was written or the ask could not happen."""
    if not out["files"]:
        return [], 0, "Nothing to write for this app."
    dry_run = bool(getattr(a, "dry_run", False))
    if not a.yes and not dry_run:
        if not sys.stdin.isatty():
            return [], 2, "--write asks first; run it in a terminal or add --yes."
        ask = "\nWrite these files now? A file that exists is copied to a backup first. [y/N] "
        if machine:                                   # stdout stays one JSON object
            print(ask, file=sys.stderr)
            ans = sys.stdin.readline().strip().lower()
        else:
            try:
                ans = input(ask).strip().lower()
            except EOFError:                         # the input ended: that is a no
                ans = ""
        if ans not in ("y", "yes"):
            return [], 0, "Nothing was written."
    # The files are written in order. One that cannot be written ends the write there: it is reported with its error, the ones after it with
    # "not_written", and the exit code is 1 (before, an OSError ended the command with a traceback and the JSON path said nothing).
    results: list[dict] = []
    for n, f in enumerate(out["files"]):
        try:
            results.append(harness.write_file(f, if_unchanged=bool(getattr(a, "if_unchanged", False)), dry_run=dry_run))
        except OSError as exc:
            path = str(harness.expand(f["path"]))
            results.append({"path": path, "backup": None, "action": "failed", "error": exc.strerror or str(exc)})
            results += [{"path": str(harness.expand(g["path"])), "backup": None, "action": "not_written"} for g in out["files"][n + 1:]]
            return results, 1, f"Could not write {path}: {exc.strerror or exc}."
    return results, 0, ("Dry run: nothing was written." if dry_run else None)

def _connect_health(url: str) -> dict | None:
    from strata_cli.client import ClientError, Endpoint
    from strata_cli.launch.harness import server_root

    try:
        health = Endpoint(server_root(url), timeout=1.0).get("/health")
    except (ClientError, ValueError):
        return None
    if not isinstance(health, dict) or health.get("service") != "strata":
        return None
    return health


def _url_matches_info(url: str, info: dict) -> bool:
    from strata_cli.launch.harness import server_root

    want = server_root(url).lower()
    candidates = info.get("urls") or ([info["url"]] if info.get("url") else [])
    return any(server_root(str(u)).lower() == want for u in candidates if u)


def run_connect(a: argparse.Namespace) -> int:
    from strata_cli.launch import harness
    machine = a.output == "json"
    if not a.harness:
        rows = [{"id": h.id, "title": h.title, "speaks": h.speaks, "status": h.status, "vendor_tested": h.tested or None} for h in harness.HARNESSES]
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, "harnesses": rows}))
        else:
            _say(f"{'App':<20}{'Works with':<22}Vendor tested")
            for r in rows:
                _say(f"{r['id']:<20}{r['speaks']:<22}{r['status']}")
            _say("")
            _say("Vendor tested is the app version its maker tested the setup with, not a check of your server.")
            _say("Check your server: strata connect opencode --check        Show one: strata connect opencode        Write it: strata connect opencode --write")
        return 0
    h = harness.find(a.harness)
    if h is None:
        near = harness.closest_name(a.harness)
        msg = f"There is no app called '{a.harness}'." + (f" Did you mean '{near}'?" if near else "") + \
              " Apps: " + ", ".join(x.id for x in harness.HARNESSES) + "."
        print(f"strata: {msg}", file=sys.stderr)
        return 2
    info = launch_info(a.preset) or {}
    if a.url and not a.preset and info and not _url_matches_info(a.url, info):
        info = {}
    url = a.url or info.get("url") or f"http://127.0.0.1:{S.DEFAULT_PORT}"
    key = a.key or (os.environ.get(a.key_env) if a.key_env else None) or info.get("key") or ""
    model = a.model or info.get("model")
    context = a.context or info.get("context")
    health = _connect_health(url) if (h.id == "opencode" or not model or not context) else None
    raw_model = (health or {}).get("model")
    health_model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    if not model and health_model:
        model = health_model
    model = model or "strata"
    raw_ctx = (health or {}).get("max_context")
    health_ctx = raw_ctx if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0 else None
    if not context and health_ctx and (not health_model or health_model == model):
        context = health_ctx
    context = context or 32768
    vision = h.id == "opencode" and bool(health and health_model == model and health.get("images") is True)
    tgt = harness.target(url, key, model, context, vision=vision)
    out = harness.render(h, tgt)
    shown_key = key if a.show_key else None
    if machine:
        payload = {"schema_version": 1, "ok": True, **{k: (harness.mask(v, key) if isinstance(v, str) else v) for k, v in out.items()
                                                       if k != "files"},
                   "files": [{**f, "text": harness.mask(f["text"], key)} for f in out["files"]],
                   "vendor_tested": h.tested or None}
        # The same order as the plain-words output: --check first, and a failed check writes nothing (exit 1); then --write (#5955).
        if a.check:
            # --check runs the same two checks as the plain-words output (one prompt, one tool call, the way this app sends them) and the answer
            # says what they found: "ok" is true only when both worked, and the exit code is 1 when one failed or the server cannot be reached.
            from strata_cli.launch import check
            results = check.run_checks(h.id if not h.built_in else "opencode", tgt.url, key, tgt.model)
            passed = all(r.ok for r in results)
            payload["checks"] = [{"name": r.name, "ok": r.ok, "detail": r.detail, "seconds": round(r.seconds, 1)} for r in results]
            payload["checked_server"] = tgt.url
            payload["ok"] = passed
            if not passed:
                reached = any(r.ok for r in results)
                payload["error"] = {"code": 1, "message": ("The server answered, but the app's prompt or tool call did not work: "
                                                           + "; ".join(f"{r.name}: {r.detail}" for r in results if not r.ok))
                                    if reached else
                                    "The server could not be reached or did not answer the check: "
                                    + "; ".join(f"{r.name}: {r.detail}" for r in results if not r.ok)}
                if a.write:
                    payload["write"] = {"written": []}
                print(json.dumps(payload))
                return 1
        if a.write or getattr(a, "dry_run", False):   # the JSON path writes too (or previews with --dry-run), and reports each file
            written, code, message = _connect_write(harness, out, a, True)
            payload["write"] = {"written": written, **({"dry_run": True} if getattr(a, "dry_run", False) else {})}
            if code:
                payload["ok"] = False
                payload["error"] = {"code": code, "message": message}
                print(json.dumps(payload))
                return code
            if message:
                payload["write"]["note"] = message
        print(json.dumps(payload))
        return 0
    _say(f"{h.title}  ({h.speaks}; {h.status})")
    if not info.get("running") and not a.url and health is None:
        _say("[!] No running Strata server was found, so this uses the default address. Start one with: strata launch")
    for f in out["files"]:
        _say("")
        _say(f"File: {f['path']}" + ("   (merged with the file if it exists)" if f["merge"] else ""))
        for line in (f["text"] if shown_key else harness.mask(f["text"], key)).splitlines():
            _say("  " + line)
    if out["env"]:
        _say("")
        _say("Environment:")
        for k, v in out["env"].items():
            _say((f"  {k}={v}" if os.name != "nt" else f"  set {k}={v}") if shown_key or v == key and not key else
                 (f"  {k}={harness.mask(v, key)}" if os.name != "nt" else f"  set {k}={harness.mask(v, key)}"))
    if key and not shown_key and (any(key in f["text"] for f in out["files"]) or any(key in str(v) for v in out["env"].values())):
        _say("")
        _say("The key is hidden here; add --show-key to print it.")      # #5948: a masked key copied as it is fails with "invalid API key"
    if out["limits"]:
        _say("")
        _say("Good to know:")
        for n in out["limits"]:
            _say(f"  - {n}")
    if h.install:
        _say("")
        _say(f"Install the app (if you have not): {h.install}")
    if h.run:
        _say(f"Then try: {h.run}")
    if a.check:
        from strata_cli.launch import check
        _say("")
        _say("Checking: one prompt and one tool call, sent the way this app sends them (this can take a minute).")
        results = check.run_checks(h.id if not h.built_in else "opencode", tgt.url, key, tgt.model)
        for r in results:
            _say(f"{'PASS' if r.ok else 'FAIL'} {r.name}: {r.detail} ({r.seconds:.0f} s)")
        if not all(r.ok for r in results):
            return 1
    if a.write or getattr(a, "dry_run", False):
        written, code, message = _connect_write(harness, out, a, False)
        for r in written:
            if r["action"] not in ("failed", "not_written"):
                label = r["action"].replace("_", " ").capitalize()
                _say(f"{label} {r['path']}" + (f" (backup: {r['backup']})" if r["backup"] else ""))
        if message:
            if code:
                print(f"strata: {message}", file=sys.stderr)
            else:
                _say(message)
            return code
    return 0
