"""The Qwen4-35B-A3B family: its files (exact sizes and SHA-256), its engine component, its defaults and its sources.  Pure data and small helpers; the fit rule is qwen4_fit.py.

Qwen's Qwen4-35B-A3B (model_type qwen4_moe: 40 layers, a full-attention layer every 4th and three GDN layers between, 256 experts top-8, PLE n-gram embeddings, one MTP layer, a 27-layer
vision tower) as Strata's own `.strata` v1.2 quantization in three builds (Compact, Balanced, Ultra), plus the files that go with it: the PLE n-gram table as a GGUF (Q4 or Q8_0), the
MTP sidecar, the Vision shard and the Loop file.  The engine is the shape engine of the `q4_lite` geometry: component `strata-q4-lite` (strata_control/shape_engine.py), a compile of
the Strata engine program, so its command line is the Strata engine's.  Sizes and hashes are the owner's SHA256SUMS.txt of 2026-12-04 (the files at the model folder, checked with sha256).

THE ENGINE'S COMMAND LINE IS NOT FINAL.  Q4-CORE publishes the real flags in phaseA-tests/qwen4/CORE-API.md; until then `ENGINE_FILE_FLAGS` below is the single place that names how each
file is handed to the engine (every consumer builds its arguments through `engine_args()`), so the real flags change one table.

Download sources: the shipped list is the Hugging Face repo strata-engine/Qwen4-35B-A3B-Strata (private until the publish step; Q4-INTAKE uploads it) and the switch `released` in
data/qwen4-sources.json is false: with it false the family is offered only for files on the disk, a source set by hand (config key "qwen4_source", environment STRATA_QWEN4_SOURCE) or
STRATA_QWEN4_SHOW=1.  Never the owner's R2 bucket: that one is internal.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from strata_control import qwen4_fit

FAMILY = "qwen4-35b-a3b"
TAG = "qwen4-35b-a3b-"                # run config file: strata-qwen4-35b-a3b-compact.json (the usual strata-<tag><model>.json)
#: the run config's "arch"; the feed family of the shape is `qwen4exp_q4_lite` (shape_engine.family_of), and the arch is the same word so serve and Control tell the model by it
ARCH = "qwen4exp_q4_lite"
SHAPE = "q4_lite"                     # the engine component is the shape q4_lite: component:strata-q4-lite (strata_control/shape_engine.py)
COMPONENT = "strata-q4-lite"
#: ONE component, two programs in its folder (packaging decision 2026-12-04): `strata` is the qwen4exp engine at the q4_lite geometry (the Unsloth GGUF build) and `strata-q4-lite` is SHIP's
#: standalone host (the owner's .strata builds Compact / Balanced / Ultra; `strata-q4-lite --version` prints `strata-q4-lite <version>`). The run config's exe names the one its source needs.
GGUF_PROGRAM = "strata"
STRATA_PROGRAM = "strata-q4-lite"
#: The first component version that holds STRATA_PROGRAM: 0.2.26 stamps ONE engine version, 0.1.74, on every engine and on Control (the coordinator's decision, as 0.2.25 stamped 0.1.73), the shape
#: component strata-q4-lite included.  An older installed component says "needs a newer engine" for the .strata builds even when the file is there (engine_has_program).
QWEN4_STRATA_ENGINE_MIN = "0.1.74"


def program_file(program: str) -> str:
    """The program's file name on this platform: "strata" -> "strata.exe" on Windows."""
    return program + (".exe" if os.name == "nt" else "")


EXE = program_file(GGUF_PROGRAM)                             # the GGUF build's program (shape_engine.exe_name("q4_lite"))
STRATA_EXE = program_file(STRATA_PROGRAM)


#: THE program table: which program of the component a build runs on, by (source, backend).  The GGUF build and every Mac build run on `strata` (the qwen4exp engine at q4_lite: on a Mac the
#: .strata tiers are converted to a dense GGUF plus the .strata experts, see METAL_* below); the .strata tiers on NVIDIA and AMD run on the standalone host `strata-q4-lite`.
PROGRAM_BY_SOURCE_BACKEND = {("strata", "cuda"): STRATA_PROGRAM, ("strata", "hip"): STRATA_PROGRAM, ("strata", "metal"): GGUF_PROGRAM, ("strata", "sycl"): STRATA_PROGRAM,
                             ("gguf", "cuda"): GGUF_PROGRAM, ("gguf", "hip"): GGUF_PROGRAM, ("gguf", "metal"): GGUF_PROGRAM, ("gguf", "sycl"): GGUF_PROGRAM}


def program_for(build=None, backend=None) -> str:
    """The program of the component this build runs on for this backend (no backend means cuda; an unknown build is the GGUF build's `strata`)."""
    src = "strata" if build in BUILDS else "gguf"
    return PROGRAM_BY_SOURCE_BACKEND.get((src, str(backend or "cuda").lower()), GGUF_PROGRAM)


def uses_standalone_host(build=None, backend=None) -> bool:
    """Does this build run on the standalone `strata-q4-lite` (a .strata tier on NVIDIA or AMD)?  False for the GGUF build and for every build on a Mac."""
    return program_for(build, backend) == STRATA_PROGRAM


def uses_metal_converter(build=None, backend=None) -> bool:
    """Is this build a .strata tier on a Mac (converted at install: METAL_* below, runs on `strata`)?"""
    return build in BUILDS and str(backend or "").lower() == "metal"


def exe_reference(build=None, backend=None) -> str:
    """The run config's `exe` of a build: "component:strata-q4-lite" for a build that runs on the component's own program `strata` (the GGUF build, and every build on a Mac: byte-identical to what
    setup wrote before), "component:strata-q4-lite/strata-q4-lite" for a .strata tier on NVIDIA or AMD (the same folder, the standalone host)."""
    from strata_control import engine_component as ec
    program = program_for(build, backend)
    return ec.program_reference(COMPONENT, "" if program == GGUF_PROGRAM else program)


def program_of(exe) -> str:
    """Which program a run config's exe asks for: "strata-q4-lite" (a .strata build), "strata" (the plain reference or a path to it), "" for something else."""
    from strata_control import engine_component as ec
    text = str(exe or "")
    if ec.is_reference(text):
        name, program = ec.split_reference(text)
        return (program or GGUF_PROGRAM) if name == COMPONENT else ""
    base = text.replace("\\", "/").rsplit("/", 1)[-1].lower()
    base = base[:-4] if base.endswith(".exe") else base
    return base if base in (GGUF_PROGRAM, STRATA_PROGRAM) else ""


def engine_has_program(components=None, program: str = STRATA_PROGRAM) -> bool | None:
    """Does the installed q4_lite component hold `program` (and, once QWEN4_STRATA_ENGINE_MIN is set, is it that version or newer)?  None when no component is installed here (nothing to
    judge: the install fetches it), False when the newest installed one lacks it: the Models panel then says "needs a newer engine" for a .strata build.  Reads the manifests only, never raises."""
    try:
        from strata_control import engine_component as ec, shape_engine
        have = shape_engine.installed(SHAPE, components)
        if not have:
            return None
        newest = have[-1]
        if not ec.program_path(newest.exe, program).is_file():
            return False
        if QWEN4_STRATA_ENGINE_MIN and ec._version_key(newest.version) < ec._version_key(QWEN4_STRATA_ENGINE_MIN):
            return False
        return True
    except Exception:                                        # noqa: BLE001 - a missing or damaged folder: not judged
        return None
TITLE = "Qwen Qwen4-35B-A3B"
BY = "Strata's own quantization of Qwen's model"
BUILDS = ("Compact", "Balanced", "Ultra")
DEFAULT_BUILD = "Compact"
#: the PLE n-gram table: a GGUF the engine reads beside the model.  Q4 is the default, Q8_0 when the RAM allows (qwen4_fit.ple_for)
PLE_KINDS = ("Q4", "Q8")
DEFAULT_PLE = "Q4"
FILE_PREFIX = "Qwen4-35B-A3B-"
MODEL_FILES = {"Compact": "Qwen4-35B-A3B-Compact.strata", "Balanced": "Qwen4-35B-A3B-Balanced.strata", "Ultra": "Qwen4-35B-A3B-Ultra.strata"}
PLE_FILES = {"Q4": "Qwen4-35B-A3B-PLE-Q4.gguf", "Q8": "Qwen4-35B-A3B-PLE-Q8_0.gguf"}
MTP_FILE = "Qwen4-35B-A3B-MTP.strata"
VISION_FILE = "Qwen4-35B-A3B-Vision.strata"
LOOP_FILE = "Qwen4-35B-A3B-Loop.safetensors"
#: Loop (2 steps): the model's recurrent-depth adapter (147 MB).  When it is on, the engine runs a 2-step recurrent-depth pass (thinks each word twice: slower, a little closer to the original model).  OFF by
#: default; optional and small: the file is fetched and handed to the engine ONLY when Loop is on.  Shown only for Qwen4 with Strata's own quant.  CLI: `--loop on|off`, run config key `qwen4_loop`.
DEFAULT_LOOP = False
LOOP_STEPS = 2
LOOP_CONFIG_KEY = "qwen4_loop"          # the run config's path of the Loop file when Loop is on (absent = off)
LOOP_WORDS = "Loop (2 steps): thinks each word twice. Slower (about 40% fewer words per second while writing, prompt reading about half as fast), a little closer to the original model."
#: the Loop file's format is strata_dual_coda_loop_v1 with bypass_effort_off = true: when Effort is Off the engine bypasses the loop, so the option has no effect there (Q4-LOOP sends the flags)
LOOP_BYPASS_EFFORT_OFF = True
LOOP_HELP = LOOP_WORDS + " It has no effect while Effort is Off."
#: THE Loop table: is Loop (2 steps) supported for a SOURCE of the model on a BACKEND of the engine?  ONE table, every use reads it (loop_ready): setup, `strata launch`, the catalog row, serve, the app
#: (which mirrors it once in app/host/server/qwen4.mjs and once in app/host/src/lib/qwen4.ts; the host test parses this dict and pins the three together).  False = "coming": Loop is shown disabled
#: ("Loop (2 steps) - coming soon"), `--loop on` warns once and behaves as off (no qwen4_loop key, no --loop-adapter / --loop-passes / --loop-coda / --loop-direct-t1 arguments, no Loop file download).
#: Sources: "strata" = the Compact / Balanced / Ultra .strata builds on the standalone strata-q4-lite host; "gguf" = UD-Q4_K_XL on the qwen4exp engine.  Loop runs ONLY on the qwen4exp engine, so
#: ("gguf", "cuda") is True (Q4-LOOP is merged: the CUDA Loop of the qwen4exp engine) and so is ("gguf", "metal") (the Metal Loop, #7776 and the dual-coda file); ("strata", "cuda") is True since
#: Q4-LOOP's strata-q4-lite --serve Loop (INFO loop=1 loop_passes=2, INT #48: an engine older than that rejects the per-request loop_passes key, so the server sends it only when the INFO says so);
#: the strata builds on HIP and Metal are not done and stay False.
# ("strata", "hip"): runtime evidence is the R9700 (RDNA4) only; RDNA2 / RDNA3 / gfx1151 are compile-checked (Q4-HIP, rx6000 / rx7900 / halo / rx9070 builds of strata-q4-lite with q4_loop.cu), see INT-0226.md.
LOOP_READY = {("strata", "cuda"): True, ("strata", "hip"): True, ("strata", "metal"): True,
              ("gguf", "cuda"): True, ("gguf", "hip"): False, ("gguf", "metal"): True}
LOOP_MTP_NOTE = "The draft layer is off while Loop (2 steps) is on."
LOOP_COMING_NOTE = "Loop (2 steps) is coming: its engine support is not in this release yet, so it stays off."
LOOP_COMING_LABEL = "Loop (2 steps) - coming soon"
_BACKEND_WORDS = {"cuda": "an NVIDIA card", "hip": "an AMD card", "metal": "a Mac", "sycl": "an Intel Arc card"}


def loop_source(build) -> str:
    """The Loop table's source of a build: "gguf" for UD-Q4_K_XL, "strata" for every other build."""
    return "gguf" if build in GGUF_BUILDS else "strata"


def loop_ready(build, backend=None) -> bool:
    """Does the engine support Loop for this build on this backend (LOOP_READY)?  An unknown build or backend is False; no backend means "cuda"."""
    if build not in ALL_BUILDS:
        return False
    return bool(LOOP_READY.get((loop_source(build), str(backend or "cuda").lower()), False))


def loop_coming_note(build=None, backend=None) -> str:
    """The line for `--loop on` that does not count yet: LOOP_COMING_NOTE, naming the model and the card when they are known."""
    if build in ALL_BUILDS and str(backend or "").lower() in _BACKEND_WORDS:
        return f"Loop (2 steps) is coming: its engine support is not in this release yet for {build} on {_BACKEND_WORDS[str(backend).lower()]}, so it stays off."
    return LOOP_COMING_NOTE


def loop_coda(build) -> str:
    """The `--loop-coda` of a build: "compact" ONLY for the Compact .strata build; "universal" for Balanced, Ultra and the GGUF build (UD-Q4_K_XL), and for anything unknown (the default)."""
    return "compact" if str(build or "") == "Compact" else "universal"


def loop_engine_args(path, build=None, backend=None) -> list[str]:
    """The engine's arguments with Loop ON (Q4-LOOP's real flags): `--loop-adapter <Loop file> --loop-passes 2 --loop-coda universal|compact`.  NEVER `--loop-direct-t1`: no engine takes it (the `strata`
    engine exits 2 on it, the standalone host skips it); it is the Python server's own option, which serve/qwen4_kind.loop_direct_default turns on from the config's Loop key (the server then sends
    loop_passes=1 for requests with thinking disabled; the Loop file has bypass_effort_off = true).  Loop OFF passes nothing at all.  The engine clamps the lookup window itself."""
    if not path:
        return []
    if loop_source(build) == "strata" and str(backend or "").strip().lower() != "metal":   # a .strata tier on a Mac runs `strata` (qwen4exp): the GGUF spelling below, with the tier's coda (compact only for Compact)
        # the standalone strata-q4-lite engine (cuda / hip): the SAME names as the GGUF engine (--loop-adapter F --loop-passes 2); never --loop-coda (auto: compact on the
        return [ENGINE_FILE_FLAGS["loop"], str(path), ENGINE_LOOP_STEPS_FLAG, str(LOOP_STEPS)]      # Compact tier, universal otherwise: the engine decides)
    return [ENGINE_FILE_FLAGS["loop"], str(path), ENGINE_LOOP_STEPS_FLAG, str(LOOP_STEPS), ENGINE_LOOP_CODA_FLAG, loop_coda(build)]


def loop_drops_mtp(build, backend=None, loop=None) -> bool:
    """Does the Loop stand in for the draft layer?  Yes on the GGUF build (CUDA, Metal: Q4-LOOP has not run the MTP drafter together with --loop-adapter on the `strata` engine) and on a .strata tier
    on the standalone strata-q4-lite (the engine turns it off with the Loop); NOT on a .strata tier on a Mac (measured: MTP works there with the Loop).  The start has no `--mtp` and, where it needs
    one (the GGUF pack), the plain `--spec 2`.  `loop` is the Loop file's path or None (Loop off: nothing changes)."""
    return bool(loop) and loop_ready(build, backend) and (is_gguf_build(build) or uses_standalone_host(build, backend))



#: Q4-INTAKE vendors these (the tiktoken tokenizer and the chat template of the HF repo); the names are provisional until it reports
TOKENIZER_FILE = "tokenizer.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"
#: the tokenizer files, in the folder tokenizer/ of the Hugging Face repo (copied unchanged from Qwen/Qwen4-35B-A3B rev 849378c8 tokenizer-compat/, Q4-INTAKE 2026-12-04), pinned (bytes, sha256).
#: Strata reads tokenizer.json (Tokenizer.from_hf, pre="qwen35"), tokenizer_config.json, chat_template.jinja and generation_config.json (the stop ids 248046 / 248044); tiktoken.model is reference only.
TOKENIZER_DIR = "tokenizer"
TOKENIZER_FILES = {
    "tokenizer.json": (13_305_274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "tokenizer_config.json": (8_645, "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9"),
    "chat_template.jinja": (11_897, "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"),
    "generation_config.json": (201, "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
}
TOKENIZER_PRE = "qwen35"
TOKENIZER_FIT_NAMES = tuple(TOKENIZER_FILES)
DEFAULT_CONTEXT = qwen4_fit.DEFAULT_CONTEXT
CONTEXTS = qwen4_fit.CONTEXTS
MAX_CONTEXT = qwen4_fit.MAX_CONTEXT
#: Thinking on / off follows the template's think tags (Q4-INTAKE reports them): `--thinking on|off` sets the default of the start, a request can still ask the other way.  Off until INTAKE says.
THINKING = ("off", "on")
DEFAULT_THINKING = "off"
#: Qwen4's thinking has EFFORT LEVELS (owner's golden probes, bf16_evals): off / low / high / xhigh.  The setting is an Effort picker, not a plain on/off: the CLI word is `--effort off|low|high|xhigh`
#: (and the run config key `effort`), the app menu says Off / Low / High / X-High.  The chat template decides how each level is passed (Q4-INTAKE reports it); EFFORT_TEMPLATE_VALUE is the one table
#: of what a level becomes in the template's variables (None = INTAKE has not said yet, serve then passes the level word itself).  `thinking on` means High, `thinking off` means Off.
EFFORTS = ("off", "low", "high", "xhigh")
DEFAULT_EFFORT = "high"                      # the model's own default (the template defaults to high; every one of the owner's BF16 evals ran high; Q4-INTAKE 2026-12-04).  Off and Low stay in the menu.
EFFORT_WORDS = {"off": "Off", "low": "Low", "high": "High", "xhigh": "X-High"}
EFFORT_CONFIG_KEY = "effort"
EFFORT_TEMPLATE_VALUE: dict = {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}   # the template writes `Reasoning effort is set to <word>.`; off also means enable_thinking=false (serve/qwen4_dialect.py)
EFFORT_FROM_THINKING = {"off": "off", "on": "high"}


def effort_of(word) -> str | None:
    """A person's word (case, "x-high", "extra high", thinking on / off, true / false) as one of EFFORTS, None for anything else."""
    w = str(word if word is not None else "").strip().lower().replace("_", "-").replace(" ", "-")
    w = {"x-high": "xhigh", "extra-high": "xhigh", "extrahigh": "xhigh", "none": "off", "false": "off", "true": "on", "medium": None}.get(w, w)
    if w in EFFORTS:
        return w
    return EFFORT_FROM_THINKING.get(w)
#: MTP (the model's own multi-token-prediction layer, the sidecar file): Auto (the engine decides at start), On (forced), Off.  Like Ling's.
DEFAULT_MTP = True
MTP_MODES = ("auto", "on", "off")
DEFAULT_MTP_MODE = "auto"
MTP_MODE_KEY = "qwen4_mtp_mode"       # the run config's word next to the path: "auto" (also when absent) or "on"; no path = off
MTP_CONFIG_KEY = "qwen4_mtp"          # the run config's path of the sidecar (serve turns it into the engine's flags; like Ling's `ling32_mtp`)
DEFAULT_VISION = True                 # pictures are in the default download set (the Vision shard)
BACKENDS = ("cuda", "hip", "metal", "sycl")   # NVIDIA, AMD (discrete + Strix Halo), Apple and Intel Arc / Battlemage (SYCL)
#: How each companion file is handed to the engine: {role: flag}.  PROVISIONAL, one table (CORE-API.md decides): the model is the engine's `--native` file like the other .strata families, the
#: PLE table is `--ple-gguf` (the flag the Flash-Next engine already has), the sidecar `--mtp`, the picture shard `--vision`.  Loop's flags are Q4-LOOP's real ones (f-0226-q4-loop):
#: `--loop-adapter FILE --loop-passes 2 --loop-coda universal|compact` and, with Loop on, the server's `--loop-direct-t1`.
ENGINE_FILE_FLAGS = {"model": "--native", "ple": "--ple-gguf", "mtp": "--mtp", "vision": "--vision", "loop": "--loop-adapter"}
ENGINE_LOOP_STEPS_FLAG = "--loop-passes"      # the number of passes (2; 3 also works, costs more: keep 2)
ENGINE_LOOP_CODA_FLAG = "--loop-coda"         # compact | universal (loop_coda(build))
ENGINE_LOOP_DIRECT_FLAG = "--loop-direct-t1"  # the Python SERVER's flag, never an engine argument (kept here only so Loop off and a stale config strip it)
LOOP_DIRECT_CONFIG_KEY = "loop_direct_t1"   # the run config key the server reads (true while Loop is on: requests with Effort Off send loop_passes=1)
ENGINE_LOOP_FLAGS = (ENGINE_FILE_FLAGS["loop"], ENGINE_LOOP_STEPS_FLAG, ENGINE_LOOP_CODA_FLAG, ENGINE_LOOP_DIRECT_FLAG)   # every Loop flag: stripped together when Loop is off
ENGINE_FLAGS_VERIFIED = True          # ENGINE_FILE_FLAGS is the table of the GGUF build on the qwen4exp engine (Q4-GGUF ran the real model with it); the .strata builds have STRATA_BUILD_FLAGS below
#: THE command line of the standalone strata-q4-lite engine, for the SOURCE "strata" (the Compact / Balanced / Ultra .strata builds): Q4-CORE's CORE-API.md section 0 (2026-12-04).  The engine
#: rejects any flag it does not know with exit 2, so a flag is written ONLY when STRATA_BUILD_FLAG_READY says the engine takes it.  The GGUF build (UD-Q4_K_XL) runs on the qwen4exp engine and
#: keeps ENGINE_FILE_FLAGS above (--native, --ctx is --max-context there).
STRATA_BUILD_FLAGS = {"model": "--model", "ple": "--ple-gguf", "ctx": "--max-ctx", "device": "--device", "mtp": "--mtp", "spec": "--spec", "vision": "--vision", "loop": ENGINE_FILE_FLAGS["loop"], "loop_passes": ENGINE_LOOP_STEPS_FLAG}
#: which flags the strata-q4-lite engine takes today (CORE-API.md section 0): flip each to True when CORE-API.md / `strata-q4-lite --version` says it is there.  mtp (+ --spec K): the MTP worker, ETA
#: 11:30; vision: after text + Loop; loop: Q4-LOOP's strata spelling `--loop 2 --loop-file PATH`; serve: the engine's `--serve` (SHIP worker), without which a strata build cannot be started by Strata.
STRATA_BUILD_FLAG_READY = {"model": True, "ple": True, "ctx": True, "device": True, "mtp": True, "vision": False, "loop": True, "serve": True}
#: what a .strata tier takes on a Mac (Metal): converted at install and run on `strata` (qwen4exp), so the draft layer (`--mtp <rt> --spec 2`) and pictures (Vision.strata converted to the mmproj, the Metal
#: tower) work today; Loop is coming (LOOP_READY).  ONE table, mirrored in app/host/server/qwen4.mjs and src/lib/qwen4.ts (the host test parses this dict and pins the three).
STRATA_METAL_READY = {"mtp": True, "vision": True, "loop": True}
STRATA_SPEC_ARGS = ["--spec", "2"]            # with --mtp <MTP.strata> on a strata build: K = 2, what the lanes measured (Q4-CORE #53/#56: A6000 Compact 1.35x, R9700 1.59x, 3060 1.08-1.12x); the engine raises the VRAM reserve to 1000 MiB by itself
STRATA_LOOP_ALIASES = ("--loop", "--loop-file")  # the engine's own short spelling (`--loop 2 --loop-file F`): accepted by it, never written by us, but stripped like the rest
ALL_LOOP_FLAGS = ENGINE_LOOP_FLAGS + STRATA_LOOP_ALIASES        # every Loop flag of either spelling: stripped together when Loop is off or not ready
#: THE flags of `strata-q4-lite --serve` (SHIP, GATE-Q4-SERVE; any other flag exits 2): {flag: values taken}.  Aliases the engine accepts: --native = --model, --max-context = --max-ctx, --gpu = --device.
STRATA_SERVE_FLAGS = {"--model": 1, "--native": 1, "--ple-gguf": 1, "--max-ctx": 1, "--max-context": 1, "--device": 1, "--gpu": 1, "--chunk": 1, "--max-tokens": 1, "--eos": 1,
                      "--vram-budget": 1, "--vram-reserve": 1, "--embed-host": 1, "--mtp": 1, "--spec": 1, "--loop-adapter": 1, "--loop-passes": 1, "--loop": 1, "--loop-file": 1, "--loop-coda": 1, "--kv": 1}      # the Loop flags: only with a Loop ready for the build (serve strips them otherwise)
#: `--kv` is in the table for when the host takes it, but passed ONLY when strata_kv_flag_ready() (KV_READY of the "strata" source); before that serve drops it with the usual one line (exit 2 otherwise)
STRATA_SERVE_GATED = ("--kv",)
#: flags the engine ACCEPTS AND IGNORES (it prints a stderr note): the launcher's and the GGUF build's spellings of options this engine does not have yet.  Serve leaves them out of the start, quietly.
STRATA_SERVE_IGNORED = frozenset({"--vision", "--loop-direct-t1", "--spec-min-p", "--conversation-cache-mib",
                                  "--ple-io", "--threads", "--batch", "--logits-rows", "--kv-init", "--tail-role-token", "--session-save-reclaim", "--no-mmap", "--ple-ram"})
#: the GEN keys the engine takes (a request sends nothing else; hold=, logprobs=, image= and the loop keys are answered ERR): serve/server.py StrataEngine.sampling_keys(q4s=True)
STRATA_GEN_KEYS = ("temperature", "top_p", "top_k", "min_p", "seed", "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "pen_from", "thinking")
STRATA_TOP_K_CAP = 64
STRATA_COMING_NOTE = "Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now."


def coming_note(build=None, backend=None) -> str:
    """The Terminal's line for what the engine of this build does not take yet: the draft layer and picture reading (both), or only one of them (the draft layer is ready on every backend now, so on
    CUDA and HIP only picture reading is left)."""
    mtp, vis = mtp_ready(build, backend), vision_ready(build, backend)
    if mtp and not vis:
        return "Coming with the engine: picture reading is not in the engine for this build yet. It stays off for now."
    if vis and not mtp:
        return "Coming with the engine: the draft layer (MTP) is not in the engine for this build yet. It stays off for now."
    return STRATA_COMING_NOTE


STRATA_SERVE_NOTE = "The engine's server mode is not in this build yet: this build starts when the engine for it is updated."
METAL_COMING_NOTE = "Picture reading is off for this build on this Mac: the tool that prepares it is not in this Strata, or it did not finish. Everything else works."


def mtp_ready(build, backend=None) -> bool:
    """Does the engine take the MTP sidecar for this build?  The GGUF build: yes (its drafter runtime); a .strata tier on a Mac: yes (the Metal drafter, `--mtp <rt> --spec 2`, Q4-METAL); a .strata
    tier on the standalone host: STRATA_BUILD_FLAG_READY["mtp"] (yes since Q4-CORE's MTP work: `--mtp <MTP.strata> --spec 2`)."""
    if uses_metal_converter(build, backend):
        return bool(STRATA_METAL_READY["mtp"])
    return True if build in GGUF_BUILDS else bool(STRATA_BUILD_FLAG_READY["mtp"]) if build in BUILDS else False


def vision_ready(build, backend=None) -> bool:
    """Does the engine read pictures for this build?  The GGUF build: yes (strata-vision with the mmproj); a .strata tier on a Mac: yes (Vision.strata converted to the mmproj, the Metal tower);
    a .strata tier on the standalone host: STRATA_BUILD_FLAG_READY["vision"] (not yet)."""
    if uses_metal_converter(build, backend):
        return bool(STRATA_METAL_READY["vision"])
    return True if build in GGUF_BUILDS else bool(STRATA_BUILD_FLAG_READY["vision"]) if build in BUILDS else False


def strata_serve_ready() -> bool:
    """The table's word for the strata-q4-lite engine's `--serve` (serve/qwen4_kind.engine_serves also asks the engine itself).  False today."""
    return bool(STRATA_BUILD_FLAG_READY["serve"])


def model_arg(args) -> str | None:
    """The model file an engine argument list names: the value of `--model` (a .strata build) or `--native` (the GGUF build's trunk view), else None."""
    a = [str(x) for x in (args or [])]
    for flag in (STRATA_BUILD_FLAGS["model"], ENGINE_FILE_FLAGS["model"]):
        if flag in a[:-1]:
            return a[a.index(flag) + 1]
    return None
LICENSE_NOTE = "Qwen's base model terms (the model card of Qwen/Qwen4-35B-A3B, Hugging Face revision 849378c8db0d4537b7c6731738147378729d8920)"
HF_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

#: file name -> (bytes, sha256)
FILES = {
    "Qwen4-35B-A3B-Compact.strata": (11_489_329_152, "57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829"),
    "Qwen4-35B-A3B-Balanced.strata": (22_636_199_936, "8f2ee55fe78b42653909e2d21caa8a120e7e9cf055b4af30506b2beca1340be7"),
    "Qwen4-35B-A3B-Ultra.strata": (28_078_309_376, "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438"),
    "Qwen4-35B-A3B-MTP.strata": (375_226_368, "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"),
    "Qwen4-35B-A3B-Vision.strata": (893_190_144, "950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0"),
    "Qwen4-35B-A3B-Loop.safetensors": (147_355_424, "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"),
    "Qwen4-35B-A3B-PLE-Q8_0.gguf": (21_760_423_792, "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56"),
    "Qwen4-35B-A3B-PLE-Q4.gguf": (11_520_226_288, "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60"),
}
BUILD_ABOUT = {
    "UD-Q4_K_XL": "Unsloth's UD-Q4_K_XL GGUF of the model (community-supported); prepared for the engine at install",
    "UD-IQ4_XS": "Unsloth's UD-IQ4_XS GGUF of the model (community-supported): faster, fits fully on a 24 GB card; prepared for the engine at install",
    "UD-IQ3_XXS": "Unsloth's UD-IQ3_XXS GGUF of the model (community-supported): the smallest, for 12 to 16 GB cards; prepared for the engine at install",
    "GSQ-RCO-IQ3_XXS": "ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF of the model (community-supported): its own quantizer moves the bits to where they pay, so one layer mixes 2-bit and 3-bit experts; prepared for the engine at install",
    "GSQ-RCO-IQ2_S": "ISTA-DASLab's GSQ-RCO IQ2_S GGUF of the model (community-supported): the smallest GSQ-RCO pack; prepared for the engine at install",
    "GSQ-RCO-Q2_K_XL": "ISTA-DASLab's GSQ-RCO Q2_K_XL GGUF of the model (community-supported): prepared for the engine at install",
    "GSQ-RCO-IQ3_S": "ISTA-DASLab's GSQ-RCO IQ3_S GGUF of the model (community-supported): the largest GSQ-RCO pack; prepared for the engine at install",
    "Compact": "the smallest build: for a 12 to 16 GB graphics card, or a Mac or PC with limited memory",
    "Balanced": "the middle build: for a 24 GB graphics card",
    "Ultra": "the best quality: for a card of 32 GB or more",
}

# ---- the GGUF builds that are not Unsloth's: ISTA-DASLab's GSQ-RCO packs of the same model (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S) ----
# The lab's own quantizer (GSQ + RCO), the one that made Qwen3.8-Flash-Next's GSQ-RCO sizes.  Strata's Q4-INTAKE pass over its published file
# (terminal/tools/qwen4_intake.py, 2026-12-06, at the revision below): arch qwen4exp, 2048 x 512 x 40 layers x 256 experts x 8 selected, 110,676 routed
# tensors, 912 split tensors, the experts IQ3_XXS 16,384 / IQ3_S 16,384 / IQ4_XS 16,384 / IQ1_M 16,384 / IQ2_XXS 16,380 / IQ2_XS 16,380 / IQ2_S 16,380,
# MTP Q8_0 + BF16, the PLE n-gram table as one BF16 file of its own.  RCO moves the bits to where they pay, so gate / up / down carry different formats and
# a DOWN lands on a 2-bit i-quant in six of the 40 layers (1 IQ2_XXS, 1 IQ2_XS, 4 IQ2_S): the CUDA expert kernels already had all three for gate/up, only
# the down list was missing them (kernels/cuda/iq_kernels.cu STRATA_D_FMTS; before that the intake said "CASE C: port first", see that list's comment).  SYCL and Metal have no kernels for those gate / down pairs
# (BACKEND_LISTS in tools/qwen4_intake.py: sycl and metal NOT ALL for this file), so this build runs on NVIDIA and AMD cards until those ports catch up; nothing here is measured on a card yet (docs/TEST_REQUESTS.md).
GSQ_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
GSQ_REVISION = "e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce"    # the repo's main branch, read from Hugging Face 2026-12-06
GSQ_BUILD = "GSQ-RCO-IQ3_XXS"
GSQ_CREDIT = "GSQ + RCO quantization by ISTA-DASLab (IST Austria), Apache-2.0, on Qwen's base weights"
#: Its second file is the n-gram PLE table on its own (40,960,917,696 B BF16 = 128 x 160,003,584 x 2 B; the 192 bytes over the product are the GGUF's own
#: header and alignment).  One table serves every GSQ-RCO size, so setup downloads it once; the repo publishes the Q8_0 table beside it (more RAM, no re-pack).
GSQ_NGRAM_REMOTE = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
GSQ_NGRAM_FILE = "Qwen4-35B-A3B-ngram-BF16.gguf"            # beside the shards, the name every other GGUF file has there
GSQ_NGRAM_BYTES = 40_960_917_696
GSQ_NGRAM_SHA = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"
GSQ_NGRAM_Q8_REMOTE = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
GSQ_NGRAM_Q8_BYTES = 21_760_487_616
GSQ_NGRAM_Q8_SHA = "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
#: The first engine release with GPU kernels for the 2-bit DOWN experts of this pack (16 / 17 / 22 added to kernels/cuda/iq_kernels.cu STRATA_D_FMTS).  Empty on purpose while the change is only in
#: this source tree: the newest engine installed here (0.1.75.1) refuses the prepared pack at start - "layer 1's experts are ?/IQ2_XXS (ggml types 29/16), which this engine has no GPU kernels for"
#: (2026-12-06, on the pack prepared from the published shard) - while an engine compiled from this tree passes the same check.  Write the version that ships those kernels here; gsq_engine_note follows it.
GSQ_ENGINE_MIN = ""


def gsq_engine_note(build: str | None = None) -> str | None:
    """Why a GSQ-RCO build can stop at the engine, in plain words (None for every other build, and None once GSQ_ENGINE_MIN names a released engine this PC already has).  The engine checks every
    layer's expert formats before it allocates anything (src/program/generate.cpp: native_expert_supported), and this quantizer's packs carry different formats per projection: gate / up / down
    differ, so a layer runs IQ1_M gate / up over an IQ2_XXS down."""
    if not str(build or "").startswith("GSQ-RCO-"):
        return None
    try:
        from strata_control import engine_component as ec, shape_engine
        have = shape_engine.installed(SHAPE, None)
    except Exception:                                          # noqa: BLE001 - a missing or damaged component folder: nothing to judge
        have = []
    if GSQ_ENGINE_MIN and have and ec._version_key(have[-1].version) >= ec._version_key(GSQ_ENGINE_MIN):
        return None
    if GSQ_ENGINE_MIN:
        return (f"{build} needs the {GSQ_ENGINE_MIN} engine or newer: it is the engine with GPU kernels for this pack's 2-bit down experts (IQ2_XXS, IQ2_XS, IQ2_S). "
                "Run `strata update` (or Download / repair in the app) to fetch it.")
    return (f"{build} needs GPU kernels for its 2-bit down experts (IQ2_XXS, IQ2_XS, IQ2_S), which this Strata's engine source has and no released engine has yet: the engine "
            "installed here stops at start with \"layer 1's experts are ?/IQ2_XXS ... this engine has no GPU kernels for\". Until that engine is released, this build runs on an engine "
            "compiled from this source (START-HERE.bat / setup.sh).")

# ---- the fourth build: Unsloth's UD-Q4_K_XL GGUF (owner, 2026-12-04), run by the SAME strata-q4-lite engine through community PR #7774's path ----
#: ALL VALUES HERE ARE PROVISIONAL until lane Q4-GGUF sends the exact repo, revision, sizes and sha256 (a size or sha of None = not pinned yet: any size is taken, nothing is verified by hash).
#: ONE table.  The files: the model in two shards (shard 2 holds the PLE table, per_layer_token_embd 11.5 GB IQ4_NL, which the engine reads with --ple-gguf), the MTP sidecar
#: MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (setup builds the engine's rt file from it with tools/mtp_qwen4_rt.py) and mmproj-BF16.gguf for pictures.  Install runs tools/qwen4_split_gguf.py (it writes a
#: 40-block trunk view, trunk40.gguf) and then iq_pack.  Engine argv: --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf <shard 2>, plus --mtp <rt> --spec 4.
GGUF_BUILDS = ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")      # Unsloth's three quants (owner 2026-12-04: "all quants able to be picked") + ISTA-DASLab's GSQ-RCO packs, smallest shard first; the first is the default pick.  The names are written out (not the constants) because app/host/tests/qwen4-family.test.mjs reads this line as text; a test pins GSQ_BUILD in the tuple
GGUF_BUILD = "UD-Q4_K_XL"                                     # the default GGUF build (the old single name: every caller that names no quant means this one)
GGUF_TITLE = "UD-Q4_K_XL (Unsloth GGUF)"
ALL_BUILDS = BUILDS + GGUF_BUILDS
GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"                   # public Hugging Face, never re-hosted
GGUF_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"   # pinned by Q4-GGUF (2026-12-04); setup.py builds the file addresses from the repo, this revision and the path

#: THE per-quant table (all three at the SAME revision, pinned by Q4-GGUF 2026-12-04).  Only shard 1 differs per quant: (local name, bytes, sha256 = the HF LFS oid, checked after the download).  `trunk_view` is the
#: size of the prepared trunk view (qwen4_split_gguf) and `pack` the iq_pack output, `extra_gb` the disk the install writes beyond the download (trunk view + pack + the drafter runtime), `vram_min_gib` the
#: card that holds the trunk (below it the rest streams from RAM: a warning, never a block), `top1`/`kl` the golden probe against BF16.  trunk_view for UD-IQ4_XS and the GSQ-RCO packs Q2_K_XL and IQ3_S is an ESTIMATE (not opened on this machine); every other number was measured.
GGUF_QUANTS = {
    "UD-Q4_K_XL": {"title": "UD-Q4_K_XL (Unsloth GGUF)", "hint": "the default Unsloth pick", "top1": 0.9769, "kl": 0.0153, "vram_min_gib": 22.0, "extra_gb": 27.0, "trunk_view": 24_125_226_112, "pack": 782_000_000,
                   "shard1": ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24_719_106_144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8")},
    "UD-IQ4_XS": {"title": "UD-IQ4_XS (Unsloth GGUF)", "hint": "faster, fits fully on a 24 GB card", "top1": 0.9705, "kl": 0.0207, "vram_min_gib": 20.0, "extra_gb": 23.0, "trunk_view": 20_000_000_000, "pack": 800_000_000,
                  "shard1": ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20_516_282_464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c")},
    "UD-IQ3_XXS": {"title": "UD-IQ3_XXS (Unsloth GGUF)", "hint": "the smallest, for 12 to 16 GB cards", "top1": 0.9644, "kl": 0.0337, "vram_min_gib": 16.0, "extra_gb": 19.5, "trunk_view": 16_728_177_792, "pack": 819_744_211,
                   "shard1": ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17_214_963_808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb")},
    # The GSQ-RCO row is measured, not copied: shard 1 and the n-gram table are the size and SHA-256 the repo publishes (they match the files downloaded
    # 2026-12-06); trunk_view and pack are what terminal/tools/qwen4_split_gguf.py and terminal/tools/iq_pack.py wrote from that shard on this machine
    # (trunk view 15,051,128,128 B; dense.bin 1,868,714,496 B, 901 index tensors, 231 served natively from the GGUF, 0 in extra.bin).
    # `vram_min_gib` is a hint, not a measurement: no card has run this build yet (docs/TEST_REQUESTS.md).  Its bits per weight are read off the trunk view, not copied: 15,040,115,200 B of tensor bytes over
    # 35,037,607,040 parameters = 3.43 bpw, 3.25 without the BF16 token embedding (n-gram table aside, it is BF16 in its own file).  The published quants' top1 / kl numbers are Unsloth's own; this pack has none here.
    "GSQ-RCO-IQ3_XXS": {"title": "GSQ-RCO-IQ3_XXS (ISTA-DASLab GGUF)", "hint": "GSQ + RCO: more bits where they pay", "top1": None, "kl": None,
                "vram_min_gib": 16.0, "extra_gb": 16.9, "trunk_view": 15_051_128_128, "pack": 1_868_714_496,
                "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15_537_914_144, "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"),
                "shard2": (GSQ_NGRAM_FILE, GSQ_NGRAM_BYTES, GSQ_NGRAM_SHA), "ple_bytes": GSQ_NGRAM_BYTES,
                "repo": GSQ_REPO, "revision": GSQ_REVISION, "credit": GSQ_CREDIT,
                "remote": {"shard1": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "shard2": GSQ_NGRAM_REMOTE},
                "ngram_q8": (GSQ_NGRAM_Q8_REMOTE, GSQ_NGRAM_Q8_BYTES, GSQ_NGRAM_Q8_SHA)},
    # The three packs added alongside IQ3_XXS (the repo's other sizes): shard 1 is pinned from the repo's API (size + LFS sha256, checked after the download).
    # They share IQ3_XXS's n-gram table and Q8_0 alternative, and every pack carries 2-bit down experts (the repo's tensor-allocation files list IQ2_XXS / IQ2_XS / IQ2_S in all four).
    # IQ2_S was opened on this machine 2026-12-06 (setup ran it): trunk view 12,899,605,824 B; dense.bin 1,868,714,496 B - the same dense part as IQ3_XXS.  Q2_K_XL and IQ3_S stay estimates.
    "GSQ-RCO-IQ2_S": {"title": "GSQ-RCO-IQ2_S (ISTA-DASLab GGUF)", "hint": "GSQ + RCO: the smallest pack", "top1": None, "kl": None,
                "vram_min_gib": 14.0, "extra_gb": 14.8, "trunk_view": 12_899_605_824, "pack": 1_868_714_496,
                "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13_386_391_840, "69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3"),
                "shard2": (GSQ_NGRAM_FILE, GSQ_NGRAM_BYTES, GSQ_NGRAM_SHA), "ple_bytes": GSQ_NGRAM_BYTES,
                "repo": GSQ_REPO, "revision": GSQ_REVISION, "credit": GSQ_CREDIT,
                "remote": {"shard1": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", "shard2": GSQ_NGRAM_REMOTE},
                "ngram_q8": (GSQ_NGRAM_Q8_REMOTE, GSQ_NGRAM_Q8_BYTES, GSQ_NGRAM_Q8_SHA)},
    "GSQ-RCO-Q2_K_XL": {"title": "GSQ-RCO-Q2_K_XL (ISTA-DASLab GGUF)", "hint": "GSQ + RCO: another size", "top1": None, "kl": None,
                "vram_min_gib": 14.0, "extra_gb": 15.9, "trunk_view": 14_000_000_000, "pack": 1_900_000_000,
                "shard1": ("Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf", 14_462_927_136, "a9664f034322c58aa2f2ccc39e7dc98e4b794ffcb835493eff1580a82b45071d"),
                "shard2": (GSQ_NGRAM_FILE, GSQ_NGRAM_BYTES, GSQ_NGRAM_SHA), "ple_bytes": GSQ_NGRAM_BYTES,
                "repo": GSQ_REPO, "revision": GSQ_REVISION, "credit": GSQ_CREDIT,
                "remote": {"shard1": "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf", "shard2": GSQ_NGRAM_REMOTE},
                "ngram_q8": (GSQ_NGRAM_Q8_REMOTE, GSQ_NGRAM_Q8_BYTES, GSQ_NGRAM_Q8_SHA)},
    "GSQ-RCO-IQ3_S": {"title": "GSQ-RCO-IQ3_S (ISTA-DASLab GGUF)", "hint": "GSQ + RCO: the largest pack", "top1": None, "kl": None,
                "vram_min_gib": 16.0, "extra_gb": 17.9, "trunk_view": 16_000_000_000, "pack": 1_900_000_000,
                "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_613_949_728, "8f6eca998b30c253110c9916abcdc6d3ce659e771036feed1d918c92e92beb6e"),
                "shard2": (GSQ_NGRAM_FILE, GSQ_NGRAM_BYTES, GSQ_NGRAM_SHA), "ple_bytes": GSQ_NGRAM_BYTES,
                "repo": GSQ_REPO, "revision": GSQ_REVISION, "credit": GSQ_CREDIT,
                "remote": {"shard1": "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "shard2": GSQ_NGRAM_REMOTE},
                "ngram_q8": (GSQ_NGRAM_Q8_REMOTE, GSQ_NGRAM_Q8_BYTES, GSQ_NGRAM_Q8_SHA)},
}
#: the files every quant shares, by role -> (local name, bytes, sha256).  Shard 2 (the PLE / n-gram table, IQ4_NL) is BYTE-IDENTICAL in all three quants: ONE local name and one download per folder (it keeps the
#: name it always had, so an existing UD-Q4_K_XL install is already complete); the picture reader is one file at the repo root; `mtp` is Unsloth's optional sidecar (the drafter is built, see GGUF_MTP_CHAIN).
#: `shard1` here is the DEFAULT build's (the old single-build name; gguf_files(build) swaps in another quant's).
GGUF_FILES = {
    "shard1": GGUF_QUANTS[GGUF_BUILD]["shard1"],
    "shard2": ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),     # the PLE / n-gram table (IQ4_NL), the same bytes in every quant
    "mtp": ("mtp-Qwen4-35B-A3B-Q8_0.gguf", 2_006_805_984, "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89"),
    "mmproj": ("mmproj-BF16.gguf", 902_822_144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"),
}
#: where a file is in the repo (the local name is the last part: every file lands beside the others).  Shard 2 is fetched from the UD-Q4_K_XL folder for every quant (identical bytes, one local name).
GGUF_REMOTE = {"shard1": GGUF_BUILD + "/" + GGUF_FILES["shard1"][0], "shard2": GGUF_BUILD + "/" + GGUF_FILES["shard2"][0], "mtp": "MTP/" + GGUF_FILES["mtp"][0], "mmproj": GGUF_FILES["mmproj"][0]}
#: extra disk the install needs beyond the download of the default build (see GGUF_QUANTS[...]["extra_gb"]): the trunk view 24.1 GB, the pack 0.78 GB and the MTP runtime
GGUF_INSTALL_EXTRA_GB = GGUF_QUANTS[GGUF_BUILD]["extra_gb"]
GGUF_TRUNK_VIEW = "trunk40.gguf"                             # written by tools/qwen4_split_gguf.py beside the shards
GGUF_MTP_RT = "mtp-rt"                                       # the drafter runtime the engine reads (built at install by the BF16 route below)
#: THE drafter of the GGUF build (#7779's BF16 route, owner 2026-12-04): built at install from the public Qwen repo at the PINNED revision (HF_REVISION), only the `mtp.*` tensors by range requests (resumable, never
#: R2): tools/mtp_fetch.py fetch -> tools/mtp_pack.py --experts q8_0 -> tools/mtp_rt.py -> <folder>/mtp-rt (923 MiB).  K of `--spec K` is 3 on every card (qwen4_fit.MTP_SPEC_DEFAULT).  Unsloth's 1.95 GB MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf is no longer downloaded.
MTP_REPO = "Qwen/Qwen4-35B-A3B"                              # the public repo (setup.py makes the URL: <host>/<repo>/resolve/<HF_REVISION>/)
GGUF_MTP_CHAIN = ("tools/mtp_fetch.py", "tools/mtp_pack.py", "tools/mtp_rt.py")
GGUF_MTP_WORKDIR = "mtp-bf16"                                # the fetched tensors and the packed GGUF: temporary, removed once the runtime is built
GGUF_MTP_PACKED = "mtp-q8_0.gguf"
MTP_SPEC_CONFIG_KEY = "qwen4_mtp_spec"                       # the run config's K of `--spec K` (an int; setup and the launcher write it from the card, serve uses it, default 3)
GGUF_SPLIT_TOOL = "tools/qwen4_split_gguf.py"
GGUF_MTP_TOOL = "tools/mtp_qwen4_rt.py"
GGUF_PACK_NAME = "pack-UD-Q4_K_XL"                           # the iq_pack output folder of the default build (data/packs/<tag>), the engine's --pack; gguf_pack_name(build) for the others
GGUF_PROFILE_FILE = "expert-profile-40x256.bin"              # a uniform 40-layer x 256-expert STRP profile (write_uniform_profile): tools/make_profile.py is hard-wired to 48 layers
#: the engine's start flags that Q4-GGUF ran the real model with (strata --serve --pack P --native T --native-dense-gguf T --ple-gguf SHARD2 --expert-profile F --expert-cache auto --prefill 4096
#: --max-context N --kv fp16 --vram-reserve-mib 512 --spec 2).  A native pack needs --spec >= 2 even for plain decode.  With MTP: --mtp <rt> --spec 4 --spec-min-p 0.5 in place of --spec 2.
GGUF_RUN_ARGS = ["--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512"]
GGUF_PLAIN_SPEC = ["--spec", "2"]
GGUF_SPEC_MIN_P = "0.5"                                      # `--spec-min-p` with --mtp <rt>; K is qwen4_fit.mtp_spec_k(card) and the config's qwen4_mtp_spec (default 3)
GGUF_SPEC_DEFAULT_K = 3


def gguf_spec_args(k=None) -> list[str]:
    """The speculative flags of the GGUF build with the drafter: `--spec K --spec-min-p 0.5`."""
    return ["--spec", str(int(k) if k else GGUF_SPEC_DEFAULT_K), "--spec-min-p", GGUF_SPEC_MIN_P]
GGUF_ABOUT = "Unsloth's UD-Q4_K_XL GGUF of the model, community-supported (the same engine reads it); setup prepares it for the engine, which takes a few minutes"


# ---- the Mac install of the .strata tiers (Q4-METAL, INT #36): the tier's dense half is converted to a qwen4exp GGUF, the routed experts stay in the .strata (read through the key qwen4exp.strata_experts),
#: and the engine is `strata` (Metal).  Everything is made once, under the tier's own folder D = <models>/qwen4-35b-a3b/metal/<tier>/:
#:   D/<Tier>.gguf            qwen4_strata_to_gguf.py --strata <Tier>.strata --hf-dir D/hf --ple-gguf <PLE> --out D/<Tier>.gguf   (the .strata must stay where it is: its path is in the GGUF)
#:   D/mtp/mtp-q2_0.gguf      qwen4_mtp_strata_to_gguf.py --strata MTP.strata --out D/mtp/mtp-q2_0.gguf   and the folder D/mtp/rt (the engine reads the GGUF next to the rt folder it is given)
#:   D/pack/                  iq_pack.py --gguf D/<Tier>.gguf --out D/pack --compat-bf16, then qwen4_strata_pack_fix.py D/pack
#:   D/profile.bin            the neutral 40 x 256 expert profile (the same STRP bytes as write_uniform_profile)
#:   D/hf/                    the layout the converter reads: tokenizer-compat/{tokenizer.json, tokenizer_config.json, chat_template.jinja} and generation_config.json
#:   D/vision/mmproj-Qwen4-35B-A3B-Vision.gguf   qwen4_vision_strata_to_gguf.py --strata Qwen4-35B-A3B-Vision.strata --out <that file> (about 1 s, 0.9 GB, tensor-identical to Unsloth's mmproj-BF16.gguf, so the
#:                            existing picture reader takes it: the config's "vision" section {exe: strata-vision, mmproj, model: D/<Tier>.gguf, gpu: true} and a bare --vision in the engine args)
METAL_TOOLS = {"to_gguf": "tools/qwen4_strata_to_gguf.py", "mtp_to_gguf": "tools/qwen4_mtp_strata_to_gguf.py", "pack_fix": "tools/qwen4_strata_pack_fix.py", "iq_pack": "tools/iq_pack.py",
               "vision_to_gguf": "tools/qwen4_vision_strata_to_gguf.py"}
METAL_VISION_GGUF = "mmproj-Qwen4-35B-A3B-Vision.gguf"
METAL_SUBDIR = "metal"                                       # <models>/qwen4-35b-a3b/metal/<tier>/
METAL_MTP_GGUF = "mtp-q2_0.gguf"
METAL_PROFILE_FILE = "profile.bin"
#: the engine's start line on a Mac (Q4-METAL): strata --pack D/pack --native D/<Tier>.gguf --native-dense-gguf D/<Tier>.gguf --ple-gguf <PLE> --expert-profile D/profile.bin --expert-cache 64
#: --mmap-experts --prefill auto --spec 2 [--mtp D/mtp/rt] --max-context N; the environment below is part of the recipe (measured on an M5 Max).
METAL_RUN_ARGS = ["--expert-cache", "64", "--mmap-experts", "--prefill", "auto"]
METAL_SPEC_ARGS = ["--spec", "2"]
METAL_ENV = {"STRATA_METAL_STREAM": "0", "STRATA_HC_Q8": "0", "STRATA_PREFILL_CPU_SHARE": "0"}
#: the tokenizer files the converter reads, by name, and where each sits in its HF directory (the repo's tokenizer/ folder is flat, the converter wants tokenizer-compat/ for three of them)
HF_DIR_LAYOUT = {"tokenizer.json": "tokenizer-compat/tokenizer.json", "tokenizer_config.json": "tokenizer-compat/tokenizer_config.json",
                 "chat_template.jinja": "tokenizer-compat/chat_template.jinja", "generation_config.json": "generation_config.json"}


def metal_paths(models_folder, build: str) -> dict:
    """Every file of the Mac install of one tier, as paths: {"dir", "gguf", "pack", "profile", "mtp_dir", "mtp_gguf", "mtp_rt", "hf"}."""
    d = Path(models_folder) / METAL_SUBDIR / build.lower()
    return {"dir": d, "gguf": d / (build + ".gguf"), "pack": d / "pack", "profile": d / METAL_PROFILE_FILE, "mtp_dir": d / "mtp", "mtp_gguf": d / "mtp" / METAL_MTP_GGUF,
            "mtp_rt": d / "mtp" / "rt", "hf": d / "hf", "vision_dir": d / "vision", "mmproj": d / "vision" / METAL_VISION_GGUF}


def metal_engine_args(paths: dict, ple, ctx=None, vision: bool = False, loop=None, build=None) -> list[str]:
    """The engine's arguments of a .strata tier on a Mac: the converted GGUF as trunk and dense half, the pack, the PLE table, the neutral profile, `--spec 2`.  The MTP runtime is NOT here: it is the run
    config's `qwen4_mtp` key (serve adds `--mtp <rt>` at the start, so Auto / On / Off decide).  NEVER a `--kv`: the Metal window keeps the K/V cache in int8 only and ignores the flag (Q4-METAL).
    `vision`: the bare `--vision` (the picture reader itself is the config's "vision" section, metal_vision_section), like the GGUF build and Flash-Next."""
    out = ["--pack", str(paths["pack"]), "--native", str(paths["gguf"]), "--native-dense-gguf", str(paths["gguf"]), "--ple-gguf", str(ple), "--expert-profile", str(paths["profile"]), *METAL_RUN_ARGS,
           *METAL_SPEC_ARGS]
    if loop:                                                  # Loop (2 steps): `--loop-adapter F --loop-passes 2 --loop-coda compact|universal`; MTP stays on with it on Metal
        out += loop_engine_args(loop, build, "metal")
    if vision:
        out += ["--vision"]
    if ctx:
        out += ["--max-context", str(qwen4_fit.clamp_context(build, ctx))]        # the .strata tiers: up to 512K (qwen4_fit.CONTEXTS_STRATA)
    return out


def metal_vision_section(reader, paths: dict, max_tokens: int) -> dict:
    """The run config's "vision" section of a Mac tier: the picture reader program `strata-vision` of the engine package, the mmproj converted from Vision.strata, the converted model (opened vocab-only)
    and the Metal tower on (`gpu`: true is the Mac build's default)."""
    return {"exe": str(reader), "mmproj": str(paths["mmproj"]), "model": str(paths["gguf"]), "gpu": True, "max_tokens": int(max_tokens)}


def build_hf_dir(found: dict, hf) -> Path:
    """The directory the converter reads, made from the flat tokenizer files: `found` is {file name: path}; each is copied to its place in HF_DIR_LAYOUT under `hf` (a copy already there is kept)."""
    import shutil
    hf = Path(hf)
    for name, rel in HF_DIR_LAYOUT.items():
        dst = hf / rel
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found[name], dst)
    return hf


# ---- the K/V cache format (owner 2026-12-04; Q4-KV's measurements on UD-Q4_K_XL, A6000, 36 probes, KL against fp16: int8 0.0070, k8v4 0.0101, q4_0 0.0113; int8 prefill at 32K 3604 tok/s against 2841) ----
#: ONE table per source: the formats the engine takes for the GGUF build (qwen4exp engine) and for the .strata builds (the standalone strata-q4-lite host allocates fp16 for --max-ctx: no flag).  The
#: .strata list gains a word when Q4-KV reports a --kv-style flag.  k8v8 is not offered.  The memory per format is qwen4_fit.KV_BYTES_PER_TOKEN.
#: Q4-KV's final data (branch f-0226-q4-kv, tables in phaseA-tests/qwen4/KV-FORMATS.md): every format works on BOTH engines, the GGUF `strata` and the standalone `strata-q4-lite` (.strata builds).  KL against fp16 on
#: UD-Q4_K_XL: int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; decode speed is equal, int8 reads the prompt faster on the GGUF engine.  The engines' own default without --kv is fp16, so Strata passes `--kv`.
KV_CHOICES = {"gguf": ["int8", "fp16", "k8v4", "fp8", "q4_0"], "strata": ["int8", "fp16", "k8v4", "fp8", "q4_0"]}
KV_DEFAULT = {"gguf": "int8", "strata": "int8"}                 # int8 on every VRAM class, both paths (owner's choice, 2026-12-04): the engines' own default without --kv is fp16, so Strata passes --kv
#: a format the engine does not take, per (source, word): offered, written and passed only where True.  ONE table, mirrored by the app host (server/qwen4.mjs QWEN4_KV_READY; the host test parses this).
#: Q4-KV is merged into int-0226 (f-0226-q4-kv 9ac2b10705): `--kv fp16|int8|fp8|k8v4|q4_0` on both engines.  The standalone strata-q4-lite crashed on the four non-fp16 formats on any real prompt (gdn_conv_l2_multi illegal memory
#: access); the fix is f-0226-q4-kvfix e79432dd9c (INT #50, verified on all five at short and 32K prompts), so every entry is True.  A False entry turns a format off everywhere (choices, default, argv, serve's flag gate): an
#: engine package from before the fix is switched off the same way (the four "strata" entries).
KV_READY = {("gguf", "fp16"): True, ("gguf", "int8"): True, ("gguf", "k8v4"): True, ("gguf", "q4_0"): True, ("gguf", "fp8"): True,
            ("strata", "fp16"): True, ("strata", "int8"): True, ("strata", "k8v4"): True, ("strata", "q4_0"): True, ("strata", "fp8"): True}
#: a format that only some backends take: {word: backends}
KV_BACKENDS = {"fp8": ("cuda",)}
#: a backend whose engine has only some formats, for BOTH sources: the Metal window stores K/V as int8 and nothing else, and `--kv` is ignored there (Q4-METAL).  The panel shows the single value (the select is
#: disabled), the Terminal offers only int8, and setup, the launcher and serve write and pass no `--kv` on a Mac (kv_flag_wanted).  The memory term is the int8 bytes.
KV_BACKEND_CHOICES = {"metal": ["int8"]}
KV_BACKEND_NOTES = {"metal": "On a Mac the context memory is int8 (the only format the Mac engine has)."}


def kv_flag_wanted(backend=None) -> bool:
    """Is `--kv` written and passed for this backend?  Not on a Mac: the Metal engine ignores it, so it stays out of the argv and the config."""
    return str(backend or "").strip().lower() not in KV_BACKEND_CHOICES
KV_WORDS = {"int8": "same quality as fp16, faster prompt reading", "k8v4": "less memory for long context", "q4_0": "less memory for long context", "fp16": "the reference, most memory",
            "fp8": "like int8, slightly less exact; NVIDIA first"}
#: the K/V format of a start that names none steps down this way (never to fp8, never to fp16) when the chosen context does not fit: qwen4_fit.KV_STEP_ORDER, the one list
STRATA_KV_FLAG = "--kv"                                          # the standalone host's flag: it takes it once ANY format but fp16 is ready (fp16 is what it allocates without the flag)


def kv_ready(build, word) -> bool:
    """Does the engine of this build's source take this K/V format today (KV_READY)?  A word nobody lists is not ready."""
    return bool(KV_READY.get((loop_source(build), str(word or "").strip().lower()), False))


def kv_choices(build, backend=None) -> list[str]:
    """The K/V formats offered for this build on this backend: the source's list, minus a format whose readiness entry is False and a format this backend does not take (no backend means cuda)."""
    src = loop_source(build)
    be = str(backend or "cuda").lower()
    if be in KV_BACKEND_CHOICES:                             # a Mac: the Metal engine has int8 and nothing else, whatever the other engines' readiness says
        return list(KV_BACKEND_CHOICES[be])
    return [k for k in KV_CHOICES[src] if KV_READY.get((src, k), False) and be in KV_BACKENDS.get(k, (be,))]


def kv_default(build) -> str:
    """The K/V format of a start that names none: int8 where the engine takes it (the GGUF build; the .strata builds once KV_READY says so), else fp16 (what the engine allocates without a flag)."""
    word = KV_DEFAULT[loop_source(build)]
    return word if kv_ready(build, word) else "fp16"


def strata_kv_flag_ready() -> bool:
    """Does the standalone strata-q4-lite take `--kv` at all?  Only once a format other than fp16 is ready for the .strata builds: before that the host has the flag in no build and rejects it (exit 2)."""
    return any(KV_READY.get(("strata", k), False) for k in KV_CHOICES["strata"] if k != "fp16")


def strata_kv_args(kv, build=None, backend=None) -> list[str]:
    """`["--kv", X]` for a .strata build's start when the host takes the flag and X is ready for it (an unknown or not-ready word becomes the build's default); [] before then, and on a Mac (the Metal engine
    ignores the flag: kv_flag_wanted)."""
    if not strata_kv_flag_ready() or not kv_flag_wanted(backend):
        return []
    word = str(kv or "").strip().lower()
    return [STRATA_KV_FLAG, word if kv_ready(build or DEFAULT_BUILD, word) else kv_default(build or DEFAULT_BUILD)]


def kv_word(word, build, backend=None) -> tuple[str, str | None]:
    """(format, note): the person's word when this build takes it, else the build's default with one plain note (None when there is nothing to say: no word, or a word that is fine)."""
    default = kv_default(build)
    w = str(word or "").strip().lower()
    be = str(backend or "").strip().lower()
    if be in KV_BACKEND_CHOICES:                             # a Mac: int8 is the only format there is (both sources), said in the one plain line
        only = KV_BACKEND_CHOICES[be][0]
        return only, (None if not w or w == only else KV_BACKEND_NOTES[be])
    if not w:
        return default, None
    choices = kv_choices(build, backend)
    if w in choices:
        return w, None
    if w in KV_CHOICES[loop_source(build)]:                  # a format of this source that its engine (or this backend) does not take yet
        return default, f"--kv {w}: the engine for this build does not take that K/V format yet, so {default} is used"
    return default, f"--kv {w} is not a K/V format of this build (choose {', '.join(choices)}): {default} is used"


def is_gguf_build(build) -> bool:
    return build in GGUF_BUILDS


def _quant(build) -> str:
    """The quant a caller means: an unknown or empty build is the default GGUF build (the old single name)."""
    return build if build in GGUF_QUANTS else GGUF_BUILD


def gguf_files(build=None) -> dict:
    """role -> (local name, bytes, sha256) of one quant: the files every quant shares, with that quant's own files over them (its shard 1; the GSQ-RCO build
    publishes its own n-gram table too, so its row names it and Unsloth's shared shard 2 is not used for it)."""
    out = dict(GGUF_FILES)
    q = GGUF_QUANTS[_quant(build)]
    out.update({r: q[r] for r in ("shard1", "shard2", "mtp", "mmproj") if q.get(r)})
    return out


def gguf_remote(build=None) -> dict:
    """role -> the path of the file in the repo it comes from, for one quant (Unsloth keeps each quant's shard in that quant's folder and the shared files
    at MTP/ and the root; a build that publishes its own files names them in its row)."""
    q = GGUF_QUANTS[_quant(build)]
    out = dict(GGUF_REMOTE)
    out["shard1"] = _quant(build) + "/" + gguf_files(build)["shard1"][0]
    out.update(q.get("remote") or {})
    return out


def gguf_repo(role: str, build=None) -> tuple[str, str]:
    """(repo, revision) one file of this build comes from: the build's own repo for the files it publishes itself (its shard, its n-gram table), Unsloth's
    repo for the files every GGUF build shares (the picture reader, Unsloth's draft-layer file).  The public Qwen repo (MTP_REPO at HF_REVISION) is a
    different matter: the draft layer is built from Qwen's own weights, whichever pack the model came in."""
    q = GGUF_QUANTS[_quant(build)]
    if role in (q.get("remote") or {}):
        return str(q.get("repo") or GGUF_REPO), str(q.get("revision") or GGUF_REVISION)
    return GGUF_REPO, GGUF_REVISION


def gguf_pack_name(build=None) -> str:
    return "pack-" + _quant(build)


def gguf_trunk_view(build=None) -> str:
    """The prepared trunk view's file name: `trunk40.gguf` for the default build (what every earlier install wrote), `trunk40-<quant>.gguf` for another, so two quants share one folder."""
    q = _quant(build)
    return GGUF_TRUNK_VIEW if q == GGUF_BUILD else GGUF_TRUNK_VIEW.replace(".gguf", "-" + q + ".gguf")


def gguf_title(build=None) -> str:
    return GGUF_QUANTS[_quant(build)]["title"]


def gguf_about(build=None) -> str:
    """One plain line about a GGUF build: who made it and that setup prepares it.  Unsloth's quants keep the sentence they have always had; a build that
    publishes its own repo is named for that repo ("ISTA-DASLab's GSQ-RCO-IQ3_XXS GGUF of the model, ...")."""
    q = GGUF_QUANTS[_quant(build)]
    repo = str(q.get("repo") or GGUF_REPO)
    who = "Unsloth" if repo == GGUF_REPO else repo.split("/", 1)[0]
    return (f"{who}'s {_quant(build)} GGUF of the model, community-supported (the same engine reads it); "
            "setup prepares it for the engine, which takes a few minutes")


def gguf_credit(build=None) -> str | None:
    """Who made this GGUF: the line beside the license, for the builds that are neither Strata's nor Unsloth's (None for the Unsloth quants)."""
    return GGUF_QUANTS[_quant(build)].get("credit")


def build_of_gguf_file(path) -> str | None:
    """"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" (or the trunk view of a quant) -> "UD-IQ4_XS"; shard 2 and the picture reader name no quant; None for anything else."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    for b in GGUF_BUILDS:
        if name == GGUF_QUANTS[b]["shard1"][0] or name == gguf_trunk_view(b):
            return b
    return None


def gguf_files_of(vision: bool = DEFAULT_VISION, mtp: bool = False, build=None) -> list[str]:
    """The file names of the GGUF build, in download order: shard 1, shard 2 (the PLE table), then the picture reader.  The drafter is NOT a download any more (it is built at install from the Qwen repo,
    GGUF_MTP_CHAIN): `mtp=True` adds Unsloth's own 1.95 GB sidecar GGUF, an optional role kept defined for a person who wants that file."""
    order = ["shard1", "shard2"] + (["mmproj"] if vision else []) + (["mtp"] if mtp else [])
    files = gguf_files(build)
    return [files[r][0] for r in order]


def write_uniform_profile(path, n_layer: int = 40, n_expert: int = 256) -> None:
    """A uniform expert-cache profile (STRP v1): pairs interleaved across layers, expert-major (every layer's expert 0, then expert 1, ...).  The same bytes as Q4-GGUF's q4g_profile.py (81,944 B at 40 x 256)."""
    import struct
    ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    with open(path, "wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
        for l, e in ranked:
            f.write(struct.pack("<HH", l, e))
        for l in range(n_layer):
            f.write(struct.pack("<%di" % n_expert, *table[l]))


#: Qwen4's KV is small (10 attention layers, 2 KV heads: 0.67 GiB at 32K in fp16, 2.7 GiB at 128K), so streaming it to RAM does not pay below 64K: measured on an A6000 held to a 12 GB budget,
#: UD-Q4_K_XL at 32K, --kv-resident 16384 gave 160 more expert slots (3,660 to 3,820) but cost 17 % of the prefill speed (2,719 to 2,243 tok/s, fp16 K/V).  The Unsloth rule applies from 64K up.
KV_RESIDENT_MIN_CTX = 65536


def kv_resident_args(vram_gb, ram_gb, ctx, *, unified: bool = False, kv: str = "fp16") -> list[str]:
    """Q4-ELASTIC: the elastic KV of the Unsloth quants (#6354, gpu_fit.unsloth_kv_resident_default): on a discrete card with at least 16 GB of RAM the older KV pages of a long context
    stream to pinned RAM (`--kv-resident N`), so the card's memory stays with the expert cache.  Nothing when the card or the RAM is unknown, on a unified-memory PC, or below 64K."""
    if not vram_gb or not ram_gb or not ctx or int(ctx) < KV_RESIDENT_MIN_CTX:
        return []
    from strata_control import gpu_fit
    n = gpu_fit.unsloth_kv_resident_default(float(vram_gb), float(ram_gb), int(ctx), kv=kv, uma=bool(unified))
    return ["--kv-resident", str(int(n))] if n else []


def gguf_engine_args(trunk, ple_shard, *, pack=None, profile=None, mtp_rt=None, vision=None, loop=None, ctx=None, kv=None, spec_k=None, vram_gb=None, ram_gb=None, unified: bool = False, backend=None) -> list[str]:
    """The engine's arguments of the GGUF build: --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf <shard 2>, plus --mtp <rt> --spec 4 when the sidecar is on,
    and --kv-resident N (the elastic KV) when the card and the RAM are given and the context is 64K or more (kv_resident_args).  `--kv` is left out on a Mac (`backend` "metal": the Metal engine stores int8 only and ignores the flag)."""
    out = (["--pack", str(pack)] if pack else []) + ["--native", str(trunk), "--native-dense-gguf", str(trunk), "--ple-gguf", str(ple_shard)]
    if profile:
        out += ["--expert-profile", str(profile)]
    out += GGUF_RUN_ARGS
    if kv_flag_wanted(backend):
        out += ["--kv", kv if kv_ready(GGUF_BUILD, kv) else kv_default(GGUF_BUILD)]          # the K/V format (default int8: same quality as fp16, faster prompt reading); a format not ready (fp8 for now) becomes the default
    out += loop_engine_args(loop, GGUF_BUILD)             # the GGUF build's coda is universal
    if vision:
        out += ["--vision"]                      # a bare flag: the picture reader is the run config's "vision" section (strata-vision with the mmproj), as for Flash-Next
    out += (([ENGINE_FILE_FLAGS["mtp"], str(mtp_rt)] + gguf_spec_args(spec_k)) if mtp_rt and not loop_drops_mtp(GGUF_BUILD, backend, loop) else GGUF_PLAIN_SPEC)      # Loop on: no --mtp (loop_drops_mtp)
    if ctx:
        out += ["--max-context", str(int(ctx))]
        out += kv_resident_args(vram_gb, ram_gb, ctx, unified=unified, kv=kv if kv in KV_CHOICES["gguf"] else KV_DEFAULT["gguf"])
    return out

#: every file the family knows (any build, the PLE tables, the sidecar, the Vision shard, the Loop file)
ALL_FILES = tuple(FILES)


def build_file(build: str = DEFAULT_BUILD) -> str:
    try:
        return MODEL_FILES[build]
    except KeyError:
        raise KeyError(build) from None


def ple_file(ple: str = DEFAULT_PLE) -> str:
    try:
        return PLE_FILES[ple]
    except KeyError:
        raise KeyError(ple) from None


def files_of(build: str | None = None, vision: bool = DEFAULT_VISION, mtp: bool = DEFAULT_MTP, ple: str | None = None, loop: bool = DEFAULT_LOOP) -> list[str]:
    """The files one choice needs, in download order: the model, the PLE table, then the Vision shard, the MTP sidecar and the Loop file when wanted (Loop only when on).  `build` None is the default build."""
    build = build or DEFAULT_BUILD
    ple = ple or DEFAULT_PLE
    return [build_file(build), ple_file(ple)] + ([VISION_FILE] if vision else []) + ([MTP_FILE] if mtp else []) + ([LOOP_FILE] if loop else [])


def size_of(name: str) -> int | None:
    got = FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = FILES.get(name)
    return got[1] if got else None


def total_bytes(names) -> int:
    return sum(FILES[n][0] for n in names)


def model_key(build: str = DEFAULT_BUILD) -> str:
    """"Compact" -> the lower-case model id in a config's model_name: qwen4-35b-a3b-compact."""
    if build not in ALL_BUILDS:
        raise KeyError(build)
    return TAG + build.lower()


def build_of_model_name(model_name: str | None) -> str | None:
    """"qwen4-35b-a3b-ultra" -> "Ultra", None for any other model (the bare family id names the default build)."""
    low = str(model_name or "").lower()
    if low == FAMILY:
        return DEFAULT_BUILD
    for b in ALL_BUILDS:
        if low == TAG + b.lower():
            return b
    return None


def build_of_file(path) -> str | None:
    """"Qwen4-35B-A3B-Balanced.strata" -> "Balanced", None for anything else."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    for b, f in MODEL_FILES.items():
        if name == f:
            return b
    return None


def is_qwen4_model_path(path) -> bool:
    """True when a path names a Qwen4-35B-A3B file of the family (a build, the sidecar, the Vision shard, a PLE table or the Loop file)."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.startswith(FILE_PREFIX.lower()) and name.endswith((".strata", ".gguf", ".safetensors"))


def engine_args(model: str | os.PathLike, *, ple: str | os.PathLike | None = None, mtp: str | os.PathLike | None = None, vision: str | os.PathLike | None = None,
                loop: str | os.PathLike | None = None, ctx: int | None = None, device: int | None = None, kv: str | None = None, backend: str | None = None) -> list[str]:
    """The engine's arguments for a .strata build (Compact / Balanced / Ultra): `--model P --ple-gguf P --max-ctx N` (+ `--device N`), CORE-API.md section 0.  An optional flag the engine does not take
    yet is NOT written (it would exit 2): `loop`, `vision` and `mtp` count only when STRATA_BUILD_FLAG_READY says so.  The MTP sidecar is NOT put here by the launcher: like Ling's, it is kept in the
    run config's `qwen4_mtp` and turned into the engine's flags at the start (mtp_engine_args), so Auto / On / Off can decide."""
    f = STRATA_BUILD_FLAGS
    ready = STRATA_BUILD_FLAG_READY
    out = [f["model"], str(model)]
    if ple:
        out += [f["ple"], str(ple)]
    if ctx:
        out += [f["ctx"], str(qwen4_fit.clamp_context(None, ctx))]        # a .strata build takes up to 512K (qwen4_fit.CONTEXTS_STRATA): the largest it takes goes to the engine
    if device is not None:
        out += [f["device"], str(int(device))]
    out += strata_kv_args(kv, build_of_file(model), backend)            # `--kv int8` (the engine's own default is fp16): only once the host takes the flag (KV_READY), else nothing
    if loop and ready["loop"]:
        out += loop_engine_args(loop, build_of_file(model), backend)
    if vision and ready["vision"]:
        out += [f["vision"], str(vision)]
    if mtp and ready["mtp"]:
        out += [f["mtp"], str(mtp), *STRATA_SPEC_ARGS]
    return out


def mtp_engine_args(mtp: str | os.PathLike | None, mode: str | None = "auto", gguf: bool = False, spec_k=None, metal: bool = False) -> list[str]:
    """The sidecar's flags for a start: nothing for off or no file; `--mtp FILE` for auto and on (the engine's own rule decides in auto, as for the other speculative sidecars).  PROVISIONAL (see ENGINE_FILE_FLAGS).
    On a Mac (`metal`, a .strata tier): `--mtp <rt>` only, the depth stays the `--spec 2` already in the arguments (Q4-METAL's measurements)."""
    if not mtp or str(mode or "auto").lower() == "off":
        return []
    if metal:
        return [ENGINE_FILE_FLAGS["mtp"], str(mtp)]
    if not gguf:                                           # a .strata build: the engine's own spelling, only when it takes it (STRATA_BUILD_FLAG_READY["mtp"])
        return [STRATA_BUILD_FLAGS["mtp"], str(mtp), *STRATA_SPEC_ARGS] if STRATA_BUILD_FLAG_READY["mtp"] else []
    return [ENGINE_FILE_FLAGS["mtp"], str(mtp)] + gguf_spec_args(spec_k)


# ---- download sources (the shipped list is the private Hugging Face repo until `released` is true) ----

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "qwen4-sources.json"
SOURCE_ENV = "STRATA_QWEN4_SOURCE"
SHOW_ENV = "STRATA_QWEN4_SHOW"
HF_REPO = "strata-engine/Qwen4-35B-A3B-Strata"


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """The download sources in the order they are tried: the config's "qwen4_source", the environment's STRATA_QWEN4_SOURCE (a base URL), then the shipped list, which counts only when
    `released` is true.  Each is {"kind": "http", "base": url, "files": {name: [urls]}?}.  A file nobody lists falls back to base + "/" + name.  Never raises on a bad file."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("qwen4_source"))
    if env.get(SOURCE_ENV):
        out += _normalise(env[SOURCE_ENV])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:        # THE release switch: the shipped sources count only when this one word is true
            out += _normalise(data.get("sources"))
    except (OSError, ValueError):
        pass
    return out


def released(shipped: Path | None = None) -> bool:
    """Is Qwen4-35B-A3B released: the one switch in data/qwen4-sources.json (`"released": true`).  Released: the model is in every model list and its shipped sources are used.  Not released:
    it is listed only when a source is configured by hand, its files are on the disk, or STRATA_QWEN4_SHOW=1 (the tests and the owner)."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def shown(env: dict | None = None) -> bool:
    """STRATA_QWEN4_SHOW=1: list the family without a source or a file."""
    return (os.environ if env is None else env).get(SHOW_ENV) == "1"


def _normalise(item) -> list[dict]:
    if isinstance(item, str):
        return [{"kind": "http", "base": item.rstrip("/"), "files": {}}] if item.startswith(("http://", "https://")) else []
    if isinstance(item, dict):
        base = str(item.get("base") or "").rstrip("/")
        files = item.get("files") if isinstance(item.get("files"), dict) else {}
        if base.startswith(("http://", "https://")) or files:
            return [{"kind": "http", "base": base, "files": files}]
        return []
    if isinstance(item, list):
        return [x for sub in item for x in _normalise(sub)]
    return []


def urls_for(name: str, source: dict) -> list[str]:
    """The URL of one file at one source (one entry: the biggest file, 28 GB, is below Hugging Face's per-file limit, so nothing is split)."""
    listed = (source.get("files") or {}).get(name)
    if listed:
        return [listed] if isinstance(listed, str) else list(listed)
    base = source.get("base") or ""
    return [f"{base}/{name}"] if base else []


def offered(folder: str | os.PathLike | None = None, env: dict | None = None, cfg: dict | None = None) -> bool:
    """Is the family in the menus: released, a source set by hand, STRATA_QWEN4_SHOW=1, or at least one model file already in `folder`."""
    if released() or sources(env, cfg) or shown(env):
        return True
    return bool(folder is not None and any(n in local_files(folder) for n in MODEL_FILES.values()))


def find_file(name: str, model: str | os.PathLike | None, extra_dirs=()) -> Path | None:
    """A file of the family next to the model (or in one of `extra_dirs`), taken only at its pinned size."""
    dirs = ([Path(model).parent] if model else []) + [Path(d) for d in extra_dirs]
    pin = size_of(name)
    for d in dirs:
        p = d / name
        try:
            if p.is_file() and (pin is None or p.stat().st_size == pin):
                return p
        except OSError:
            continue
    return None


def find_mtp(model: str | os.PathLike | None, extra_dirs=()) -> Path | None:
    return find_file(MTP_FILE, model, extra_dirs)


def find_vision(model: str | os.PathLike | None, extra_dirs=()) -> Path | None:
    return find_file(VISION_FILE, model, extra_dirs)


def local_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The family's files that are already in `folder` (by name; a size that is not the pinned one is left out): the family is offered for these even with no source."""
    found: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in FILES.items():
        p = base / name
        try:
            if p.is_file() and p.stat().st_size == size:
                found[name] = p
        except OSError:
            continue
    return found
