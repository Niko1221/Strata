"""What a launch is made of, as plain data: the choices of the setup screens, the rules that turn them into warnings, and the
flags that say the same thing without the TUI.

No Textual, no network, standard library only: the screens, the flags and the saved presets all use this one description,
so `strata launch --preset X` and clicking through the screens cannot drift apart.

Rules of this file: recommend, never force. A choice that does not fit this computer is a warning with the reason; only
a value that cannot be run at all (a port that is not a number, an unknown access kind) is an error.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
from pathlib import Path
from dataclasses import asdict, dataclass, field, fields
from typing import Any

SCHEMA = "strata.launch/1"

#: setup.py's CONTEXTS (kept here only as the fallback when the installer files are not next to this terminal).
FALLBACK_CONTEXTS = (8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288)

ACCESS_KINDS = ("local", "lan", "address", "cloudflare", "tailscale")
#: Where the picture reader runs, in the words the plan, the summary and the running-server line all use (#0221 APPTUI: the plan said "the reader runs on the processor", the running line "pictures gpu").
PICTURE_WORDS = {"off": "off", "on": "on", "cpu": "on (the picture reader runs on the processor)", "gpu": "on (the picture reader runs on the graphics card)"}
PICTURE_SHORT = {"off": "off", "on": "on", "cpu": "on, read by the processor", "gpu": "on, read by the graphics card"}   # the same, for inside a bracket
ACCESS_WORDS = {"local": "This computer only", "lan": "My local network", "address": "One address only", "cloudflare": "Cloudflare tunnel",
                "tailscale": "Tailscale"}
TUNE_MODES = ("quick", "thorough", "skip")
VISION_MODES = ("off", "on", "gpu", "cpu")
MTP_MODES = ("on", "off", "auto")             # auto: Ling-3.2-Air and Qwen4-35B-A3B only (the engine decides at start; the default there); the other models take it as nothing said
#: Qwen4-35B-A3B (strata_control/qwen4_family.py PLE_KINDS + PLE_CHOICES; tests/terminal/test_qwen4_launch.py keeps them the same): the PLE n-gram table, Q4 (the default) or Q8_0 (when the RAM holds it) for
#: Compact / Balanced / Ultra; default (the build's own) or bf16 (full precision, 41 GB) for the kquants builds and GSQ-RCO-IQ3_S (qwen4_family.gguf_ple_options)
PLE_MODES = ("q4", "q8", "default", "bf16")
#: Qwen4-35B-A3B thinking effort (strata_control/qwen4_family.py EFFORTS; the test keeps them the same): `--effort off|low|high|xhigh`; `--thinking on|off` is the alias (on = high)
EFFORT_MODES = ("off", "low", "high", "xhigh")
#: Qwen4-35B-A3B Loop adapter (qwen4_family.LOOP_*): `--loop on|off`, off unless asked
LOOP_MODES = ("on", "off")
QWEN4_FAMILY = "qwen4-35b-a3b"
#: strata_control/split_engine.py MODES: the all-cards split engine on NVIDIA and AMD gfx1201 cards (auto = by itself where it is supported, the default)
SPLIT_MODES = ("auto", "on", "off")
#: Explicit 2-GPU Tensor Parallelism mode (`--tp auto|on|off` or `--tp auto|2|1`; translated per engine at launch)
TP_MODES = ("auto", "on", "off")


def normalize_tp(value: Any) -> str:
    """Normalize `--tp` values (`auto|on|off|2|1|0`) to canonical LaunchSettings form (`auto|on|off`)."""
    v = str(value or "").strip().lower()
    if v in ("auto",):
        return "auto"
    if v in ("on", "2", "true", "yes"):
        return "on"
    if v in ("off", "1", "0", "false", "no"):
        return "off"
    raise ValueError(f"'{value}' is not a tensor parallelism setting. Choose one of: auto, on, off, 2, 1.")
#: Ling-3.2-Air (strata_control/ling32_family.py THINKING, TIERS; tests/terminal/test_ling32_launch.py keeps them the same)
THINKING_MODES = ("on", "off")
TIER_MODES = ("auto", "A", "B", "C")
TURBO_SSD_NOTE = "--turbo-ssd: faster, may change answers. It only acts in tier C (part of the experts read from the SSD); off unless you ask."
#: strata_control/drafting.py MODES (tests/terminal/test_drafting.py keeps the two the same)
DRAFTING_MODES = ("auto", "mtp", "dflash2", "off")
#: setup.py DRAFT_VOCABS (tests/terminal/test_launch_draft_vocab.py keeps the two the same)
DRAFT_VOCAB_MODES = ("cjk", "en", "cyrillic", "fr", "latin", "arabic")
KV_MODES = ("int8", "q4_0", "k8v4", "fp16", "fp8", "k8v8", "bf16", "q8_0", "auto", "q5_0", "q4_1", "nvfp4")      # bf16/q8_0: NemoChonk; auto/q5_0/q4_1/nvfp4: Muse-Glimmer 1.5
INKLING_KV_MODES_CUDA = ("fp16", "fp8", "k8v8", "k8v4")
INKLING_KV_MODES_SAFE = ("fp16", "fp8")        # #6681: HIP/Metal/SYCL support fp16 and fp8 only (k8v4/k8v8 OOM on HIP)


def inkling_kv_modes(backend: str | None = None) -> tuple[str, ...]:
    """KV cache formats supported by strata-inkling for `backend` (fp16/fp8 on HIP/Metal/SYCL; fp16/fp8/k8v8/k8v4 on CUDA)."""
    return INKLING_KV_MODES_SAFE if str(backend or "").strip().lower() in ("hip", "metal", "sycl") else INKLING_KV_MODES_CUDA


def safe_inkling_kv(kv: str | None, backend: str | None = None) -> tuple[str | None, bool]:
    """Return (effective_kv, clamped) for Inkling-2-Mini: clamps k8v4/k8v8 -> fp8 on HIP/Metal/SYCL (#6681)."""
    if not kv:
        return None, False
    val = str(kv).strip().lower()
    allowed = inkling_kv_modes(backend)
    if val in allowed:
        return val, False
    if val in ("k8v4", "k8v8"):
        return "fp8", True
    return None, False


def inkling_kv_note(kv: str | None, backend: str | None = None) -> str | None:
    """The sentence for a `--kv` that Inkling-2-Mini does not take as it was typed: a Qwen format (int8, q4_0) or a format this card's backend lacks (k8v4 / k8v8
    on HIP, Metal and SYCL, which use fp8 instead). None when the value goes through as it is, or none was asked. Said at every launch, never dropped quietly
    (0.2.20 accepted `--kv k8v4` for an Inkling GGUF and wrote none: the 8-bit comparison it was meant for ran on the default)."""
    if not kv:
        return None
    val = str(kv).strip().lower()
    eff, clamped = safe_inkling_kv(val, backend)
    allowed = ", ".join(inkling_kv_modes(backend))
    if eff is None:
        return f"--kv {val} is not a memory format of Inkling-2-Mini (it takes {allowed}), so the engine's own default is used."
    if clamped:
        return f"Inkling-2-Mini on {backend or 'this card'} does not support --kv {val} (it takes {allowed}); using --kv {eff} instead."
    return None
DEFAULT_PORT = 8080

#: How many requests the card can answer at once (the spec's "fit to card" default): by graphics memory.
PARALLEL_BY_VRAM = ((32.0, 4), (24.0, 3), (20.0, 2), (0.0, 1))


def fit_parallel(vram_gb: float | None) -> int:
    """12 GB -> 1, 20 -> 2, 24 -> 3, 32 and more -> 4 (each step starts at the listed size)."""
    gb = float(vram_gb or 0.0)
    for floor, n in PARALLEL_BY_VRAM:
        if gb >= floor - 0.5:
            return n
    return 1


def parse_context(text: Any) -> int:
    """`128k`, `128K`, `131072` or `64 K` -> tokens. 1K is 1024 tokens (the engine's and setup's unit)."""
    raw = str(text).strip().lower().replace(" ", "").replace("_", "").replace(",", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(k|m)?", raw)
    if not m:
        raise ValueError(f"'{text}' is not a context size. Use a number of tokens or a size such as 32k, 64k, 128k, 256k.")
    value = float(m.group(1)) * {"k": 1024, "m": 1024 * 1024, None: 1}[m.group(2)]
    n = int(round(value))
    if n < 1024:
        raise ValueError(f"A context of {n} tokens is too small to be useful; the smallest size offered is 8k.")
    return n


def context_label(tokens: int | None) -> str:
    if not tokens:
        return "default"
    if tokens >= 1048576 and tokens % 1048576 == 0:        # 1,048,576 positions: "1M"
        return f"{tokens // 1048576}M"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    if tokens >= 1000:
        return f"{tokens / 1000:g}K"
    return str(tokens)


def words_for(tokens: int) -> str:
    """About how many English words fit (0.75 words per token, rounded to two figures)."""
    words = tokens * 0.75
    mag = 10 ** max(0, len(str(int(words))) - 2)
    return f"about {int(round(words / mag) * mag):,} words"


#: the name of a Hy4-Flash GGUF launch that was given none: the family's own, which is what the model's README tells people to stop
#: (`strata launch --stop --preset hy4-flash`) and what launch-hy4-flash.sh saves it as
HY4_GGUF_LAUNCH_NAME = "hy4-flash"


def unnamed_hy4_gguf_name(s) -> str | None:
    """The name a launch gets when its settings carry none and it is a Hy4-Flash GGUF: "hy4-flash", so that `--stop --preset hy4-flash` finds the
    launch however it was started (there is one Hy4 GGUF engine at a time). None for every other launch: they keep "<model> <context>"."""
    return HY4_GGUF_LAUNCH_NAME if is_hy4_gguf(s) and not getattr(s, "custom_id", None) else None


def is_hy4_gguf(s) -> bool:
    if s.family != "hy4-flash":
        return False
    from strata_control import hy4_gguf
    gguf_model = bool(s.model and (hy4_gguf.is_build(s.model) or hy4_gguf.is_pending_build(s.model)
                                   or hy4_gguf.is_legacy_build(s.model) or hy4_gguf.is_gsq_rco_build(s.model)))
    if s.model_path:
        path = Path(s.model_path).expanduser()
        if path.is_dir():
            if s.model and not gguf_model:
                return False
            return any(f for f in path.glob("*.gguf") if not f.name.lower().startswith("mmproj"))
        return path.suffix.lower() == ".gguf"
    return gguf_model


def is_hy4_gguf_local(s) -> bool:
    """True only when a Hy4-Flash GGUF launch targets explicit local files or a local engine (--model-path / --engine-path / --pack-path).
    Fresh downloads (`strata launch --family hy4-flash --model IQ2_CH` or choosing Hy4.1-Flash in the TUI) use the shipped `strata-hy4` shape engine + setup.py."""
    return is_hy4_gguf(s) and bool(s.model_path or s.engine_path or s.pack_path)


def tuning_applies(family: str | None, model: str | None) -> bool:
    """Whether launch can run the tuner for this model choice (matches Runner.is_native_strata_family)."""
    if family == "qwen4-35b-a3b":
        from strata_control import qwen4_family
        return qwen4_family.is_gguf_build(model)
    return family not in ("hy4-flash", "inkling-2-mini", "ling-3.2-air", "nemochonk", "glimmer", "muse-glimmer", "deepseek41", "deepseek-v4.1-flash")


@dataclass
class LaunchSettings:
    """Every choice of `strata launch`. `None` means "the recommendation for this computer"."""

    name: str | None = None                    # the saved preset's name
    family: str | None = None                  # catalog family id (qwen, swift, coder, unsloth, gyro, nvfp4...)
    model: str | None = None                   # catalog size (IQ3_XXS ...)
    model_path: str | None = None              # "Use model files I already have": a .gguf file or a folder
    custom_id: str | None = None               # a custom build (the person's own .strata / .gguf files): its run config's id (strata-<id>.json); family / model are its base model
    custom_label: str | None = None            # the display name the person gave that build (--custom-label); setup writes it into the run config
    engine_path: str | None = None           # hy4-flash source build, kept in saved launch presets
    pack_path: str | None = None
    engram_path: str | None = None            # hy4-flash separate Engram GGUF (e.g. GSQ-RCO ngram.gguf)
    engram_quant: str | None = None           # hy4-flash GSQ-RCO Engram choice: "bf16" (126.7 GB) or "iq4_nl" (35.6 GB / 33.2 GiB)
    expert_vram: float | None = None           # hy4-flash resident expert budget, GiB
    resident_experts: bool = False             # split hy4-flash trunk experts across GPU and RAM
    kv_resident: int | None = None             # --kv-resident N: resident KV cells in VRAM (0=off, >0=cells; Qwen4, NemoChonk, Hy4.1)
    kv_grow: bool | None = None                # --kv-grow / --no-kv-grow: elastic VMM KV cache growth (Qwen4, NemoChonk)
    dfly_model: str | None = None             # external hy4-flash draft GGUF
    draft_tokens: int | None = None            # hy4-flash speculative tokens per verify window (1..7)
    data_dir: str | None = None                # where model files are stored (None: the Strata default)
    gpus: list[int] | None = None              # None = the engine's choice (all usable cards)
    gpu_roles: dict[str, str] | None = None    # {"1": "main", "0": "helper", "2": "off"}: a role for every card; None = the recommendation
    context: int | None = None
    kv: str | None = None                      # None = int8 above 8K, as setup
    vision: str | None = None                  # None = the default (on when the model can read pictures and the engine has the reader), off | on | gpu | cpu
    vision_tokens: int | None = None           # explicit budget for a separate picture reader
    parallel: int | None = None                # None = fit to the card
    drafting: str | None = None                # None = Auto (recommended): the table in strata_control/drafting.py; mtp | dflash2 | off choose one. Saved in the launch config
    draft_vocab: str | None = None              # setup's token subset for the MTP/DFlash2 draft head
    split_engine: str | None = None            # None = auto (the all-cards split engine runs by itself where it is supported); on | off. Saved in the preset and the launch config
    tp: str | None = None                      # None = engine default; auto | on | off (2-GPU tensor parallelism)
    thinking: str | None = None                # Ling-3.2-Air: on | off (None = the model's default, off: it answers at once; a request can ask the other way)
    tier: str | None = None                    # Ling-3.2-Air: auto | A | B | C (None = auto: Strata chooses from video memory, RAM and disk)
    vram_budget: float | None = None           # Ling-3.2-Air: GiB of the card the engine may use (None = what is free)
    ram_budget: float | None = None            # Ling-3.2-Air: GiB of RAM the engine may hold (None = the available RAM less 6 GiB)
    expert_skip: str | None = None             # Ling-3.2-Air expert skip: None = as installed (off), "off", "medium" (--skip-tau 0.05: faster, slightly less exact; every Ling engine except the Mac's)
    turbo_ssd: bool = False                    # Ling-3.2-Air tier C: skip cold experts once memory covers enough of the routing weight: faster, may change answers (off unless asked)
    reasoning_loop_recovery: str | None = None
    effort: str | None = None                  # Qwen4-35B-A3B: off | low | high | xhigh (None = the model's default, off; `--thinking on|off` is read as high | off)
    loop: str | None = None                    # Qwen4-35B-A3B Loop adapter (2 steps: thinks each word twice, slower, a little closer to the original model): on | off (None = off)
    ple: str | None = None                     # Qwen4-35B-A3B: q4 | q8 (None = the fit rule: Q4, Q8_0 when the RAM holds it; strata_control/qwen4_fit.py)
    mtp: str | None = None                     # None = as installed (draft layer on); "off" starts without it (less graphics memory and RAM, slower); "on" overrides an installed "off"
    tune: str = "skip"                         # quick | thorough | skip
    tune_allow_small: bool = False             # the "answer-changing" tick, off by default, as in the app
    access: str = "local"
    listen: str | None = None                  # access "address" (#5917): the one address of this computer the server listens on
    port: int = DEFAULT_PORT
    api_key: str | None = None                 # never shown whole; stored only in the private preset file
    api_key_env: str | None = None             # #12675: env var name supplying api_key so plaintext secret is never persisted on disk
    no_key: bool = False                       # served beyond this computer without a key, on purpose (--no-api-key); a warning, never a refusal
    extra: dict[str, str] = field(default_factory=dict)    # Advanced: --set key=value (flags and STRATA_* variables)
    set_keys: tuple[str, ...] = ()    # the keys --set and the Advanced screen supplied: the launch checks them against the engine's own flag list, so a name it does not have is warned and dropped instead of becoming an engine flag
    # filled in by the run, kept in the preset
    tuned_preset: str | None = None            # id of the tuning preset the tuner saved
    tuned_at: str | None = None
    last_used: str | None = None
    created: str | None = None

    @property
    def is_tuned(self) -> bool:
        """Tuning was done for this preset: it saved faster settings (tuned_preset), or it measured that the standard settings are already the
        fastest (only tuned_at is set). Either way the next start must not tune again."""
        return bool(self.tuned_preset or self.tuned_at)

    def to_dict(self, *, with_key: bool = True) -> dict[str, Any]:
        d = {"schema": SCHEMA, **asdict(self)}
        if self.reasoning_loop_recovery is None:
            d.pop("reasoning_loop_recovery")
        if self.vision_tokens is None:
            d.pop("vision_tokens")
        if self.api_key_env is None:
            d.pop("api_key_env")
        elif with_key:
            d["api_key"] = None                # #12675: env-backed keys store only the env var name, never plaintext
        if not with_key:
            d["api_key"] = "set" if (self.api_key or self.api_key_env) else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LaunchSettings":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in (data or {}).items() if k in known}
        if isinstance(clean.get("extra"), dict):
            clean["extra"] = {str(k): str(v) for k, v in clean["extra"].items()}
        else:
            clean.pop("extra", None)
        if isinstance(clean.get("set_keys"), (list, tuple)):               # a preset saved through JSON carries a list; the field is a tuple
            clean["set_keys"] = tuple(str(k) for k in clean["set_keys"])
        else:
            clean.pop("set_keys", None)
        if clean.get("family") == "hy4next":
            clean["family"] = "hy4-flash"
            overrides = clean.get("extra", {})
            for key in list(overrides):
                for old, new in (("STRATA_HY4_", "STRATA_HY4_FLASH_"), ("HY4_", "HY4_FLASH_")):
                    if key.startswith(old) and not key.startswith(new):
                        overrides.setdefault(new + key[len(old):], overrides.pop(key))
                        break
        # Older hy4-flash presets named a prefetch size. It cannot determine whether
        # the caller wants a full host copy or exclusive ownership of each expert.
        if clean.get("family") == "hy4-flash" and (data or {}).get("expert_host") is not None and "resident_experts" not in clean:
            clean.setdefault("extra", {}).setdefault("--expert-host", str(data["expert_host"]))
        return cls(**clean)

    def copy(self, **changes: Any) -> "LaunchSettings":
        d = asdict(self)
        d.update(changes)
        return LaunchSettings.from_dict(d)


# ----------------------------------------------------------------------------------------------------- checks

@dataclass
class Notice:
    level: str        # "warn" | "error"
    text: str         # plain words: what it means
    next: str = ""    # plain words: what to do
    after_write: bool = False   # true only once the thing it reports has really been written: the launch says it then (Runner.announce_key_written), not in the plan or before a refusal

    def line(self) -> str:
        return self.text + (f" {self.next}" if self.next else "")


def closest(word: str, options: list[str]) -> str | None:
    hit = difflib.get_close_matches(word.lower(), [o.lower() for o in options], n=1, cutoff=0.5)
    if not hit:
        return None
    return next(o for o in options if o.lower() == hit[0])


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Whether something answers on host:port (the check the launch makes before it starts: Runner.check_port_free)."""
    import socket
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def next_free_port(port: int, host: str = "127.0.0.1", tries: int = 50) -> int | None:
    """The first port after `port` that nothing answers on (and that a server could take), or None within `tries` ports (T11)."""
    import socket
    for p in range(int(port) + 1, min(65535, int(port) + tries) + 1):
        if port_in_use(p, host):
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind((host if host not in ("", "0.0.0.0") else "127.0.0.1", p))
        except OSError:
            continue
        return p
    return None


def cpu_missing_avx2(*, platform_name: str | None = None, machine: str | None = None,
                     cpuinfo: str | None = None) -> tuple[bool, list[str]]:
    """#10591: pre-download x86-64 CPU ISA check (AVX2 + FMA + F16C required by prebuilt engines).
    Returns (missing, missing_flags). Never false-positives on ARM64/macOS or when CPU flags cannot be read."""
    import platform as _plat
    import sys as _sys
    plat = (platform_name or _sys.platform).lower()
    mach = (machine or _plat.machine() or "").lower()
    if mach not in ("x86_64", "amd64", "x64"):
        return False, []
    if plat.startswith("linux"):
        text = cpuinfo
        if text is None:
            try:
                text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            except OSError:
                return False, []
        for line in text.splitlines():
            if line.lower().startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].lower().split())
                missing = [f for f in ("avx2", "fma", "f16c") if f not in flags]
                return bool(missing), missing
        return False, []
    if plat in ("win32", "cygwin") or (platform_name is None and os.name == "nt"):
        try:
            import ctypes
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40 (Win10+ / Server 2016+); skip check if OS doesn't support the query.
            is_avail = ctypes.windll.kernel32.IsProcessorFeaturePresent
            is_avail.argtypes = [ctypes.c_uint32]
            is_avail.restype = ctypes.c_int
            # Verify AVX is queryable (PF_AVX_INSTRUCTIONS_AVAILABLE = 39) before trusting 40; if neither is reported on very old Windows, don't false-positive.
            if not is_avail(40) and is_avail(39):
                return True, ["avx2"]
        except Exception:                                    # noqa: BLE001
            return False, []
    return False, []


def check_cpu_isa(*, platform_name: str | None = None, machine: str | None = None,
                  cpuinfo: str | None = None) -> list[Notice]:
    """#10591: warn before downloading tens of GB on a pre-AVX2 x86-64 CPU (e.g. Xeon E5 v2)."""
    bad, missing = cpu_missing_avx2(platform_name=platform_name, machine=machine, cpuinfo=cpuinfo)
    if not bad:
        return []
    flags = ", ".join(f.upper() for f in missing)
    return [Notice(
        "warn",
        f"This CPU does not report {flags}, which prebuilt Strata engines require (Intel Haswell 2013+ / AMD Zen 2017+).",
        'Prebuilt engines will fail to start after downloading; see "Older CPUs" in docs/INSTALL.md (STRATA_ISA_FLOOR).',
    )]


def check_port(port: Any) -> Notice | None:
    try:
        p = int(port)
    except (TypeError, ValueError):
        return Notice("error", f"'{port}' is not a port number.", "Use a number from 1 to 65535, for example 8080.")
    if not 1 <= p <= 65535:
        return Notice("error", f"Port {p} does not exist.", "Use a number from 1 to 65535, for example 8080.")
    if p < 1024:
        return Notice("warn", f"Port {p} is below 1024; on many computers only an administrator can use it.",
                      "8080 works without special rights.")
    return None


NO_KEY_NETWORK = "No API key: anyone who can reach this port can use the model and its tools (they can read and change files on this computer)."
NO_KEY_PUBLIC = ("No API key on a public address: anyone on the internet who finds it can use the model and its tools "
                 "(they can read and change files on this computer).")


def check_access(s: LaunchSettings) -> list[Notice]:
    out: list[Notice] = []
    if s.access not in ACCESS_KINDS:
        near = closest(s.access, list(ACCESS_KINDS))
        out.append(Notice("error", f"'{s.access}' is not a way to share Strata.",
                          f"Choose one of: {', '.join(ACCESS_KINDS)}." + (f" Did you mean '{near}'?" if near else "")))
        return out
    port = check_port(s.port)
    if port:
        out.append(port)
    if s.access != "local" and not s.api_key:
        if s.access == "cloudflare":
            out.append(Notice("warn", NO_KEY_PUBLIC, "Leave --no-api-key out to get a key."))
        elif s.no_key:
            out.append(Notice("warn", NO_KEY_NETWORK, "Leave --no-api-key out to get a key."))
        else:
            out.append(Notice("warn", f"{ACCESS_WORDS[s.access]} without an API key lets anyone who can reach it use your computer's model.",
                              "Add an API key (Strata makes one for you in the Access step)."))
    return out


#: The most requests one engine answers at once, by model family (0221 APPTUI, from the engines: strata-inkling kMaxParallelSlots = 64; strata-hy4 has no slots;
#: the Strata engine's batch window holds 16 rows in the CUDA and HIP builds and 8 in the others (engine/include/strata/kernels/window_limits.hpp), and more
#: only as pipelined groups on a layer split, which a lone card does not have).
INKLING_MAX_PARALLEL = 64
QWEN_WINDOW = {"nvidia": 16, "amd": 16}
QWEN_WINDOW_OTHER = 8


def max_parallel(family: str | None, vendor: str | None = None) -> int:
    """The most slots the engine of this family really runs (one card)."""
    if family in ("inkling-2-mini", "glimmer"):
        return INKLING_MAX_PARALLEL
    if family == "nemochonk":
        from strata_control import nemochonk_family
        return nemochonk_family.PARALLEL_MAX if str(vendor or "").lower() in ("nvidia", "cuda") else 1
    if family in ("hy4-flash", "ling-3.2-air"):
        return 1
    return QWEN_WINDOW.get(str(vendor or "").lower(), QWEN_WINDOW_OTHER)


def inkling_slots_notices(s: LaunchSettings, *, vram_gb: float | None, ram_gb: float | None, vendor: str | None = None) -> list[Notice]:
    """Inkling-2-Mini: can the card hold N conversations (--parallel N) at the chosen context? The planner's own arithmetic (strata_control/inkling_fit.py) with N slots against
    one: an error when the slots' memory alone does not fit the card (the engine would stop at the start), a warning when the experts in graphics memory shrink."""
    out: list[Notice] = []
    n = int(s.parallel or 1)
    if n <= 1 or not vram_gb or not s.model:
        return out
    try:
        from strata_control import inkling_fit as F
        if s.model not in F.BUILDS:
            return out
        ctx = int(s.context or F.DEFAULT_CONTEXT)
        backend = {"amd": "hip", "intel": "sycl"}.get(str(vendor or "").lower())
        ram = float(ram_gb or 0.0)
        one = F.place(s.model, vram_gb, ram, False, ctx, False, parallel=1, backend=backend)
        many = F.place(s.model, vram_gb, ram, False, ctx, False, parallel=n, backend=backend)
        fp8 = F.auto_fp8_kv(vram_gb, ctx, n)
        dense = F.BUILDS[s.model]["dense_gb"]
        host_kv = (backend not in ("hip", "sycl")) and F.global_kv_gb(ctx, n, fp8_kv=fp8) > 1.5
        need = dense + F.non_expert_gb(ctx, n, dspark=True, fp8_kv=fp8, hybrid=True, host_offload_global_kv=host_kv)
        have = float(vram_gb) * F.GIB_TO_GB
    except Exception:                                         # noqa: BLE001 - a plan that cannot work this out stays silent rather than wrong
        return out
    ctx_k = f"{ctx // 1024}K"
    if need > have:
        out.append(Notice("error", f"{n} requests at once at {ctx_k} need about {need:.1f} GB of graphics memory for the conversations alone (before any expert); "
                                   f"this card has {have:.1f} GB, so the engine cannot start.",
                          f"Use fewer requests (--parallel), a shorter context (--context), or a card with more memory. {n} at {min(ctx, 8192) // 1024}K is a smaller ask."))
    elif many.get("vram_gb", 0.0) < one.get("vram_gb", 0.0) - 0.05 or many.get("ssd_gb", 0.0) > one.get("ssd_gb", 0.0) + 0.05:
        out.append(Notice("warn", f"{n} requests at once at {ctx_k} leave room for {many.get('vram_gb', 0.0):.1f} GB of the model's experts in graphics memory "
                                  f"(one request: {one.get('vram_gb', 0.0):.1f} GB); the rest runs from RAM" + (f" and the SSD ({many['ssd_gb']:.1f} GB)" if many.get("ssd_gb", 0.0) > 0.05 else "") + ".",
                          "Each answer is slower than with fewer requests. A shorter context or fewer requests keeps more experts on the card."))
    return out


def qwen4_planned_slots(build: str, backend: str, n: int) -> int | None:
    """The requests a Qwen4 start of `build` runs together for --parallel n, from the server's own rule (serve/server_parts/engines.py parallel_plan), when the installed engine package has
    the wide windows (BUILD.json verify_max_t above 8) or a KQP switch of the person's is set: there the fixed 8 of the 8-row engine is wrong (0.2.34: a W=128 package with KQP ran 16 while
    this said "keeps 8").  None: the 8-row package, or nothing can be read - the caller keeps its own number."""
    try:
        from serve import kqp_default
        from serve.server_parts import engines
        from strata_control import qwen4_family
        ref = "component:strata-q4-lite" if build in getattr(qwen4_family, "GGUF_BUILDS", ()) else "component:strata-q4-lite/strata-q4-lite"
        cfg = {"exe": ref, "arch": "qwen4exp_q4_lite", "backend": backend, "model_name": "qwen4-35b-a3b-" + str(build).lower(), "parallel": int(n), "args": []}
        have = kqp_default.effective_env(cfg)
        wide = kqp_default.verify_max_t(ref, cfg)
        mine = str(have.get("STRATA_KQP_PARALLEL", "") or "").strip() not in ("", "0")       # the one switch the server's rule reads (64 requests)
        if (wide is None or wide <= 8) and not mine:
            return None
        _batch, slots, _line = engines.parallel_plan(cfg, [], int(n))
        return int(slots)
    except Exception:                                         # noqa: BLE001 - a plan that cannot work this out keeps the old number
        return None


def qwen4_parallel_notices(s: LaunchSettings, *, vram_gb: float | None, ram_gb: float | None, vendor: str | None = None) -> list[Notice]:
    """`--parallel N` for Qwen4-35B-A3B: a .strata build on NVIDIA or AMD runs up to qwen4_family.PARALLEL_MAX requests at once once the engine takes the flag (READY-TO-FILL: STRATA_BUILD_FLAG_READY["parallel"]);
    the GGUF build, a Mac and an engine without slots answer one at a time; Loop (2 steps) runs one request at a time.  Warn, never block."""
    from strata_control import qwen4_family, qwen4_fit
    out: list[Notice] = []
    n = int(s.parallel or 1)
    if n <= 1:
        return out
    build = str(s.model) if str(s.model) in qwen4_family.ALL_BUILDS else qwen4_family.DEFAULT_BUILD
    backend = {"amd": "hip", "apple": "metal"}.get(str(vendor or "").lower(), "cuda")
    if not qwen4_family.parallel_offered(build, backend):
        out.append(Notice("warn", f"Qwen4-35B-A3B answers one request at a time here, so --parallel {n} is not used.",
                          "Other requests wait their turn."))
        return out
    if str(s.loop or "").lower() == "on":
        out.append(Notice("warn", qwen4_family.LOOP_ONE_REQUEST_NOTE, f"--parallel {n} is not used while Loop is on."))
        return out
    if backend == "metal":                                    # a Mac with STRATA_KQP_METAL's wide engine: as many requests as its memory holds with this model at this context (the server's cap, serve/server_parts/engines.py)
        held = qwen4_family.metal_parallel_cap(build, ram_gb, int(s.context or qwen4_fit.DEFAULT_CONTEXT))
        if n > held:
            out.append(Notice("warn", f"{n} requests at once is more than this Mac's memory holds with {build} at this context: it keeps {held}.",
                              "The others wait their turn; a shorter context or a smaller model holds more."))
        return out
    top = qwen4_family.MAIN_PARALLEL_MAX if qwen4_family.main_parallel_offered(build, backend) else qwen4_family.PARALLEL_MAX      # the main route's batch window holds eight rows
    planned = qwen4_planned_slots(build, backend, n)
    if planned is not None:
        top = planned                                         # a wide-window package or a KQP switch: the server's own number (engines.parallel_plan), the slot sessions the engine makes
    if n > top:
        out.append(Notice("warn", f"{n} requests at once is more than this engine runs for Qwen4-35B-A3B: it keeps {top}.", "The others wait their turn."))
        return out
    if vram_gb and ram_gb:
        fits = qwen4_fit.max_parallel(build, float(vram_gb), float(ram_gb), int(s.context or qwen4_fit.DEFAULT_CONTEXT), choices=qwen4_family.PARALLEL_CHOICES, backend=backend)
        if n > fits:
            out.append(Notice("warn", f"{n} requests at once is more than a {vram_gb:.0f} GB card holds without reading more of the model from RAM or the drive (it fits {fits}).",
                              "It still starts; the engine runs fewer slots if they do not fit and says so, and answers get slower."))
    return out


def check_parallel(s: LaunchSettings, *, vram_gb: float | None, fitted: int | None = None, ram_gb: float | None = None, vendor: str | None = None,
                   cards: list[dict] | None = None) -> list[Notice]:
    out: list[Notice] = []
    if s.parallel is None:
        return out
    max_p = 64                                                # what any engine takes at all; the family's own limit is below
    if not 1 <= int(s.parallel) <= max_p:
        out.append(Notice("error", f"{s.parallel} requests at once is outside what the engine can do (1 to {max_p}).",
                          f"Pick a number from 1 to {max_p}."))
        return out
    if s.family == "inkling-2-mini":
        return inkling_slots_notices(s, vram_gb=vram_gb, ram_gb=ram_gb, vendor=vendor)
    if s.family == "hy4-flash":
        if int(s.parallel) > 1:
            out.append(Notice("warn", f"Hy4-Flash answers one request at a time, so --parallel {s.parallel} is not used.",
                              "Other requests wait their turn. Inkling-2-Mini runs up to 64 at once."))
        return out
    if s.family == "ling-3.2-air":
        if int(s.parallel) > 1:
            out.append(Notice("warn", f"Ling-3.2-Air answers one request at a time, so --parallel {s.parallel} is not used.",
                              "Other requests wait their turn. Inkling-2-Mini runs up to 64 at once."))
        return out
    if s.family == "nemochonk":
        cap = max_parallel(s.family, vendor)
        if cards is None:
            count = len(s.gpus) if s.gpus else int(bool(vram_gb))
        else:
            selected = [c for i, c in enumerate(cards) if c.get("usable", True)
                        and (not s.gpus or c.get("index", i) in s.gpus)]
            count = len(selected)
            if _cards_unified(selected, vendor):
                count = 0
        if count != 1 or (s.gpus and len(s.gpus) != 1):
            cap = 1
        if int(s.parallel) > cap:
            out.append(Notice("error", f"This NemoChonk setup supports up to {cap} concurrent requests.",
                              "Use 2 to 4 only with an ncx pack on one NVIDIA GPU."))
        elif int(s.parallel) > 1 and (s.kv_grow is False or (s.kv_resident or 0) > 0):
            out.append(Notice("error", "Concurrent NemoChonk requests need growing GPU KV.",
                              "Remove --no-kv-grow and --kv-resident or use one request."))
        elif int(s.parallel) > 1:
            out.append(Notice("warn", "Concurrent NemoChonk requests turn off drafting and conversation parking.",
                              "Each request has its own context. Image requests run alone."))
        return out
    if s.family == "glimmer":
        if int(s.parallel) > INKLING_MAX_PARALLEL:
            out.append(Notice("warn", f"Meta Muse-Glimmer 1.5 supports up to {INKLING_MAX_PARALLEL} parallel slots; --parallel {s.parallel} will be capped to {INKLING_MAX_PARALLEL}.", ""))
        return out
    if s.family == "qwen4-35b-a3b":
        return qwen4_parallel_notices(s, vram_gb=vram_gb, ram_gb=ram_gb, vendor=vendor)
    cap = max_parallel(s.family, vendor)
    if int(s.parallel) > cap:
        out.append(Notice("warn", f"{s.parallel} requests at once is more than this engine runs on one card: it keeps {cap} (its batch window holds {cap} requests).",
                          "The others wait their turn. Inkling-2-Mini runs up to 64 at once; two or more cards in a layer split can run more."))
        return out
    fitted = fit_parallel(vram_gb) if fitted is None else fitted
    if vram_gb and s.parallel > fitted:
        out.append(Notice("warn", f"{s.parallel} requests at once is more than a {vram_gb:.0f} GB card usually holds "
                                  f"(it fits {fitted}).",
                          "It can still start; the engine keeps less of the model in graphics memory, so each answer is slower."))
    return out


def old_nvidia_cards(cards) -> list[dict]:
    """The NVIDIA cards in `cards` with a compute capability from 6.0 to 7.0 (GTX 10, Titan Xp, P100, V100): a card dict's `arch` / `cc` as 61, "sm_70" or "6.1"."""
    import re
    out = []
    for c in cards or []:
        if str(c.get("vendor") or "nvidia").lower() not in ("nvidia", "cuda"):
            continue
        m = re.search(r"(\d)\.?(\d)\b", str(c.get("arch") or c.get("cc") or "").replace("sm_", ""))
        if m and 60 <= int(m.group(1)) * 10 + int(m.group(2)) < 75:
            out.append(c)
    return out


def expert_skip_applies(s: LaunchSettings, comp) -> bool:
    """Is the Ling expert skip offered on this computer for these settings (ling32_fit.expert_skip_applies: every Ling engine except the Mac's).  Never raises."""
    try:
        if s.family != "ling-3.2-air":
            return False
        from strata_control import ling32_fit
        vendor = str(getattr(comp, "engine_vendor", "") or "").lower()
        return ling32_fit.expert_skip_applies({"apple": "metal", "amd": "hip", "intel": "sycl"}.get(vendor, "cuda"))
    except Exception:                                         # noqa: BLE001
        return False


def nemochonk_mtp_choice(s: LaunchSettings) -> str | None:
    """Effective DMTP-5 choice for NemoChonk (PR #10370): explicit --mtp on|off wins, else --drafting mtp|on (Docker DRAFTING=mtp) -> 'on' and --drafting off -> 'off'."""
    if s.mtp in ("on", "off"):
        return s.mtp
    d = str(s.drafting or "").strip().lower()
    if d in ("mtp", "on"):
        return "on"
    if d == "off":
        return "off"
    return None


def _cards_unified(cards, vendor: str | None = None) -> bool:
    """True when the usable cards for `vendor` are unified memory / UMA (e.g., Strix Halo gfx1151, #10561)."""
    if not cards:
        return False
    v = str(vendor or "").lower()
    matching = [c for c in cards if isinstance(c, dict) and str(c.get("vendor") or "").lower() in ("", v) and c.get("usable", True)]
    if not matching:
        matching = [c for c in cards if isinstance(c, dict)]
    if not matching:
        return False
    if any(c.get("unified_gb") or c.get("uma") or c.get("unified_memory") for c in matching):
        return True
    return all(bool(c.get("integrated")) for c in matching)


def check_nemochonk(s: LaunchSettings, *, vram_gb: float | None, ram_gb: float | None, unified: bool = False, vendor: str | None = None, cards=None) -> list[Notice]:
    """NemoChonk-Nano-95B-A7B: where the model will sit on this computer (strata_control/nemochonk_fit.py): one warning when part of it is read from the SSD or does not fit, the notes of a card of
    another make, and a plain line for a NemoChonk-only flag given to another model.  Never an error: recommend, never force."""
    out: list[Notice] = []
    if s.family != "nemochonk":
        return out
    try:
        from strata_control import nemochonk_family, nemochonk_fit
        build = str(s.model) if str(s.model) in nemochonk_family.ALL_BUILDS else nemochonk_family.DEFAULT_BUILD
        gcards = [float(c.get("vram_gb") or 0.0) for c in (cards or []) if str(c.get("vendor") or "").lower() in ("", str(vendor or "").lower()) and c.get("vram_gb")] or ([float(vram_gb)] if vram_gb else [])
        mac = str(vendor or "").lower() == "apple"
        is_unified = bool(unified or mac or _cards_unified(cards, vendor))
        plan_backend = {"amd": "hip", "intel": "sycl", "apple": "metal"}.get(str(vendor or "").lower(), "cuda")          # #12070: Mac NemoChonk must plan as metal (not cuda)
        p = nemochonk_fit.plan(build, gcards, float(ram_gb or 0.0), slots=int(s.parallel or 1), ctx=int(s.context or nemochonk_family.DEFAULT_CONTEXT), unified=is_unified, mac=mac,
                               vision=s.vision not in ("off", "no"), vision_device_choice=s.vision if s.vision in ("cpu", "gpu") else None,
                               dmtp5=nemochonk_mtp_choice(s), kv=(s.kv or nemochonk_family.DEFAULT_KV).lower(), tier=s.tier or "auto", backend=plan_backend)
    except Exception:                                         # noqa: BLE001 - a plan that cannot be worked out stays silent rather than wrong
        return out
    backend = {"amd": "hip", "intel": "sycl", "apple": "metal"}.get(str(vendor or "").lower(), "cuda")
    if not nemochonk_family.backend_shipped(backend):         # THE switch (nemochonk_family.SHIPPED_BACKENDS)
        out.append(Notice("warn", nemochonk_family.not_shipped_words(backend), "It will not start on this computer in this release."))
    if not p["fits"]:
        out.append(Notice("warn", f"NemoChonk-Nano-95B-A7B {build}: {p['words']}.", "The engine would stop at the start with this choice: close other programs, add memory or take a smaller context."))
    elif p["tier"] == "nvme":
        out.append(Notice("warn", f"NemoChonk-Nano-95B-A7B {build}: {p['words']}.", "It runs, slowly: the Compact build or more RAM or video memory makes it faster."))
    for w in p["warnings"]:
        if "No graphics card" in w or "biggest" in w or "Multi-GPU peer mode" in w:
            out.append(Notice("warn", w, ""))
    return out


def check_glimmer(s: LaunchSettings, *, vram_gb: float | None, ram_gb: float | None, unified: bool = False, vendor: str | None = None, cards=None) -> list[Notice]:
    """Meta Muse-Glimmer 1.5 30B: check backend availability and memory placement (never blocks)."""
    out: list[Notice] = []
    if s.family != "glimmer":
        return out
    try:
        from strata_control import glimmer_family, glimmer_fit
        backend = {"amd": "hip", "intel": "sycl", "apple": "metal"}.get(str(vendor or "").lower(), "cuda")
        if not glimmer_family.backend_shipped(backend):
            out.append(Notice("warn", glimmer_family.not_shipped_words(backend), "It will not start on this computer in this release."))
        build = glimmer_family.resolve_build(s.model) or glimmer_family.DEFAULT_BUILD
        n_gpus = 2 if (cards and len([c for c in cards if c.get("usable", True)]) >= 2) else 1
        row = glimmer_fit.fit_row(
            build, float(vram_gb or 0.0), float(ram_gb or 32.0),
            context=int(s.context or glimmer_family.DEFAULT_CONTEXT),
            parallel=int(s.parallel or 1),
            is_uma=bool(unified or backend == "metal"),
            gpus=n_gpus,
            vision=s.vision not in ("off", "no"),
            vision_mode=s.vision if s.vision in ("cpu", "gpu") else None,
            draft=(True if s.mtp == "on" else False if s.mtp == "off" else None),
            kv=s.kv if s.kv in glimmer_family.KV_FORMATS else None,
            backend=backend,
        )
        if not row["feasible"]:
            out.append(Notice("warn", f"Meta Muse-Glimmer 1.5 {build}: may exceed available VRAM + RAM.", "Try GSQ-RCO-IQ2_XS or a smaller context."))
    except Exception:                                         # noqa: BLE001
        return out
    return out


def check_ling32(s: LaunchSettings, *, vram_gb: float | None, ram_gb: float | None, disk_free_gb: float | None = None, unified: bool = False, vendor: str | None = None,
                 cards=None) -> list[Notice]:
    """Ling-3.2-Air: what the memory tier will be on this computer and what the person chose for it (strata_control/ling32_fit.py, the engine's planner): the tier and its
    speed as one warning when the model is not all in video memory, the --turbo-ssd note (faster, may change answers), and a plain line for a Ling-only flag given to another
    model.  Never an error: recommend, never force."""
    out: list[Notice] = []
    is_ling = s.family == "ling-3.2-air"
    chose = [n for n, v in (("--thinking", s.thinking if s.family != QWEN4_FAMILY else None), ("--tier", s.tier if s.tier not in (None, "auto") and s.family != "nemochonk" else None), ("--vram-budget-gib", s.vram_budget if s.family != "nemochonk" else None),
                            ("--ram-budget-gib", s.ram_budget if s.family != "nemochonk" else None), ("--turbo-ssd", s.turbo_ssd or None)) if v]
    if not is_ling:
        if chose and s.family:
            out.append(Notice("warn", f"{', '.join(chose)} {'is' if len(chose) == 1 else 'are'} for Ling-3.2-Air only and {'is' if len(chose) == 1 else 'are'} not used with this model.", ""))
        return out
    try:
        from strata_control import ling32_family, ling32_fit
        mtp_mode = ling32_fit.mtp_mode(s.mtp, default_on=ling32_family.DEFAULT_MTP, vram_gib=vram_gb, unified=bool(unified))      # auto (the default), on (forced) or off
        engine_backend = {"amd": "hip", "intel": "sycl" if ling32_family.sycl_available() else "cuda", "apple": "metal"}.get(str(vendor or "").lower(), "cuda")      # the chunk of the card class follows the backend (Intel only once its engine ships: the notice below says it)
        adv = ling32_fit.advise(vram_gb, float(ram_gb or 0.0), unified=unified, disk_free_gb=disk_free_gb, tier=s.tier or "auto", vram_budget_gib=s.vram_budget or 0.0,
                                ram_budget_gib=s.ram_budget or 0.0, turbo_ssd=bool(s.turbo_ssd), ctx=s.context, vision=s.vision not in ("off", "no"),
                                vision_device=s.vision if s.vision in ("gpu", "cpu") else "auto", mtp="auto" if mtp_mode == "auto" else mtp_mode == "on", backend=engine_backend, pin_half=sys.platform == "win32")
    except Exception:                                         # noqa: BLE001 - a plan that cannot be worked out stays silent rather than wrong
        return out
    v = str(vendor or "").lower()
    if v == "intel" and not ling32_family.sycl_available():
        out.append(Notice("warn", "Ling-3.2-Air has no Intel engine yet (it runs on NVIDIA, AMD and Apple Silicon).", "It will not start on this computer until one exists."))
    elif v == "intel":
        level, words = ling32_family.sycl_support(next((c.get("name") for c in (cards or []) if str(c.get("vendor") or "").lower() == "intel"), None))
        if level != "tested":
            out.append(Notice("warn", f"Ling-3.2-Air on Intel Arc: {words}.", "The first start compiles the kernels for this card (a few minutes); later starts are quick."))
        if not ling32_family.SYCL_MTP_VERIFIED and s.mtp in (None, "auto"):
            out.append(Notice("warn", "Ling-3.2-Air on Intel Arc starts without MTP (the faster-writing helper is not verified on Intel yet).", "--mtp on asks for it."))
    elif v and v not in ("nvidia", "cuda", "amd", "apple"):
        out.append(Notice("warn", "Ling-3.2-Air runs on NVIDIA, AMD and Apple Silicon computers; this one is none of them.", "It will not start on this computer."))
    if not adv["plan"]["ok"] and v != "apple":
        out.append(Notice("warn", adv["plan"]["error"], "The engine would stop at the start with this choice. Take --tier away to let Strata choose."))
    if s.mtp == "on":                                       # asked for by hand: what it is, and the licence (on by default it is part of the plan and says nothing more)
        out.append(Notice("warn", ling32_fit.MTP_NOTE if adv["tier"] in ("A", None) else ling32_fit.MTP_NOTE_TIERED, "Take --mtp on away (or --mtp off) to start without it."))
        if ling32_fit.mtp_small_card(vram_gb, bool(unified)):
            out.append(Notice("warn", ling32_fit.MTP_SMALL_CARD_NOTE, ""))
        from strata_control import ling32_family
        out.append(Notice("warn", f"MTP sidecar licence: {ling32_family.MTP_LICENSE['spdx']}. {ling32_family.MTP_LICENSE['attribution']}", ""))
    if s.expert_skip == "medium":
        out.append(Notice("warn", ling32_fit.EXPERT_SKIP_NOTE if ling32_fit.expert_skip_applies(engine_backend) else
                          "--expert-skip changes nothing here: the Mac's engine has no expert skip.", ""))
    if s.turbo_ssd:
        out.append(Notice("warn", ling32_fit.TURBO_SSD_NOTE if adv["tier"] == "C" else "--turbo-ssd changes nothing here: it only acts in tier C and this computer plans another tier.",
                          "Take the flag away to get exact answers again."))
    return out


def check_qwen4(s: LaunchSettings, *, vram_gb: float | None, ram_gb: float | None, disk_free_gb: float | None = None, unified: bool = False, vendor: str | None = None,
                cards=None) -> list[Notice]:
    """Qwen4-35B-A3B: the build and PLE table this computer gets (strata_control/qwen4_fit.py: the one table), where they live, whether the card has an engine, and a plain line for a
    Qwen4-only flag (--ple) given to another model.  Never an error: recommend, never force."""
    out: list[Notice] = []
    if s.family != QWEN4_FAMILY:
        chose4 = [n for n, v in (("--ple", s.ple), ("--effort", s.effort if s.family not in ("nemochonk", "glimmer") else None), ("--loop", s.loop if s.loop == "on" else None)) if v]
        if chose4 and s.family:
            out.append(Notice("warn", f"{', '.join(chose4)} {'is' if len(chose4) == 1 else 'are'} for Qwen4-35B-A3B only and {'is' if len(chose4) == 1 else 'are'} not used with this model.", ""))
        return out
    from strata_control import qwen4_family as _q4f                  # the GGUF builds: one list (qwen4_family.GGUF_BUILDS)
    if s.model in _q4f.GGUF_BUILDS:      # Unsloth's GGUF builds (qwen4_family.GGUF_BUILDS): never recommended, their own memory estimate (qwen4_fit.gguf_plan), no PLE file of their own
        return _check_qwen4_gguf(s, vram_gb=vram_gb, ram_gb=ram_gb, disk_free_gb=disk_free_gb, unified=unified, vendor=vendor, cards=cards)
    be = {"amd": "hip", "apple": "metal", "intel": "sycl"}.get(str(vendor or "").lower()) or "cuda"
    try:
        from strata_control import qwen4_family, qwen4_fit
        build = s.model if s.model in qwen4_fit.BUILD_BYTES else None
        ple = str(s.ple).upper() if s.ple else None
        adv = qwen4_fit.advise(vram_gb, float(ram_gb or 0.0), unified=bool(unified), disk_free_gb=None if s.model_path else disk_free_gb, ctx=s.context, build=build,
                               ple=ple if ple in qwen4_fit.PLE_BYTES else None, vision=s.vision not in ("off", "no"), mtp=s.mtp != "off", loop=s.loop == "on" and qwen4_family.loop_ready(build or qwen4_fit.recommend(vram_gb, float(ram_gb or 0.0), unified=bool(unified))["build"], be),
                               kv=qwen4_family.kv_word(s.kv, build or qwen4_fit.recommend(vram_gb, float(ram_gb or 0.0), unified=bool(unified))["build"], be)[0], kv_auto=not s.kv, backend=be)
    except Exception:                                         # noqa: BLE001 - a plan that cannot be worked out stays silent rather than wrong
        return out
    v = str(vendor or "").lower()
    backend = {"amd": "hip", "apple": "metal", "intel": "sycl"}.get(v)
    if v and v not in ("nvidia", "cuda", "amd", "apple", "intel"):
        out.append(Notice("warn", "Qwen4-35B-A3B runs on NVIDIA, AMD, Intel Arc and Apple Silicon computers; this one is none of them.", "It will not start on this computer."))
    elif backend != "metal":
        for c in (cards or [])[:1]:                           # the main card: its row of the engine table
            row = qwen4_fit.engine_pick(backend or "cuda", c.get("arch") or c.get("gfx") or c.get("cc"))
            if not row.get("supported"):
                out.append(Notice("warn", f"{row['words']}.", "It may not start on this card."))
    if s.model_path and disk_free_gb is not None:             # the person's own files are used where they are (#8261): only what is not beside them is a download
        left = _qwen4_download_left_gb(s.model_path, adv["files"])
        if left >= 0.05 and disk_free_gb < left + qwen4_fit.DISK_MARGIN_GB:
            adv["warnings"].append(f"The download is {left:.1f} GB and the disk has {disk_free_gb:.1f} GB free; free some space first.")
    out += [Notice("warn", w, "") for w in adv["warnings"] if w.startswith("The download is")]      # only the disk-space line: no memory plan or fit notes
    if s.mtp == "on":
        out.append(Notice("warn", "MTP drafts several tokens per step: the model's own multi-token-prediction layer proposes them and the model checks them in one pass, so the answers are the same.",
                          "Take --mtp on away (or --mtp off) to start without it."))
    if s.kv:                                                  # the K/V format: a word this build does not take is said once (qwen4_family.KV_CHOICES)
        _, kv_note = qwen4_family.kv_word(s.kv, adv.get("build"), backend)
        if kv_note:
            out.append(Notice("warn", kv_note, ""))
    if s.loop == "on":
        from strata_control import qwen4_family
        if s.custom_id or s.model_path and qwen4_family.build_of_file(s.model_path) is None and qwen4_family.build_of_gguf_file(s.model_path) is None:
            out.append(Notice("warn", "--loop is for Strata's own Qwen4-35B-A3B builds only and is not used with other files.", ""))
        elif not qwen4_family.loop_ready(adv["build"], be):
            out.append(Notice("warn", qwen4_family.loop_coming_note(adv["build"], be), ""))
        else:
            out.append(Notice("warn", qwen4_family.LOOP_HELP, "Take --loop on away (or --loop off) for the normal speed."))
    return out


def _qwen4_download_left_gb(model_path: str, files: list[str]) -> float:
    """What of a Qwen4 plan's `files` is not on this computer yet when the person gave their own files (--model-path: a file or its folder), in GB.  The file itself is the model;
    the others (PLE table, Vision, MTP, Loop) count as there when they sit beside it.  Files that setup finds elsewhere in its own folders are counted as missing: the number only errs high."""
    from strata_control import qwen4_fit
    try:
        path = Path(model_path).expanduser()
        folder = path if path.is_dir() else path.parent
        left = 0
        for i, n in enumerate(files):
            if i == 0 and path.is_file():                     # the build file is first in the plan; a file that is given is that build, whatever it is called
                continue
            ple_here = n in (qwen4_fit.ple_file_of(k) for k in qwen4_fit.PLE_BYTES) and any((folder / qwen4_fit.ple_file_of(k)).is_file() for k in qwen4_fit.PLE_BYTES)
            if not (folder / n).is_file() and not ple_here:   # (either PLE table is a table: the plan's choice between them is not a download)
                left += qwen4_fit.file_bytes(n)
        return left / 1e9
    except OSError:
        return 0.0


def _qwen4_standard_download_bytes(build) -> int:
    """The download of `build` with its own word table, as setup counts it (shard 1, the table, the picture reader, the drafter's tensors): the total the full-precision extra is shown against."""
    from strata_control import qwen4_family
    from strata_control import qwen4_fit
    files = qwen4_family.gguf_files(build)
    return int(files["shard1"][1] or 0) + int(files["shard2"][1] or 0) + int(files["mmproj"][1] or 0) + int(qwen4_fit.gguf_mtp_fetch_bytes(build))


def _qwen4_model_dirs(s: LaunchSettings) -> list:
    """Where this launch's Qwen4 GGUF files are or go: the person's own folder, --data-dir's and the default data folder's models/qwen4-35b-a3b (for ple_have_in)."""
    from strata_control import qwen4_family
    out = []
    if s.model_path:
        p = Path(s.model_path).expanduser()
        out.append(p if p.is_dir() else p.parent)
    if s.data_dir:
        out.append(Path(s.data_dir).expanduser() / "models" / qwen4_family.FAMILY)
    try:
        from strata_control.drafting import default_data_dir
        d = default_data_dir()
        if d:
            out.append(Path(d) / "models" / qwen4_family.FAMILY)
    except Exception:                                        # noqa: BLE001 - a notice never fails on this
        pass
    return out


def _check_qwen4_gguf(s: LaunchSettings, *, vram_gb, ram_gb, disk_free_gb=None, unified=False, vendor=None, cards=None) -> list[Notice]:
    """Qwen4-35B-A3B's GGUF builds (Unsloth's UD-* and ISTA-DASLab's GSQ-RCO-*; community-supported; the same engine, one rule for all three): the card's engine row (no memory paragraph: the owner's rule), the K/V word,
    the --ple word that does not apply, and the Loop help."""
    out: list[Notice] = []
    try:
        from strata_control import qwen4_family, qwen4_fit
        build = s.model if qwen4_family.is_gguf_build(s.model) else qwen4_family.GGUF_BUILD
        title = qwen4_family.gguf_title(build)
        gbe = {"apple": "metal", "amd": "hip", "intel": "sycl"}.get(str(vendor or "").lower(), "cuda")
        kv = qwen4_family.kv_word(s.kv, build, gbe)[0]
        if not s.kv:                                          # nobody named a K/V format: int8, stepped down while the context does not fit (qwen4_fit.kv_step_down); a Mac has int8 only
            kv, _ = qwen4_fit.kv_step_down(build, s.context, vram_gb, ram_gb, kv=kv, unified=bool(unified), mtp=s.mtp != "off", ready=qwen4_family.kv_choices(build, gbe))
    except Exception:                                         # noqa: BLE001 - a plan that cannot be worked out stays silent rather than wrong
        return out
    v = str(vendor or "").lower()
    why_hidden = qwen4_family.gsq_hidden(build, gbe)          # a GSQ-RCO build (ISTA-DASLab's GGUFs): only where the engine has the kernels for its expert types (NVIDIA / AMD, engine 0.1.76 or newer)
    if why_hidden:
        out.append(Notice("warn", why_hidden + ".", "Choose another build."))
    if s.kv:                                                  # the K/V word: one plain line when this build / card does not take it (on a Mac: int8 is the only format)
        _, kv_note = qwen4_family.kv_word(s.kv, build, gbe)
        if kv_note:
            out.append(Notice("warn", kv_note, ""))
    if v in ("nvidia", "cuda", "amd", "intel", ""):
        for c in (cards or [])[:1]:
            row = qwen4_fit.engine_pick("hip" if v == "amd" else "sycl" if v == "intel" else "cuda", c.get("arch") or c.get("gfx") or c.get("cc"))
            if not row.get("supported"):
                out.append(Notice("warn", f"{row['words']}.", "It may not start on this card."))
    if s.ple in ("default", "bf16") and qwen4_family.gguf_ple_options(build):          # the word table choice of the kquants builds and GSQ-RCO-IQ3_S: what it costs, and the one line when this PC streams it
        if s.ple == "bf16":
            have = qwen4_family.ple_have_in(build, _qwen4_model_dirs(s))
            extra = qwen4_family.ple_download_extra_bytes(build, "bf16", have)          # THE figure (the app's option and total, setup's question use the same function)
            note = qwen4_fit.ple_stream_note(build, "bf16", None if unified else vram_gb, ram_gb, unified=bool(unified), mac=v == "apple", ctx=s.context, kv=kv)
            total = _qwen4_standard_download_bytes(build)
            out.append(Notice("warn", f"{qwen4_family.PLE_CHOICE_LABELS['bf16']}. {qwen4_family.PLE_BF16_LINE} {qwen4_family.ple_extra_words(extra, total)}.", note or ""))
    elif s.ple in ("default", "bf16"):
        out.append(Notice("warn", f"--ple {s.ple} is not offered for {title}: it runs with its own PLE table.", ""))
    elif s.ple:
        out.append(Notice("warn", f"--ple is not used with {title}: its PLE table is in the second file.", ""))
    if s.loop == "on":
        gbe = {"amd": "hip", "apple": "metal", "intel": "sycl"}.get(str(vendor or "").lower()) or "cuda"
        if qwen4_family.loop_ready(build, gbe):
            out.append(Notice("warn", qwen4_family.LOOP_HELP, "Take --loop on away (or --loop off) for the normal speed."))
        else:
            out.append(Notice("warn", qwen4_family.loop_coming_note(build, gbe), ""))
    return out


def trained_context(s: LaunchSettings) -> int | None:
    """The context the selected model was trained on: the family module's MAX_CONTEXT when it declares one
    (NemoChonk and Qwen4 1M; Ling-3.2-Air 256K; Inkling-2-Mini's number lives in inkling_fit.MAX_CONTEXT). None for a family that declares none
    (the Flash-Next shared table): check_context keeps its 256K rule there, the one setup extends with rope scaling."""
    try:
        if s.family == "nemochonk":
            from strata_control import nemochonk_family
            return int(nemochonk_family.MAX_CONTEXT)
        if s.family == "qwen4-35b-a3b":
            from strata_control import qwen4_family
            return int(qwen4_family.MAX_CONTEXT)
        if s.family == "ling-3.2-air":
            from strata_control import ling32_family
            return int(ling32_family.MAX_CONTEXT)
        if s.family == "inkling-2-mini":
            from strata_control import inkling_fit
            return int(inkling_fit.MAX_CONTEXT)
    except Exception:                                        # noqa: BLE001 - a family module that is not there stays on the 256K rule
        return None
    return None


def check_context(s: LaunchSettings, *, max_fit_tokens: int | None = None) -> list[Notice]:
    out: list[Notice] = []
    if is_hy4_gguf(s):
        if s.context and s.context > 131072:
            out.append(Notice("warn", f"{context_label(s.context)} is more than Hy4-Flash is set up for (128K).", ""))
        return out
    declared = trained_context(s)
    trained = declared if declared is not None else 262144        # a family with no declared maximum keeps the shared table's 256K rule
    if s.context is not None and s.context > trained:
        out.append(Notice("warn", f"{context_label(s.context)} is more than the model was trained on ({context_label(trained)}).",
                          "" if declared is not None else "Setup adds rope scaling for it (experimental); answers may get less reliable."))
    if max_fit_tokens and s.context and s.context > max_fit_tokens:
        out.append(Notice("warn", f"{context_label(s.context)} is bigger than this computer's memory comfortably holds.",
                          f"{context_label(max_fit_tokens)} is the recommended size."))
    return out


# ----------------------------------------------------------------------------------------------------- advanced settings

_ENV_NAME = re.compile(r"^(?=[A-Za-z0-9_]*[A-Z])[A-Za-z_][A-Za-z0-9_]*$")     # any name with a capital letter: STRATA_X, IGC_EnableDPEmulation, ZES_ENABLE_SYSMAN
_FLAG_NAME = re.compile(r"^[a-z][a-z0-9-]*$")


def split_setting(text: str) -> tuple[str, str]:
    """`prefill=65536`, `--prefill=65536`, `STRATA_PIN_BY_NEED=1` -> (key, value); the key is a `--flag` or an ENV name."""
    key, sep, value = text.partition("=")
    key = key.strip()
    if not key:
        raise ValueError("an empty setting name")
    if _ENV_NAME.match(key):
        return key, value.strip()
    flag = key[2:] if key.startswith("--") else key
    flag = flag.replace("_", "-")
    if not _FLAG_NAME.match(flag):
        raise ValueError(f"'{text}' is not a setting name. Write it like prefill=65536 or STRATA_PIN_BY_NEED=1.")
    return "--" + flag, value.strip()


def settings_from_pairs(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in pairs or []:
        k, v = split_setting(p)
        out[k] = v
    return out


def unknown_set_flag_note(key: str, engine_flags: list[str]) -> str:
    """The sentence for a `--set` name the engine's own list does not have: what happened to the setting and, when the list has one,
    the closest name it does (the same suggestion params.check_name makes for the Advanced screen)."""
    near = closest(key, list(engine_flags))
    return (f"This engine does not list {key}, so --set {key[2:]} was dropped and the launch continues without it."
            + (f" Did you mean {near}?" if near else ""))


def split_set_flags(extra: dict[str, str], set_keys: tuple[str, ...], engine_flags: list[str] | None,
                    server_options: frozenset[str] = frozenset()) -> tuple[dict[str, str], list[str]]:
    """The Advanced entries this launch applies, checked against the engine's own flag list (the read `strata tune` uses,
    params.flag_list): a name the engine does not list is never fabricated into an engine flag — it is dropped here and named in
    the warning the caller says, the documented "unknown names get a warning, not a refusal" (`strata launch --set`). Only the
    names --set and the Advanced screen supplied are checked (set_keys): Strata's own flags for the family are not the person's
    to mistype, and server options and STRATA_* environment names are not engine flags. `engine_flags` None (the engine's list
    cannot be read here): nothing is checked and everything passes — the engine's own "unknown argument" error stays the backstop."""
    if not set_keys or not engine_flags:
        return dict(extra), []
    surface = set(engine_flags)
    kept: dict[str, str] = {}
    notes: list[str] = []
    for key, value in extra.items():
        if key in set_keys and key.startswith("--") and key not in surface and key not in server_options:
            notes.append(unknown_set_flag_note(key, engine_flags))
        else:
            kept[key] = value
    return kept, notes


#: Options whose value is a WORD the engine reads (on, off, auto, none): the word goes through as typed (none since DeepSeek's --dspark left, #3959).
#: --draft (Inkling-2-Mini): `on` asks for DFlash 2 by name, so the engine never leaves it out to keep the model on the card; without this the word "on" read as "the flag is present"
#: and the engine got a bare `--draft` (`strata launch --set draft=on`, the Advanced screen).
WORD_VALUE_FLAGS: frozenset[str] = frozenset({"--draft", "--prefetch", "--kv-offload", "--tp"})        # --prefetch/--kv-offload/--tp and --draft on|off|<file>: a bare flag would swallow the next token
_WORD_KEYWORDS: frozenset[str] = frozenset({"on", "off", "true", "false", "yes", "no", "none", "auto", "dflash2", "dspark"})


def as_argv_changes(extra: dict[str, str], bool_flags: frozenset[str],
                    word_flags: frozenset[str] = WORD_VALUE_FLAGS) -> tuple[dict[str, Any], dict[str, str | None]]:
    """Turn the Advanced table's values into `tune_knobs.apply_to_argv` changes and environment changes.

    A flag without a value (or on/true/yes) is "present"; off/false/no/none removes it; anything else is a value.
    A word-valued option (WORD_VALUE_FLAGS) keeps its word (preserving case for file paths like `--draft /path/DFlash.gguf`, #12789)."""
    args: dict[str, Any] = {}
    env: dict[str, str | None] = {}
    for key, value in extra.items():
        if key.startswith("--"):
            low = value.lower()
            if key in word_flags and key not in bool_flags:
                if low:
                    args[key] = low if low in _WORD_KEYWORDS else value
                continue                          # an empty value is no change, as for every option that takes one (#3504)
            if low == "" and key not in bool_flags:
                continue                          # an empty value for an option that takes one is no change, never a bare flag (#3504)
            if key in bool_flags or low in ("on", "true", "yes", ""):
                args[key] = None if low in ("off", "false", "no", "none") else True
            elif low in ("off", "false", "no", "none"):
                args[key] = None
            else:
                args[key] = value
        else:
            env[key] = None if value.lower() in ("off", "unset", "none") else value
    return args, env


def flags_text(s: LaunchSettings, *, preset: str | None = None) -> str:
    """The `strata launch ...` line that says the same as these choices (copyable)."""
    parts = ["strata launch"]
    if preset:
        parts.append(f'--preset "{preset}"')
    else:
        if s.custom_label and s.model_path:           # the person's own files, named: setup writes a run config of its own for them
            parts.append(f'--model-path "{s.model_path}"')
            parts.append(f'--custom-label "{s.custom_label}"')
        elif s.custom_id:                             # an installed custom build, by its id
            parts.append(f"--model {s.custom_id}")
        else:
            if s.model_path:
                parts.append(f'--model-path "{s.model_path}"')
            if s.model:                               # own files the table recognised say which model they are, so the line stays exact
                parts.append(f"--model {s.model.lower()}" + (f" --family {s.family}" if s.family and s.family != "qwen" else ""))
        if s.data_dir:
            parts.append(f'--data-dir "{s.data_dir}"')
        for key in ("engine_path", "pack_path", "expert_vram", "draft_tokens", "dfly_model"):
            value = getattr(s, key)
            if value is not None:
                parts.append(f'--{key.replace("_", "-")} "{value}"')
        if s.engram_path:
            parts.append(f'--engram "{s.engram_path}"')
        if s.engram_quant:
            parts.append(f"--engram-quant {s.engram_quant}")
        if s.resident_experts:
            parts.append("--resident-experts")
        if s.kv_resident is not None:
            parts.append(f"--kv-resident {s.kv_resident}")
        if s.kv_grow is True:
            parts.append("--kv-grow")
        elif s.kv_grow is False:
            parts.append("--no-kv-grow")
        if s.context:
            parts.append(f"--context {context_label(s.context).lower()}")
        if s.kv:
            parts.append(f"--kv {s.kv}")
        if s.vision:
            parts.append(f"--vision {s.vision}")
        if s.vision_tokens is not None:
            parts.append(f"--vision-tokens {s.vision_tokens}")
        if s.parallel:
            parts.append(f"--parallel {s.parallel}")
        if s.mtp:
            parts.append(f"--mtp {s.mtp}")
        if s.drafting:
            parts.append(f"--drafting {s.drafting}")
        if s.draft_vocab:
            parts.append(f"--draft-vocab {s.draft_vocab}")
        if s.split_engine:
            parts.append(f"--split-engine {s.split_engine}")
        if s.tp:
            parts.append(f"--tp {s.tp}")
        if s.thinking:
            parts.append(f"--thinking {s.thinking}")
        if s.reasoning_loop_recovery:
            parts.append(f"--reasoning-loop-recovery {s.reasoning_loop_recovery}")
        if s.effort:
            parts.append(f"--effort {s.effort}")
        if s.loop:
            parts.append(f"--loop {s.loop}")
        if s.ple:
            parts.append(f"--ple {s.ple}")
        if s.tier and s.tier != "auto":
            parts.append(f"--tier {s.tier}")
        if s.vram_budget:
            parts.append(f"--vram-budget-gib {s.vram_budget:g}")
        if s.ram_budget:
            parts.append(f"--ram-budget-gib {s.ram_budget:g}")
        if s.turbo_ssd:
            parts.append("--turbo-ssd")
        if s.expert_skip:
            parts.append(f"--expert-skip {s.expert_skip}")
        parts.append(f"--tune {s.tune}")
        if s.tune_allow_small:
            parts.append("--tune-allow-small")
        parts.append(f"--listen {s.listen}" if s.access == "address" and s.listen else f"--access {s.access}")
        parts.append(f"--port {s.port}")
        if s.gpu_roles:
            parts.append("--gpu-roles " + ",".join(f"{k}={v}" for k, v in sorted(s.gpu_roles.items(), key=lambda kv: int(kv[0]))))
        elif s.gpus:
            parts.append("--gpu " + ",".join(str(g) for g in s.gpus))
    for k, v in sorted(s.extra.items()):
        if k == "STRATA_INK_TAIL_SKIP" and v in ("turbo", "turbo-max"):
            parts.append("--" + v)                      # the copyable line says --turbo / --turbo-max, as typed
            continue
        if k == "STRATA_DETERMINISTIC" and v == "1":
            parts.append("--deterministic")              # the copyable line says --deterministic, as typed
            continue
        if k == "STRATA_INK_FAST_KERNELS" and v == "1":
            parts.append("--fast-kernels")               # the copyable line says --fast-kernels, as typed
            continue
        parts.append(f"--set {k[2:] if k.startswith('--') else k}={v}" if v else f"--set {k[2:] if k.startswith('--') else k}")
    return " ".join(parts)


def slug(name: str) -> str:
    """A name safe for profile ids and file names: lowercase letters, digits, - and _, starting with a letter."""
    text = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9_-]+", "-", name.lower())).strip("-_") or "launch"
    if not text[0].isalpha():
        text = "l" + text
    return text[:48]
