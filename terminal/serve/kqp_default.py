"""0.2.34 X4: the KQP (kquants-parallel) switches are ON by default for Qwen4 starts where they were measured faster, with answers inside the noise and no stop.

Owner, 2026-12-17: "every KQP path that is faster with quality within noise and stable goes ON by default".  The engine reads the switches by name
(engine/include/strata/core/kqp_parallel.hpp, kqp_cuda.hpp, kqp_amd.hpp; engine/sycl/include/strata/kqp_b70.hpp); this module decides whether the Control
adds them to the engine's environment, as serve/hip_graph_env.py does for its switch.  Three families:

* NVIDIA (CUDA): STRATA_KQP_PARALLEL=1 + STRATA_KQP_CUDA=1 (on these two "=1" is the exact mode), ONLY for a start with "parallel" 2 or more: a single chat is slower with
  them (RTX 5070, GSQ, W=128, 3 interleaved rounds: d0 160 against 189, d4k 149 against 182 tok/s), so parallel 1 gets nothing.  The wide batch windows need the W=128 package: the
  package's BUILD.json (next to the engine program; the build scripts write it since rc-0234 9ea17bd063) says "verify_max_t": 128 or more.  The X2 packages (W=8) and a
  default build carry no such key: nothing is switched on for them.
* Intel Arc Pro B70 (SYCL, bmg-g31): STRATA_KQP_B70=1 (exact by default).  WINDOWS ONLY (B70_WINDOWS_ONLY): no Linux Intel card was available to test, so Linux Intel keeps
  the W=8 SYCL packages and the switch stays off there, whatever the package says; a later Linux W=128 package needs a deliberate change here.  Same W=128 package rule.
  STRATA_KQP_B70_BURST_ADMIT is never set here (the engine
  has it off unless a person sets it).
* Radeon AI PRO R9700 (HIP, every card gfx1201, discrete, 30 GiB or more): STRATA_KQP_R9700=1 + STRATA_KQP_R9700_EXACT=1, only for a K-quant GGUF tier
  (R9700_GGUF_TIERS_ON) and only with "parallel" 2 or more; the .strata tiers (Compact / Balanced / Ultra) are listed in R9700_STRATA_TIERS_ON, empty until KQP-AMD
  measures them (Ultra C1 was 12-27% slower).  The release rx9070 package is W=64 already: "verify_max_t" 64 or more when the key is there, else the engine version
  (ENGINE_FEATURE_MIN["kqp_r9700"]).
* Not here: Strix Halo, any other AMD card, Mac (Metal), the spill-side STRATA_KQP_SPILL.

A family is switched on ONLY when all of these hold:
1. the run config is a Qwen4 one (the family the switches were measured on) on one card, not a layer split;
2. the engine is new enough (ENGINE_FEATURE_MIN["kqp_default"]) and its package has the window (above);
3. the person set none of the family's names (the shell or the run config's "env", any value, =0 included): the whole family is then theirs, nothing is added;
3b. NVIDIA only: none of the #8211 per-architecture switches (NV8211_NAMES: STRATA_SM120_PERF ...) is in force in that environment, the Control's own FASTSET default included
   (the hook in child_env must run after the one that sets them);
4. the card is a measured one (NVIDIA sm_86 / sm_89 / sm_120; bmg-g31; gfx1201 of 30 GiB or more) and its memory is known.
The VRAM guard of the window graphs: STRATA_KQP_PARALLEL exact at 48 chats on a 24 GB RTX 3090 ran out of VRAM for window graphs ("no VRAM for a new window graph", -6%),
so a card under SLOT_CAP_BIG_MIB (32 GB) runs at most SLOT_CAP_SMALL (32) requests together, a bigger one 64 (slot_cap).  When "parallel" asks for more, parallel_args
passes the cap and says so in one line.  The cap belongs to the Control's own default: a person who sets STRATA_KQP_PARALLEL has chosen and gets the 64 they ask for.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

#: the package field the build scripts write into BUILD.json (the manifest engine-component.json is read second, for a package that carries it there): the widest verify window the engine was compiled for
#: (-DSTRATA_WINDOW_MAX_T).  The X4 W=128 packages: 128; the release rx9070 package: 64; the X2 CUDA / SYCL packages: 8 (or no key).
VERIFY_MAX_T_KEY = "verify_max_t"
#: family -> the smallest "verify_max_t" that switches it on.  NVIDIA and B70 need the key; R9700 only checks it when the package has it.
VERIFY_MAX_T_MIN = {"nvidia": 128, "b70": 128, "r9700": 64}
REQUIRES_KEY = {"nvidia": True, "b70": True, "r9700": False}
#: the engine version gate: "kqp_default" (NVIDIA, B70) and "kqp_r9700" (R9700, only where the package has no verify_max_t) of qwen4_family.ENGINE_FEATURE_MIN
FEATURE = {"nvidia": "kqp_default", "b70": "kqp_default", "r9700": "kqp_r9700"}

NVIDIA_ENV = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}
B70_ENV = {"STRATA_KQP_B70": "1"}
R9700_ENV = {"STRATA_KQP_R9700": "1", "STRATA_KQP_R9700_EXACT": "1"}
FAMILY_ENV = {"nvidia": NVIDIA_ENV, "b70": B70_ENV, "r9700": R9700_ENV}
#: every name of a family the engine reads: a person's value for ANY of them (any value) keeps the whole family out of the default
FAMILY_NAMES = {
    "nvidia": ("STRATA_KQP_PARALLEL", "STRATA_KQP_PARALLEL_EXACT", "STRATA_KQP_PARALLEL_FAST", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_EXACT", "STRATA_KQP_CUDA_FAST"),
    "b70": ("STRATA_KQP_B70", "STRATA_KQP_B70_EXACT"),
    "r9700": ("STRATA_KQP_R9700", "STRATA_KQP_R9700_EXACT"),
}
#: The NVIDIA per-architecture default sets of #8211 (engine/include/strata/core/nv8211.hpp; docs/DETAILS.md) that the Control may turn on for a start (the FASTSET default of
#: STRATA_SM120_PERF=1 on a main-route Compact 5080 / 5090 / PRO 6000, or the person's own).  No combination of two defaults that was not measured together: with any of them in
#: force (in the environment or the run config's env, not 0) the KQP default stays off.  SM70 / SM60 are cards the KQP switches do not run on.
NV8211_NAMES = ("STRATA_NV8211", "STRATA_SM120_PERF", "STRATA_SM120_5070", "STRATA_SM120_UNMEASURED", "STRATA_SM121_PERF", "STRATA_SM89_PERF", "STRATA_SM86_PERF")
BACKEND_FAMILY = {"cuda": "nvidia", "sycl": "b70", "hip": "r9700"}
#: does the family need "parallel" 2 or more?  (NVIDIA: yes, a single chat is slower with KQP on - 5070 d0 160 against 189 tok/s; R9700: its gain is the batch, Ultra C1 is slower;
#: B70: no, its C1 was measured faster.)
NEEDS_PARALLEL = {"nvidia": True, "b70": False, "r9700": True}

#: NVIDIA cards the switches were measured on and the engine's header lists (kqp_cuda.hpp)
CUDA_ARCHS = ("sm_86", "sm_89", "sm_120")
B70_ARCH = "bmg-g31"
#: the B70 default is for Windows only (module text); flip this one constant, with a Linux Arc test behind it, to change that
B70_WINDOWS_ONLY = True


def on_windows() -> bool:
    """This Control runs on Windows (tests patch this)."""
    return sys.platform.startswith("win")
R9700_ARCH = "gfx1201"
R9700_MIN_MIB = 30 * 1024          # a 32 GB card reports a little less than its name
#: R9700 by tier: the K-quant GGUF tiers (GSQ-RCO-*, UD-*, a GGUF of the person's own) are on; of the .strata tiers (Compact / Balanced / Ultra) the ones named here
#: (none yet: KQP-AMD measures Compact / Balanced; Ultra C1 is -12..-27%).  One place to grow.
R9700_GGUF_TIERS_ON = True
R9700_STRATA_TIERS_ON: tuple = ()

#: the VRAM guard of the window graphs (module text).  Under SLOT_CAP_BIG_MIB: at most SLOT_CAP_SMALL requests; from it: SLOT_CAP_BIG.
SLOT_CAP_SMALL = 32
SLOT_CAP_BIG = 64
SLOT_CAP_BIG_MIB = 30 * 1024       # "32 GB or more": a 32 GB card reports 31.2 - 32 GiB; a 24 GB one 24 GiB

DEFAULT_NOTE = ("{what} runs the wide-window kernels for parallel chats by default ({names}; the exact mode); set {first}=0 in the run config's env "
                "(or the environment) to turn it off")
CAP_NOTE = ('"parallel": {n} - this {gb:.0f} GB card runs at most {cap} requests together with the wide windows (more ran it out of VRAM for window graphs); '
            "it will use {cap}. Set STRATA_KQP_PARALLEL=1 in the environment to ask for more, or =0 to turn the wide windows off")

_READ = object()


@dataclass
class Decision:
    family: str                       # "nvidia" | "b70" | "r9700"
    env: dict = field(default_factory=dict)   # what to add to the engine's environment
    slot_cap: int = SLOT_CAP_BIG      # the most requests together (the VRAM guard)
    vram_mib: int = 0                 # the card's memory this was judged on
    card: str = ""


def slot_cap(vram_mib) -> int:
    """The most requests the wide windows run together on a card of `vram_mib`: SLOT_CAP_BIG from SLOT_CAP_BIG_MIB, else SLOT_CAP_SMALL."""
    try:
        return SLOT_CAP_BIG if int(vram_mib) >= SLOT_CAP_BIG_MIB else SLOT_CAP_SMALL
    except (TypeError, ValueError):
        return SLOT_CAP_SMALL


def effective_env(cfg: dict | None, env: dict | None = None) -> dict:
    """What the engine would inherit for a name: the process environment, over it the run config's "env" (child_env's order).  `env` (given): used as it is."""
    if env is not None:
        return env
    out = dict(os.environ)
    for k, v in ((cfg or {}).get("env") or {}).items():
        out[str(k)] = str(v)
    return out


def nv8211_in_force(env: dict) -> bool:
    """One of the #8211 per-architecture switches is on in `env` (set and not 0; =0 is the released path)."""
    return any(str(env.get(name, "") or "").strip() not in ("", "0") for name in NV8211_NAMES)


def person_set(family: str, env: dict) -> bool:
    """The person named any of the family's switches (any value, =0 and the empty string included)."""
    return any(name in env for name in FAMILY_NAMES[family])


def package_field(exe, cfg: dict | None, key: str):
    """`key` from the engine package of `exe` (a path or a component reference): BUILD.json first, then engine-component.json.  None when it is not there or cannot be read."""
    try:
        from strata_control import engine_component as ec
        path = ec.expand(exe, cfg, full=False) if ec.is_reference(exe) else exe
        if not path:
            return None
        folder = Path(str(path)).parent
        for name in ("BUILD.json", ec.MANIFEST):
            try:
                data = json.loads((folder / name).read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and key in data:
                return data[key]
        return None
    except Exception:                                    # noqa: BLE001 - cannot say: nothing changes
        return None


def verify_max_t(exe, cfg: dict | None = None) -> int | None:
    """The package's "verify_max_t" as a whole number, None when the key is absent or is not one (a text, a bool, a negative number)."""
    value = package_field(exe, cfg, VERIFY_MAX_T_KEY)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _package_ok(family: str, cfg: dict, window) -> bool:
    from strata_control import qwen4_family
    t = verify_max_t(cfg.get("exe"), cfg) if window is _READ else window
    if t is not None:
        return t >= VERIFY_MAX_T_MIN[family]
    if REQUIRES_KEY[family]:
        return False                                      # the X2 packages (W=8) carry no key: no wide windows, no switches
    return qwen4_family.engine_has(FEATURE[family])      # R9700 without the key: the engine version decides


def _engine_ok(family: str) -> bool:
    from strata_control import qwen4_family
    return qwen4_family.engine_has(FEATURE[family])


def _named_cards(cfg: dict) -> list[int]:
    from strata_control import engine_component as ec
    return list(ec.cuda_devices_of_config(cfg) or [])


def _cuda_card(cfg: dict, cards) -> dict | None:
    """The ONE NVIDIA card of the start as {"arch", "mib", "name"}, None when it is none or not one (several named, several present and none named, unreadable)."""
    from strata_control import engine_component as ec
    present = ec.cuda_cards_present() if cards is None else list(cards)
    if not present:
        return None
    named = _named_cards(cfg)
    if named:
        if len(named) != 1 or not (0 <= named[0] < len(present)):
            return None
        return present[named[0]]
    return present[0] if len(present) == 1 else None


def _sycl_card(cfg: dict, cards, vram_mib) -> dict | None:
    if len(_named_cards(cfg)) > 1:
        return None
    if cards is None:
        from strata_control import qwen4_family
        archs = list(qwen4_family.intel_card_archs())
        if len(archs) != 1:
            return None
        if vram_mib is _READ:
            from serve import server
            vram_mib = server.drafting_vram_mib(cfg, "sycl", archs)
        return {"arch": archs[0], "mib": int(vram_mib or 0), "name": "Intel Arc"}
    present = list(cards)
    return present[0] if len(present) == 1 else None


def _hip_cards(cfg: dict, cards) -> list[dict] | None:
    """Every AMD card of this PC as {"arch", "mib"} in HIP's order, None when the cards cannot be read; the start itself must be one card (several named: None)."""
    if len(_named_cards(cfg)) > 1 or cfg.get("layer_split"):
        return None
    if cards is not None:
        return list(cards)
    from serve import hip_card_repair, server
    archs = hip_card_repair.card_archs()
    if not archs:
        return None
    ordinals = sorted(archs)
    mibs = server.gpu_vram_mib(ordinals, hip=True)           # the amdgpu sysfs (Linux)
    if not mibs and os.name == "nt":                         # Windows: the display adapters know the memory
        from strata_control import engine_component as ec
        amd = [a for a in ec.windows_display_adapters() if str(a.get("vendor")) == "1002"]
        if len(amd) == len(ordinals):
            mibs = {o: int(float(a.get("vram_gb") or 0) * 1024) for o, a in zip(ordinals, amd)}
    return [{"arch": archs[o], "mib": int((mibs or {}).get(o) or 0)} for o in ordinals]


def r9700_tier_on(cfg: dict, args) -> bool:
    """The tier of this start may run the R9700 switches: a K-quant GGUF tier (R9700_GGUF_TIERS_ON), or a .strata tier named in R9700_STRATA_TIERS_ON."""
    from strata_control import qwen4_family
    build = qwen4_family.build_of_config(cfg, args)
    if build in qwen4_family.GGUF_BUILDS:
        return bool(R9700_GGUF_TIERS_ON)
    return build in R9700_STRATA_TIERS_ON


def requested_parallel(cfg: dict, args) -> int:
    """The number of requests this start asks for (an explicit --batch / --parallel / --slots, else the config's "parallel"); 1 when none."""
    from serve import qwen4_kind
    return qwen4_kind._requested_parallel([str(a) for a in (args if args is not None else cfg.get("args") or [])], cfg) or 1


def decide(cfg: dict | None, env: dict | None = None, *, args=None, cards=_READ, vram_mib=_READ, window=_READ) -> Decision | None:
    """The default for this start, or None (nothing is switched on).  `env`: the environment the start has (None: the process's with the run config's "env" over it).
    cards / vram_mib / window: what a test says instead of reading the PC and the package.  Never raises."""
    try:
        return _decide(cfg or {}, env, args, cards, vram_mib, window)
    except Exception:                                    # noqa: BLE001 - nothing can be read: nothing changes
        return None


def _decide(cfg: dict, env, args, cards, vram_mib, window) -> Decision | None:
    from serve import qwen4_kind
    if not qwen4_kind.is_qwen4(cfg):
        return None
    family = BACKEND_FAMILY.get(str(cfg.get("backend") or "cuda").strip().lower())
    if family is None:
        return None
    if family == "b70" and B70_WINDOWS_ONLY and not on_windows():
        return None
    have = effective_env(cfg, env)
    if person_set(family, have):
        return None
    if family == "nvidia" and nv8211_in_force(have):
        return None
    if args is None:
        args = list(cfg.get("args") or [])
    if NEEDS_PARALLEL[family] and requested_parallel(cfg, args) < 2:
        return None
    if family == "r9700" and not r9700_tier_on(cfg, args):
        return None
    if family != "r9700" and not _engine_ok(family):
        return None
    if not _package_ok(family, cfg, window):
        return None
    card_name = ""
    if family == "nvidia":
        card = _cuda_card(cfg, None if cards is _READ else cards)
        if not card or str(card.get("arch") or "") not in CUDA_ARCHS or int(card.get("mib") or 0) <= 0:
            return None
        mib, card_name = int(card["mib"]), str(card.get("name") or "")
    elif family == "b70":
        card = _sycl_card(cfg, None if cards is _READ else cards, vram_mib)
        if not card or str(card.get("arch") or "") != B70_ARCH or int(card.get("mib") or 0) <= 0:
            return None
        mib, card_name = int(card["mib"]), str(card.get("name") or "")
    else:
        found = _hip_cards(cfg, None if cards is _READ else cards)
        if not found or any(str(c.get("arch") or "") != R9700_ARCH or int(c.get("mib") or 0) < R9700_MIN_MIB for c in found):
            return None
        mib = min(int(c["mib"]) for c in found)
    return Decision(family=family, env=dict(FAMILY_ENV[family]), slot_cap=slot_cap(mib), vram_mib=mib, card=card_name)


def parallel_on(cfg: dict | None, args=None, env: dict | None = None) -> bool:
    """STRATA_KQP_PARALLEL is in force for this start: the person's (not 0, in the process environment or the run config's env), or the Control's default on NVIDIA."""
    have = effective_env(cfg, env)
    if "STRATA_KQP_PARALLEL" in have:
        return str(have.get("STRATA_KQP_PARALLEL") or "").strip() not in ("", "0")
    dec = decide(cfg, have, args=args)
    return dec is not None and dec.family == "nvidia"


def with_kqp_default_env(cfg: dict, args, env: dict, *, announce: bool = True, **given) -> dict:
    """env with the family's switches for a start `decide` says yes to (called after the config's own env went into env: a name of the person's there keeps the family out)."""
    dec = decide(cfg, env, args=args, **given)
    if dec is None:
        return env
    env.update(dec.env)
    if announce:
        what = {"nvidia": "this NVIDIA card", "b70": "this Intel Arc Pro B70", "r9700": "this Radeon AI PRO R9700"}[dec.family]
        print(f"[strata] Qwen4-35B-A3B: {DEFAULT_NOTE.format(what=what, names=' '.join(f'{k}={v}' for k, v in dec.env.items()), first=next(iter(dec.env)))}", flush=True)
    return env


# ---- --lookup-max-t 12 for a single chat on a wide-window CUDA package (pending the owner's decision; its own commit) ----
#: The engine's default of --lookup-max-t is 12 only in the 8-row build (generate.cpp, engine/include/strata/core/lookup_default.hpp: narrow_window = kVerifyMaxT == kVerifyNarrowT).
#: A W=128 package therefore ran single chats with 5-row windows (RTX 5070: 107 against 161 tok/s with KQP off).  The Control passes the 12 itself there, with the same other conditions
#: as the header: serve, one card, no layer split, no --batch above 1, no DFlash2, no --lookup-chain, --suffix-draft above 0 (the engine's own default is 3), --spec 2 or more.
LOOKUP_FLAG = "--lookup-max-t"
LOOKUP_VALUE = "12"
LOOKUP_ENV = "STRATA_LOOKUP_MAX_T"
#: also pass the 12 when the KQP switches are in force for the start (the Control's default, or the person's STRATA_KQP_PARALLEL / STRATA_KQP_CUDA)?  Set once the KQP-on arm is measured.
#: In effect today: the Control's NVIDIA default is parallel-only (NEEDS_PARALLEL) and the lookup flag goes only to single chats, so this decides only for a person who set
#: STRATA_KQP_PARALLEL / STRATA_KQP_CUDA themselves on a single-chat start.
LOOKUP12_WITH_KQP = False
LOOKUP_NOTE = "this single-chat start runs lookup windows of up to 12 tokens ({flag} {value}, the 8-row build's default) on the wide-window engine package; set STRATA_LOOKUP_MAX_T=0 in the run config's env (or the environment) to turn it off"


def _flag_value(args, name):
    a = [str(x) for x in args or []]
    return a[a.index(name) + 1] if name in a[:-1] else None


def kqp_in_force(cfg: dict | None, args=None, env: dict | None = None) -> bool:
    """A KQP switch is in force for this start: the person's STRATA_KQP_PARALLEL / STRATA_KQP_CUDA (not 0), or the Control's own default (parallel_on)."""
    have = effective_env(cfg, env)
    for name in ("STRATA_KQP_PARALLEL", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_EXACT"):
        if str(have.get(name, "") or "").strip() not in ("", "0"):
            return True
    return parallel_on(cfg, args, have)


def lookup_args(cfg: dict | None, args, env: dict | None = None, *, window=_READ, announce: bool = True) -> list:
    """["--lookup-max-t", "12"] for this Qwen4 start, or [].  All of these hold: backend cuda; the package's BUILD.json verify_max_t above 8 (an X2 package has none); a single chat (no --batch / --parallel / --slots
    above 1, "parallel" 1 or unset); one card, no layer split, no --peer-device, no DFlash2, no --lookup-chain; --suffix-draft above 0 (absent: the engine's 3) and --spec 2 or more in the arguments; the person gave
    no --lookup-max-t and STRATA_LOOKUP_MAX_T does not start with 0; and, unless LOOKUP12_WITH_KQP, no KQP switch is in force.  Never raises."""
    try:
        cfg = cfg or {}
        a = [str(x) for x in (args if args is not None else cfg.get("args") or [])]
        from serve import qwen4_kind
        if not qwen4_kind.is_qwen4(cfg) or str(cfg.get("backend") or "cuda").strip().lower() != "cuda":
            return []
        if LOOKUP_FLAG in a or LOOKUP_FLAG in [str(x) for x in cfg.get("user_args") or []]:
            return []
        have = effective_env(cfg, env)
        if str(have.get(LOOKUP_ENV, "") or "").startswith("0"):
            return []
        t = verify_max_t(cfg.get("exe"), cfg) if window is _READ else window
        if t is None or t <= 8:
            return []
        if requested_parallel(cfg, a) > 1 or len(_named_cards(cfg)) > 1 or cfg.get("layer_split") or "--layer-split" in a or "--peer-device" in a:
            return []
        if _flag_value(a, "--draft") == "dflash2":
            return []
        chain = _flag_value(a, "--lookup-chain")
        if chain is not None and str(chain).lstrip("-").isdigit() and int(chain) > 0:
            return []
        suffix = _flag_value(a, "--suffix-draft")
        if suffix is not None and not (str(suffix).isdigit() and int(suffix) > 0):
            return []
        spec = _flag_value(a, "--spec")
        if spec is None or not str(spec).isdigit() or int(spec) < 2:
            return []
        if not LOOKUP12_WITH_KQP and kqp_in_force(cfg, a, have):
            return []
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {LOOKUP_NOTE.format(flag=LOOKUP_FLAG, value=LOOKUP_VALUE)}", flush=True)
        return [LOOKUP_FLAG, LOOKUP_VALUE]
    except Exception:                                    # noqa: BLE001 - nothing can be read: nothing changes
        return []


def capped_batch(cfg: dict, args, n: int, *, env: dict | None = None, **given) -> tuple[int, int, str]:
    """(cap, batch, line) for "parallel" n on a start the Control's own KQP default is in force for: cap = the most requests together (slot_cap), batch = what --batch gets, line = the one
    sentence that says it is fewer than asked ("" when n fits).  (0, n, "") when the default is not in force (the person's switch, no switch, another card): the caller keeps its own rule."""
    dec = decide(cfg, env, args=args, **given)
    if dec is None:
        return 0, n, ""
    if n > dec.slot_cap:
        return dec.slot_cap, dec.slot_cap, f"[strata] {CAP_NOTE.format(n=n, gb=dec.vram_mib / 1024.0, cap=dec.slot_cap)}"
    return dec.slot_cap, n, ""
