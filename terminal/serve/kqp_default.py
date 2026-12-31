"""0.2.34 X4: the KQP (kquants-parallel) switches are ON by default for Qwen4 starts where they were measured faster, with answers inside the noise and no stop.

Owner, 2026-12-17: "every KQP path that is faster with quality within noise and stable goes ON by default".  The engine reads the switches by name
(engine/include/strata/core/kqp_parallel.hpp, kqp_cuda.hpp, kqp_amd.hpp; engine/sycl/include/strata/kqp_b70.hpp); this module decides whether the Control
adds them to the engine's environment, as serve/hip_graph_env.py does for its switch.  Three families:

TIERS (GGUF_TIERS_ON / STRATA_TIERS_ON, every family): the K-quant GGUF tiers only (native experts); NEVER a .strata tier (Compact / Balanced / Ultra, one engine with the GGUF
tiers): KQP on with their Q4S draft layer makes the engine exit at the first parallel admission (STRATA_TIERS_ON).  A single NVIDIA chat on a .strata tier gets --lookup-max-t 12
(lookup_args) whenever the lookup conditions hold, without KQP, which keeps 0.2.33's rewrite / agent speed.
X5 PACKAGE MARKER (KQP_FIX_KEY / KQP_FIX_MIN): every family's default also needs the package's "kqp_fix" (the MtpDrafter drafter-graph fix); a package without it gets none.
NVIDIA CARD CLASSES (NV_KQP_DEFAULT_ON / NV_KQP_MIN_MIB): one line per class (sm_120 / sm_89 / sm_86) and its smallest card; all on, floors 0.

* NVIDIA (CUDA): STRATA_KQP_PARALLEL=1 + STRATA_KQP_CUDA=1 (on these two "=1" is the exact mode) for EVERY Qwen4 start of a K-quant GGUF tier (never a .strata tier) on a marked W=128 package (kqp_fix), single chats AND parallel ones with the VRAM slot cap (X5,
  coordinator 2026-12-17: the kqp_fix packages carry the drafter-graph fix of the C16 crash, so SINGLE_ONLY["nvidia"] is False again).  X4 history (owner /
  coordinator, 2026-12-17, after the 5070 / 3090 controls: W=128 + KQP on + --lookup-max-t 12 is bit-identical to the 0.2.33 engine, and KQP on is not slower at C1).  A single chat
  also gets --lookup-max-t 12 where the lookup conditions hold (lookup_args; the engine's own default of 12 exists only in the 8-row build, so a W=128 package ran 5-row windows);
  where they do not hold it gets the KQP switches and no lookup flag.  KQP OFF on a wide package (the person's STRATA_KQP_PARALLEL=0 / STRATA_KQP_CUDA=0) is an explicit opt-out: it
  differs numerically from 0.2.33 at 12-row windows.  X4 (SINGLE_ONLY True): "parallel" 2 or more on NVIDIA got NO KQP default (RTX 3090: KQP on crashed silently at C16, 2 of 2,
  off 0 of 4; the drafter-graph fix that kqp_fix marks): it kept the 0.2.33 path (--batch N, eff_max 16 on a wide package) and a person's own STRATA_KQP_PARALLEL=1 is still honoured.  The wide windows need the W=128 package: the
  package's BUILD.json (next to the engine program; the build scripts write it since rc-0234 9ea17bd063) says "verify_max_t": 128 or more.  The X2 packages (W=8) and a
  default build carry no such key: nothing is switched on for them.
* Intel Arc Pro B70 (SYCL, bmg-g31) - ON from 0.2.34 X5 with a kqp_fix package (B70_DEFAULT_ON; X4: dormant, on devcloud2 KQP on with the default draft layer made the engine exit
  at the first request, "fused_gr_read_multi: invalid arguments").  When on: STRATA_KQP_B70=1 (exact by default).  WINDOWS ONLY (B70_WINDOWS_ONLY): no Linux Intel card was available to test, so Linux Intel keeps
  the W=8 SYCL packages and the switch stays off there, whatever the package says; a later Linux W=128 package needs a deliberate change here.  Same W=128 package rule.
  STRATA_KQP_B70_BURST_ADMIT is never set here (the engine
  has it off unless a person sets it).
* Radeon AI PRO R9700 (HIP, every card gfx1201, discrete, 30 GiB or more) - OFF by default (`R9700_DEFAULT_ON = False`, opt-in via `STRATA_KQP_R9700=1`), because release checks for the default did not pass.
  When opted in or flipped on with a kqp_fix package: STRATA_KQP_R9700=1 + STRATA_KQP_R9700_EXACT=1, only for a K-quant GGUF tier
  (GGUF_TIERS_ON) and only with "parallel" 2 or more; the .strata tiers are listed in STRATA_TIERS_ON["r9700"], empty until KQP-AMD
  measures them (Ultra C1 was 12-27% slower).  The release rx9070 package is W=64 already: "verify_max_t" 64 or more when the key is there, else the engine version
  (ENGINE_FEATURE_MIN["kqp_r9700"]).
* Not here: Strix Halo, any other AMD card, Mac (Metal), the spill-side STRATA_KQP_SPILL.

A family is switched on ONLY when all of these hold:
1. the run config is a Qwen4 one (the family the switches were measured on), a K-quant GGUF tier (tier_on), on one card, not a layer split;
2. the engine is new enough (ENGINE_FEATURE_MIN["kqp_default"]) and its package has the window (above);
2b. the package says it carries the engine fix the defaults wait for: BUILD.json "kqp_fix" of KQP_FIX_MIN[family] or more (X5 builders write "kqp_fix": 1; no key: off);
3. the person set none of the family's names (the shell or the run config's "env", any value, =0 included): the whole family is then theirs, nothing is added;
3b. NVIDIA only: none of the #8211 per-architecture switches (NV8211_NAMES: STRATA_SM120_PERF ...) is in force in that environment, the Control's own FASTSET default included
   (the hook in child_env must run after the one that sets them);
4. the card is a measured one (NVIDIA sm_86 / sm_89 / sm_120; bmg-g31; gfx1201 of 30 GiB or more) and its memory is known;
4b. NVIDIA only: the card's class is on in NV_KQP_DEFAULT_ON and the card is at or above NV_KQP_MIN_MIB of its class (one line per class).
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
#: does the family need "parallel" 2 or more?  (NVIDIA: no, a W=128 start is KQP-on at any parallel count - the 5070 / 3090 controls: bit-identical to 0.2.33 with the lookup 12, not
#: slower at C1 over 5 rounds; R9700: its gain is the batch, Ultra C1 is slower; B70: no, its C1 was measured faster.)
NEEDS_PARALLEL = {"nvidia": False, "b70": False, "r9700": True}
#: does the family's default apply to single chats only?  NVIDIA: X4 yes (2026-12-17: on the RTX 3090 KQP on crashed silently at C16, 2 of 2 starts, KQP off 0 of 4); X5 no (coordinator:
#: the default needs a kqp_fix package, which carries the drafter-graph fix; parallel starts get KQP with the VRAM slot cap).  True again: parallel 2 or more gets no KQP default and keeps
#: the 0.2.33 path (eff_max 16 on a wide package); a person's own STRATA_KQP_PARALLEL=1 is honoured either way.
SINGLE_ONLY = {"nvidia": False}

#: NVIDIA cards the switches were measured on and the engine's header lists (kqp_cuda.hpp)
CUDA_ARCHS = ("sm_86", "sm_89", "sm_120")
#: The NVIDIA default PER CARD CLASS (the "arch" of engine_component.cuda_cards_present(): sm_120 = RTX 50 / RTX PRO 6000, sm_89 = RTX 40, sm_86 = RTX 30 / RTX A-series), and the
#: smallest card of the class it is on for (the total memory the driver reports, MiB: a 12 GB card reports about 12 282, so "12 GB and up" is 11 * 1024).  A class that is False,
#: or a card under its floor, gets no KQP switch; a single chat on it still gets the lookup window of 12 (NV_OFF_CLASS_LOOKUP12, lookup_args).  One line per class to flip
#: (X5: NV-STAB's 4090 / 3060 12 GB / 3090 runs decide them).  A class missing here is off.
NV_KQP_DEFAULT_ON = {"sm_120": True, "sm_89": True, "sm_86": True}
NV_KQP_MIN_MIB = {"sm_120": 0, "sm_89": 0, "sm_86": 0}
#: True: a single chat on a class switched off above (or a card under its floor) still gets --lookup-max-t 12 (the 0.2.33 speed of the 8-row build's lookup window), with KQP off.
#: NOTE: on the X4/X5 engines, W=128 with KQP off is NOT the 0.2.33 output (RTX 5070 controls, 2026-12-17: ids differ at 2/42/1); only KQP on + the 12 is.  Off here is "no KQP",
#: not "the 0.2.33 numbers" - that needs the engine fix (a KQP-off narrow window on the 8-row path) or a W=8 package.
NV_OFF_CLASS_LOOKUP12 = True


def nv_class_on(arch: str, mib) -> bool:
    """The NVIDIA KQP default is on for this card class (NV_KQP_DEFAULT_ON) and the card is at or above the class's floor (NV_KQP_MIN_MIB)."""
    try:
        return bool(NV_KQP_DEFAULT_ON.get(str(arch))) and int(mib or 0) >= int(NV_KQP_MIN_MIB.get(str(arch), 0) or 0)
    except (TypeError, ValueError):
        return False


#: The package marker of the engine fix the defaults wait for (X5: the MtpDrafter drafter-graph fix of the C16 crash): BUILD.json (then engine-component.json) "kqp_fix", a whole number.
#: Every family's default needs kqp_fix >= KQP_FIX_MIN[family]; a package without the key (X, X2, X4 and every older one) or with a smaller number gets no KQP default, whatever
#: its window or engine version.  A later fix that must be required raises the number here and in the builders.  Mac Metal (STRATA_KQP_METAL) is not decided here.
KQP_FIX_KEY = "kqp_fix"
KQP_FIX_MIN = {"nvidia": 1, "b70": 1, "r9700": 1}
B70_ARCH = "bmg-g31"
#: the B70 default is for Windows only (module text); flip this one constant, with a Linux Arc test behind it, to change that
B70_WINDOWS_ONLY = True


def on_windows() -> bool:
    """This Control runs on Windows (tests patch this)."""
    return sys.platform.startswith("win")


#: The R9700 default: ON from 0.2.34 X5 (owner / coordinator, 2026-12-17), only with a kqp_fix package (KQP_FIX_MIN).  X4 had it OFF: a draining-batch drafter-graph crash (stale
#: MtpDrafter prefill graph-exec handle, host code, under the slim batch-MTP drafter of kqp_parallel_or_amd_batch(), seen at C16 on the RTX 3090) is reachable with STRATA_KQP_R9700 too;
#: the kqp_fix packages carry the fix.  False: the X4 rule (a person's own STRATA_KQP_R9700 passes through as opt-in).
R9700_DEFAULT_ON = False                # (0.2.34 X5 fallback: the release checks for this card did not pass)
#: The B70 default: ON from 0.2.34 X5 too, only with a kqp_fix package.  X4 had it OFF (coordinator, 2026-12-17): on devcloud2, KQP on with the Control's default draft layer made the
#: engine exit at the first request ("fused_gr_read_multi: invalid arguments"; phaseA-tests/kqp-take/def/b70/out/cap2/r1).  False: the X4 rule (opt-in only).
B70_DEFAULT_ON = True
R9700_ARCH = "gfx1201"
R9700_MIN_MIB = 30 * 1024          # a 32 GB card reports a little less than its name
#: KQP by tier, for EVERY family: the K-quant GGUF tiers (GSQ-RCO-*, UD-*, a GGUF of the person's own) are on; of the .strata tiers (Compact / Balanced / Ultra, which run on the same
#: W=128 packages: one engine) only the ones named per family in STRATA_TIERS_ON (R9700: Ultra C1 is -12..-27%).  One place to grow.  A .strata tier not named keeps KQP off; a single
#: NVIDIA chat on one gets --lookup-max-t 12 either way (lookup_args).
#: NO .strata tier on any family (coordinator, 2026-12-17, REQUIRED): FIX-GRAPH found that KQP on + a .strata tier (its draft layer is Q4S) makes the engine EXIT at the first parallel
#: admission - generate.cpp:31311 calls mtp.draft_slots without can_draft_slots, which is always false for a q4s solo drafter (mtp.cpp:3285), and the failure path returns 1 (2 of 2 on
#: the RTX 5070, Compact --batch 16; it predates the drafter-graph fix; no engine change for 0.2.34).  A .strata tier keeps the X4 path on a marked W=128 package: KQP off, the 16-slot
#: limit, --lookup-max-t 12 for a single chat (lookup_args).  Naming a tier here needs that engine fix first.
GGUF_TIERS_ON = {"nvidia": True, "b70": True, "r9700": True}
STRATA_TIERS_ON = {"nvidia": (), "b70": (), "r9700": ()}

#: the VRAM guard of the window graphs (module text).  Under SLOT_CAP_BIG_MIB: at most SLOT_CAP_SMALL requests; from it: SLOT_CAP_BIG.
SLOT_CAP_SMALL = 32
SLOT_CAP_BIG = 64
SLOT_CAP_BIG_MIB = 30 * 1024       # "32 GB or more": a 32 GB card reports 31.2 - 32 GiB; a 24 GB one 24 GiB
#: 0.2.34 X5 (coordinator 2026-12-17): the B70 default runs at most this many requests together.  KQP-DEF-GATE tested N=16 with KQP on (+53%, clean);
#: N=64 never completed (private memory 50.5 GB on the 33.8 GB box, 1 GB of RAM left in both rounds), so only the tested 16 is the default's cap
#: (min(slot_cap, B70_SLOT_CAP)); a person's own STRATA_KQP_B70 keeps its own rule.  NVIDIA and R9700 are unchanged.
B70_SLOT_CAP = 16

DEFAULT_NOTE = ("{what} runs the wide-window kernels for parallel chats by default ({names}; the exact mode); set {first}=0 in the run config's env "
                "(or the environment) to turn it off")
DEFAULT_NOTE_NVIDIA = ("{what} runs the wide-window kernels for parallel chats by default ({names}); set {first}=0 in the run config's env "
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


def kqp_fix(exe, cfg: dict | None = None) -> int | None:
    """The package's "kqp_fix" as a whole number, None when the key is absent or is not one (a text, a bool, a negative number)."""
    value = package_field(exe, cfg, KQP_FIX_KEY)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _fix_ok(family: str, cfg: dict, fix) -> bool:
    v = kqp_fix(cfg.get("exe"), cfg) if fix is _READ else fix
    return isinstance(v, int) and not isinstance(v, bool) and v >= KQP_FIX_MIN[family]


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


def tier_kind(cfg: dict, args) -> str:
    """"gguf" (a K-quant GGUF tier), "strata" (Compact / Balanced / Ultra) or "" (no tier can be named)."""
    from strata_control import qwen4_family
    build = qwen4_family.build_of_config(cfg, args)
    if build in qwen4_family.GGUF_BUILDS:
        return "gguf"
    return "strata" if build in qwen4_family.BUILDS else ""


def tier_on(family: str, cfg: dict, args) -> bool:
    """The tier of this start may run the family's KQP switches: a K-quant GGUF tier (GGUF_TIERS_ON), or a .strata tier named in STRATA_TIERS_ON[family]."""
    from strata_control import qwen4_family
    kind = tier_kind(cfg, args)
    if kind == "gguf":
        return bool(GGUF_TIERS_ON.get(family))
    return kind == "strata" and qwen4_family.build_of_config(cfg, args) in STRATA_TIERS_ON.get(family, ())


def requested_parallel(cfg: dict, args) -> int:
    """The number of requests this start asks for (an explicit --batch / --parallel / --slots, else the config's "parallel"); 1 when none."""
    from serve import qwen4_kind
    return qwen4_kind._requested_parallel([str(a) for a in (args if args is not None else cfg.get("args") or [])], cfg) or 1


def decide(cfg: dict | None, env: dict | None = None, *, args=None, cards=_READ, vram_mib=_READ, window=_READ, fix=_READ, classes: bool = True) -> Decision | None:
    """The default for this start, or None (nothing is switched on).  `env`: the environment the start has (None: the process's with the run config's "env" over it).
    cards / vram_mib / window / fix: what a test says instead of reading the PC and the package.  classes=False: the NVIDIA card-class table (NV_KQP_DEFAULT_ON / NV_KQP_MIN_MIB)
    is not asked (lookup_args: a class switched off keeps the lookup window).  Never raises."""
    try:
        return _decide(cfg or {}, env, args, cards, vram_mib, window, fix, classes)
    except Exception:                                    # noqa: BLE001 - nothing can be read: nothing changes
        return None


def _decide(cfg: dict, env, args, cards, vram_mib, window, fix=_READ, classes=True) -> Decision | None:
    from serve import qwen4_kind
    if not qwen4_kind.is_qwen4(cfg):
        return None
    family = BACKEND_FAMILY.get(str(cfg.get("backend") or "cuda").strip().lower())
    if family is None:
        return None
    if family == "b70" and B70_WINDOWS_ONLY and not on_windows():
        return None
    if family == "r9700" and not R9700_DEFAULT_ON:
        return None
    if family == "b70" and not B70_DEFAULT_ON:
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
    if SINGLE_ONLY.get(family) and requested_parallel(cfg, args) >= 2:
        return None
    if not tier_on(family, cfg, args):
        return None
    if family != "r9700" and not _engine_ok(family):
        return None
    if not _package_ok(family, cfg, window):
        return None
    if not _fix_ok(family, cfg, fix):
        return None
    card_name = ""
    if family == "nvidia":
        card = _cuda_card(cfg, None if cards is _READ else cards)
        if not card or str(card.get("arch") or "") not in CUDA_ARCHS or int(card.get("mib") or 0) <= 0:
            return None
        if classes and not nv_class_on(str(card.get("arch") or ""), card.get("mib")):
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
    cap = slot_cap(mib)
    if family == "b70":
        cap = min(cap, B70_SLOT_CAP)                         # only the tested count (B70_SLOT_CAP)
    return Decision(family=family, env=dict(FAMILY_ENV[family]), slot_cap=cap, vram_mib=mib, card=card_name)


def parallel_on(cfg: dict | None, args=None, env: dict | None = None) -> bool:
    """STRATA_KQP_PARALLEL is in force for this start: the person's (not 0, in the process environment or the run config's env), or the Control's default on NVIDIA."""
    have = effective_env(cfg, env)
    if "STRATA_KQP_PARALLEL" in have:
        return str(have.get("STRATA_KQP_PARALLEL") or "").strip() not in ("", "0")
    dec = decide(cfg, have, args=args)
    return dec is not None and dec.family == "nvidia"


def batch_mtp_keep(cfg: dict | None, args=None) -> bool:
    """--batch-mtp stays through a Qwen4 start's drafting: only for "parallel" 2 or more (a single chat never goes through the batch code) with STRATA_KQP_PARALLEL in force (the person's)."""
    cfg = cfg or {}
    return requested_parallel(cfg, args if args is not None else list(cfg.get("args") or [])) >= 2 and parallel_on(cfg, args)


def with_kqp_default_env(cfg: dict, args, env: dict, *, announce: bool = True, **given) -> dict:
    """env with the family's switches for a start `decide` says yes to (called after the config's own env went into env: a name of the person's there keeps the family out)."""
    dec = decide(cfg, env, args=args, **given)
    if dec is None:
        return env
    env.update(dec.env)
    if announce:
        what = {"nvidia": "this NVIDIA card", "b70": "this Intel Arc Pro B70", "r9700": "this Radeon AI PRO R9700"}[dec.family]
        note_tmpl = DEFAULT_NOTE_NVIDIA if dec.family == "nvidia" else DEFAULT_NOTE
        print(f"[strata] Qwen4-35B-A3B: {note_tmpl.format(what=what, names=' '.join(f'{k}={v}' for k, v in dec.env.items()), first=next(iter(dec.env)))}", flush=True)
    return env


# ---- --lookup-max-t 12 for a single chat on a wide-window CUDA package (with the KQP default) ----
#: The engine's default of --lookup-max-t is 12 only in the 8-row build (generate.cpp, engine/include/strata/core/lookup_default.hpp: narrow_window = kVerifyMaxT == kVerifyNarrowT).
#: A W=128 package therefore ran single chats with 5-row windows (RTX 5070: 107 against 161 tok/s with KQP off).  Controls (RTX 5070 and RTX 3090, 2026-12-17): W=128 + KQP on (exact)
#: + --lookup-max-t 12 is bit-identical to the 0.2.33 engine and the fastest arm; KQP on is not slower at C1; KQP on with 5-row windows was 14% slower; KQP off on W=128 differs
#: numerically from 0.2.33 at 12-row windows.  So the Control passes the 12 itself, with the engine default's other conditions (lookup_conditions: serve, one card, no layer split, no
#: --batch above 1, no DFlash2, no --lookup-chain, --suffix-draft above 0 (the engine's own default is 3), --spec 2 or more, the person gave no --lookup-max-t, STRATA_LOOKUP_MAX_T does
#: not start with 0), when the NVIDIA KQP default is in force for the start (one decision: decide()).  Where the conditions do not hold, the single chat still gets the KQP switches and
#: no lookup flag.  A .strata tier (Compact / Balanced / Ultra) on the wide package gets the 12 whenever the conditions hold, with or without KQP (STRATA_TIERS_ON): it keeps
#: 0.2.33's rewrite / agent speed.  A card class switched off (NV_KQP_DEFAULT_ON / NV_KQP_MIN_MIB) keeps the 12 too, with KQP off (NV_OFF_CLASS_LOOKUP12).  For a GGUF tier, a name of the person's (any KQP name, =0 included; STRATA_LOOKUP_MAX_T=0) wins and nothing is added: KQP off on a wide package is an explicit opt-out.
LOOKUP_FLAG = "--lookup-max-t"
LOOKUP_VALUE = "12"
LOOKUP_ENV = "STRATA_LOOKUP_MAX_T"
#: Engines from this version on widen the lookup window themselves: 32 tokens on a wide build, back to 12 when more than a quarter of the experts do not fit on the card
#: (lookup_default.hpp and the "E9 wide-lookup" lines of generate.cpp), but only while nobody passes --lookup-max-t.  A passed 12 switched that off for every single chat, so a
#: K-quant GGUF tier on such a package gets no flag.  An older package, one whose BUILD.json names no version, and the .strata tiers (KQP off, not measured at 32) keep the 12.
LOOKUP_ENGINE_DECIDES_FROM = (0, 1, 99)
#: True: the 12 goes with the Control's KQP default (above).  False: the earlier arrangement - the 12 only where no KQP switch is in force (the KQP-off W=128 arm).
LOOKUP12_WITH_KQP = True
LOOKUP_NOTE = ("this single-chat start runs lookup windows of up to 12 tokens ({flag} {value}, the 8-row build's default) on the wide-window engine package, with the KQP switches "
               "(the same answers as the 8-row engine); set STRATA_LOOKUP_MAX_T=0 or STRATA_KQP_PARALLEL=0 in the run config's env (or the environment) to leave it out "
               "(KQP off on a wide package differs numerically from 0.2.33)")
LOOKUP_NOTE_OFF = ("this single-chat start runs lookup windows of up to 12 tokens ({flag} {value}, the 8-row build's default) on the wide-window engine package; the KQP switches "
                   "stay off on this card; set STRATA_LOOKUP_MAX_T=0 in the run config's env (or the environment) to leave it out")


def _flag_value(args, name):
    a = [str(x) for x in args or []]
    return a[a.index(name) + 1] if name in a[:-1] else None


def lookup_conditions(cfg: dict, args, have: dict, window=_READ) -> bool:
    """The conditions of the engine's own default of --lookup-max-t 12 (lookup_default.hpp), for a start on a wide-window package: the package's BUILD.json verify_max_t above 8; a single chat
    (no --batch / --parallel / --slots above 1, "parallel" 1 or unset); one card, no layer split, no --peer-device, no DFlash2, no --lookup-chain; --suffix-draft above 0 (absent: the engine's 3);
    --spec 2 or more in `args` (the engine's final argument list); the person gave no --lookup-max-t (arguments or user_args) and STRATA_LOOKUP_MAX_T in `have` does not start with 0."""
    a = [str(x) for x in (args if args is not None else cfg.get("args") or [])]
    if LOOKUP_FLAG in a or LOOKUP_FLAG in [str(x) for x in cfg.get("user_args") or []]:
        return False
    if str(have.get(LOOKUP_ENV, "") or "").startswith("0"):
        return False
    t = verify_max_t(cfg.get("exe"), cfg) if window is _READ else window
    if t is None or t <= 8:
        return False
    if requested_parallel(cfg, a) > 1 or len(_named_cards(cfg)) > 1 or cfg.get("layer_split") or "--layer-split" in a or "--peer-device" in a:
        return False
    if _flag_value(a, "--draft") == "dflash2" or str(cfg.get("drafting") or "").strip().lower() == "dflash2":
        return False
    chain = _flag_value(a, "--lookup-chain")
    if chain is not None and str(chain).lstrip("-").isdigit() and int(chain) > 0:
        return False
    suffix = _flag_value(a, "--suffix-draft")
    if suffix is not None and not (str(suffix).isdigit() and int(suffix) > 0):
        return False
    spec = _flag_value(a, "--spec")
    return spec is not None and str(spec).isdigit() and int(spec) >= 2


def kqp_in_force(cfg: dict | None, args=None, env: dict | None = None) -> bool:
    """A KQP switch is in force for this start: the person's STRATA_KQP_PARALLEL / STRATA_KQP_CUDA (not 0), or the Control's own default (parallel_on)."""
    have = effective_env(cfg, env)
    for name in ("STRATA_KQP_PARALLEL", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_EXACT"):
        if str(have.get(name, "") or "").strip() not in ("", "0"):
            return True
    return parallel_on(cfg, args, have)


def engine_decides_lookup(cfg: dict) -> bool:
    """The engine package of this start is new enough to choose the lookup window itself (LOOKUP_ENGINE_DECIDES_FROM).  False when its version cannot be read."""
    try:
        return tuple(int(x) for x in str(package_field(cfg.get("exe"), cfg, "version")).split(".")[:3]) >= LOOKUP_ENGINE_DECIDES_FROM
    except ValueError:
        return False

def lookup_args(cfg: dict | None, args, env: dict | None = None, *, window=_READ, announce: bool = True, **given) -> list:
    """["--lookup-max-t", "12"] for this Qwen4 start's FINAL argument list, or [].  With LOOKUP12_WITH_KQP (True): the lookup conditions hold and decide() gives the start the NVIDIA KQP default
    (a person's KQP name or STRATA_LOOKUP_MAX_T=0 keeps both out); a .strata tier (no KQP) gets it whenever the lookup conditions hold.  With it False: backend cuda, the lookup conditions hold and no KQP switch is in force.  Never raises."""
    try:
        cfg = cfg or {}
        a = [str(x) for x in (args if args is not None else cfg.get("args") or [])]
        from serve import qwen4_kind
        if not qwen4_kind.is_qwen4(cfg) or str(cfg.get("backend") or "cuda").strip().lower() != "cuda":
            return []
        have = effective_env(cfg, env)
        if not lookup_conditions(cfg, a, have, window):
            return []
        kind = tier_kind(cfg, a)
        if kind == "strata":
            ok = True                                    # a .strata tier on a wide package: the 12-token lookup window of 0.2.33 (rewrite / agent speed) whenever the conditions hold, with or without KQP
        elif kind and LOOKUP12_WITH_KQP:
            dec = decide(cfg, have, args=a, window=window, **given)
            ok = dec is not None and dec.family == "nvidia"
            if ok and engine_decides_lookup(cfg):
                return []                                    # the engine's own default: 32, or 12 when the experts spill
            if not ok and NV_OFF_CLASS_LOOKUP12:
                # the card class is switched off (NV_KQP_DEFAULT_ON / NV_KQP_MIN_MIB) and everything else says yes: no KQP, but the 12-token window
                off = decide(cfg, have, args=a, window=window, classes=False, **given)
                if off is not None and off.family == "nvidia":
                    if announce:
                        print(f"[strata] Qwen4-35B-A3B: {LOOKUP_NOTE_OFF.format(flag=LOOKUP_FLAG, value=LOOKUP_VALUE)}", flush=True)
                    return [LOOKUP_FLAG, LOOKUP_VALUE]
        elif kind:
            ok = not kqp_in_force(cfg, a, have)
        else:
            ok = False
        if not ok:
            return []
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {LOOKUP_NOTE.format(flag=LOOKUP_FLAG, value=LOOKUP_VALUE)}", flush=True)
        return [LOOKUP_FLAG, LOOKUP_VALUE]
    except Exception:                                    # noqa: BLE001 - nothing can be read: nothing changes
        return []


# ---- the engine's own draft rule (STRATA_SPEC_COST) for a single chat, when every expert is on the card ----
#: From 0.1.99 on the engine can weigh every further draft against what a longer window costs; its table (engine/src/core/nv_defaults.cpp) has that rule on for RTX 50 cards, but it leaves
#: it out as soon as --spec-min-p is on the command line, and the Control always passes 0.5 (qwen4_family.gguf_spec_args).  With every expert on the card the rule is better, with experts
#: in RAM it is not: a step takes now this long, now that, and the rule gives up drafts that pay (RTX 5070: 1.9 instead of 2.6 tokens a step).  Only the engine knows which case it is,
#: after it has sized its expert cache.  So the 0.5 stays on the command line, and STRATA_SPEC_FIT says that nobody chose it: an engine that knows the name lets the rule decide if every
#: expert fits, with windows of up to 6 tokens (5 drafts), and any other engine ignores it.  Measured on an RTX 5090: code +3 %, prose +5 %, same texts.
SPEC_RULE_FROM = (0, 1, 99)
SPEC_RULE_ENV = "STRATA_SPEC_COST"
#: card class -> the switch that turns the engine's whole table for it off (=0).  One line per class that was measured.
SPEC_RULE_ARCHS = {"sm_120": "STRATA_SM120_PERF"}
SPEC_MIN_P_FLAG = "--spec-min-p"
SPEC_FIT_ENV = "STRATA_SPEC_FIT"
SPEC_FIT_VALUE = "6"


def _chosen(cfg: dict, flag: str) -> bool:
    """The person set `flag` themselves (user_args, or a value of "args" changed by hand), whatever the value is."""
    from strata_control import user_args
    return any(user_args.flag_of(g) == flag for g in user_args.groups(user_args.capture(cfg)))


def _calibrated(cfg: dict, flag: str) -> bool:
    """A calibration of this computer wrote a value for `flag` into the config."""
    cal = cfg.get("calibrated")
    settings = cal.get("settings") if isinstance(cal, dict) else None
    if isinstance(settings, dict):
        return settings.get(flag) is not None
    return isinstance(settings, (list, tuple)) and flag in [str(x) for x in settings]


def _off(value) -> bool:
    return str(value or "").strip().startswith("0")


def engine_has_spec_rule(cfg: dict) -> bool:
    """The engine package of this start is new enough to run its cost rule by default (SPEC_RULE_FROM).  False when its version cannot be read."""
    try:
        return tuple(int(x) for x in str(package_field(cfg.get("exe"), cfg, "version")).split(".")[:3]) >= SPEC_RULE_FROM
    except ValueError:
        return False


def spec_rule(cfg: dict | None, args=None, env: dict | None = None, *, cards=_READ) -> dict | None:
    """The one NVIDIA card ({"arch", "mib", "name"}) of a single-chat GGUF start on which the engine's own table turns the cost rule on and for which nobody chose a threshold
    (user args, a calibration, the config's qwen4_mtp_min_p); None: the start stays as it was.  Not for several chats (their drafts still need the threshold), several cards, a
    layer split, DFlash2, a .strata tier, an engine before 0.1.99 or without a readable version, STRATA_DEFAULTS=026, the card's table switched off, or a STRATA_SPEC_COST that is
    set already (the person's, any value, or the 1 setup writes for GSQ-RCO-IQ2_S / -IQ3_S, measured together with the 0.5): there nothing changes.  Never raises."""
    try:
        cfg = cfg or {}
        a = [str(x) for x in (args if args is not None else cfg.get("args") or [])]
        from serve import qwen4_kind
        from strata_control import qwen4_family
        if not qwen4_kind.is_qwen4(cfg) or str(cfg.get("backend") or "cuda").strip().lower() != "cuda" or tier_kind(cfg, a) != "gguf":
            return None
        if requested_parallel(cfg, a) > 1 or len(_named_cards(cfg)) > 1 or cfg.get("layer_split") or "--layer-split" in a or "--peer-device" in a:
            return None
        if _flag_value(a, "--draft") == "dflash2" or str(cfg.get("drafting") or "").strip().lower() == "dflash2":
            return None
        if cfg.get(qwen4_family.MTP_MIN_P_CONFIG_KEY) is not None or _calibrated(cfg, SPEC_MIN_P_FLAG) or _chosen(cfg, SPEC_MIN_P_FLAG):
            return None
        have = effective_env(cfg, env)
        if SPEC_RULE_ENV in have or str(have.get("STRATA_DEFAULTS") or "").strip() in ("026", "0.2.6", "v0.2.6"):
            return None
        if not engine_has_spec_rule(cfg):
            return None
        card = _cuda_card(cfg, None if cards is _READ else cards)
        table = SPEC_RULE_ARCHS.get(str((card or {}).get("arch") or ""))
        return card if table and not _off(have.get(table)) else None
    except Exception:                                    # noqa: BLE001 - nothing can be read: nothing changes
        return None


def with_spec_fit_env(cfg: dict | None, args, env: dict, **given) -> dict:
    """env with STRATA_SPEC_FIT=6 (the engine's cost rule and up to 5 drafts when every expert is on the card: the engine checks that) for a start for which nobody chose a threshold
    (spec_rule), unless somebody chose the depth: --spec in the user args or a calibration, a qwen4_mtp_spec that is not setup's own number for this card, or a STRATA_SPEC_FIT of the person's."""
    card = spec_rule(cfg, args, env, **given)
    if card is None or SPEC_FIT_ENV in env:
        return env
    try:
        from strata_control import qwen4_family, qwen4_fit
        own = (cfg or {}).get(qwen4_family.MTP_SPEC_CONFIG_KEY)
        if _chosen(cfg, "--spec") or _calibrated(cfg, "--spec") or (own is not None and own != qwen4_fit.mtp_spec_k(card.get("name"))):
            return env
    except Exception:                                    # noqa: BLE001 - cannot say: nothing changes
        return env
    env[SPEC_FIT_ENV] = SPEC_FIT_VALUE
    return env


def capped_batch(cfg: dict, args, n: int, *, env: dict | None = None, **given) -> tuple[int, int, str]:
    """(cap, batch, line) for "parallel" n on a start the Control's own KQP default is in force for: cap = the most requests together (slot_cap), batch = what --batch gets, line = the one
    sentence that says it is fewer than asked ("" when n fits).  (0, n, "") when the default is not in force (the person's switch, no switch, another card): the caller keeps its own rule."""
    dec = decide(cfg, env, args=args, **given)
    if dec is None:
        return 0, n, ""
    if n > dec.slot_cap:
        return dec.slot_cap, dec.slot_cap, f"[strata] {CAP_NOTE.format(n=n, gb=dec.vram_mib / 1024.0, cap=dec.slot_cap)}"
    return dec.slot_cap, n, ""
