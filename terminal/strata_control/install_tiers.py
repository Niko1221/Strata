"""Install tiers: `setup --install-tier exact|balanced|max` and `setup --tune none|small|large`.

One data file (terminal/data/install-tiers.json) lists, per engine (Qwen4 q4_lite, Qwen3.6, Flash-Next IQ2_XS, Inkling-2-Mini), per GPU
architecture (gfx1100 today: the measured box), what each tier switches on: env switches, engine options, build options, tuning-table files,
with the evidence and a status (measured / provisional / pending-gate).  Updating the membership after a gate is a change of that file only.

* exact    = OUR exact: upstream v0.2.27 defaults plus our speed-ups that do not change the answers.  Upstream's defaults are the REFERENCE
             of every number, never a tier.
* balanced = exact + the lossy members whose measured cost is small (mean KL <= kl_balanced_max, task gate not REJECT).
* max      = every conflict-free member that is faster, larger KL allowed, no untested switch.

Rules this module keeps:
* the default is `exact` and on any GPU / engine / backend the data does not list, every tier writes NOTHING (today's behaviour);
* a tier never overrides an explicit setting of the person: a variable already in the process environment or in the run config's "env",
  or an engine option the person gave (cfg "user_args"), always wins and is reported as kept;
* a member the binary does not contain (a build option the engine was built without, a table file that does not ship) is skipped with a line;
* precedence of the tier NAME: `--install-tier` > STRATA_INSTALL_TIER (setup run) > the run config's remembered tier > exact; at a server start
  STRATA_INSTALL_TIER overrides the config's tier for the env members (engine options are fixed by the setup run).

The functions are pure (data in, plan out) so that they are host-testable: tests/terminal/test_install_tiers.py.
"""
from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

TIERS = ("exact", "balanced", "max")
DEFAULT_TIER = "exact"
TUNES = ("none", "small", "large")
TIER_VAR = "STRATA_INSTALL_TIER"
BUILD_OPTS_VAR = "STRATA_TIER_BUILD_OPTS"      # "STRATA_MMQ,..." the build options the binary has, when BUILD.json does not say
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "install-tiers.json"
OFF = ("", "0", "off", "no", "false", "none")

#: every user-facing string, in one place (translation / polish later)
S = {
    "tier_exact": "Exact: same answers as upstream Strata, with our exact speed-ups",
    "tier_balanced": "Balanced: exact plus a few small, measured quality differences for more speed",
    "tier_max": "Max: everything that is faster; larger quality cost, measured below",
    "stock_row": "Stock Strata (upstream v0.2.27 defaults)",
    "not_measured": "optimised for AMD RDNA 3; nothing measured on {gpu}: only Exact is offered (it changes nothing here)",
    "lossy": "LOSSY: text differs from the default in some prompts ({kl}){text}",
    "startup": "tier: {tier} ({scope}): {n} switches applied: {names}; lossy members: {lossy}{kl}",
    "startup_exact": "tier: exact (ours): {n} speed-ups{prof}, answers match upstream within noise",
    "startup_none": "tier: {tier}: nothing applies to this GPU / model ({why}); the defaults are used",
    "kept_explicit": "{name} was set explicitly and is kept (the tier does not override it)",
    "skip_build": "{name} skipped: the binary was not built with {opt}",
    "skip_file": "{name} skipped: the table file {path} is not shipped with this install",
    "skip_args": "{name} skipped: not changed at a server start (run setup again with --install-tier to change engine options)",
    "q_model": "Which model?",
    "q_tier": "Which install tier?",
    "q_tune": "Tune-up for this PC?",
    "q_confirm": "Apply this plan?",
    "tune_none": "none: no measurement",
    "tune_small": "small (a few minutes): this PC's own hipBLASLt table where a tuner is shipped (AMD), the cheap per-system picks that already exist; exact",
    "tune_small_cuda": "small (seconds): detects VRAM / RAM and picks the existing memory profile and drafting options; there is no GEMM tuner on NVIDIA; exact",
    "tune_large": "large (hours, opt-in, can be resumed): runs the small tune-up, then measures the three tiers on this PC and recommends one",
    "repeat": "to repeat this without questions:",
    "cancelled": "cancelled: nothing was changed",
}


# ------------------------------------------------------------------ data
def load(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or DATA_FILE).read_text(encoding="utf-8-sig"))


def _set(v: Any) -> bool:
    return str(v).strip().lower() not in OFF


def norm_arch(arch: Any) -> str:
    return str(arch or "").split(":")[0].strip().lower()


def validate(data: dict) -> list[str]:
    """Problems of the data file: a tier with a conflicting pair, an unmet requirement, an unknown tier, a gain without a reference value.
    An empty list is a valid file."""
    bad: list[str] = []
    conflicts = data.get("conflicts") or []
    requires = data.get("requires") or []
    for ek, e in (data.get("engines") or {}).items():
        ref = ((e.get("reference") or {}).get("tok_s")) or {}
        for t in TIERS:
            if t not in (e.get("tiers") or {}):
                bad.append(f"{ek}: tier {t} is missing")
        for t, v in (e.get("tiers") or {}).items():
            if t not in TIERS:
                bad.append(f"{ek}: unknown tier {t}")
                continue
            env = {k: str(x) for k, x in (v.get("env") or {}).items()}
            bad += conflict_pairs(env, conflicts, f"{ek}/{t}", v.get("args") or [])
            if v.get("profile") and v["profile"] in (e.get("dropped_members") or []):
                bad.append(f"{ek}/{t}: profile {v['profile']} is a dropped member and must never be offered")
            for dm in e.get("dropped_members") or []:
                if dm in env or dm in (v.get("args") or []):
                    bad.append(f"{ek}/{t}: {dm} is a dropped member")
            for r in requires:
                m = r["member"]
                if m in env and _set(env[m]):
                    if r.get("needs_env") and not _set(env.get(r["needs_env"], "")):
                        bad.append(f"{ek}/{t}: {m} needs {r['needs_env']}")
                    if r.get("needs_build") and r["needs_build"] not in (v.get("build") or []):
                        bad.append(f"{ek}/{t}: {m} needs the build option {r['needs_build']}")
            for metric in (v.get("gains_pct") or {}):
                if metric not in ref:
                    bad.append(f"{ek}/{t}: gain {metric} has no reference value (add it to reference.tok_s, null = n/m)")
            if t != "exact" and not v.get("lossy") and v.get("env") != e["tiers"]["exact"].get("env"):
                bad.append(f"{ek}/{t}: members beyond exact but lossy is false")
            for n, c in (v.get("member_class") or {}).items():
                if t == "exact" and c != "exact":
                    bad.append(f"{ek}/exact: member {n} is class {c}, the exact tier takes class exact only")
    return bad


#: names whose mere presence means "on", whatever the value: STRATA_VERIFY_ECAP=0 is the strongest cap (cap 0), not "off"
PRESENT_MEANS_ON = frozenset({"STRATA_VERIFY_ECAP"})


def conflict_pairs(env: dict[str, str], conflicts: Iterable[dict], where: str = "", args: Iterable[str] = ()) -> list[str]:
    out = []
    names = {str(a) for a in args if str(a).startswith("--")}

    def on(n: str) -> bool:
        return (n in env and (str(env[n]).strip() != "" if n in PRESENT_MEANS_ON else _set(env[n]))) or n in names
    for c in conflicts:
        a_on, b_on = on(c["a"]), on(c["b"])
        if a_on and b_on:
            out.append(f"{where}: {c['a']} x {c['b']} conflict: {c.get('why', '')}")
    return out


def match_engine(data: dict, model_name: str | None) -> tuple[str, dict] | None:
    name = str(model_name or "").lower()
    for k, e in (data.get("engines") or {}).items():
        m = e.get("model_match") or {}
        if m.get("prefix") and name.startswith(m["prefix"]) and all(c in name for c in m.get("contains", [])):
            return k, e
    return None


def applicable(engine: dict, arch: Any, backend: str, multi: bool = False) -> tuple[bool, str]:
    if multi:
        return False, "several GPUs share this model (measured on one card)"
    if backend not in (engine.get("backends") or []):
        return False, f"measured on {'/'.join(engine.get('backends') or [])} only, this install is {backend or 'another backend'}"
    if norm_arch(arch) not in (engine.get("arches") or []):
        return False, f"measured on {'/'.join(engine.get('arches') or [])} only, this GPU is {norm_arch(arch) or 'unknown'}"
    return True, ""


# ------------------------------------------------------------------ resolution
@dataclass
class Resolution:
    tier: str
    engine: str | None = None
    arch: str = ""
    applies: bool = False
    why_not: str = ""
    env: dict[str, str] = field(default_factory=dict)
    args: list[str] = field(default_factory=list)
    build: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    lossy: list[str] = field(default_factory=list)
    status: str = ""
    kl: float | None = None
    kl_note: str = ""
    text_note: str = ""
    summary: str = ""
    evidence: list[dict] = field(default_factory=list)
    gains_pct: dict[str, float] = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    gains_note: str = ""
    thin_note: str = ""
    offer_notes: list[str] = field(default_factory=list)
    build_missing: list[str] = field(default_factory=list)
    cfg_keys: dict[str, str] = field(default_factory=dict)
    profile: str | None = None
    quality_evidence: str = ""
    gates_stand_in: bool = False
    alternatives: list[str] = field(default_factory=list)

    def n_switches(self) -> int:
        return len(self.env) + len([a for a in self.args if a.startswith("--")])

    def block(self) -> dict:
        """What setup writes into the run config ("install_tier")."""
        return {"tier": self.tier, "engine": self.engine, "arch": self.arch, "env": dict(self.env), "args": list(self.args),
                "lossy": list(self.lossy), "status": self.status, "skipped": list(self.skipped),
                "cfg_keys": dict(self.cfg_keys), "profile": self.profile}

    def startup_line(self) -> str:
        if not self.applies:
            return S["startup_none"].format(tier=self.tier, why=self.why_not or "no data")
        if self.tier == "exact" and not self.lossy:
            return S["startup_exact"].format(n=self.n_switches() + len(self.cfg_keys), prof=(f" + profile {self.profile}" if self.profile else ""))
        kl = f" (measured KL {self.kl:g} against the default)" if self.kl is not None else " (no KL tool for this engine yet)"
        return S["startup"].format(tier=self.tier, scope=f"{self.arch}, {self.engine}", n=self.n_switches(),
                                   names=", ".join([*self.env, *[a for a in self.args if a.startswith('--')]]) or "none",
                                   lossy=", ".join(self.lossy) or "none", kl=kl if self.lossy else "")

    def lossy_notice(self) -> str:
        if not self.lossy:
            return ""
        kl = f"measured mean KL {self.kl:g} against the default" if self.kl is not None else "no KL number yet"
        return S["lossy"].format(kl=kl, text=(f": {self.text_note}" if self.text_note else "")) + f" (status: {self.status})"


def build_features(environ: dict | None = None, build_json: dict | None = None) -> set[str]:
    """The build options the binary has: `STRATA_TIER_BUILD_OPTS` (names, comma separated) and BUILD.json's "cmake_options" / "features" when the
    package says so.  Unknown = empty = a member that needs a build option is skipped (never assumed present)."""
    out: set[str] = set()
    for tok in str((environ if environ is not None else os.environ).get(BUILD_OPTS_VAR, "")).replace(";", ",").split(","):
        if tok.strip():
            out.add(tok.strip().upper().removeprefix("-D").split("=")[0])
    for key in ("cmake_options", "features"):
        v = (build_json or {}).get(key)
        if isinstance(v, dict):
            out |= {str(k).upper() for k, x in v.items() if _set(x)}
        elif isinstance(v, list):
            out |= {str(x).upper().removeprefix("-D").split("=")[0] for x in v}
    return out


def _opt_name(opt: str) -> str:
    return opt.upper().removeprefix("-D").split("=")[0]


def resolve(data: dict, tier: str | None, model_name: str | None, arch: Any, backend: str, *, multi: bool = False,
            features: set[str] | None = None, explicit_env: Iterable[str] = (), explicit_args: Iterable[str] = (),
            roots: Iterable[Path] = (), hipblaslt_version: int | None = None, profiles_available: Iterable[str] | None = None) -> Resolution:
    """The members of `tier` for this install.  Pure: nothing is read except the table files under `roots` (to see that they exist)."""
    tier = (tier or DEFAULT_TIER).lower()
    res = Resolution(tier=tier, arch=norm_arch(arch))
    if tier not in TIERS:
        res.why_not = f"unknown tier {tier!r}"
        return res
    hit = match_engine(data, model_name)
    if hit is None:
        res.why_not = "no tier data for this model"
        return res
    key, eng = hit
    res.engine, res.reference = key, eng.get("reference") or {}
    ok, why = applicable(eng, arch, backend, multi)
    if not ok:
        res.why_not = why
        return res
    res.applies = True
    t = eng["tiers"][tier]
    res.status, res.kl, res.kl_note, res.text_note = t.get("status", ""), t.get("kl"), t.get("kl_note", ""), t.get("text_note", "")
    res.quality_evidence = eng.get("quality_evidence", "") if t.get("kl") is None else ""
    res.gates_stand_in = bool(eng.get("balanced_rule") == "gates-stand-in")
    res.alternatives = list(t.get("alternatives", []))
    res.gains_note = t.get("gains_note", "")
    res.offer_notes = list(t.get("offer_notes", []))
    res.thin_note = eng.get("exact_note", "") if tier == "exact" else ""
    res.summary, res.evidence, res.gains_pct = t.get("summary", ""), t.get("evidence", []), t.get("gains_pct", {})
    feats = {f.upper() for f in (features or set())}
    exp_env, exp_args = set(explicit_env), {a for a in explicit_args}
    lossy = set(t.get("lossy_members") or [])
    needs = {r["member"]: r for r in (data.get("requires") or [])}
    conflicts = data.get("conflicts") or []

    def clash(k: str) -> str | None:
        for c in conflicts:
            other = c["b"] if c["a"] == k else (c["a"] if c["b"] == k else None)
            if other and (other in exp_env or other in exp_args):
                return other
        return None
    for k, v in (t.get("env") or {}).items():
        if k in exp_env:
            res.kept.append(S["kept_explicit"].format(name=k))
            continue
        other = clash(k)
        if other:
            res.skipped.append(f"{k} skipped: it conflicts with {other}, which is set explicitly (or by a profile you chose)")
            continue
        r = needs.get(k)
        if r and r.get("needs_build") and _opt_name(r["needs_build"]) not in feats:
            res.skipped.append(S["skip_build"].format(name=k, opt=r["needs_build"]))
            res.build_missing.append(r["needs_build"])
            continue
        res.env[k] = str(v)
        if k in lossy:
            res.lossy.append(k)
    for opt in t.get("build") or []:
        if _opt_name(opt) in feats:
            res.build.append(opt)
    i, a = 0, [str(x) for x in t.get("args") or []]
    while i < len(a):
        j = i + 1
        while j < len(a) and not a[j].startswith("--"):
            j += 1
        if a[i] in exp_args:
            res.kept.append(S["kept_explicit"].format(name=a[i]))
        else:
            res.args += a[i:j]
        i = j
    for ck, cv in (t.get("cfg_keys") or {}).items():
        res.cfg_keys[ck] = str(cv)
    if t.get("profile"):
        if profiles_available is None:
            try:
                from strata_control import pancake_profile as _pp
                profiles_available = _pp.PROFILES
            except ImportError:
                profiles_available = ()
        if t["profile"] in set(profiles_available) and t["profile"] not in (eng.get("dropped_members") or []):
            res.profile = t["profile"]
            for m in (t.get("profile_members") or {}):      # what the profile writes (it is applied by setup, not here): its lossy members are announced like env ones
                if m in lossy and m not in exp_env and m not in res.lossy:
                    res.lossy.append(m)
        else:
            res.skipped.append(f"profile {t['profile']} skipped: " + str(t.get("profile_pending_note") or "not available in this tree"))
    for f in t.get("files") or []:
        if f["env"] in exp_env:
            res.kept.append(S["kept_explicit"].format(name=f["env"]))
            continue
        want = f.get("needs_hipblaslt")
        if want and hipblaslt_version and int(hipblaslt_version) != int(want):
            res.skipped.append(f"{f['env']} skipped: the table is for hipBLASLt {want}, this install has {hipblaslt_version}")
            continue
        found = next((Path(r) / p for r in roots for p in (f.get("package_path"), f.get("path")) if p and (Path(r) / p).is_file()), None)
        if found is None:
            res.skipped.append(S["skip_file"].format(name=f["env"], path=f.get("path")))
        else:
            res.env[f["env"]] = str(found)
    return res


# ------------------------------------------------------------------ run config + runtime
def apply_to_cfg(cfg: dict, res: Resolution) -> dict:
    """Write the resolution into a run config (in place): the engine options go into "args" (an option already there is replaced, the person's own
    options are never in `res.args`), the env switches into the "install_tier" block that the server applies at a start (so the person's own
    environment and "env" still win).  A config of the exact tier on an unlisted GPU gets no block at all (byte for byte as before)."""
    old = cfg.pop("install_tier", None)
    if isinstance(old, dict):                          # what an earlier tier wrote into the config itself goes first (only at the value it wrote)
        for k, v in (old.get("cfg_keys") or {}).items():
            if str(cfg.get(k)) == str(v):
                cfg.pop(k, None)
    if not res.applies or not (res.env or res.args or res.lossy or res.cfg_keys or res.profile):
        return cfg
    for k, v in list(res.cfg_keys.items()):
        if k in cfg:
            res.kept.append(S["kept_explicit"].format(name=k))
            del res.cfg_keys[k]
        else:
            cfg[k] = v
    args = [str(x) for x in cfg.get("args") or []]
    i, add = 0, res.args
    groups: list[list[str]] = []
    for a in add:
        if a.startswith("--") or not groups:
            groups.append([a])
        else:
            groups[-1].append(a)
    for g in groups:
        k = next((n for n, x in enumerate(args) if x == g[0]), None)
        if k is not None:
            e = k + 1
            while e < len(args) and not args[e].startswith("--"):
                e += 1
            args[k:e] = g
        else:
            args += g
    if isinstance(cfg.get("args"), list):
        cfg["args"][:] = args
    else:
        cfg["args"] = args
    cfg["install_tier"] = res.block()
    return cfg


def user_arg_names(cfg: dict) -> set[str]:
    ua = cfg.get("user_args") or []
    return {str(x) for x in ua if str(x).startswith("--")} if isinstance(ua, list) else set()


def runtime_env(cfg: dict, env: dict, environ: dict | None = None, data: dict | None = None, say: Callable[[str], None] | None = None) -> dict:
    """Server start: add the config's tier env members to the engine environment `env` (in place).  A name already in the process environment
    or in the config's own "env" is never touched.  STRATA_INSTALL_TIER in the environment overrides the config's tier for the env members."""
    environ = os.environ if environ is None else environ
    blk = cfg.get("install_tier") if isinstance(cfg.get("install_tier"), dict) else None
    want = str(environ.get(TIER_VAR, "")).strip().lower()
    own = {str(k) for k in (cfg.get("env") or {})}
    members: dict[str, str] = dict((blk or {}).get("env") or {})
    line = None
    if want in TIERS and (blk is None or want != blk.get("tier")):
        try:
            d = data or load()
        except (OSError, ValueError):
            d = None
        if d is not None and blk is not None:
            res = resolve(d, want, cfg.get("model_name"), blk.get("arch"), "hip", explicit_env=set(environ) | own,
                          features=build_features(environ), roots=())
            members = dict(res.env)
            line = res.startup_line() + "  (STRATA_INSTALL_TIER; engine options stay as setup wrote them)"
        elif d is not None:
            line = f"{TIER_VAR}={want}: this config has no tier data (setup was not run with a tier on a measured GPU): nothing applied"
            members = {}
    elif blk is not None:
        line = _block_line(blk)
    for k, v in members.items():
        if k in environ or k in own:
            continue
        env[k] = str(v)
    if line and say:
        say(line)
    return env


def _block_line(blk: dict) -> str:
    r = Resolution(tier=blk.get("tier", "exact"), engine=blk.get("engine"), arch=blk.get("arch", ""), applies=True,
                   env=dict(blk.get("env") or {}), args=list(blk.get("args") or []), lossy=list(blk.get("lossy") or []), status=blk.get("status", ""))
    notice = r.lossy_notice()
    return r.startup_line() + (chr(10) + notice if notice else "")


# ------------------------------------------------------------------ plan (also --plan-json) and the wizard
def tok_s(ref: dict, metric: str, pct: float | None) -> str:
    """'stock -> tier' for one metric, 'n/m' when no measured reference value exists."""
    base = (ref.get("tok_s") or {}).get(metric)
    if pct is None:
        return "n/m"
    if base is None:
        return f"{pct:+.1f}% (vs {ref['gains_vs']})" if ref.get("gains_vs") else f"{pct:+.1f}% (stock speed n/m)"
    return f"{base:g} -> {base * (1 + pct / 100):.1f} tok/s ({pct:+.1f}%)"


def not_measured(gpu: str = "") -> str:
    return S["not_measured"].format(gpu=gpu or "this GPU")


def hardware_lines(data: dict) -> list[str]:
    """The 'Optimised for AMD RDNA 3' explanation (data["hardware"]), for the wizard and the README."""
    h = data.get("hardware") or {}
    return [h.get("headline", ""), *h.get("why", []), h.get("other_gpus", ""), h.get("get_tiers_for_your_gpu", "")]


def tier_card(data: dict, res: Resolution, gpu: str = "") -> list[str]:
    head = S["tier_" + res.tier]
    lines = [head + (f"  [{res.status}]" if res.status else "")]
    if not res.applies:
        lines.append("  " + not_measured(gpu or res.arch))
        return lines
    lines.append("  " + (res.summary or "defaults"))
    if res.gains_pct:
        for m, p in res.gains_pct.items():
            lines.append(f"  {m}: {tok_s(res.reference, m, p)}")
    else:
        lines.append("  speed: n/m (no measured gain for the tier as a whole)")
    if res.quality_evidence:
        lines.append("  quality evidence: " + res.quality_evidence)
    for a in res.alternatives:
        lines.append("  alternative (does not add): " + a)
    if res.gains_note:
        lines.append("  (" + res.gains_note + ")")
    if res.thin_note:
        lines.append("  " + res.thin_note)
    lines += ["  " + n for n in res.offer_notes]
    if res.lossy:
        lines.append("  " + res.lossy_notice())
    lines += ["  skipped: " + s for s in res.skipped] + ["  kept: " + s for s in res.kept]
    return lines


def machine_dict(*, gpu_name: str = "", arch: Any = "", vram_gb: float = 0.0, ram_gb: float = 0.0, disk_gb: float = 0.0, os_name: str = "",
                 backend: str = "", runtime: str = "", multi: bool = False) -> dict:
    return {"gpu": gpu_name, "arch": norm_arch(arch), "vram_gb": round(float(vram_gb or 0), 1), "ram_gb": round(float(ram_gb or 0), 1),
            "disk_gb": round(float(disk_gb or 0), 1), "os": os_name, "backend": backend, "runtime": runtime, "multi": bool(multi)}


def make_plan(data: dict, machine: dict, model_name: str | None, tier: str, tune: str = "none", *, features: set[str] | None = None,
              explicit_env: Iterable[str] = (), explicit_args: Iterable[str] = (), roots: Iterable[Path] = (),
              hipblaslt_version: int | None = None, repeat_prefix: str = "python setup.py") -> dict:
    """A JSON-able plan (`--plan-json`): the machine, the resolved tier, the tune choice and the command that repeats it."""
    res = resolve(data, tier, model_name, machine.get("arch"), machine.get("backend", ""), multi=machine.get("multi", False),
                  features=features, explicit_env=explicit_env, explicit_args=explicit_args, roots=roots, hipblaslt_version=hipblaslt_version)
    cmd = f"{repeat_prefix} --install-tier {res.tier} --tune {tune} --yes"
    if model_name:
        cmd += f" --model {shlex.quote(str(model_name))}"
    return {"machine": machine, "model": model_name, "tier": res.tier, "tune": tune, "applies": res.applies, "why_not": res.why_not,
            "engine": res.engine, "reference": res.reference, "env": res.env, "args": res.args, "build": res.build,
            "skipped": res.skipped, "kept": res.kept, "build_missing": sorted(set(res.build_missing)), "lossy": res.lossy, "status": res.status, "kl": res.kl,
            "gains_pct": res.gains_pct, "startup_line": res.startup_line(), "lossy_notice": res.lossy_notice(),
            "card": tier_card(data, res, machine.get("gpu", "")), "repeat": cmd, "tune_text": S["tune_" + tune] if tune != "small" or machine.get("backend") == "hip" else S["tune_small_cuda"]}


def offered_tiers(data: dict, machine: dict, model_name: str | None) -> list[str]:
    """Tiers the wizard offers: all three where the data covers this GPU and model, else only exact."""
    hit = match_engine(data, model_name)
    if hit is None or not applicable(hit[1], machine.get("arch"), machine.get("backend", ""), machine.get("multi", False))[0]:
        return ["exact"]
    return list(TIERS)


def _ask(inp: Callable[[], str], out: Callable[[str], None], question: str, choices: list[str], default: str) -> str:
    for _ in range(5):
        out(f"{question} [{'/'.join(choices)}] (Enter = {default}) ")
        try:
            ans = (inp() or "").strip().lower()
        except EOFError:
            return default
        if not ans:
            return default
        if ans in choices:
            return ans
        if ans.isdigit() and 1 <= int(ans) <= len(choices):
            return choices[int(ans) - 1]
        out(f"  please answer one of: {', '.join(choices)}")
    return default


def wizard(data: dict, machine: dict, inp: Callable[[], str], out: Callable[[str], None], *, model_name: str | None = None,
           models: list[str] | None = None, tier: str | None = None, tune: str | None = None, yes: bool = False,
           features: set[str] | None = None, explicit_env: Iterable[str] = (), explicit_args: Iterable[str] = (),
           roots: Iterable[Path] = (), hipblaslt_version: int | None = None) -> dict | None:
    """The question flow, pure: answers (from `inp`) -> plan.  Returns None when the person declines (nothing changed).  Values given
    (`tier`, `tune`, `model_name`) are not asked; `yes` takes every default."""
    out("This PC: " + ", ".join(f"{k} {v}" for k, v in machine.items() if v not in ("", 0, 0.0, False)))
    ask = (lambda q, c, d: d) if yes else (lambda q, c, d: _ask(inp, out, q, c, d))
    if tier is None and not yes:
        for line in hardware_lines(data)[:1]:
            out(line)
    if model_name is None and models:
        model_name = ask(S["q_model"], models, models[0])
    offered = offered_tiers(data, machine, model_name)
    if tier is None:
        for t in TIERS:
            r = resolve(data, t, model_name, machine.get("arch"), machine.get("backend", ""), multi=machine.get("multi", False), features=features)
            if t not in offered:
                out(S["tier_" + t] + "\n  " + S["not_measured"])
            else:
                for line in tier_card(data, r):
                    out(line)
        tier = ask(S["q_tier"], offered, DEFAULT_TIER)
    if tier not in offered:
        out(f"  {tier}: {not_measured(machine.get('gpu') or machine.get('arch', ''))}; using exact")
        tier = "exact"
    if tune is None:
        for t in TUNES:
            out("  " + (S["tune_small_cuda"] if t == "small" and machine.get("backend") != "hip" else S["tune_" + t]))
        tune = ask(S["q_tune"], list(TUNES), "none")
    plan = make_plan(data, machine, model_name, tier, tune, features=features, explicit_env=explicit_env, explicit_args=explicit_args,
                     roots=roots, hipblaslt_version=hipblaslt_version)
    out("Plan:")
    for line in plan["card"]:
        out("  " + line)
    if plan["build_missing"]:
        out(f"  needs a build with {', '.join(plan['build_missing'])} (HIP): this install's engine lacks it, so that member is skipped until the engine is built with it")
        if ask(f"Build the engine with {plan['build_missing'][0]} (setup --build; takes a while)?", ["yes", "no"], "no") == "yes":
            plan["build_requested"] = list(plan["build_missing"])
            plan["repeat"] += " --build"
            out("  noted: run the repeat command below; the build options are NOT passed on by setup yet (design), so the member stays skipped until they are")
    out(f"  env: {plan['env'] or 'none'}   options: {' '.join(plan['args']) or 'none'}   build: {plan['build'] or 'none'}")
    out(f"  tune-up: {plan['tune_text']}")
    out(S["repeat"] + " " + plan["repeat"])
    if ask(S["q_confirm"], ["yes", "no"], "yes") != "yes":
        out(S["cancelled"])
        return None
    return plan


# ------------------------------------------------------------------ tune-ups
@dataclass
class TuneStep:
    name: str
    command: list[str] | None
    output: str | None
    skipped: str = ""


def small_tune_plan(machine: dict, *, tuner: Path | None, shapes_file: Path | None, out_dir: Path, hipblaslt_version: int | None) -> list[TuneStep]:
    """The small tune-up: what exists and is exact.  HIP: this GPU's hipBLASLt table with the repo's tuner (tune_hipblaslt, docs/AMD_HIP.md);
    a table only picks a GEMM algorithm, it never changes what is computed.  Others: the existing per-system picks (VRAM / RAM -> memory
    profile, MTP, hybrid rows) which setup already makes: reported, nothing new written.  A step whose input is missing is SKIPPED with the
    reason, never faked."""
    steps: list[TuneStep] = []
    if machine.get("backend") == "hip":
        arch, ver = norm_arch(machine.get("arch")), hipblaslt_version
        if tuner is None or not Path(tuner).is_file():
            steps.append(TuneStep("hipblaslt table", None, None, "the tuner (tune_hipblaslt) is not shipped with this install"))
        elif shapes_file is None or not Path(shapes_file).is_file():
            steps.append(TuneStep("hipblaslt table", None, None, "no shape census file (shapes-canon.json) for this model: not shipped"))
        elif not ver:
            steps.append(TuneStep("hipblaslt table", None, None, "the hipBLASLt version of this install is unknown"))
        else:
            out = str(Path(out_dir) / f"{arch}-hipblaslt-{ver}-user.txt")
            steps.append(TuneStep("hipblaslt table", [str(tuner), "--shapes-file", str(shapes_file), "--tokens", "4096,8192", "--workspace-mib", "32",
                                                     "--tuning-out", out], out))
    steps.append(TuneStep("per-system picks", None, None, "already made by setup (MTP / draft length, hybrid rows, resident experts, prefill chunk): reported, nothing new"))
    return steps


METRICS_LARGE = ("decode_short", "prefill_32k", "prefill_64k")


def recommend(measured: dict[str, dict], *, allow_lossy: bool = False, gates_stand_in: bool = False, kl_max: float = 0.0025, min_decode_pct: float = 5.0,
              min_prefill_pct: float = 2.0) -> tuple[str, list[str]]:
    """The tier for THIS machine from measured numbers (pure).  `measured[tier]` = {"decode_gain_pct", "prefill_gain_pct", "kl", "task_gate"}
    (gains against the stock default measured on this PC; None = not measured).  Rules (owner): exact is always
    allowed; balanced needs kl <= kl_max (a missing KL is NOT enough) and decode >= 5% or prefill >= 2%, and a task gate that is not REJECT;
    max only when the person explicitly allows lossy, with the same speed floor.  The highest allowed tier wins; reasons are returned."""
    why: list[str] = []

    def fast(m: dict) -> bool:
        d, p = m.get("decode_gain_pct"), m.get("prefill_gain_pct")
        return (d is not None and d >= min_decode_pct) or (p is not None and p >= min_prefill_pct)
    best = "exact"
    b = measured.get("balanced")
    if b is None:
        why.append("balanced: not measured")
    elif b.get("kl") is None and not (gates_stand_in and b.get("gates_pass") and fast(b)):
        why.append("balanced: no KL number, not recommended")
    elif b.get("kl") is not None and b["kl"] > kl_max:
        why.append(f"balanced: KL {b['kl']:g} > {kl_max:g}")
    elif str(b.get("task_gate", "")).upper() == "REJECT":
        why.append("balanced: task gate REJECT")
    elif not fast(b):
        why.append("balanced: gain below the floor (5% decode or 2% prefill)")
    else:
        best = "balanced"
        why.append("balanced: KL and gain within the rules" if b.get("kl") is not None else "balanced: passing gates stand in for the KL (no KL tool for this engine), gain within the rules")
    m = measured.get("max")
    if m is None:
        why.append("max: not measured")
    elif not allow_lossy:
        why.append("max: lossy not allowed by the person")
    elif str(m.get("task_gate", "")).upper() == "REJECT":
        why.append("max: task gate REJECT")
    elif not fast(m):
        why.append("max: gain below the floor")
    else:
        gb, gm = (measured.get(best) or {}), m
        if best == "exact" or (gm.get("decode_gain_pct") or 0) + (gm.get("prefill_gain_pct") or 0) > (gb.get("decode_gain_pct") or 0) + (gb.get("prefill_gain_pct") or 0):
            best = "max"
            why.append("max: explicitly allowed and faster")
        else:
            why.append("max: not faster than the tier already chosen")
    return best, why


class GpuBusy(RuntimeError):
    pass


class NotShipped(RuntimeError):
    pass


def large_tune(data: dict, machine: dict, model_name: str | None, *, state_path: Path, measure: Callable[[str, str], dict] | None,
               gpu_busy: Callable[[], bool], small: Callable[[], list[str]] | None = None, quality: Callable[[str], dict] | None = None,
               allow_lossy: bool = False, repeats: int = 3, workloads: Iterable[str] = METRICS_LARGE, say: Callable[[str], None] = print,
               clock: Callable[[], float] = time.time) -> dict:
    """The large tune-up (orchestration): refuses while another engine uses the GPU, runs the small tune-up, then measures stock and the tiers
    that apply (repeats x workloads each, plus a stock-vs-stock null), writes the state after every step so an interrupted run resumes where
    it stopped, and returns {"recommended", "why", "table", "report"}.  `measure(tier, workload)` -> {"tok_s": float} is the engine harness;
    when it is None the run stops with NotShipped naming what is missing (there is no user-runnable entry point that starts a server per tier and
    reads decode / prefill tok/s yet: strata_cli/bench.py measures a running server and strata_control/tune_engine.py boots one engine, nothing
    combines them for a user).  Nothing here invents a number."""
    if gpu_busy():
        raise GpuBusy("another engine is using the GPU: stop it first (the measurements would be wrong)")
    if measure is None:
        raise NotShipped("the user-runnable measurement entry point is not shipped: needs a managed server start per tier plus the "
                         "strata_cli/bench.py phases (prefill / decode, n=3) reduced to tok/s; the small tune-up and the recommendation "
                         "logic are in place")
    state: dict = {"model": model_name, "done": {}, "started": clock()}
    try:
        old = json.loads(Path(state_path).read_text(encoding="utf-8"))
        if old.get("model") == model_name:
            state = old
            say(f"resuming: {len(state['done'])} measurements already done")
    except (OSError, ValueError):
        pass

    def save() -> None:
        tmp = Path(str(state_path) + ".tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, state_path)
    small_lines = small() if small else []
    plans = {t: resolve(data, t, model_name, machine.get("arch"), machine.get("backend", "")) for t in TIERS}
    tiers = ["stock"] + [t for t in TIERS if plans[t].applies and (t == "exact" or plans[t].env or plans[t].args)]
    for t in [*tiers, "stock-null"]:
        for w in workloads:
            for r in range(repeats):
                k = f"{t}|{w}|{r}"
                if k in state["done"]:
                    continue
                if gpu_busy():
                    raise GpuBusy("another engine started using the GPU")
                v = measure("stock" if t == "stock-null" else t, w)
                state["done"][k] = float(v["tok_s"])
                save()

    def mean(t: str, w: str) -> float | None:
        xs = [state["done"][f"{t}|{w}|{r}"] for r in range(repeats) if f"{t}|{w}|{r}" in state["done"]]
        return sum(xs) / len(xs) if xs else None

    def gain(t: str, ws: list[str]) -> float | None:
        out = []
        for w in ws:
            a, b = mean("stock", w), mean(t, w)
            if a and b:
                out.append((b / a - 1) * 100)
        return max(out) if out else None
    measured: dict[str, dict] = {}
    for t in TIERS:
        if t in tiers:
            q = quality(t) if quality else {}
            measured[t] = {"decode_gain_pct": gain(t, [w for w in workloads if w.startswith("decode")]),
                           "prefill_gain_pct": gain(t, [w for w in workloads if w.startswith("prefill")]),
                           "kl": q.get("kl"), "task_gate": q.get("task_gate"), "gates_pass": q.get("gates_pass")}
    null = [abs((mean("stock-null", w) / mean("stock", w) - 1) * 100) for w in workloads if mean("stock", w) and mean("stock-null", w)]
    hit = match_engine(data, model_name)
    best, why = recommend(measured, allow_lossy=allow_lossy, gates_stand_in=bool(hit and hit[1].get("balanced_rule") == "gates-stand-in"))
    rep = [f"measured on this PC ({machine.get('gpu')}), n={repeats}; stock-vs-stock null {max(null):.1f}%" if null else "no null measured"]
    for t, m in measured.items():
        rep.append(f"{t}: decode {_p(m['decode_gain_pct'])}, prefill {_p(m['prefill_gain_pct'])}, KL {m['kl'] if m['kl'] is not None else 'n/m'}")
    rep += why + small_lines + [f"recommended: {best}"]
    return {"recommended": best, "why": why, "measured": measured, "report": rep}


def _p(x: float | None) -> str:
    return "n/m" if x is None else f"{x:+.1f}%"


# ------------------------------------------------------------------ ingesting the per-pack tier tables (packs.json)
PACK_KEYS = {"iq2_xs": "flashnext-iq2xs", "iq3_s": "flashnext-iq3s", "q2_0": "flashnext-q20"}


def _member(m: Any) -> tuple[str | None, str | None, list[str], bool]:
    """(env name, value, option words, lossy) of one member of a packs.json tier: a string ("STRATA_X=1", "--opt v") or a dict
    ({"env"|"name", "value", "args", "lossy"|"class"})."""
    if isinstance(m, str):
        tok = m.strip()
        if tok.startswith("--"):
            return None, None, tok.split(), False
        k, _, v = tok.partition("=")
        return k.strip(), (v.strip() or "1"), [], False
    if not isinstance(m, dict):
        return None, None, [], False
    lossy = bool(m.get("lossy")) or str(m.get("class", "")).lower().startswith("lossy")
    args = [str(x) for x in m.get("args", [])] if isinstance(m.get("args"), list) else []
    if isinstance(m.get("env"), dict) and m["env"]:
        k, v = next(iter(m["env"].items()))
        return str(k), str(v), args, lossy
    name = m.get("env") or m.get("name") or m.get("switch")
    if name and str(name).startswith("STRATA_"):
        return str(name), str(m.get("value", "1")), args, lossy
    return None, None, args, lossy


def ingest_packs(data: dict, packs: dict) -> dict:
    """Merge the verified per-pack tables ({pack: {name, description, hardware, base, stock, tiers: {exact, balanced, max: {members, metrics,
    together, quality, kl, status, statusNote}}, conflicts, gaps}}) into a copy of the data file's engines.  A pack with no entry of
    PACK_KEYS is ignored; a tier the pack does not list stays as it is; every status word that is not measured / provisional / pending-gate
    becomes provisional (never stronger than the pack says).  The conflicts of the packs are added to the conflict table.  Run
    `validate()` on the result before writing it back."""
    out = json.loads(json.dumps(data))
    for pk, pack in packs.items():
        key = PACK_KEYS.get(str(pk).lower().replace("-", "_")) or PACK_KEYS.get(str(pack.get("name", "")).lower().replace("-", "_").replace(" ", "_"))
        if key is None or key not in out["engines"]:
            continue
        eng = out["engines"][key]
        stock = pack.get("stock") or {}
        eng["reference"] = {**eng.get("reference", {}), "tok_s": {k: (float(v) if isinstance(v, (int, float)) else None) for k, v in stock.items()},
                            "source": "packs.json (data extraction)", "note": str(pack.get("base", ""))}
        eng["hardware_note"] = str(pack.get("hardware", ""))
        eng["description"] = str(pack.get("description", ""))
        eng["gaps"] = pack.get("gaps", [])
        for t, tv in (pack.get("tiers") or {}).items():
            if t not in TIERS:
                continue
            env, args, lossy, cls = {}, [], [], {}
            for m in tv.get("members", []):
                k, v, a, ls = _member(m)
                if k:
                    env[k] = v
                    cls[k] = "lossy" if ls else "exact"
                    if ls:
                        lossy.append(k)
                args += a
            st = str(tv.get("status", "")).lower()
            status = st if st in ("measured", "provisional", "pending-gate") else "provisional"
            met = {k: float(v) for k, v in (tv.get("metrics") or {}).items() if isinstance(v, (int, float))}
            eng["tiers"][t] = {"status": status, "lossy": bool(lossy), "lossy_members": lossy, "env": env, "args": args, "build": [], "files": [],
                               "kl": tv.get("kl") if isinstance(tv.get("kl"), (int, float)) else None, "kl_note": str(tv.get("quality", "")),
                               "text_note": str(tv.get("statusNote", "")),
                               "evidence": [{"switch": "together", "numbers": str(tv.get("together", "")), "ledger": "packs.json"}],
                               "summary": str(tv.get("together", "")) or "see evidence", "gains_pct": met, "gains_note": str(tv.get("statusNote", "")),
                               "member_class": cls}
        prev = None
        for t in TIERS:                                    # a tier the pack does not list repeats the one below it (pending-data), never a stale placeholder
            if t not in (pack.get("tiers") or {}) and prev is not None:
                eng["tiers"][t] = {**json.loads(json.dumps(prev)), "status": "pending-data", "gains_pct": {}, "gains_note": "pending-data: the pack table has no entry for this tier"}
            prev = eng["tiers"][t]
        for c in pack.get("conflicts", []) or []:
            a, b = (c if isinstance(c, (list, tuple)) else (c.get("a"), c.get("b")))[:2] if not isinstance(c, dict) else (c.get("a"), c.get("b"))
            if a and b:
                out["conflicts"].append({"a": str(a), "b": str(b), "why": f"{pk} pack table conflict" + (f": {c.get('why')}" if isinstance(c, dict) and c.get("why") else "")})
    return out
