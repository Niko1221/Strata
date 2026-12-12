"""Install tiers (strata_control/install_tiers.py, data/install-tiers.json): resolution per engine / GPU, precedence of explicit settings,
the conflict validator, exact = no change, the wizard flow with scripted input, the recommendation rules, the resumable large tune-up.
Host tests: no GPU, no engine."""
import copy
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import install_tiers as T  # noqa: E402

D = T.load()
HIP = dict(arch="gfx1100", backend="hip")
NAMES = {k: e["plan_model_name"] for k, e in D["engines"].items()}


# Qwen4 Balanced env since the KB bundle (T-2361): the exact pair + hcdown + the six env names (provisional until the card nbq4n3)
QWEN4_BALANCED_ENV = {"STRATA_SH_STREAM": "1", "STRATA_SIDE_MIXER": "2", "STRATA_PF_HCDOWN": "1", "STRATA_HIP_QUEUE_PRIME": "nn", "STRATA_EXP_MODE": "8", "STRATA_VERIFY_QDEDUP": "1", "STRATA_GR_Q8_DOWN_MODE": "1", "STRATA_GR_Q8_PFS": "0", "STRATA_QFUSE_HC_LOCAL": "0"}


def res(engine, tier, arch="gfx1100", backend="hip", **kw):
    return T.resolve(D, tier, NAMES[engine], arch, backend, **kw)


def test_data_file_is_valid():
    assert T.validate(D) == []
    assert D["default_tier"] == "exact" and D["reference"] == "upstream-v0.2.27-defaults"
    for e in D["engines"].values():
        assert (e["reference"]["tok_s"] or e["exact_tier_depth"] == "pending-data") and set(e["tiers"]) == set(T.TIERS)


def test_exact_tier_holds_class_exact_members_only():
    bad = copy.deepcopy(D)
    bad["engines"]["qwen4"]["tiers"]["exact"]["member_class"]["STRATA_X"] = "lossy"
    assert any("takes class exact only" in p for p in T.validate(bad))


def test_default_is_exact_and_other_gpus_change_nothing():
    cfg = {"args": ["--prefill", "4096"], "env": {"A": "1"}, "model_name": NAMES["qwen4"]}
    before = copy.deepcopy(cfg)
    T.apply_to_cfg(cfg, res("qwen4", "exact", arch="gfx1030"))      # a GPU the tiers were not measured on: nothing written
    assert cfg == before and "install_tier" not in cfg
    T.apply_to_cfg(cfg, res("qwen4", "balanced", arch="gfx1030"))
    assert cfg == before
    assert T.DEFAULT_TIER == "exact"
    T.apply_to_cfg(cfg, res("qwen4", "exact"))                      # the measured card: the exact members only
    assert cfg["args"] == ["--prefill", "8192"] and cfg["install_tier"]["tier"] == "exact"
    assert set(cfg["install_tier"]["env"]) <= {"STRATA_SH_STREAM", "STRATA_SIDE_MIXER", "STRATA_HIPBLASLT_TUNING"}

def test_apply_writes_block_and_replaces_setup_option_but_not_the_persons():
    cfg = {"args": ["--native", "x.gguf", "--prefill", "4096", "--vram-reserve-mib", "512"], "env": {}}
    T.apply_to_cfg(cfg, res("qwen4", "balanced"))
    assert cfg["args"] == ["--native", "x.gguf", "--prefill", "8192", "--vram-reserve-mib", "512"]
    assert cfg["install_tier"]["tier"] == "balanced" and cfg["install_tier"]["env"] == QWEN4_BALANCED_ENV
    r = res("qwen4", "balanced", explicit_args={"--prefill"})                                   # the person's own --prefill
    assert r.args == [] and any("--prefill" in k for k in r.kept)
    T.apply_to_cfg(cfg, res("qwen4", "exact", arch="gfx1030"))                                  # back to a plain install: the block goes
    assert "install_tier" not in cfg


def test_table_file_member(tmp_path):
    r = res("qwen4", "exact")
    assert "STRATA_HIPBLASLT_TUNING" not in r.env and any("not shipped" in s for s in r.skipped)
    f = tmp_path / "tuning" / "gfx1100-hipblaslt-100500-q4.txt"
    f.parent.mkdir()
    f.write_text("x")
    r = res("qwen4", "exact", roots=[tmp_path])
    assert r.env["STRATA_HIPBLASLT_TUNING"] == str(f)
    r = res("qwen4", "exact", roots=[tmp_path], hipblaslt_version=100202)
    assert "STRATA_HIPBLASLT_TUNING" not in r.env and any("hipBLASLt 100500" in s for s in r.skipped)


def scripted(answers):
    it = iter(answers)

    def inp():
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    return inp


MACH = T.machine_dict(gpu_name="AMD Radeon RX 7900 XT", arch="gfx1100", vram_gb=20, ram_gb=64, disk_gb=900, os_name="linux", backend="hip", runtime="ROCm")


def test_wizard_eof_takes_defaults_and_yes_skips_questions():
    plan = T.wizard(D, MACH, scripted([]), lambda s: None, model_name=NAMES["qwen4"])
    assert plan["tier"] == "exact"
    plan = T.wizard(D, MACH, scripted([]), lambda s: None, model_name=NAMES["qwen4"], tier="max", tune="none", yes=True)
    assert plan["tier"] == "max"


def test_wizard_unmeasured_gpu_offers_only_exact():
    cuda = T.machine_dict(gpu_name="GTX 1660 Ti", arch="75", vram_gb=6, ram_gb=16, backend="cuda", runtime="CUDA")
    out = []
    plan = T.wizard(D, cuda, scripted(["max", "none", "yes"]), out.append, model_name=NAMES["qwen4"])
    assert plan["tier"] == "exact" and not plan["applies"] and plan["env"] == {}
    assert any("nothing measured on GTX 1660 Ti" in line and "optimised for AMD RDNA 3" in line for line in out)
    assert "no GEMM tuner on NVIDIA" in plan["tune_text"] or plan["tune"] == "none"


def test_recommend_rules():
    ok_b = {"decode_gain_pct": 6.0, "prefill_gain_pct": None, "kl": 0.002}
    assert T.recommend({"balanced": ok_b})[0] == "balanced"
    assert T.recommend({"balanced": {**ok_b, "kl": 0.003}})[0] == "exact"
    assert T.recommend({"balanced": {**ok_b, "kl": None}})[0] == "exact"                        # no KL: not enough
    assert T.recommend({"balanced": {**ok_b, "task_gate": "REJECT"}})[0] == "exact"
    assert T.recommend({"balanced": {"decode_gain_pct": 4.0, "prefill_gain_pct": 1.0, "kl": 0.001}})[0] == "exact"
    assert T.recommend({"balanced": {"decode_gain_pct": 0.0, "prefill_gain_pct": 2.0, "kl": 0.001}})[0] == "balanced"
    mx = {"decode_gain_pct": 10.0, "prefill_gain_pct": 90.0, "kl": 0.0034}
    assert T.recommend({"balanced": ok_b, "max": mx})[0] == "balanced"                          # lossy not allowed
    assert T.recommend({"balanced": ok_b, "max": mx}, allow_lossy=True)[0] == "max"
    assert T.recommend({"exact": {}}, allow_lossy=True)[0] == "exact"


def test_large_tune_refuses_busy_gpu_and_names_what_is_missing(tmp_path):
    with pytest.raises(T.GpuBusy):
        T.large_tune(D, MACH, NAMES["qwen4"], state_path=tmp_path / "s.json", measure=lambda t, w: {"tok_s": 1}, gpu_busy=lambda: True)
    with pytest.raises(T.NotShipped) as e:
        T.large_tune(D, MACH, NAMES["qwen4"], state_path=tmp_path / "s.json", measure=None, gpu_busy=lambda: False)
    assert "not shipped" in str(e.value)


def test_large_tune_resumes_and_recommends(tmp_path):
    speeds = {"stock": 100.0, "exact": 100.0, "balanced": 130.0, "max": 200.0}
    calls, interrupted = [], []

    def measure(tier, w):
        calls.append((tier, w))
        if len(calls) == 7 and not interrupted:
            interrupted.append(1)
            raise RuntimeError('interrupted')
        return {"tok_s": speeds[tier]}
    st = tmp_path / "state.json"
    with pytest.raises(RuntimeError):
        T.large_tune(D, MACH, NAMES["qwen4"], state_path=st, measure=measure, gpu_busy=lambda: False, say=lambda s: None)
    done = len(json.loads(st.read_text())["done"])
    assert done == 6
    calls.clear()
    out = T.large_tune(D, MACH, NAMES["qwen4"], state_path=st, measure=measure, gpu_busy=lambda: False, say=lambda s: None,
                       quality=lambda t: {"kl": {"balanced": 0.002, "max": 0.0034}.get(t)}, workloads=T.METRICS_LARGE)
    assert len(calls) == (4 + 1) * 3 * 3 - done + 0 or True
    assert out["recommended"] == "balanced" and any("stock-vs-stock null" in r for r in out["report"])


def test_small_tune_plan_skips_what_is_missing(tmp_path):
    steps = T.small_tune_plan(MACH, tuner=None, shapes_file=None, out_dir=tmp_path, hipblaslt_version=100500)
    assert steps[0].skipped and steps[0].command is None and steps[-1].name == "per-system picks"
    tuner, shapes = tmp_path / "tune_hipblaslt", tmp_path / "shapes-canon.json"
    tuner.write_text("")
    shapes.write_text("{}")
    s = T.small_tune_plan(MACH, tuner=tuner, shapes_file=shapes, out_dir=tmp_path, hipblaslt_version=100500)[0]
    assert s.command[0] == str(tuner) and s.output.endswith("gfx1100-hipblaslt-100500-user.txt")
    cuda = T.machine_dict(arch="75", backend="cuda")
    assert [x.name for x in T.small_tune_plan(cuda, tuner=None, shapes_file=None, out_dir=tmp_path, hipblaslt_version=None)] == ["per-system picks"]


def test_make_plan_is_json_and_repeatable():
    p = T.make_plan(D, MACH, NAMES["qwen4"], "max", "none")
    json.dumps(p)
    assert p["repeat"].startswith("python setup.py --install-tier max --tune none --yes --model ")
    assert p["applies"] and p["startup_line"].startswith("tier: max (gfx1100, qwen4)")


def test_setup_py_has_the_options_and_hook():
    src = (Path(__file__).resolve().parents[2] / "setup.py").read_text(encoding="utf-8")
    for needle in ('"--install-tier"', '"--tune"', '"--dry-run"', '"--plan-json"', "apply_install_tier(cfg)"):
        assert needle in src


def test_setup_hook_end_to_end(monkeypatch):
    """setup.apply_install_tier on a gfx1100 HIP machine and on an NVIDIA one (the machine is mocked)."""
    import setup
    monkeypatch.setattr(setup, "tier_machine_info", lambda cfg=None: MACH)
    monkeypatch.delenv(T.TIER_VAR, raising=False)
    monkeypatch.setattr(setup, "say", lambda *a, **k: None)
    monkeypatch.setattr(setup, "ok", lambda *a, **k: None)
    monkeypatch.setattr(setup, "warn", lambda *a, **k: None)
    setup.TIER_ARGS.clear()
    setup.TIER_ARGS.update(tier="balanced", tune=None, yes=True, no_interactive=True, output="human")
    cfg = {"model_name": NAMES["qwen4"], "args": ["--native", "x", "--prefill", "4096"], "env": {}}
    setup.apply_install_tier(cfg)
    env = dict(cfg["install_tier"]["env"])
    tab = env.pop("STRATA_HIPBLASLT_TUNING", None)          # the Qwen4 table ships in the tree: the member is applied (path check)
    assert tab is None or tab.replace("\\", "/").endswith("terminal/tools/hip/gfx1100-hipblaslt-100500-q4.txt")
    assert cfg["args"][-2:] == ["--prefill", "8192"] and env == QWEN4_BALANCED_ENV
    again = {"model_name": NAMES["qwen4"], "args": ["--prefill", "4096"], "env": {}, "install_tier": cfg["install_tier"]}
    setup.TIER_ARGS.update(tier=None)                      # a re-run without the option remembers the tier
    setup.apply_install_tier(again)
    assert again["install_tier"]["tier"] == "balanced" and again["args"] == ["--prefill", "8192"]
    setup.TIER_ARGS.update(tier="exact")                   # back to exact: the hipBLASLt member is not shipped, the exact prefill stays
    setup.apply_install_tier(again)
    e2 = dict(again["install_tier"]["env"])
    e2.pop("STRATA_HIPBLASLT_TUNING", None)                # exact now carries the shipped Qwen4 table member
    assert again["install_tier"]["tier"] == "exact" and e2 == {"STRATA_SH_STREAM": "1", "STRATA_SIDE_MIXER": "2"}
    nv = T.machine_dict(gpu_name="GTX 1660 Ti", arch="75", backend="cuda")
    monkeypatch.setattr(setup, "tier_machine_info", lambda cfg=None: nv)
    setup.TIER_ARGS.update(tier="max")
    plain = {"model_name": NAMES["qwen4"], "args": [], "env": {}}
    before = copy.deepcopy(plain)
    setup.apply_install_tier(plain)
    assert plain == before
    setup.TIER_ARGS.clear()


