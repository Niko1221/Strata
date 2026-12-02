"""Unit tests for spec_lint.py: the phantom arm check (every STRATA_* env key and --flag of every arm in bench/specs must be
recognised by this repo's sources), on a synthetic source tree and synthetic specs.
Static only: no engine, no GPU, no git (git_ls is replaced by a fixed list).
Run: python -m pytest tools/pancake/test_spec_lint.py   (or python tools/pancake/test_spec_lint.py)"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_lint as S  # noqa: E402


class Tree:
    """A fake repo: a settings register, one source file that parses --good-flag, and a spec directory.  Redirects spec_lint to it."""

    def __init__(self, root):
        self.root = Path(root)
        self.register = self.root / "settings-register.json"
        self.register.write_text(json.dumps({"settings": [{"name": "STRATA_KNOWN_KNOB", "status": "opt-in"},
                                                         {"name": "STRATA_GONE", "status": "retired"}]}), encoding="utf-8")
        self.src = self.root / "generate.cpp"
        self.src.write_text('if (a == "--good-flag") {}\nconst char* k = "STRATA_IN_SOURCE";\n', encoding="utf-8")
        self.specs = self.root / "specs"
        self.specs.mkdir()

    def spec(self, name, arms):
        (self.specs / name).write_text(json.dumps({"base": "p.json", "arms": arms}), encoding="utf-8")

    def __enter__(self):
        self.saved = (S.REGISTER, S.git_ls, dict(S._TEXT_CACHE))
        S.REGISTER = self.register
        S.git_ls = lambda: [str(self.src)]
        S._TEXT_CACHE.clear()
        return self

    def __exit__(self, *a):
        S.REGISTER, S.git_ls = self.saved[0], self.saved[1]
        S._TEXT_CACHE.clear()
        S._TEXT_CACHE.update(self.saved[2])


def tree():
    return tempfile.TemporaryDirectory()


def run_main(t, *extra):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = S.main(["--dir", str(t.specs), *extra])
    return code, out.getvalue(), err.getvalue()


def test_check_arm_recognises_env_from_the_register_and_from_sources():
    with tree() as d, Tree(d):
        assert S.check_arm(Path("s.json"), "a", "STRATA_KNOWN_KNOB", "env", [str(Path(d) / "generate.cpp")], True)
        assert S.check_arm(Path("s.json"), "a", "STRATA_IN_SOURCE", "env", [str(Path(d) / "generate.cpp")], True)
        assert S.check_arm(Path("s.json"), "a", "STRATA_GGML_DIR", "env", [], True)                 # the one built-in exception
        assert not S.check_arm(Path("s.json"), "a", "STRATA_NOWHERE", "env", [str(Path(d) / "generate.cpp")], True)
        assert not S.check_arm(Path("s.json"), "a", "STRATA_GONE", "env", [str(Path(d) / "generate.cpp")], True)    # retired
        assert not S.check_arm(Path("s.json"), "a", "STRATA_IN_SOUR", "env", [str(Path(d) / "generate.cpp")], True) # whole names


def test_check_arm_flags_are_matched_without_the_dashes():
    with tree() as d, Tree(d):
        srcs = [str(Path(d) / "generate.cpp")]
        assert S.check_arm(Path("s.json"), "a", "--good-flag", "args", srcs, True)
        assert not S.check_arm(Path("s.json"), "a", "--bad-flag", "args", srcs, True)


def test_walk_specs_yields_every_arm_and_skips_unreadable_files():
    with tree() as d, Tree(d) as t:
        t.spec("a.json", {"base": {}, "x": {"env": {"STRATA_KNOWN_KNOB": "1"}}})
        (t.specs / "broken.json").write_text("{not json", encoding="utf-8")
        (t.specs / "plan.json").write_text(json.dumps({"runner": "bench_win_ab"}), encoding="utf-8")   # no arms: nothing yielded
        got = [(f.name, arm) for f, arm, _ in S.walk_specs(t.specs)]
        assert got == [("a.json", "base"), ("a.json", "x")]


def test_clean_specs_exit_0():
    with tree() as d, Tree(d) as t:
        t.spec("a.json", {"base": {}, "x": {"env": {"STRATA_KNOWN_KNOB": "1", "OTHER_VAR": "1"}, "args": {"--good-flag": "2", "plain": 1}}})
        code, out, _ = run_main(t)
        assert code == 0 and "PHANTOM" not in out


def test_phantom_env_and_flag_exit_1_and_are_named():
    with tree() as d, Tree(d) as t:
        t.spec("a.json", {"base": {}, "x": {"env": {"STRATA_NOWHERE": "1"}, "args": {"--bad-flag": "2"}}})
        code, out, err = run_main(t)
        assert code == 1
        assert "PHANTOM-ENV  a.json arm(x) STRATA_NOWHERE" in out and "PHANTOM-FLAG a.json arm(x) --bad-flag" in out
        assert "2 phantom" in err
        code, out, err = run_main(t, "--quiet")
        assert code == 1 and err == ""                                                           # quiet: findings only, no summary


def test_usage_errors_exit_2():
    with tree() as d, Tree(d) as t:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            assert S.main(["--dir", str(t.root / "missing")]) == 2                              # not a directory
            S.git_ls = lambda: []
            assert S.main(["--dir", str(t.specs)]) == 2                                          # no sources


PRESET = ["--kv", "int8", "--kv-resident", "32768", "--max-context", "131072"]


def test_inert_gate_kv_grow_under_kv_resident():
    assert "--kv-resident 32768" in S.inert_gate(PRESET, {"args": {"--kv-grow": ""}})
    assert "--kv-resident" in S.inert_gate(PRESET, {"env": {"STRATA_KV_GROW": "1"}})
    assert S.inert_gate(PRESET, {}) is None                                                    # the base arm
    assert S.inert_gate(PRESET, {"args": {"--kv-grow": "", "--kv-resident": None}}) is None    # ring removed: the switch can act
    assert S.inert_gate(PRESET, {"args": {"--kv-grow": "", "--kv-resident": "0"}}) is None
    assert S.inert_gate(PRESET, {"args": {"--kv-grow": ""}, "env": {"STRATA_KV_GROW": "0"}}) is None   # the env wins, as in the engine
    assert S.inert_gate(PRESET, {"args": {"--kv-grow": "", "--no-kv-grow": ""}}) is None


def test_inert_gate_is_a_warning_not_a_failure():
    with tree() as d, Tree(d) as t:
        t.src.write_text(t.src.read_text(encoding="utf-8") + 'if (a == "--kv-grow") {}' + chr(10), encoding="utf-8")
        preset = Path(d) / "p.json"
        preset.write_text(json.dumps({"args": PRESET}), encoding="utf-8")
        (t.specs / "a.json").write_text(json.dumps({"base": str(preset), "arms": {"base": {}, "g": {"args": {"--kv-grow": ""}}}}), encoding="utf-8")
        code, out, err = run_main(t)
        assert code == 0 and "INERT-GATE   a.json arm(g)" in out and "INERT-GATE   a.json arm(base)" not in out
        assert "1 arm(s)" in err

SPEC_P = {"arms": {"base": {}, "x": {}}, "cases": {"short": {}, "edit": {}},
          "predict": [{"arm": "x", "case": "short", "lo": 1.0, "hi": 4.0}, {"arm": "x", "lo": 0.0, "hi": 2.0, "metric": "kld"}],
          "stop": ["stop when any case is below -3%", {"if": "kld above 0.01", "then": "drop the arm"}]}


def test_predict_shape_ok_and_errors():
    assert S.predict_problems(SPEC_P) == []
    assert S.predict_problems({"arms": {"base": {}}}) == []                                   # both keys are optional
    bad = dict(SPEC_P, predict=[{"arm": "nope", "lo": 1, "hi": 2}, {"arm": "x", "case": "zz", "lo": 1, "hi": 2},
                                {"arm": "x", "lo": 3, "hi": 2}, {"arm": "x", "lo": "a", "hi": 2}, 5], stop=["", {"if": "a"}])
    msgs = S.predict_problems(bad)
    assert len(msgs) == 7, msgs


def test_score_predictions_hit_miss_nodata():
    rows = S.score_predictions(SPEC_P, {"x/short": 5.2, "kld": {"x": 1.0}})
    assert [r[4] for r in rows] == ["MISS", "hit"]
    assert S.score_predictions(SPEC_P, {})[0][4] == "no data"
    assert S.score_predictions(SPEC_P, {"x/short": 2.0})[0][4] == "hit"      # bounds are inclusive


def test_require_predict_from_and_score_cli():
    with tree() as d, Tree(d) as t:
        (t.specs / "5-old.json").write_text(json.dumps({"base": "p.json", "arms": {"base": {}}}), encoding="utf-8")
        assert run_main(t, "--require-predict-from", "100")[0] == 0
        (t.specs / "150-new.json").write_text(json.dumps({"base": "p.json", "arms": {"base": {}}}), encoding="utf-8")
        code, out, _ = run_main(t, "--require-predict-from", "100")
        assert code == 1 and '150-new.json: "predict" is missing' in out and "5-old" not in out
        sp, ob = Path(d) / "s.json", Path(d) / "o.json"
        sp.write_text(json.dumps(SPEC_P), encoding="utf-8")
        ob.write_text(json.dumps({"x/short": 2.5, "kld": {"x": 1.5}}), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = S.main(["--score", str(sp), str(ob)])
        assert code == 0 and "2 hit, 0 missed" in out.getvalue()


def test_real_specs_walk_without_crashing():
    if not (S.ROOT / "bench/specs").is_dir():
        return                                                  # this tree has no specs yet
    n = 0
    for _spec, arm, body in S.walk_specs(S.ROOT / "bench/specs"):
        assert isinstance(arm, str) and isinstance(body, dict)
        n += 1
    assert n > 0


def test_the_real_register_and_sources_are_found():
    """The v0.2.23 layout: the register loads, git lists the sources, and a setting only the server reads is known."""
    assert len(S.register_names()) > 100
    srcs = S.git_ls()
    posix = [Path(p).as_posix() for p in srcs]   # git_ls gives OS paths: backslashes on Windows
    assert any(p.endswith("serve/server.py") for p in posix) and any("/engine/src/" in p for p in posix)
    S._TEXT_CACHE.clear()
    assert S.check_arm(Path("s.json"), "a", "STRATA_AGENT_COUNTERS", "env", srcs, True)
    assert S.check_arm(Path("s.json"), "a", "STRATA_LOOP_GUARD", "env", srcs, True)
    assert not S.check_arm(Path("s.json"), "a", "STRATA_NO_SUCH_SETTING_X", "env", srcs, True)


def test_git_ls_lists_untracked_files_of_a_tar_synced_tree(tmp_path):
    """The Linux box gets new files by `tar xmf` over an old checkout: they are untracked there, and an env key defined only in one of them
    (serve/tool_idle.py) was reported as PHANTOM-ENV, so spec_lint exit=1 in every chain header.  git_ls must list them (--others)."""
    import shutil
    import subprocess
    if not shutil.which("git"):
        return
    (tmp_path / "terminal" / "serve").mkdir(parents=True)
    (tmp_path / "terminal" / "serve" / "old.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "terminal/serve/old.py"], check=True)
    (tmp_path / "terminal" / "serve" / "new.py").write_text('K = "STRATA_ONLY_IN_NEW_FILE"\n')
    saved = S.ROOT
    S.ROOT = tmp_path
    try:
        names = sorted(Path(p).name for p in S.git_ls())
    finally:
        S.ROOT = saved
    assert names == ["new.py", "old.py"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


# ---- shared start fields (abtest "Shared start")
def test_share_problems_accepts_a_good_spec_and_names_each_defect():
    good = {"share_start": True, "arms": {"base": {}, "a": {"request_overrides": {"spec_min_p": 0.35}}, "b": {"request_overrides": {"aux_cpus": 1}}}}
    assert S.share_problems(good) == []
    assert S.share_problems({"arms": {"base": {}, "x": {"args": {"--spec": "3"}}}}) == []           # no shared fields: nothing to say
    bad = {"share_start": "yes", "arms": {"base": {}, "a": {"request_overrides": {"spec": 3, "spec_min_p": 2, "aux_cpus": 2, "pcie_frac": "x"}},
                                          "c": {"args": {"--spec-min-p": "0.4"}, "request_overrides": {"spec_min_p": 0.3}}}}
    text = "\n".join(S.share_problems(bad))
    for part in ("true or false", "request_overrides.spec is not a per-request knob", "spec_min_p=2 is outside", "aux_cpus=2 is outside", "must be a number",
                 "sets --spec-min-p and request_overrides.spec_min_p"):
        assert part in text, part
    useless = {"share_start": True, "arms": {"base": {}, "a": {"args": {"--spec": "3"}}}}
    assert any("no two arms have the same" in p for p in S.share_problems(useless))


def test_share_table_equals_abtests():
    import os
    if not hasattr(os, "sysconf"):
        os.sysconf = lambda n: 100
        os.sysconf_names = {"SC_CLK_TCK": 2}
    import abtest
    assert S.SHARE_TUNE == abtest.SHARE_TUNE


def test_main_prints_a_share_line_and_exits_1():
    with tree() as d, Tree(d) as t:
        (t.specs / "900-x.json").write_text(json.dumps({"base": "p.json", "share_start": True,
                                                         "arms": {"base": {}, "a": {"request_overrides": {"nope": 1}}}}), encoding="utf-8")
        code, out, _ = run_main(t)
        assert code == 1 and "SHARE        900-x.json" in out and "nope" in out
