"""drafter_probe.py: the decision rule, the spec it generates, the record parsing and the config write, with a fake abtest (no engine, no GPU).

Run: python -m pytest tools/pancake/test_drafter_probe.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drafter_probe as P  # noqa: E402


def d(edit, long, de=0.0, dl=0.0):
    return {"edit": edit, "long": long, "drift_edit": de, "drift_long": dl}


@pytest.mark.parametrize("workload,dd,on", [
    ("mixed", d(-8.0, 6.0), False),          # our box: MTP loses 8% on a warm edit -> off for a mixed workload
    ("mixed", d(-2.0, 6.0), True),
    ("mixed", d(-3.0, 3.0), True),           # bars are inclusive
    ("mixed", d(-3.1, 6.0), False),
    ("mixed", d(0.0, 2.9), False),
    ("long", d(-8.0, 6.0), True),            # long documents: only the long gain counts
    ("long", d(5.0, 2.0), False),
    ("editing", d(-8.0, 6.0), False),
    ("editing", d(3.0, -9.0), True),
])
def test_rule(workload, dd, on):
    assert P.decide(dd, workload)[0] is on


def test_drift_and_missing_numbers_keep_it_off():
    on, why = P.decide(d(0.0, 20.0, dl=9.0), "long")
    assert not on and "INCONCLUSIVE" in why
    on, why = P.decide(d(None, 20.0), "mixed")
    assert not on and "INCONCLUSIVE" in why
    assert not P.decide(d(5, 5), "nonsense")[0]
    assert P.decide(d(-20.0, 20.0, de=50.0), "long")[0]   # drift on a case the rule does not use does not matter


def test_long_case_fits_context():
    assert P.pick_long_case("131072") == "longdec64k"
    assert P.pick_long_case("40000") == "longdec32k"
    assert P.pick_long_case("16384") == "longdec10k"
    assert P.pick_long_case(None) == "longdec32k"


def test_spec_is_three_arms_and_lintable_keys():
    s = P.build_spec("/x/cfg.json", "longdec32k")
    assert list(s["arms"]) == ["base", "plus-mtp", "base-late"]
    assert s["arms"]["plus-mtp"] == {"drafting": "mtp", "args": {"--lookup-max-t": "12"}}
    assert s["cases"] == ["edit", "longdec32k"] and s["reps"] == 1 and s["base"] == "/x/cfg.json"


def recs(base, mtp, late, long_case="longdec32k"):
    def r(arm, e, l):
        return {"arm": arm, "rep": 0, "clean": True, "rows": [{"case": "edit", "decode_tps": e}, {"case": long_case, "decode_tps": l}]}
    return [r("base", *base), r("plus-mtp", *mtp), r("base-late", *late)]


def test_deltas_from_records():
    m = P.per_case(recs((100.0, 60.0), (92.0, 64.0), (100.0, 60.0)))
    dd = P.deltas(m, "longdec32k")
    assert dd["edit"] == -8.0 and dd["long"] == 6.7 and dd["drift_edit"] == 0.0
    assert not P.decide(dd, "mixed")[0] and P.decide(dd, "long")[0]


def test_apply_choice_writes_config_only(tmp_path):
    p = tmp_path / "run.json"
    p.write_text(json.dumps({"args": ["--spec", "4", "--max-context", "131072"], "drafting": "auto", "env": {}}))
    cfg = P.apply_choice(p, True, "why")
    assert cfg["drafting"] == "mtp" and cfg["args"][-2:] == ["--lookup-max-t", "12"]
    again = P.apply_choice(p, True)                       # idempotent: no duplicate pair
    assert again["args"].count("--lookup-max-t") == 1
    off = P.apply_choice(p, False)
    assert off["drafting"] == "auto" and "--lookup-max-t" not in off["args"] and off["args"][:2] == ["--spec", "4"]
    q = tmp_path / "own.json"                             # a --lookup-max-t of the person's own (another value) is kept when off
    q.write_text(json.dumps({"args": ["--lookup-max-t", "8"]}))
    assert P.apply_choice(q, False)["args"] == ["--lookup-max-t", "8"]


def test_probe_with_fake_abtest(tmp_path):
    cfg = tmp_path / "run.json"
    cfg.write_text(json.dumps({"args": ["--max-context", "131072"]}))
    seen = {}

    def runner(cmd, timeout):
        seen["cmd"], seen["timeout"] = cmd, timeout
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text("\n".join(json.dumps(x) for x in recs((100.0, 60.0), (95.0, 66.0), (101.0, 61.0), "longdec64k")) + "\n")
        return SimpleNamespace(returncode=0)

    means, dd, case = P.probe(cfg, workdir=tmp_path / "w", runner=runner)
    assert case == "longdec64k" and seen["timeout"] == 15 * 60 and "--tier" in seen["cmd"] and "screen" in seen["cmd"]
    assert dd["long"] > 3 and dd["edit"] < -3
    assert P.decide(dd, "long")[0] and not P.decide(dd, "mixed")[0]


def test_probe_failure_changes_nothing(tmp_path):
    cfg = tmp_path / "run.json"
    cfg.write_text(json.dumps({"args": []}))
    with pytest.raises(RuntimeError):
        P.probe(cfg, workdir=tmp_path / "w", runner=lambda cmd, timeout: SimpleNamespace(returncode=3))
    assert json.loads(cfg.read_text()) == {"args": []}


def test_cli_decide(capsys):
    assert P.main(["--decide", "edit=-8,long=6", "--workload", "mixed"]) == 0
    assert "MTP OFF" in capsys.readouterr().out
    assert P.main(["--decide", "edit=-8,long=6", "--workload", "long"]) == 0
    assert "MTP ON" in capsys.readouterr().out


def test_ask_workload():
    answers = iter(["x", "2"])
    assert P.ask_workload(lambda _p: next(answers), lambda *_a: None) == "long"
    assert P.ask_workload(lambda _p: "", lambda *_a: None) == "mixed"
