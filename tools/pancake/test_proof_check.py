"""proof_check.py and the spec_lint check of "proof" keys.  python -m pytest tools/pancake/test_proof_check.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proof_check as PC  # noqa: E402
import spec_lint as SL  # noqa: E402


def test_counts_and_exit_code(tmp_path, capsys):
    spec = {"arms": {"a": {}, "b": {}}, "proof": {"b": ["divergence checkpoint at \\d+", "never printed"]}}
    sp, lg = tmp_path / "s.json", tmp_path / "e.log"
    sp.write_text(json.dumps(spec))
    lg.write_text("x\nstrata serve: divergence checkpoint at 9000 (read from 0)\n")
    assert PC.main(["p", str(sp), "b", str(lg)]) == 1                       # one regex has no line: INERT
    assert "INERT" in capsys.readouterr().out
    spec["proof"]["b"] = ["divergence checkpoint at \\d+"]
    sp.write_text(json.dumps(spec))
    assert PC.main(["p", str(sp), "b", str(lg)]) == 0
    assert PC.main(["p", str(sp), "a", str(lg)]) == 2                        # no patterns for arm a
    spec2 = {"arms": {"b": {}}, "replay": {"proof": {"b": ["x"]}}}
    assert PC.proof_patterns(spec2, "b") == ["x"]


def test_spec_lint_checks_proof_shape():
    ok = {"arms": {"a": {}, "b": {}}, "proof": {"b": ["abc"]}}
    assert SL.predict_problems(ok) == []
    assert SL.predict_problems({"arms": {"a": {}}, "proof": {"zz": ["abc"]}})                    # unknown arm
    assert SL.predict_problems({"arms": {"a": {}}, "proof": {"a": ["(unclosed"]}})               # bad regex
    assert SL.predict_problems({"arms": {"a": {}}, "replay": {"proof": {"a": []}}})              # empty list
    assert SL.predict_problems({"arms": {"a": {}}, "replay": {"proof": {"a": ["ok"]}}}) == []
