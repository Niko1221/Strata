"""Synthetic receipts only. These values do not describe actual engines."""
import json

import pytest

from muse_peer_bench import PEERS, score


def rows(pp_ms, tg_ms):
    return [dict(tokens=list(range(32)), pp_ms=a, tg_ms=b)
            for a, b in ((1, 1), (pp_ms * 2, tg_ms * 2), (pp_ms, tg_ms), (pp_ms / 2, tg_ms / 2))]


@pytest.fixture
def evidence(tmp_path):
    meta = dict(scope="model", date="2026-12-21", system="test host", driver="test driver",
                gpus=["Test GPU@0000:01:00.0"], model="Muse-Glimmer-1.5-30B", quant="Q4_K",
                dense_sha256="a" * 64, kv="f16", qsa="off", draft="off", context=4096,
                temperature=0, prefix_cache=False, timing="resident", batch=1)
    prompt = [15, 198] * 256
    manifest = {k: dict(meta, version="test " + k, prompt_ids=prompt.copy(), max_new=32,
                        rows=rows(563.2, 440)) for k in PEERS}
    manifest["candidate"] = dict(meta, version="test build", comparison="result.json",
                                 engine_sha256="c" * 64, moe_sha256="d" * 64,
                                 practical="moe.json", review=dict(pelican="pass", pagoda="pass"))
    commands = "GEN 32 temperature=0 " + ",".join(map(str, prompt)) + "\n"
    runs = {}
    for label in ("candidate", "dense"):
        (tmp_path / (label + ".input")).write_text(commands * 4 + "GEN 8 temperature=0 1,2\n" * 7)
        runs[label] = rows(256, 200) + [dict(tokens=[30, 31])] * 7
    data = dict(runs=runs, same_tokens=True, exact=True,
                kl=dict(vocab=202048, rows=14, top1_equal=14, exact_rows=14, passed=True,
                        max_kl=0, mean_kl=0, max_abs=0))
    (tmp_path / "result.json").write_text(json.dumps(data))
    checks = dict(arithmetic_ja=dict(correct=True), python=dict(tests=22, tests_passed=22),
                  pelican=dict(svg_root=True), pagoda=dict(closed_html=True, script=True))
    tasks = {k: dict(checks=v, stopped=True, output_count=2, same_as_dense=True) for k, v in checks.items()}
    tasks["prompt_logits"] = dict(passed=True, vocab=202048, rows=4, exact_rows=4, max_kl=0)
    (tmp_path / "moe.json").write_text(json.dumps(tasks))
    hashes = dict(dense="a" * 64, engine="c" * 64, moe="d" * 64, qsa=None)
    (tmp_path / "sha256.json").write_text(json.dumps(hashes))
    return manifest


def test_two_phase_boundaries_and_medians(evidence, tmp_path):
    report = score(evidence, tmp_path)
    assert report["passed"]
    assert report["candidate"]["rates"] == {"prefill": 2000, "decode": 155}
    assert report["peers"]["basalt"]["ratios"] == {"prefill": 2.2, "decode": 2.2}
    for k, phase in (("pp_ms", "prefill"), ("tg_ms", "decode")):
        evidence["maya"]["rows"][2][k] -= 0.01
        result = score(evidence, tmp_path)
        assert not result["passed"] and all(result["absolute"].values())
        assert not result["peers"]["maya"]["relative"][phase]
        evidence["maya"]["rows"][2][k] += 0.01


def test_relative_does_not_meet_absolute(evidence, tmp_path):
    path = tmp_path / "result.json"
    data = json.loads(path.read_text())
    data["runs"]["candidate"][:4] = rows(300, 250)
    path.write_text(json.dumps(data))
    for k in PEERS:
        evidence[k]["rows"] = rows(720, 600)
    report = score(evidence, tmp_path)
    assert report["all_peers"] and not report["passed"]
    assert report["absolute"] == {"prefill": False, "decode": False}


def test_missing_incompatible_and_kernel_never_count(evidence, tmp_path):
    del evidence["basalt"]
    del evidence["leansonic"]
    evidence["maya"] = {"scope": "incompatible", "reason": "no runner"}
    evidence["yasakani"]["scope"] = "kernel"
    report = score(evidence, tmp_path)
    assert [p["status"] for p in report["peers"].values()] == ["unmeasured", "incompatible", "kernel", "unmeasured"]
    assert not report["passed"] and all("ratios" not in p for p in report["peers"].values())


@pytest.mark.parametrize("field,value", [
    ("model", "different"), ("quant", "NVFP4"), ("gpus", ["Test GPU@0000:04:00.0"]), ("context", 8192),
    ("dense_sha256", "b" * 64), ("kv", "int8"), ("prompt_ids", [3] * 512), ("draft", "lookup"),
])
def test_mismatch(evidence, tmp_path, field, value):
    evidence["basalt"][field] = value
    result = score(evidence, tmp_path)["peers"]["basalt"]
    assert result["different"] == [field]
    assert result["status"] == "incompatible" and "ratios" not in result


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf")])
def test_bad_timing(evidence, tmp_path, bad):
    evidence["maya"]["rows"][2]["pp_ms"] = bad
    assert score(evidence, tmp_path)["peers"]["maya"]["status"] == "invalid"


def test_short_samples_and_changed_generation(evidence, tmp_path):
    evidence["basalt"]["rows"].pop()
    evidence["maya"]["rows"][3]["tokens"].pop()
    evidence["yasakani"]["prompt_ids"].pop()
    evidence["leansonic"]["prompt_ids"].pop()
    assert all(p["status"] == "invalid" for p in score(evidence, tmp_path)["peers"].values())
    for r in evidence["maya"]["rows"]:
        r["tokens"] = [3] * 32
    result = score(evidence, tmp_path)["peers"]["maya"]
    assert not result["same_ids"] and "ratios" not in result


def test_quality_gates_are_independent(evidence, tmp_path):
    path = tmp_path / "result.json"
    data = json.loads(path.read_text())
    data["kl"]["exact_rows"] = 4
    path.write_text(json.dumps(data))
    evidence["candidate"]["review"]["pagoda"] = "pending"
    path = tmp_path / "moe.json"
    tasks = json.loads(path.read_text())
    tasks["python"]["checks"]["tests_passed"] = 21
    path.write_text(json.dumps(tasks))
    result = score(evidence, tmp_path)
    assert result["all_peers"] and not result["passed"]
    assert result["quality"] == dict(dense_ids=True, exact_logits=False, practical=False,
                                     visuals=False, passed=False)
    path.unlink()
    assert not score(evidence, tmp_path)["quality"]["passed"]


def test_compare_requires_matching_raw_inputs(evidence, tmp_path):
    (tmp_path / "dense.input").write_text("")
    assert score(evidence, tmp_path)["candidate"]["status"] == "invalid"


def test_wrong_practical_build(evidence, tmp_path):
    evidence["candidate"]["engine_sha256"] = "e" * 64
    result = score(evidence, tmp_path)
    assert not result["passed"] and not result["quality"]["practical"]


def test_nn_receipts_must_match_both_measured_runs(evidence, tmp_path):
    proposal = "e" * 64
    for arm in evidence.values():
        arm["draft"] = "julietta:" + proposal
    candidate = evidence["candidate"]
    candidate["practical"] = "draft.json"
    data = json.loads((tmp_path / "result.json").read_text())
    tasks = json.loads((tmp_path / "moe.json").read_text())
    hashes = json.loads((tmp_path / "sha256.json").read_text())
    record = dict(attempts=13, batches=7, delivered=21, tokens_per_batch=3.)
    mode = candidate["draft"]
    data.update(draft_mode=mode, draft_sha256=proposal, draft=record)
    tasks.update(draft_mode=mode, draft=record)
    hashes["draft"] = proposal

    def result():
        for name, obj in (("result", data), ("draft", tasks), ("sha256", hashes)):
            (tmp_path / (name + ".json")).write_text(json.dumps(obj))
        return score(evidence, tmp_path)

    assert result()["passed"]
    hashes["draft"] = "f" * 64
    assert not result()["quality"]["passed"]
    hashes["draft"] = proposal
    hybrid = dict(record, neural_offers=5, ngram_offers=2, ngram_backend="DSE1")
    tasks["draft"] = hybrid
    assert result()["passed"]
    for incorrect in ({"neural_offers": 7}, {"ngram_offers": -1}, {"ngram_backend": ""}, {"ngram_offers": True}):
        tasks["draft"] = dict(hybrid, **incorrect)
        assert not result()["quality"]["passed"]
    tasks["draft"] = dict(record, batches=0)
    assert not result()["quality"]["passed"]
    tasks["draft"] = record
    candidate["practical"] = "moe.json"
    assert not result()["quality"]["passed"]
    candidate["practical"] = "draft.json"
    data["draft_sha256"] = None
    assert not result()["quality"]["passed"]


@pytest.mark.parametrize("pp,tg", [(384, 300), (460.8, 360)])
def test_previous_thresholds_are_not_enough(evidence, tmp_path, pp, tg):
    evidence["basalt"]["rows"] = rows(pp, tg)
    report = score(evidence, tmp_path)
    assert report["minimum_ratio"] == 2.2
    assert not report["passed"] and not report["peers"]["basalt"]["passed"]
