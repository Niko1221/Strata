"""Synthetic receipts only. No model accesses, native processes or GPU calls."""
from copy import deepcopy
import json

import pytest

from all_peer_bench import FAMILIES, PEERS, WINDOW, ids_sha256, model_names, read_receipt, score
from muse_peer_bench import VOCAB, measurement, valid_ids


ARCH = "qwen4exp"
GPU = ["Test A@0000:01:00.0", "Test B@0000:04:00.0"]
BUILD = dict(version="fixture-1", engine_sha256="1" * 64, families=" ".join(FAMILIES), geometry="flash_next")


def arm(arch, name):
    candidate = name == "candidate"
    engine = "strata" if candidate else name
    vocab = {"muse-glimmer": VOCAB, "nemochonk": 262144}.get(arch, 248320)
    prompt = [0, 1] * 274 + [5, vocab - 1]
    digest = ids_sha256(prompt)
    pp, tg = (250, 200) if candidate else (550, 440)
    rows = [dict(tokens=list(range(44)) + [vocab - 1], prompt_ids_sha256=digest,
                 pp_ms=pp * factor, tg_ms=tg * factor) for factor in (0.01, 2, 1, 0.5)]
    return dict(scope="model", arch=arch, engine=engine, model=model_names(arch, BUILD["geometry"])[0],
                version=BUILD["version"] if candidate else engine + "-2",
                engine_sha256=BUILD["engine_sha256"] if candidate else str(PEERS.index(name) + 2) * 64,
                weights_sha256="a" * 64, tokenizer_sha256="b" * 64, date="2026-12-21",
                system="test host and OS", driver="test driver", runtime="test CUDA", gpus=list(GPU),
                placement="all layers on two test GPUs, split equally", context=4096, vocab=vocab,
                quant="Q4_K", kv="f16", qsa="off", draft="off", temperature=0, prefix_cache=False,
                batch=1, timing="resident", window=WINDOW, prompt_ids=prompt, max_new=45, rows=rows)


def receipt(*arches):
    return dict(build=dict(BUILD), results={
        arch: {name: arm(arch, name) for name in ("candidate", *PEERS)} for arch in arches
    })


@pytest.fixture
def pair():
    data = receipt(ARCH)
    return data, data["results"][ARCH]["basalt"]


def peer(data, arch=ARCH, name="basalt"):
    report = score(data)
    assert report["speed_passed"] is False  # one family cannot stand in for seven
    return report["families"][arch]["peers"][name]


def assert_no_ratio(result, reason):
    assert result["status"] == reason
    assert result["speed_passed"] is False
    assert "ratios" not in result and "relative" not in result


def test_empty_inventory_is_complete_but_unverified():
    assert tuple(FAMILIES) == ("qwen4exp", "qwen35moe", "hy_v4_flash", "qwen35",
                                "nemochonk", "muse-glimmer", "deepseek41")
    assert PEERS == ("basalt", "maya", "yasakani", "leansonic")
    result = score({})
    assert result["required_comparisons"] == 28
    assert result["comparison_counts"] == {"unmeasured": 28}
    assert result["comparison_gaps"] == {a: list(PEERS) for a in FAMILIES}
    assert all(f["availability"] == "unverified" for f in result["families"].values())
    assert not result["speed_passed"] and result["build"] is None


def test_exact_threshold_and_quality_is_never_inferred():
    result = score(receipt(*FAMILIES))
    assert result["minimum_ratio"] == 2.2
    assert result["speed_passed"] and not result["comparison_gaps"]
    assert result["comparison_counts"] == {"comparable": 28}
    assert result["quality"] == "not_evaluated" and "passed" not in result
    for f in result["families"].values():
        assert f["speed_passed"] and f["quality"] == "not_evaluated"
        assert f["candidate"]["rates"] == {"prefill": 2200, "decode": 220}
        assert f["candidate"]["warmups"] == 1 and f["candidate"]["repeats"] == 3
        for p in f["peers"].values():
            assert p["rates"] == {"prefill": 1000, "decode": 100}
            assert p["ratios"] == {"prefill": 2.2, "decode": 2.2}
            assert p["relative"] == {"prefill": True, "decode": True}


def test_high_vocab_and_legacy_default():
    assert not valid_ids([VOCAB]) and valid_ids([VOCAB], VOCAB + 1)
    assert not valid_ids([False], 248320)
    assert not valid_ids([0], True)
    original = arm("muse-glimmer", "candidate")
    original["dense_sha256"] = original["weights_sha256"]
    assert measurement(original, original["rows"]) == measurement(original, original["rows"], vocab=VOCAB)
    large = arm("nemochonk", "candidate")
    large["dense_sha256"] = large["weights_sha256"]
    with pytest.raises(ValueError):
        measurement(large, large["rows"])
    assert measurement(large, large["rows"], vocab=262144)["output_count"] == 45


def test_advertised_subset_is_not_complete(pair):
    data, _ = pair
    data["build"]["families"] = ARCH + " muse-glimmer\n"
    result = score(data)
    assert result["families"][ARCH]["speed_passed"]
    assert result["families"]["muse-glimmer"]["availability"] == "advertised"
    assert result["families"]["muse-glimmer"]["candidate"]["status"] == "unmeasured"
    assert result["families"]["deepseek41"]["availability"] == "not_advertised"
    assert result["comparison_counts"] == {"unmeasured": 24, "comparable": 4}
    assert result["speed_passed"] is False


def test_unadvertised_native_family_cannot_score():
    data = receipt("qwen35")
    data["build"]["families"] = ARCH
    assert_no_ratio(peer(data, "qwen35"), "invalid")


@pytest.mark.parametrize("value", ["", "muse-glimmer", "qwen4exp unseen", "qwen4exp qwen4exp",
                                   "qwen4exp deepseek41 qwen35", ["qwen4exp"]])
def test_bad_inventory_is_not_a_smaller_target(pair, value):
    data, _ = pair
    data["build"]["families"] = value
    result = score(data)
    assert result["errors"] and result["build"] is None and not result["speed_passed"]


def test_q4_lite_shape_and_ornith():
    data = receipt(ARCH, "qwen35moe")
    data["build"]["geometry"] = "q4_lite"
    assert_no_ratio(peer(data), "invalid")
    for row in data["results"][ARCH].values():
        row["model"] = "Qwen4-35B-A3B"
    for row in data["results"]["qwen35moe"].values():
        row["model"] = "Ornith-1.5-35B-A3B"
    assert all(score(data)["families"][k]["speed_passed"] for k in data["results"])


@pytest.mark.parametrize("scope", ["unmeasured", "incompatible", "kernel"])
def test_non_model_evidence_never_counts(pair, scope):
    data, _ = pair
    data["results"][ARCH]["basalt"] = dict(scope=scope, reason="synthetic")
    assert_no_ratio(peer(data), scope)


def test_missing_candidate_and_missing_peer_are_distinct(pair):
    data, _ = pair
    del data["results"][ARCH]["candidate"]
    del data["results"][ARCH]["maya"]
    assert_no_ratio(peer(data), "no_candidate")
    assert_no_ratio(peer(data, name="maya"), "unmeasured")


@pytest.mark.parametrize("phase,field", [("prefill", "pp_ms"), ("decode", "tg_ms")])
def test_each_phase_must_reach_target(phase, field):
    data = receipt(*FAMILIES)
    for row in data["results"][ARCH]["basalt"]["rows"]:
        row[field] *= 0.99
    result = score(data)
    assert not result["speed_passed"]
    p = result["families"][ARCH]["peers"]["basalt"]
    assert p["status"] == "comparable" and not p["speed_passed"]
    assert p["relative"][phase] is False and sum(p["relative"].values()) == 1


def test_even_median_uses_rates_and_all_repeats(pair):
    data, _ = pair
    for row in data["results"][ARCH].values():
        faster = deepcopy(row["rows"][-1])
        faster["pp_ms"] /= 2
        faster["tg_ms"] /= 2
        row["rows"].append(faster)
    p = peer(data)
    assert p["repeats"] == 4
    assert p["rates"] == {"prefill": 1500, "decode": 150}


@pytest.mark.parametrize("key,value", [
    ("date", "2026-12-22"), ("system", "other host"), ("driver", "other driver"),
    ("runtime", "other CUDA"), ("gpus", GPU[::-1]), ("gpus", [GPU[0]]),
    ("placement", "offload one layer to RAM"), ("context", 8192), ("quant", "Q3_K"),
    ("weights_sha256", "e" * 64), ("tokenizer_sha256", "d" * 64), ("vocab", 248321),
    ("qsa", "e" * 64), ("draft", "lookup"), ("kv", "q8"),
])
def test_different_conditions_suppress_ratios(pair, key, value):
    data, record = pair
    record[key] = value
    p = peer(data)
    assert_no_ratio(p, "incompatible")
    assert p["different"] == [key]


@pytest.mark.parametrize("key,value", [
    ("scope", "device"), ("arch", "qwen35"), ("model", "Qwen3.8-27B"), ("engine", "maya"),
    ("engine_sha256", "bad"), ("engine_sha256", BUILD["engine_sha256"]),
    ("weights_sha256", "0" * 64), ("tokenizer_sha256", "unknown"), ("version", ""),
    ("driver", "unknown"), ("runtime", ""), ("placement", "pending"), ("vocab", True),
    ("vocab", 248319), ("gpus", [GPU[0], GPU[0]]), ("gpus", ["Test A"]),
    ("temperature", False), ("batch", True), ("prefix_cache", True), ("timing", "cold"),
    ("window", "decode_includes_first"), ("context", 594), ("max_new", 31),
    ("speed_passed", True), ("quality", "passed"),
])
def test_invalid_or_unexpected_fields(pair, key, value):
    data, record = pair
    record[key] = value
    assert_no_ratio(peer(data), "invalid")


@pytest.mark.parametrize("key", ["version", "engine_sha256", "weights_sha256", "tokenizer_sha256",
                                 "prompt_ids", "vocab", "gpus", "rows", "window"])
def test_required_fields(pair, key):
    data, record = pair
    del record[key]
    assert_no_ratio(peer(data), "invalid")


def test_cannot_reuse_candidate_build_or_relabel_peer(pair):
    data, record = pair
    records = data["results"][ARCH]
    record["engine_sha256"] = records["maya"]["engine_sha256"]
    assert_no_ratio(peer(data), "invalid")
    assert_no_ratio(peer(data, name="maya"), "invalid")
    records["candidate"]["version"] = "unrelated build"
    assert_no_ratio(peer(data, name="yasakani"), "no_candidate")


def test_missing_or_extra_repeat(pair):
    data, record = pair
    record["rows"].append(deepcopy(record["rows"][-1]))
    assert_no_ratio(peer(data), "incompatible")
    record["rows"] = record["rows"][:3]
    assert_no_ratio(peer(data), "invalid")


@pytest.mark.parametrize("field,bad", [("tg_ms", 0), ("pp_ms", -1), ("pp_ms", float("inf")),
                                        ("tg_ms", float("nan")), ("pp_ms", True)])
def test_bad_timing_including_warmup(pair, field, bad):
    data, record = pair
    record["rows"][0][field] = bad
    assert_no_ratio(peer(data), "invalid")


def test_every_input_and_output_id(pair):
    data, record = pair
    record["prompt_ids"][235] += 1
    assert_no_ratio(peer(data), "invalid")  # stale per-run input digests
    for row in record["rows"]:
        row["prompt_ids_sha256"] = ids_sha256(record["prompt_ids"])
    assert peer(data)["different"] == ["prompt_ids"]
    record["prompt_ids"][235] -= 1
    for row in record["rows"]:
        row["prompt_ids_sha256"] = ids_sha256(record["prompt_ids"])
        row["tokens"][17] += 1
    assert peer(data)["different"] == ["tokens"]
    record["rows"][3]["tokens"][17] -= 1
    assert_no_ratio(peer(data), "invalid")


@pytest.mark.parametrize("bad", [True, -1, 248320, 1.0])
def test_even_matching_bad_token_ids_fail(pair, bad):
    data, _ = pair
    for record in data["results"][ARCH].values():
        for row in record["rows"]:
            row["tokens"][1] = bad
    assert_no_ratio(peer(data), "invalid")


def test_muse_does_not_accept_different_vocabulary():
    data = receipt("muse-glimmer")
    for row in data["results"]["muse-glimmer"].values():
        row["vocab"] += 1
    assert_no_ratio(peer(data, "muse-glimmer"), "invalid")


def test_duplicate_json_and_unknown_names(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text('{"build":{},"build":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_receipt(path)
    data = receipt(*FAMILIES)
    data["results"]["unknown"] = {}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not score(read_receipt(path))["speed_passed"]
    del data["results"]["unknown"]
    data["results"][ARCH]["typo_engine"] = {}
    assert not score(data)["speed_passed"]
