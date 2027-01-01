"""docs/bench-results/README.md lists every result folder and validates evidence.json."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_results_index as bri  # noqa: E402


def sample_evidence(**overrides):
    doc = {
        "format": "strata-perf-evidence",
        "schema_version": 1,
        "id": "2026-12-31-qwen4-vhead-wide-fixture",
        "recorded_at": "2026-12-31T00:00:00Z",
        "hypothesis": {
            "title": "Widen single-token Q6_K head stage-2 grid from 32 to 512 blocks",
            "change_class": "kernel_perf",
            "subjects": ["STRATA_VHEAD_Q6_WIDE", "vhead_bitplane.cu"],
            "code_disposition": "closed_not_merged",
            "baseline": {
                "git_commit": "03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3",
                "binary_sha256": "a" * 64,
                "flags": [],
                "env": {"STRATA_VHEAD_Q6_WIDE": "0"},
            },
            "candidate": {
                "git_commit": "d061d394ab5f81cf9e6beb765934d62d8d944b79",
                "binary_sha256": "a" * 64,
                "flags": [],
                "env": {"STRATA_VHEAD_Q6_WIDE": "1"},
            },
        },
        "environment": {
            "hardware": {
                "gpus": [{
                    "name": "Fixture GPU",
                    "arch_code": "sm_120",
                    "vram_bytes": 34190917632,
                    "memory_kind": "dedicated",
                }],
                "cpu": "Fixture CPU",
                "ram_bytes": 137438953472,
            },
            "os": {"name": "Linux", "version": "6.17"},
            "drivers": [{"name": "nvidia", "version": "580.126.09"}],
            "toolchain": {"compiler": "gcc", "gpu_sdk": "cuda 13.0"},
        },
        "model_artifact": {
            "family": "qwen4_moe",
            "geometry": "q4_lite",
            "quantization": "UD-Q4_K_XL",
            "files": [{"path": "model.gguf", "sha256": "b" * 64}],
        },
        "execution_config": {
            "backend": "cuda",
            "kv_format": "fp16",
            "parallel_slots": 1,
            "path_activation_evidence": {
                "verified": True,
                "method": "cuda_ctest_grid_count",
                "summary": "observed 512 blocks vs 32",
            },
        },
        "workload_and_numerics": {
            "workload": {"id": "abba-short", "design": "ABBA"},
            "numerical_contract": {
                "declared_class": "greedy_parity",
                "observed": {"greedy_token_matches": 192, "greedy_token_total": 192, "max_ulp": None},
            },
        },
        "measurements": {
            "runs": [
                {"arm": "A", "round": 1, "status": "completed", "decode_tps": 900.0, "prefill_tps": 2400.0},
                {"arm": "B", "round": 1, "status": "completed", "decode_tps": 899.5, "prefill_tps": 2401.0},
            ],
            "summaries": {"decode_tps_delta_pct": -0.06, "prefill_tps_delta_pct": 0.04},
            "raw_artifacts": [{"kind": "runs", "path": "runs.json", "sha256": "c" * 64}],
        },
        "conclusion": {
            "verdict": "no_measurable_gain",
            "scope_summary": "Within run-to-run noise on fixture workload.",
            "limitations": ["Single card and single quant."],
            "supersedes": [],
            "superseded_by": None,
        },
        "retest_triggers": [{
            "dimension": "quant_format",
            "tested_value": "UD-Q4_K_XL",
            "trigger_condition": "quant != UD-Q4_K_XL",
            "rationale": "Different head format changes launch balance.",
        }],
        "missing": {
            "/workload_and_numerics/numerical_contract/observed/max_ulp": "token parity only in fixture",
            "/conclusion/superseded_by": "no follow-up run exists yet",
        },
    }
    doc.update(overrides)
    return doc


class BenchResultsIndex(unittest.TestCase):
    def test_the_index_is_current_and_lists_every_folder(self):
        with open(bri.OUT, encoding="utf-8", newline="") as fh:
            have = fh.read().replace("\r\n", "\n")
        self.assertEqual(have, bri.build(), "run python tools/bench_results_index.py")
        for name in os.listdir(bri.RESULTS):
            if os.path.isdir(os.path.join(bri.RESULTS, name)):
                self.assertIn("[%s](%s/)" % (name, name), have)

    def test_indexes_valid_evidence_json_and_omits_section_when_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain = root / "2026-12-30-plain"
            plain.mkdir()
            (plain / "README.md").write_text("# Plain run\n", encoding="utf-8")
            idx_without = bri.build(str(root))
            self.assertNotIn("## Indexed experiments and negative results", idx_without)

            ev_dir = root / "2026-12-31-vhead-neg"
            ev_dir.mkdir()
            (ev_dir / "README.md").write_text("# Vhead comparison\n", encoding="utf-8")
            (ev_dir / "runs.json").write_text("[]\n", encoding="utf-8")
            ev_path = ev_dir / "evidence.json"
            ev_path.write_text(json.dumps(sample_evidence()), encoding="utf-8")

            idx_with = bri.build(str(root))
            self.assertIn("## Indexed experiments and negative results", idx_with)
            self.assertIn("[2026-12-31-vhead-neg](2026-12-31-vhead-neg/evidence.json)", idx_with)
            self.assertIn("STRATA_VHEAD_Q6_WIDE, vhead_bitplane.cu", idx_with)
            self.assertIn("qwen4_moe / UD-Q4_K_XL", idx_with)
            self.assertIn("Fixture GPU (sm_120)", idx_with)
            self.assertIn("no_measurable_gain", idx_with)
            self.assertIn("quant_format", idx_with)
            self.assertEqual(bri.main(["--validate-evidence", str(ev_path)]), 0)

    def test_non_speed_verdicts_allow_unreached_path_or_empty_runs(self):
        for verdict in ("path_not_reached", "contract_rejected"):
            doc = sample_evidence()
            doc["conclusion"]["verdict"] = verdict
            doc["execution_config"]["path_activation_evidence"]["verified"] = False
            doc["measurements"]["runs"] = []
            summary = bri.validate_evidence(doc)
            self.assertEqual(summary["verdict"], verdict)

    def test_fail_closed_validation_rejections(self):
        bad_cases = []

        d = sample_evidence(format="other")
        bad_cases.append(("bad format", d))

        d = sample_evidence(schema_version=2)
        bad_cases.append(("unknown schema version", d))

        d = sample_evidence(schema_version=True)
        bad_cases.append(("bool schema version", d))

        d = sample_evidence(unexpected_field=1)
        bad_cases.append(("unknown top key", d))

        d = sample_evidence()
        del d["missing"]["/conclusion/superseded_by"]
        bad_cases.append(("unexplained null", d))

        d = sample_evidence()
        d["measurements"]["runs"][0]["decode_tps"] = float("nan")
        bad_cases.append(("non-finite float", d))

        d = sample_evidence()
        d["measurements"]["runs"][0]["decode_tps"] = -5.0
        bad_cases.append(("negative decode_tps on speed verdict", d))

        d = sample_evidence()
        d["measurements"]["runs"][0]["prefill_tps"] = 0.0
        bad_cases.append(("zero prefill_tps on speed verdict", d))

        d = sample_evidence()
        d["execution_config"]["path_activation_evidence"]["verified"] = False
        bad_cases.append(("speed verdict without path activation", d))

        d = sample_evidence()
        d["measurements"]["runs"] = []
        bad_cases.append(("speed verdict without per-run records", d))

        # B1: unverified speed verdicts (single arm, failed runs, missing decode/prefill, omitted git_commit/binary_sha256)
        d = sample_evidence()
        d["conclusion"]["verdict"] = "positive_gain"
        d["measurements"]["runs"] = [{"arm": "B", "round": 1, "status": "completed", "decode_tps": 910.0, "prefill_tps": 2400.0}]
        bad_cases.append(("B1a single-arm speed verdict", d))

        d = sample_evidence()
        d["conclusion"]["verdict"] = "positive_gain"
        d["measurements"]["runs"] = [
            {"arm": "A", "round": 1, "status": "failed", "decode_tps": 900.0, "prefill_tps": 2400.0},
            {"arm": "B", "round": 1, "status": "failed", "decode_tps": 910.0, "prefill_tps": 2400.0},
        ]
        bad_cases.append(("B1b all-failed runs", d))

        d = sample_evidence()
        d["measurements"]["summaries"] = {}
        bad_cases.append(("B1c empty summaries on speed verdict", d))

        d = sample_evidence()
        d["measurements"]["summaries"] = {"prefill_tps_delta_pct": 1.2}
        bad_cases.append(("B1c missing decode summary metric", d))

        d = sample_evidence()
        del d["hypothesis"]["baseline"]["binary_sha256"]
        bad_cases.append(("B1d omitted binary_sha256 key", d))

        d = sample_evidence()
        del d["hypothesis"]["candidate"]["git_commit"]
        bad_cases.append(("B1d omitted git_commit key", d))

        # B2: hygiene, dead-code ban, inconclusive force_check, private path leaks
        d = sample_evidence()
        d["conclusion"]["scope_summary"] = "Delta \u2014 within noise."
        bad_cases.append(("B2a em-dash in prose", d))

        d = sample_evidence()
        d["hypothesis"]["title"] = "Tier-" + "1 speedup check"
        bad_cases.append(("B2a numbered tier label", d))

        d = sample_evidence()
        d["hypothesis"]["code_disposition"] = "merged"
        d["conclusion"]["verdict"] = "negative_slowdown"
        bad_cases.append(("B2b dead-code merged on negative_slowdown", d))

        d = sample_evidence()
        d["conclusion"]["verdict"] = "positive_gain"
        d["workload_and_numerics"]["numerical_contract"]["observed"]["force_check_verdict"] = "inconclusive"
        bad_cases.append(("B2c inconclusive force_check under positive_gain", d))

        d = sample_evidence()
        d["hypothesis"]["baseline"]["flags"] = ["--model", "/mnt/private-store/model.gguf"]
        bad_cases.append(("B2d private /mnt path leak", d))

        d = sample_evidence()
        sample_home = Path("/Users") / "example" / "workspace"
        d["conclusion"]["limitations"] = [f"Ran on {sample_home.as_posix()}"]
        bad_cases.append(("B2d private /Users path leak", d))

        # B3: vram_bytes bool/str, impossible calendar date
        d = sample_evidence()
        d["environment"]["hardware"]["gpus"][0]["vram_bytes"] = "lots"
        bad_cases.append(("B3a string vram_bytes", d))

        d = sample_evidence()
        d["environment"]["hardware"]["gpus"][0]["vram_bytes"] = True
        bad_cases.append(("B3a bool vram_bytes", d))

        d = sample_evidence(recorded_at="9999-99-99T99:99:99Z")
        bad_cases.append(("B3b invalid calendar timestamp", d))

        d = sample_evidence()
        d["measurements"]["raw_artifacts"][0]["path"] = "../escape.json"
        bad_cases.append(("parent traversal path", d))

        d = sample_evidence()
        d["model_artifact"]["files"][0]["path"] = "/abs/model.gguf"
        bad_cases.append(("absolute model path", d))

        d = sample_evidence()
        d["hypothesis"]["baseline"]["binary_sha256"] = "not-a-sha"
        bad_cases.append(("invalid sha256", d))

        d = sample_evidence()
        d["retest_triggers"] = []
        bad_cases.append(("empty retest triggers", d))

        d = sample_evidence()
        d["conclusion"]["verdict"] = "fast"
        bad_cases.append(("invalid verdict", d))

        d = sample_evidence()
        d["hypothesis"]["code_disposition"] = "kept_dead_code"
        bad_cases.append(("invalid code disposition", d))

        for label, payload in bad_cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    bri.validate_evidence(copy.deepcopy(payload))

        # Extensions block allows extra fields while still rejecting non-finite numbers and em-dashes.
        ok_ext = sample_evidence(extensions={"custom_note": "ok", "nullable_extra": None})
        self.assertEqual(bri.validate_evidence(ok_ext)["verdict"], "no_measurable_gain")
        bad_ext = sample_evidence(extensions={"inf_val": float("inf")})
        with self.assertRaises(ValueError):
            bri.validate_evidence(bad_ext)

    def test_build_rejects_duplicate_ids_and_missing_raw_artifacts_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # B3c: missing raw_artifacts file on disk fails closed
            miss = root / "2026-12-31-missing-art"
            miss.mkdir()
            (miss / "README.md").write_text("# Missing art\n", encoding="utf-8")
            (miss / "evidence.json").write_text(json.dumps(sample_evidence()), encoding="utf-8")
            with self.assertRaises(ValueError):
                bri.build(str(root))

            # Add runs.json so miss passes, then add duplicate ID in second folder -> fails closed
            (miss / "runs.json").write_text("[]\n", encoding="utf-8")
            dup = root / "2026-12-31-dup-id"
            dup.mkdir()
            (dup / "README.md").write_text("# Dup id\n", encoding="utf-8")
            (dup / "runs.json").write_text("[]\n", encoding="utf-8")
            (dup / "evidence.json").write_text(json.dumps(sample_evidence()), encoding="utf-8")
            with self.assertRaises(ValueError):
                bri.build(str(root))

    def test_build_fails_closed_on_corrupt_evidence_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "2026-12-31-corrupt"
            bad.mkdir()
            (bad / "README.md").write_text("# Corrupt\n", encoding="utf-8")
            (bad / "evidence.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                bri.build(str(root))
            self.assertEqual(bri.main(["--validate-evidence", str(bad / "evidence.json")]), 1)


if __name__ == "__main__":
    unittest.main()
