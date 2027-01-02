#!/usr/bin/env python3
"""Tests for tools/validators/cuda_capability_gate.py.

Negative controls run on synthetic broken fixtures (each must fail with its
exact error/finding id) and on live read-only extraction of this Strata
repository checkout. No GPU, no network, standard library only.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
VALIDATORS_DIR = HERE / "validators"
if str(VALIDATORS_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATORS_DIR))

import cuda_capability_gate as gate  # noqa: E402

# gr_ssp4_locked helper present and used by another kernel, but gr_down_q8_fast_kernel
# itself unlocked: the shape of fused_gr.cu at commit 3a91848c1 (8f9a4a315 locked it).
_GR_UNLOCKED_FIXTURE = """\
__device__ __forceinline__ float gr_ssp4_locked(float4 r) {
    return fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, r.w * r.w)));
}
__global__ void some_other_kernel(float* ssp) {
    float4 r; ssp[0] = gr_ssp4_locked(r);
}
__global__ void __launch_bounds__(THREADS) gr_down_q8_fast_kernel(GrMulti m, float* part, float* ssg) {
    float ssp[Q8_KC];
    for (int k = 0; k < Q8_KC; ++k) ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
}
"""

# The lock inside the kernel body: the shape at 8f9a4a315 and later.
_GR_LOCKED_FIXTURE = """\
__device__ __forceinline__ float gr_ssp4_locked(float4 r) {
    return fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, r.w * r.w)));
}
__global__ void __launch_bounds__(THREADS) gr_down_q8_fast_kernel(GrMulti m, float* part, float* ssg) {
    float ssp[Q8_KC];
    for (int k = 0; k < Q8_KC; ++k) ssp[k] += gr_ssp4_locked(r);
}
"""


def _plan(**over):
    plan = {
        "engine": "strata",
        "geometry": "any",
        "arch": "120a-real",
        "cuda": "13.2.86",
        "driver": "595.0",
        "quant": "q4_k",
        "tier": "tier2_quality_gated",
        "env": {},
    }
    plan.update(over)
    return plan


def _ids(rows, key="id"):
    return {r[key] for r in rows}


class TestNvDefaultsParser(unittest.TestCase):
    def test_later_fill_helper_cannot_replace_arch_defaults(self):
        classifier = "if (mj == 12 && mn == 0) return NvArchClass::BwSmall;"
        src = """\
Table nv_default_env() { return nv_default_env(84); }
Table nv_default_env(int sms) {
    const NvArchClass ac = classify_nv_arch(12, 0, sms);
    if (ac == NvArchClass::BwSmall) {
        if (off("STRATA_SM120_PERF") || defaults026) return t;
        t = {{"STRATA_PREFILL_NVFP4", "w4a4"}};
    }
    return t;
}
void apply_fill_set(NvArchClass ac) {
    if (ac == NvArchClass::BwSmall) {
        t = {{"STRATA_HC_FAST", "3"}};
    }
}
void apply_nv_defaults() {}
"""
        table = gate.parse_nv_defaults(src, classifier)["sm_120"]
        self.assertEqual(table["gate"], "STRATA_SM120_PERF")
        self.assertTrue(table["respects_defaults026"])
        self.assertEqual(table["entries"], [{"key": "STRATA_PREFILL_NVFP4", "value": "w4a4", "line": 6}])


class TestLiveRepo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t0 = time.time()
        cls.matrix = gate.extract_capability_matrix(REPO_ROOT)
        cls.extract_s = time.time() - cls.t0

    def test_extract_and_audit_clean(self):
        audit = gate.audit_matrix_invariants(self.matrix, REPO_ROOT)
        self.assertTrue(audit["ok"], f"live audit findings: {audit['findings']}")
        self.assertGreaterEqual(len(self.matrix["features"]), 16)
        self.assertLess(self.extract_s, 5.0, "extraction must stay fast")

    def test_extracted_facts(self):
        feats = self.matrix["features"]
        # strata_pf_fp4: exactly the 4 real .cu sources, extracted from cuda.cmake
        srcs = self.matrix["build_facts"]["strata_pf_fp4_sources"]
        self.assertEqual(len(srcs), 4)
        self.assertTrue(all(s.endswith(".cu") for s in srcs), srcs)
        self.assertTrue(all("absent" not in s for s in srcs))
        # STRATA_HC_UPMIX is ON in the sm_120 nv_defaults table
        sm120 = self.matrix["nv_defaults_by_arch"]["sm_120"]
        upmix = [e for e in sm120["entries"] if e["key"] == "STRATA_HC_UPMIX"]
        self.assertEqual([e["value"] for e in upmix], ["1"])
        self.assertEqual(sm120["gate"], "STRATA_SM120_PERF")
        # toolchain constants come from terminal/setup.py
        kb = {k["id"]: k for k in self.matrix["known_bad_toolchains"]}
        self.assertEqual(kb["ERR_CUDA_132_SM120_MISCOMPILE"]["cuda"], "13.2")
        self.assertEqual(kb["ERR_CUDA_132_SM120_MISCOMPILE"]["fixed_build"], 86)
        # PLE and DF_PLE are distinct features over distinct default fns
        self.assertEqual(feats["STRATA_PLE_BATCH"]["default_fn"], "ple_batch_default")
        self.assertEqual(feats["STRATA_DF_PLE"]["default_fn"], "df_ple_default")
        # VMM truth: only SLOT_KV_ELASTIC is driver-VMM-gated
        self.assertTrue(feats["STRATA_SLOT_KV_ELASTIC"]["runtime_gate"]["driver_gate"])
        self.assertIsNone(feats["STRATA_SLOT_SLIM"]["runtime_gate"]["driver_gate"])
        self.assertIsNone(feats["STRATA_SHARED_KV_POOL"]["runtime_gate"]["driver_gate"])
        # quant coverage lists were extracted live, NVFP4 excluded
        allowed = feats["STRATA_PF_MXFP8_MOE"]["quant_formats"]["allowed"]
        self.assertIn("q8_0", allowed)
        self.assertNotIn("nvfp4", allowed)
        # the contraction lock is inside gr_down_q8_fast_kernel in this tree
        self.assertTrue(self.matrix["build_facts"]["gr_ssp4_locked"])
        self.assertTrue(self.matrix["build_facts"]["gr_down_q8_fast_kernel_locked"])
        # live gate wiring: parsed floors, not hardcoded fallbacks
        for fid in (
            "STRATA_DMA_BATCH",
            "STRATA_GREEN_PREFILL_SMS",
            "STRATA_PF_MXFP8_MOE",
            "STRATA_PF_MXFP8",
            "STRATA_NVFP4_DEC_SM120",
            "STRATA_DF_PLE",
        ):
            self.assertEqual(feats[fid]["gate_source"], "live", fid)
        self.assertEqual(feats["STRATA_DMA_BATCH"]["compile_gate"]["cudart_min"], [13, 0])
        self.assertEqual(feats["STRATA_GREEN_PREFILL_SMS"]["runtime_gate"]["driver_min"], 550)
        self.assertEqual(feats["STRATA_PF_MXFP8_MOE"]["compile_gate"]["cudart_min"], [13, 0])
        self.assertTrue(feats["STRATA_PF_MXFP8_MOE"]["compile_gate"]["requires_a_suffix"])
        self.assertEqual(feats["STRATA_PF_MXFP8"]["compile_gate"]["cudart_min"], [12, 8])
        # DF2 is tier1_exact (0-ULP) and sm_120-only
        self.assertEqual(feats["STRATA_DF2_SM120_GEMM"]["precision_tier"], "tier1_exact")
        self.assertEqual(feats["STRATA_DF2_SM120_GEMM"]["runtime_gate"]["arch_exact_or_min"], 120)

    def test_emitted_json_has_no_host_paths(self):
        blob = json.dumps(self.matrix)
        self.assertNotIn(str(Path.home()), blob)
        self.assertNotIn(str(REPO_ROOT), blob)

    def test_diff_matrices_detects_additions_removals_and_settings_changes(self):
        base = copy.deepcopy(self.matrix)
        removed_fid = "STRATA_GREEN_PREFILL_SMS"
        base["features"].pop(removed_fid, None)
        base["features"]["STRATA_HC_UPMIX"]["registered_in_settings"] = not self.matrix["features"][
            "STRATA_HC_UPMIX"
        ]["registered_in_settings"]
        diff = gate.diff_matrices(base, self.matrix)
        self.assertEqual(diff["added_features"], [removed_fid])
        self.assertEqual(diff["removed_features"], [])
        self.assertEqual(
            [c["id"] for c in diff["registered_in_settings_changes"]],
            ["STRATA_HC_UPMIX"],
        )


class TestToolchainControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = gate.extract_capability_matrix(REPO_ROOT)

    def test_cuda_132_sm120_miscompile(self):
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.2.51"))
        self.assertFalse(rep["ok"])
        self.assertIn("ERR_CUDA_132_SM120_MISCOMPILE", _ids(rep["toolchain_errors"]))
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.2.86"))
        self.assertNotIn("ERR_CUDA_132_SM120_MISCOMPILE", _ids(rep["toolchain_errors"]))
        self.assertTrue(rep["ok"], rep["summary"])

    def test_driver_ptx_jit_incompatible(self):
        rep = gate.evaluate_plan(self.matrix, _plan(arch="120-virtual", driver="580.126.09"))
        self.assertFalse(rep["ok"])
        self.assertIn("ERR_DRIVER_PTX_JIT_INCOMPATIBLE", _ids(rep["toolchain_errors"]))
        rep = gate.evaluate_plan(self.matrix, _plan(arch="120a-real", driver="580.126.09"))
        self.assertTrue(rep["ok"], rep["summary"])
        self.assertIn("WARN_DRIVER_OLDER_THAN_TOOLKIT", _ids(rep["toolchain_warnings"]))

    def test_cuda_128_sm120_prompt_crash_warning(self):
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="12.8.0", driver="580.0"))
        self.assertIn("WARN_CUDA_128_SM120_PROMPT_CRASH", _ids(rep["toolchain_warnings"]))
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="12.9.0", driver="580.0"))
        self.assertNotIn("WARN_CUDA_128_SM120_PROMPT_CRASH", _ids(rep["toolchain_warnings"]))
        self.assertEqual(rep["feature_status"]["STRATA_PLE_BATCH"]["status"], "inactive")


class TestPlanSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = gate.extract_capability_matrix(REPO_ROOT)

    def test_silently_ignored_mxfp8_with_nvfp4(self):
        rep = gate.evaluate_plan(self.matrix, _plan(quant="nvfp4", env={"STRATA_PF_MXFP8_MOE": "1"}))
        self.assertIn("STRATA_PF_MXFP8_MOE", _ids(rep["silently_ignored_flags"]))
        self.assertEqual(rep["feature_status"]["STRATA_PF_MXFP8_MOE"]["status"], "unavailable")
        rep = gate.evaluate_plan(self.matrix, _plan(quant="q8_0", env={"STRATA_PF_MXFP8_MOE": "1"}))
        self.assertIn("STRATA_PF_MXFP8_MOE", rep["active_features"])
        self.assertNotIn("STRATA_PF_MXFP8_MOE", _ids(rep["silently_ignored_flags"]))

    def test_wrong_engine_target_inkling_fast_kernels(self):
        rep = gate.evaluate_plan(self.matrix, _plan(env={"STRATA_INK_FAST_KERNELS": "1"}))
        self.assertIn("STRATA_INK_FAST_KERNELS", _ids(rep["wrong_engine_target_flags"]))
        self.assertFalse(rep["ok"])
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(engine="strata-inkling", env={"STRATA_INK_FAST_KERNELS": "1"}),
        )
        self.assertEqual(rep["wrong_engine_target_flags"], [])
        self.assertTrue(rep["ok"], rep["summary"])

    def test_tier2_leak_and_clean_pass(self):
        rep = gate.evaluate_plan(
            self.matrix, _plan(quant="q8_0", tier="tier1_exact", env={"STRATA_PF_MXFP8_MOE": "1"})
        )
        self.assertFalse(rep["ok"])
        self.assertIn({"id": "STRATA_PF_MXFP8_MOE", "source": "env"}, rep["tier2_leaks"])
        rep = gate.evaluate_plan(
            self.matrix, _plan(quant="q8_0", tier="tier1_exact", env={"STRATA_SM120_PERF": "0"})
        )
        self.assertTrue(rep["ok"], rep["summary"])
        self.assertEqual(rep["auto_injected_defaults"], [])
        self.assertEqual(rep["tier2_leaks"], [])

    def test_nvfp4_auto_injection_caught_on_tier1(self):
        rep = gate.evaluate_plan(self.matrix, _plan(quant="nvfp4", tier="tier1_exact"))
        injected = {e["key"]: e["value"] for e in rep["auto_injected_defaults"]}
        self.assertEqual(injected.get("STRATA_PREFILL_NVFP4"), "w4a4")
        self.assertIn({"id": "STRATA_PREFILL_NVFP4", "source": "auto_injected"}, rep["tier2_leaks"])
        self.assertFalse(rep["ok"])
        rep = gate.evaluate_plan(
            self.matrix, _plan(quant="nvfp4", tier="tier1_exact", env={"STRATA_SM120_PERF": "0"})
        )
        self.assertTrue(rep["ok"], rep["summary"])

    def test_pf_fp4_unavailable_without_a_suffix(self):
        rep = gate.evaluate_plan(self.matrix, _plan(arch="120-real", env={"STRATA_PREFILL_NVFP4": "w4a4"}))
        status = rep["feature_status"]["STRATA_PREFILL_NVFP4"]
        self.assertEqual(status["status"], "unavailable")
        self.assertIn("strata_pf_fp4", status["reason"])
        self.assertIn("STRATA_PREFILL_NVFP4", _ids(rep["silently_ignored_flags"]))
        rep = gate.evaluate_plan(
            self.matrix, _plan(arch="120a-real", cuda="13.0.88", env={"STRATA_PREFILL_NVFP4": "w4a4"})
        )
        self.assertEqual(rep["feature_status"]["STRATA_PREFILL_NVFP4"]["status"], "active")
        self.assertIn("STRATA_PREFILL_NVFP4", rep["active_features"])
        self.assertNotIn("STRATA_PREFILL_NVFP4", _ids(rep["silently_ignored_flags"]))

    def test_pf_fp4_unavailable_on_cuda_128(self):
        rep = gate.evaluate_plan(
            self.matrix, _plan(cuda="12.8.0", driver="580.0", env={"STRATA_PREFILL_NVFP4": "w4a4"})
        )
        status = rep["feature_status"]["STRATA_PREFILL_NVFP4"]
        self.assertEqual(status["status"], "unavailable")
        self.assertIn("CUDART", status["reason"])
        self.assertIn("STRATA_PREFILL_NVFP4", _ids(rep["silently_ignored_flags"]))
        rep = gate.evaluate_plan(
            self.matrix, _plan(cuda="13.0.88", driver="580.0", env={"STRATA_PREFILL_NVFP4": "w4a4"})
        )
        self.assertEqual(rep["feature_status"]["STRATA_PREFILL_NVFP4"]["status"], "active")
        self.assertIn("STRATA_PREFILL_NVFP4", rep["active_features"])
        self.assertNotIn("STRATA_PREFILL_NVFP4", _ids(rep["silently_ignored_flags"]))


class TestAuditNegativeControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = gate.extract_capability_matrix(REPO_ROOT)

    def test_broken_citation_rejected(self):
        broken = copy.deepcopy(self.matrix)
        broken["features"]["STRATA_HC_UPMIX"]["evidence"][0]["line"] = 10**9
        res = gate.audit_matrix_invariants(broken, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertIn("BROKEN_CITATION", _ids(res["findings"]))
        broken = copy.deepcopy(self.matrix)
        broken["features"]["STRATA_HC_UPMIX"]["evidence"][0]["path"] = "engine/no_such_file.cpp"
        res = gate.audit_matrix_invariants(broken, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertIn("BROKEN_CITATION", _ids(res["findings"]))
        broken = copy.deepcopy(self.matrix)
        broken["features"]["STRATA_HC_UPMIX"]["evidence"][0]["path"] = "/abs/path.cpp"
        res = gate.audit_matrix_invariants(broken, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertIn("BROKEN_CITATION", _ids(res["findings"]))

    def test_vmm_conflation_rejected(self):
        for fid in ("STRATA_SLOT_SLIM", "STRATA_SHARED_KV_POOL"):
            broken = copy.deepcopy(self.matrix)
            broken["features"][fid]["runtime_gate"]["driver_gate"] = True
            res = gate.audit_matrix_invariants(broken, REPO_ROOT)
            self.assertFalse(res["ok"], fid)
            self.assertIn("VMM_GATE_CONFLATION", _ids(res["findings"]))

    def test_sycl_path_for_cuda_dma_rejected(self):
        broken = copy.deepcopy(self.matrix)
        broken["features"]["STRATA_DMA_BATCH"]["evidence"].append(
            {"path": "engine/sycl/include/strata/core/dma_batch.hpp", "line": 1}
        )
        res = gate.audit_matrix_invariants(broken, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertIn("SYCL_PATH_FOR_CUDA_FEATURE", _ids(res["findings"]))

    def test_ple_conflation_rejected(self):
        broken = copy.deepcopy(self.matrix)
        broken["features"]["STRATA_PLE_BATCH"]["default_fn"] = "df_ple_default"
        res = gate.audit_matrix_invariants(broken, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertIn("PLE_CONFLATION", _ids(res["findings"]))

    def test_synthetic_matrix_audits_clean(self):
        res = gate.audit_matrix_invariants(gate.synthetic_matrix())
        self.assertTrue(res["ok"], res["findings"])


class TestBugFixes(unittest.TestCase):
    """Regression tests for gate extraction and evaluation edge cases."""

    @classmethod
    def setUpClass(cls):
        cls.matrix = gate.extract_capability_matrix(REPO_ROOT)

    def test_mxfp8_moe_uses_strata_pf_fp4_gates(self):
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(arch="120-real", cuda="12.8.0", driver="580.0", quant="q4_k", env={"STRATA_PF_MXFP8_MOE": "1"}),
        )
        self.assertNotIn("STRATA_PF_MXFP8_MOE", rep["active_features"])
        self.assertEqual(rep["feature_status"]["STRATA_PF_MXFP8_MOE"]["status"], "unavailable")
        self.assertIn("STRATA_PF_MXFP8_MOE", _ids(rep["silently_ignored_flags"]))
        self.assertIn("strata_pf_fp4", rep["feature_status"]["STRATA_PF_MXFP8_MOE"]["reason"])
        self.assertIn("13.0", rep["feature_status"]["STRATA_PF_MXFP8_MOE"]["reason"])
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(arch="120a-real", cuda="13.0.88", driver="580.0", quant="q4_k", env={"STRATA_PF_MXFP8_MOE": "1"}),
        )
        self.assertIn("STRATA_PF_MXFP8_MOE", rep["active_features"])
        self.assertIn("STRATA_PF_MXFP8", self.matrix["features"])
        dense = self.matrix["features"]["STRATA_PF_MXFP8"]
        self.assertEqual(dense["env_switches"], ["STRATA_PF_MXFP8"])
        self.assertEqual(dense["compile_gate"]["cudart_min"], [12, 8])
        self.assertEqual(dense["runtime_gate"]["cc_exact_any"], [120, 121])
        rep = gate.evaluate_plan(
            self.matrix, _plan(arch="86a-real", cuda="13.0.88", env={"STRATA_PF_MXFP8": "1"})
        )
        self.assertNotIn("STRATA_PF_MXFP8", rep["active_features"])

    def test_dma_batch_value_aware_floors(self):
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.0.88", driver="580.0", env={"STRATA_DMA_BATCH": "2"}))
        self.assertNotIn("STRATA_DMA_BATCH", rep["active_features"])
        self.assertIn("STRATA_DMA_BATCH", _ids(rep["silently_ignored_flags"]))
        self.assertIn("mode 2", rep["feature_status"]["STRATA_DMA_BATCH"]["reason"])
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.4.0", driver="615.40", env={"STRATA_DMA_BATCH": "2"}))
        self.assertIn("STRATA_DMA_BATCH", rep["active_features"])
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.0.88", driver="580.0", env={"STRATA_DMA_BATCH": "1"}))
        self.assertIn("STRATA_DMA_BATCH", rep["active_features"])
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.4.0", driver="580.0", env={"STRATA_DMA_BATCH": "2"}))
        self.assertNotIn("STRATA_DMA_BATCH", rep["active_features"])

    def test_nvfp4_tier2_is_value_and_quant_scoped(self):
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(quant="nvfp4", tier="tier1_exact", env={"STRATA_PREFILL_NVFP4": "w4a8", "STRATA_SM120_PERF": "0"}),
        )
        self.assertEqual(rep["tier2_leaks"], [])
        self.assertTrue(rep["ok"], rep["summary"])
        rep = gate.evaluate_plan(self.matrix, _plan(quant="q4_k", tier="tier1_exact", env={}))
        injected = {e["key"]: e["value"] for e in rep["auto_injected_defaults"]}
        self.assertEqual(injected.get("STRATA_PREFILL_NVFP4"), "w4a4")
        self.assertEqual(rep["tier2_leaks"], [])
        rep = gate.evaluate_plan(self.matrix, _plan(quant="nvfp4", tier="tier1_exact", env={}))
        self.assertIn({"id": "STRATA_PREFILL_NVFP4", "source": "auto_injected"}, rep["tier2_leaks"])
        rep = gate.evaluate_plan(
            self.matrix, _plan(quant="nvfp4", tier="tier1_exact", env={"STRATA_PREFILL_NVFP4": "w4a4"})
        )
        self.assertIn({"id": "STRATA_PREFILL_NVFP4", "source": "env"}, rep["tier2_leaks"])

    def test_df2_tier1_and_arch_exact_enforced(self):
        df2 = self.matrix["features"]["STRATA_DF2_SM120_GEMM"]
        self.assertEqual(df2["precision_tier"], "tier1_exact")
        rep = gate.evaluate_plan(self.matrix, _plan(arch="121a-real", env={"STRATA_DF2_SM120_GEMM": "1"}))
        self.assertNotIn("STRATA_DF2_SM120_GEMM", rep["active_features"])
        self.assertEqual(rep["feature_status"]["STRATA_DF2_SM120_GEMM"]["status"], "unavailable")
        self.assertIn("sm_120", rep["feature_status"]["STRATA_DF2_SM120_GEMM"]["reason"])
        rep = gate.evaluate_plan(self.matrix, _plan(arch="120a-real", env={"STRATA_DF2_SM120_GEMM": "1"}))
        self.assertIn("STRATA_DF2_SM120_GEMM", rep["active_features"])
        rep = gate.evaluate_plan(
            self.matrix, _plan(arch="120a-real", tier="tier1_exact", env={"STRATA_DF2_SM120_GEMM": "1"})
        )
        self.assertEqual(rep["tier2_leaks"], [])

    def test_mxfp8_cublaslt_min_cuda_is_dotted(self):
        src = "if(TARGET CUDA::cublasLt AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)\n"
        facts = gate.parse_cuda_cmake(src)
        self.assertEqual(facts["mxfp8_cudart_min"], [12, 8])
        self.assertEqual(".".join(map(str, facts["mxfp8_cudart_min"])), "12.8")
        self.assertEqual(self.matrix["build_facts"]["mxfp8_cublaslt_min_cuda"], "12.8")

    def test_cudart_pairs_minor_ge_ten(self):
        self.assertEqual(gate._cudart_pairs(13040), [13, 4])
        self.assertEqual(gate._cudart_pairs(13100), [13, 10])
        self.assertEqual(gate._cudart_pairs(12080), [12, 8])
        self.assertEqual(gate._cudart_pairs(13000), [13, 0])

    def test_prefill_nvfp4_w4a8_not_gated_on_a_suffix(self):
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(arch="86-real", cuda="13.0.88", driver="580.0", quant="nvfp4", env={"STRATA_PREFILL_NVFP4": "w4a8"}),
        )
        self.assertNotIn("STRATA_PREFILL_NVFP4", _ids(rep["silently_ignored_flags"]))
        self.assertEqual(rep["feature_status"]["STRATA_PREFILL_NVFP4"]["status"], "active")
        self.assertIn("STRATA_PREFILL_NVFP4", rep["active_features"])
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(arch="86-real", cuda="13.0.88", driver="580.0", quant="nvfp4", env={"STRATA_PREFILL_NVFP4": "w4a4"}),
        )
        self.assertIn("STRATA_PREFILL_NVFP4", _ids(rep["silently_ignored_flags"]))
        self.assertEqual(rep["feature_status"]["STRATA_PREFILL_NVFP4"]["status"], "unavailable")
        rep = gate.evaluate_plan(
            self.matrix,
            _plan(arch="120a-real", cuda="13.0.88", driver="580.0", quant="nvfp4", env={"STRATA_PREFILL_NVFP4": "w4a8"}),
        )
        self.assertIn("STRATA_PREFILL_NVFP4", rep["active_features"])

    def test_nvfp4_dec_sm120_is_quant_family_scoped(self):
        feat = self.matrix["features"]["STRATA_NVFP4_DEC_SM120"]
        self.assertEqual(feat.get("quant_family"), ["nvfp4"])
        rep = gate.evaluate_plan(
            self.matrix, _plan(quant="q4_k", tier="tier1_exact", env={"STRATA_NVFP4_DEC_SM120": "1"})
        )
        self.assertEqual(rep["tier2_leaks"], [])
        rep = gate.evaluate_plan(
            self.matrix, _plan(quant="nvfp4", tier="tier1_exact", env={"STRATA_NVFP4_DEC_SM120": "1"})
        )
        self.assertIn({"id": "STRATA_NVFP4_DEC_SM120", "source": "env"}, rep["tier2_leaks"])
        rep = gate.evaluate_plan(
            self.matrix, _plan(arch="86-real", quant="nvfp4", tier="tier1_exact", env={"STRATA_NVFP4_DEC_SM120": "1"})
        )
        self.assertNotIn("STRATA_NVFP4_DEC_SM120", rep["active_features"])
        self.assertIn("STRATA_NVFP4_DEC_SM120", _ids(rep["silently_ignored_flags"]))

    def test_green_ctx_dlsym_line_points_at_the_load_site(self):
        fixture = (
            'err = "cuGreenCtxCreate(prefill) failed";\n'
            '        load_sym(loaded.create, "cuGreenCtxCreate");\n'
        )
        facts = gate.parse_green_ctx(fixture)
        self.assertEqual(facts["dlsym_line"], 2)

        src = (REPO_ROOT / "engine/include/strata/core/green_ctx.hpp").read_text(encoding="utf-8")
        live_facts = gate.parse_green_ctx(src)
        line = live_facts["dlsym_line"]
        self.assertIsNotNone(line)
        self.assertIn("load_sym", src.splitlines()[line - 1])
        self.assertNotIn("failed", src.splitlines()[line - 1])
        ev = [
            e
            for e in self.matrix["features"]["STRATA_GREEN_PREFILL_SMS"]["evidence"]
            if e["path"].endswith("green_ctx.hpp") and e["line"] == line
        ]
        self.assertTrue(ev, "catalog evidence must point at the same load site")

    def test_gr_lock_must_be_inside_the_kernel(self):
        facts = gate.parse_gr_lock(_GR_UNLOCKED_FIXTURE)
        self.assertTrue(facts["gr_ssp4_locked"])
        self.assertFalse(facts["gr_down_q8_fast_kernel_locked"])
        facts = gate.parse_gr_lock(_GR_LOCKED_FIXTURE)
        self.assertTrue(facts["gr_down_q8_fast_kernel_locked"])
        broken = copy.deepcopy(self.matrix)
        broken["build_facts"]["gr_down_q8_fast_kernel_locked"] = False
        rep = gate.evaluate_plan(broken, _plan(cuda="13.2.86", driver="595.0"))
        self.assertIn("WARN_CUDA_132_133_CONTRACTION_DRIFT", _ids(rep["toolchain_warnings"]))
        rep = gate.evaluate_plan(self.matrix, _plan(cuda="13.2.86", driver="595.0"))
        self.assertNotIn("WARN_CUDA_132_133_CONTRACTION_DRIFT", _ids(rep["toolchain_warnings"]))


class TestSecondaryFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = gate.extract_capability_matrix(REPO_ROOT)

    def test_fallback_gate_source_reported(self):
        broken = copy.deepcopy(self.matrix)
        broken["features"]["STRATA_DMA_BATCH"]["gate_source"] = "fallback"
        res = gate.audit_matrix_invariants(broken)
        self.assertTrue(res["ok"])
        self.assertIn("FALLBACK_GATE_USED", [w["id"] for w in res["warnings"]])

    def test_defaults026_token_semantics(self):
        rep = gate.evaluate_plan(self.matrix, _plan(quant="nvfp4", env={"STRATA_DEFAULTS": "027"}))
        self.assertIn("STRATA_PREFILL_NVFP4", {e["key"] for e in rep["auto_injected_defaults"]})
        rep = gate.evaluate_plan(self.matrix, _plan(quant="nvfp4", env={"STRATA_DEFAULTS": "026"}))
        self.assertNotIn("STRATA_PREFILL_NVFP4", {e["key"] for e in rep["auto_injected_defaults"]})

    def test_df_ple_follows_cuda_and_arch_defaults(self):
        for cuda, env, expected in [
            ("13.2.86", {}, True),
            ("13.2.86", {"STRATA_NV8211": "0"}, True),
            ("13.2.86", {"STRATA_SM120_PERF": "0"}, False),
            ("12.8.0", {"STRATA_NV8211": "1"}, False),
            ("13.2.86", {"STRATA_DF_PLE": "0"}, False),
        ]:
            with self.subTest(cuda=cuda, env=env):
                rep = gate.evaluate_plan(self.matrix, _plan(cuda=cuda, env=env))
                keys = {e["key"] for e in rep["auto_injected_defaults"]}
                self.assertEqual("STRATA_DF_PLE" in keys, expected)

    def test_arch_class_tables_and_missing_defaults(self):
        tables = self.matrix["nv_defaults_by_arch"]
        self.assertEqual(tables["sm_100"]["mn"], [0, 3])
        self.assertEqual(tables["sm_70"]["mn"], [0, 2])
        self.assertEqual(tables["sm_121"]["mn"], [1])
        broken = dict(self.matrix, nv_defaults_by_arch={})
        result = gate.audit_matrix_invariants(broken)
        self.assertIn("MISSING_SM120_DEFAULTS", _ids(result["findings"]))

    def test_build_options_are_not_runtime_env(self):
        for fid in ("STRATA_BW_Q4_BUILD", "STRATA_EXPERIMENTAL_SM60"):
            feat = self.matrix["features"][fid]
            self.assertEqual(feat["env_switches"], [], fid)
            self.assertIsNone(feat["registered_in_settings"], fid)
        rep = gate.evaluate_plan(self.matrix, _plan(env={"STRATA_BW_Q4_BUILD": "1"}))
        self.assertNotIn("STRATA_BW_Q4_BUILD", rep["feature_status"])
        self.assertNotIn("STRATA_BW_Q4_BUILD", _ids(rep["silently_ignored_flags"]))

    def test_cli_accepts_arbitrary_geometry(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate.main(
                [
                    "--repo",
                    str(REPO_ROOT),
                    "--check-plan",
                    "--geometry",
                    "q4_big",
                    "--cuda",
                    "13.2.86",
                    "--driver",
                    "595.0",
                    "--tier",
                    "tier2_quality_gated",
                ]
            )
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate.main(
                [
                    "--repo",
                    str(REPO_ROOT),
                    "--check-plan",
                    "--json",
                    "--geometry",
                    "flash_next",
                    "--cuda",
                    "13.2.86",
                    "--driver",
                    "595.0",
                    "--tier",
                    "tier2_quality_gated",
                ]
            )
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["geometry"], "flash_next")

    def test_catalog_features_present_with_evidence(self):
        feats = self.matrix["features"]
        expected = {
            "STRATA_PF_MXFP8": "strata",
            "STRATA_NVFP4_DEC_SM120": "strata",
            "STRATA_HC_SOA128": "strata",
            "STRATA_BF16_TC_DSM_KS": "strata",
            "STRATA_MTP_COND_GRAPH": "strata",
            "STRATA_INK_FAST_KERNELS": "strata-inkling",
            "STRATA_CPUEXP_KERNEL": "strata-hy4",
        }
        for fid, target in expected.items():
            self.assertIn(fid, feats, fid)
            self.assertEqual(feats[fid]["engine_target"], target, fid)
            self.assertTrue(feats[fid]["evidence"], fid)
        self.assertEqual(feats["STRATA_BF16_TC_DSM_KS"]["compile_gate"]["cudart_min"], [12, 0])
        self.assertEqual(feats["STRATA_BF16_TC_DSM_KS"]["verify_max_t_min"], 16)
        rep = gate.evaluate_plan(self.matrix, _plan(env={"STRATA_BF16_TC_KS": "4"}, verify_max_t=8))
        self.assertEqual(rep["feature_status"]["STRATA_BF16_TC_DSM_KS"]["status"], "unavailable")
        rep = gate.evaluate_plan(self.matrix, _plan(env={"STRATA_BF16_TC_KS": "4"}, verify_max_t=16))
        self.assertEqual(rep["feature_status"]["STRATA_BF16_TC_DSM_KS"]["status"], "active")
        rep = gate.evaluate_plan(
            self.matrix, _plan(cuda="12.2.0", driver="580.0", env={"STRATA_MTP_COND_GRAPH": "1"})
        )
        self.assertEqual(rep["feature_status"]["STRATA_MTP_COND_GRAPH"]["status"], "unavailable")


class TestCliAndHygiene(unittest.TestCase):
    def test_audit_cli_default_repo_and_json(self):
        proc = subprocess.run(
            [sys.executable, str(VALIDATORS_DIR / "cuda_capability_gate.py"), "--audit", "--json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["findings"], [])

    def test_check_plan_cli_exit_codes_and_pure_json(self):
        base = ["--repo", str(REPO_ROOT), "--check-plan", "--json"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate.main(base + ["--cuda", "13.2.51", "--driver", "595.0", "--tier", "tier2_quality_gated"])
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertIn("ERR_CUDA_132_SM120_MISCOMPILE", _ids(payload["toolchain_errors"]))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate.main(
                base
                + [
                    "--cuda",
                    "13.2.86",
                    "--driver",
                    "595.0",
                    "--tier",
                    "tier2_quality_gated",
                    "--env",
                    "STRATA_SM120_PERF=0",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])

    def test_emit_json_is_pure_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate.main(["--repo", str(REPO_ROOT), "--emit-json"])
        self.assertEqual(rc, 0)
        matrix = json.loads(buf.getvalue())
        self.assertEqual(matrix["schema"], gate.SCHEMA_VERSION)

    def test_no_em_dashes_in_portable_validators(self):
        targets = [
            *sorted(VALIDATORS_DIR.glob("*.py")),
            HERE / "test_cuda_capability_gate.py",
            HERE / "test_msvc_wddm_portability.py",
            HERE / "test_hc_soa128_contract_gate.py",
            HERE / "test_low_vram_wddm_budget.py",
            HERE / "test_sim_vram_gate.py",
            REPO_ROOT / "validators.toml",
        ]
        for path in targets:
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", text, f"em-dash in {path.name}")


if __name__ == "__main__":
    unittest.main()
