#!/usr/bin/env python3
"""Static CUDA capability gate for the Strata engine family.

Live-parses a Strata checkout (--repo, default: repository root) into a
CapabilityMatrix_v1 dict and audits invariants or evaluates a launch plan
against it. No GPU, no network, standard library only, well under one second
on CPU.

Pure functions (no IO except the reads inside extract):
  extract_capability_matrix(repo_root) -> CapabilityMatrix_v1 dict
  evaluate_plan(matrix, plan)          -> report dict
  audit_matrix_invariants(matrix, repo_root=None) -> {ok, findings, warnings, summary}

CLI:
  --audit [--repo R] [--json]              extract matrix and audit all invariants
  --emit-json [--repo R]                   print the CapabilityMatrix_v1 JSON only
  --diff-repo R2 [--repo R] [--json]       feature/settings additions and removals
  --check-plan [--repo R] --engine E --geometry G --arch A --cuda C --driver D
      --quant Q --tier T [--verify-max-t N] [--env K=V]... [--json]

Exit codes:
  0  audit/plan/diff succeeded cleanly
  1  invariant finding, toolchain error, precision leak, or wrong-engine flag
  2  invalid CLI input, missing checkout, or extraction failure

Extraction is live parsing: the nv_defaults.cpp per-arch tables, the
cuda.cmake strata_pf_fp4 source list and gates, the moe_fp8_mxf_tc.cu
quant coverage lists, terminal/setup.py CUDA_SM120_SUSPECT /
CUDA_SM120_FIXED_BUILD, the settings-register.json membership, the
sm120_series.hpp / dma_batch.hpp / green_ctx.hpp compile-time gates, the
defaults_026.hpp token list and the fused_gr.cu gr_ssp4_locked placement
are all read from the tree given at --repo. Hardcoded values exist only as
fallback when a parse fails; each wired feature records gate_source
("live" or "fallback") and audit_matrix_invariants reports fallbacks.

Engine-target boundaries are kept strict: strata (the main engine),
strata-q4-lite (the separate .strata v1.1 engine built by
engine/src/q4lite/CMakeLists.txt add_executable(strata-q4-lite ...), NOT
strata with -DSTRATA_GEOMETRY=q4_lite), strata-inkling (engine/src/inkling2)
and strata-hy4 (engine/src/hy4flash).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "CapabilityMatrix_v1"
DEFAULT_REPO = Path(__file__).resolve().parents[2]
ENGINE_TARGETS = ("strata", "strata-q4-lite", "strata-inkling", "strata-hy4")
PRECISION_TIERS = ("tier1_exact", "tier2_quality_gated", "n/a")
GEOMETRY_GATES = ("q4_lite", "any")
ON_GATE_FAILURES = ("hard_error", "silent_fallback", "disabled", "stderr_warning")

# Driver floors for PTX JIT of CUDA 13.x toolkits (policy constant, not repo truth):
# a -virtual (PTX) arch built with a newer CUDA needs a newer driver; -real cubins
# only need the CUDA 13.0 floor. Newer-driver features stay advisory for real builds.
_DRIVER_PTX_FLOOR = (((13, 0), 580), ((13, 1), 590), ((13, 2), 595), ((13, 3), 610), ((13, 4), 615))

# Policy constant (not repo truth): dma_batch.hpp carries no driver reference. The
# mode-2 overlap flag path (CUDART >= 13040) needs driver 615; mode 1 has no floor.
_DMA_BATCH_MODE2_DRIVER_MIN = 615

# nv8211.hpp arch opt-in env per compute capability (nv8211_arch_env switch), plus the
# two sm_120 SKU opt-ins. Used to decide whether nv8211_main_card_flag() can be 1.
_NV8211_ARCH_ENV = {120: "STRATA_SM120_PERF", 121: "STRATA_SM121_PERF", 89: "STRATA_SM89_PERF",
                    86: "STRATA_SM86_PERF", 70: "STRATA_SM70_PERF", 60: "STRATA_SM60_PERF",
                    61: "STRATA_SM60_PERF"}

# defaults_026.hpp is_026_token() fallback (only used when that header cannot be parsed).
_DEFAULTS_026_TOKENS_FALLBACK = ("026", "0.2.6", "v0.2.6")

REQUIRED_FEATURE_FIELDS = (
    "id", "name", "engine_target", "env_switches", "registered_in_settings",
    "geometry_gate", "verify_max_t_min", "quant_formats", "precision_tier",
    "compile_gate", "runtime_gate", "default_behavior", "on_gate_failure", "evidence",
)


# ---------------------------------------------------------------------------
# small parsing helpers
# ---------------------------------------------------------------------------

def _read(repo: Path, rel: str) -> str:
    p = repo / rel
    try:
        return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
    except OSError:
        return ""


def _lines(src: str) -> list[str]:
    return src.splitlines()


def _line_of(src: str, pattern: str) -> int | None:
    for i, ln in enumerate(_lines(src), 1):
        if re.search(pattern, ln):
            return i
    return None


def _all_line_nos(src: str, pattern: str) -> list[int]:
    return [i for i, ln in enumerate(_lines(src), 1) if re.search(pattern, ln)]


def _cudart_pairs(version: int) -> list[int]:
    """CUDART_VERSION constant to [major, minor]: 13040 -> [13, 4] (maj*1000 + min*10).

    The minor digit can exceed 9 (13100 -> [13, 10]), so the minor is the
    low three digits divided by 10, not a single decimal place."""
    return [version // 1000, (version % 1000) // 10]


def parse_cuda(version: str) -> tuple[int, int, int | None]:
    m = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?$", str(version).strip())
    if not m:
        raise ValueError(f"bad CUDA version: {version!r}")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None)


def parse_driver(version: str) -> tuple[int, int, int | None]:
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?$", str(version).strip())
    if not m:
        raise ValueError(f"bad driver version: {version!r}")
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3)) if m.group(3) else None)


def parse_arch(arch: str) -> dict[str, Any]:
    """'120a-real' -> {base:120, a:True, mode:'real'}; '120-virtual' -> mode 'virtual'."""
    m = re.match(r"^(\d{2,3})(a)?(-real|-virtual)?$", str(arch).strip())
    if not m:
        raise ValueError(f"bad arch: {arch!r}")
    return {"base": int(m.group(1)), "a": bool(m.group(2)), "mode": (m.group(3) or "default").lstrip("-")}


def _driver_ptx_floor(cuda: tuple[int, int, int | None]) -> int | None:
    if cuda[0] != 13:
        return None
    floor = 580
    for (mj, mn), f in _DRIVER_PTX_FLOOR:
        if (mj, mn) <= (cuda[0], cuda[1]):
            floor = f
    return floor


def _parse_function_body(src: str, func_name: str) -> tuple[str, int]:
    """Return (function_body_text, 1_based_start_line) for the definition of func_name.

    Same extraction pattern as tools/validators/hc_soa128_contract_gate.py: balance the
    parameter parentheses, require '{' after ')', then balance braces."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.end() - 1
        pdepth = 0
        close_paren = -1
        for i in range(pos, len(src)):
            if src[i] == "(":
                pdepth += 1
            elif src[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    close_paren = i
                    break
        if close_paren == -1:
            continue
        j = close_paren + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if j >= len(src) or src[j] != "{":
            continue
        depth = 0
        end = j
        for i in range(j, len(src)):
            ch = src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        return src[m.start():end], src.count("\n", 0, m.start()) + 1
    return "", 0


# ---------------------------------------------------------------------------
# live parsers for the mutable tables
# ---------------------------------------------------------------------------

def parse_nv_defaults(src: str) -> dict[str, Any]:
    """Parse the per-arch nv_default_env() tables out of nv_defaults.cpp."""
    tables: dict[str, Any] = {}
    start = src.find("nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes, int cudart_version)")
    end = src.find("apply_nv_defaults(", start + 1) if start >= 0 else -1
    if start < 0 or end < 0:
        return tables
    body = src[start:end]
    body_lines = _lines(body)
    base_line = src.count("\n", 0, start) + 1

    branches: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    cur_cond = ""
    for i, ln in enumerate(body_lines):
        mj = re.search(r"\bmj\s*==\s*(\d+)", ln)
        if mj and ("if (" in ln or "else if" in ln):
            window = ln[mj.start():] + "\n" + (body_lines[i + 1] if i + 1 < len(body_lines) else "")
            mns = [int(x) for x in re.findall(r"mn\s*==\s*(\d+)", window)]
            current = {
                "mj": int(mj.group(1)), "mn": mns,
                "gate": None, "gate_polarity": None, "respects_defaults026": False,
                "entries": [], "conditionals": [], "guard_line": base_line + i,
            }
            branches.append(current)
            cur_cond = ""
            continue
        if current is None:
            continue
        if current["gate"] is None and re.search(r"(off|q4_arch_flag)\(\s*\"(STRATA_[A-Z0-9_]+)\"", ln):
            m = re.search(r"(off|q4_arch_flag)\(\s*\"(STRATA_[A-Z0-9_]+)\"", ln)
            current["gate"] = m.group(2)
            current["gate_polarity"] = "off_zero" if m.group(1) == "off" else "require_one"
            current["respects_defaults026"] = "defaults026" in ln
        if "if (" in ln:
            cur_cond = ln.strip()
        m = re.search(r"t\.push_back\(\{\s*\"(STRATA_[A-Z0-9_]+)\"\s*,\s*\"([^\"]*)\"", ln)
        if m:
            current["conditionals"].append({"key": m.group(1), "value": m.group(2),
                                            "line": base_line + i, "condition": cur_cond[:200]})
            continue
        m = re.search(r"\{\s*\"(STRATA_[A-Z0-9_]+)\"\s*,\s*\"([^\"]*)\"", ln)
        if m:
            current["entries"].append({"key": m.group(1), "value": m.group(2), "line": base_line + i})
    for b in branches:
        if not b["mn"]:
            continue
        name = "sm_" + str(b["mj"] * 10 + b["mn"][0])
        tables[name] = {k: v for k, v in b.items() if k != "mn"} | {"mn": b["mn"]}
    return tables


def parse_defaults_026(src: str) -> dict[str, Any]:
    """defaults_026.hpp is_026_token(): only '026', '0.2.6' and 'v0.2.6' count; '027' does not."""
    start = src.find("is_026_token")
    if start < 0:
        return {"tokens": None}
    body = src[start:src.find("}", start) + 1]
    tokens = re.findall(r'strcmp\(\s*v\s*,\s*"([^"]+)"\s*\)', body)
    return {"tokens": tokens or None, "line": src.count("\n", 0, start) + 1}


def parse_cuda_cmake(src: str) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "option_experimental_sm60_line": _line_of(src, r"option\(STRATA_EXPERIMENTAL_SM60\b"),
        "option_bw_q4_build_line": _line_of(src, r"option\(STRATA_BW_Q4_BUILD\b"),
        "mxfp8_gate_line": _line_of(src, r"cublasLt.*VERSION_GREATER_EQUAL 12\.8|VERSION_GREATER_EQUAL 12\.8.*cublasLt"),
        "mxfp8_cudart_min": None,
        "mxfp8_define_line": _line_of(src, r"add_compile_definitions\(STRATA_CUBLASLT_MXFP8=1\)"),
        "sm120_cuda13_warning_line": _line_of(src, r"VERSION_LESS 13\.0"),
        "fp4_archs_cuda13_gate_line": None,
        "fp4_cudart_min": None,
        "strata_pf_fp4_sources": [],
        "strata_pf_fp4_line": None,
        "fp4_archs_120a_line": _line_of(src, r"list\(APPEND _strata_fp4_archs 120a-real 121a-real\)"),
    }
    if facts["mxfp8_gate_line"]:
        m = re.search(r"VERSION_GREATER_EQUAL (\d+)\.(\d+)", _lines(src)[facts["mxfp8_gate_line"] - 1])
        if m:
            facts["mxfp8_cudart_min"] = [int(m.group(1)), int(m.group(2))]
    m = re.search(r"add_library\(strata_pf_fp4 STATIC ([^)]+)\)", src)
    if m:
        srcs = [s.strip() for s in m.group(1).split() if s.strip()]
        facts["strata_pf_fp4_sources"] = srcs
        facts["strata_pf_fp4_line"] = _line_of(src, r"add_library\(strata_pf_fp4 STATIC")
    for i, ln in enumerate(_lines(src), 1):
        if "VERSION_GREATER_EQUAL" in ln:
            window = "\n".join(_lines(src)[max(0, i - 4):i + 4])
            if "_strata_fp4_archs" in window or "fp4" in window:
                m = re.search(r"VERSION_GREATER_EQUAL (\d+)\.(\d+)", ln)
                if m:
                    facts["fp4_archs_cuda13_gate_line"] = i
                    facts["fp4_cudart_min"] = [int(m.group(1)), int(m.group(2))]
                    break
    return facts


def parse_sm120_series(src: str) -> dict[str, Any]:
    out: dict[str, Any] = {"ple_batch_default": None, "df_ple_default": None}
    for name in ("ple_batch_default", "df_ple_default"):
        start = src.find(f"inline bool {name}(")
        if start < 0:
            continue
        end = src.find("\n}", start)
        body = src[start:end + 2] if end >= 0 else src[start:start + 400]
        lo = re.search(r"cudart_version >= (\d+)", body)
        hi = re.search(r"cudart_version < (\d+)", body)
        out[name] = {
            "cudart_min": int(lo.group(1)) if lo else None,
            "cudart_max_excl": int(hi.group(1)) if hi else None,
            "requires_sm120": "is_sm120" in body,
            "requires_cuda_not_hip": "!hip" in body,
            "line": src.count("\n", 0, start) + 1,
        }
    return out


def parse_dma_batch(src: str) -> dict[str, Any]:
    """Mode-aware floors from dma_batch.hpp.

    mode 1 (any batch_mode != 0) is guarded by the outer CUDART_VERSION >= 13000 #if;
    mode 2 (the overlap flag) adds an inner CUDART_VERSION >= 13040 #if. A build below
    a mode's floor never compiles that mode's code path, so a higher plan value
    degrades: at 13.0.x STRATA_DMA_BATCH=2 runs the mode-1 batch path with no overlap
    flag. The header carries no driver reference; the mode-2 driver floor is a labeled
    policy constant (see _DMA_BATCH_MODE2_DRIVER_MIN)."""
    modes: list[dict[str, Any]] = []
    stack: list[int] = []
    for i, ln in enumerate(_lines(src), 1):
        m = re.search(r"#if\b.*CUDART_VERSION >= (\d+)", ln)
        if m:
            stack.append(int(m.group(1)))
            continue
        if re.search(r"#endif", ln):
            if stack:
                stack.pop()
            continue
        if re.search(r"batch_mode != 0", ln):
            modes.append({"mode": 1, "cudart_min": stack[-1] if stack else None, "line": i})
            continue
        m = re.search(r"batch_mode == (\d+)", ln)
        if m and int(m.group(1)) > 0:  # batch_mode == 0 is the off path, not a mode
            modes.append({"mode": int(m.group(1)), "cudart_min": stack[-1] if stack else None, "line": i})
    return {"modes": modes, "driver_ref_in_source": bool(re.search(r"driver >= \d+", src)),
            "header": "engine/include/strata/core/dma_batch.hpp"}


def parse_green_ctx(src: str) -> dict[str, Any]:
    if not src:
        return {}
    return {
        "cudart_min": next((int(m.group(1)) for m in re.finditer(r"CUDART_VERSION >= (\d+)", src)), None),
        "cudart_min_line": _line_of(src, r"CUDART_VERSION >= \d+.*CUDA_VERSION >= \d+|CUDART_VERSION >= \d+"),
        "driver_min": next((int(m.group(1)) for m in re.finditer(r"driver >= (\d+)", src)), None),
        "driver_min_line": _line_of(src, r"driver >= \d+"),
        # the symbol-load site, not any other occurrence of the symbol name
        # (green_ctx.hpp carries the string in error messages first)
        "dlsym_line": _line_of(src, r"load_sym\([^)]*\"cuGreenCtxCreate\"\)|GetProcAddress\([^)]*\"cuGreenCtxCreate\"\)"),
    }


def parse_gr_lock(src: str) -> dict[str, Any]:
    """The contraction-drift lock must sit INSIDE gr_down_q8_fast_kernel.

    On commit 3a91848c1 the gr_ssp4_locked helper existed (used by other kernels)
    while gr_down_q8_fast_kernel itself was still unlocked; only 8f9a4a315 locked
    that kernel. A bare 'gr_ssp4_locked appears somewhere' check is a false negative
    trap, so the kernel body is extracted and searched."""
    helper_line = _line_of(src, r"float gr_ssp4_locked\(")
    body, line = _parse_function_body(src, "gr_down_q8_fast_kernel")
    return {
        "gr_ssp4_locked": helper_line is not None,
        "gr_ssp4_locked_line": helper_line,
        "gr_down_q8_fast_kernel_line": line or None,
        "gr_down_q8_fast_kernel_locked": bool(body) and "gr_ssp4_locked(" in body,
    }


def parse_moe_fp8_coverage(src: str) -> dict[str, Any]:
    out: dict[str, Any] = {"dev_state_line": _line_of(src, r"const DevState& dev_state\(\)")}
    for name, key in (("gu_covered_base", "gu"), ("d_covered_base", "d")):
        start = src.find(f"bool {name}(int t)")
        if start < 0:
            out[key] = []
            continue
        end = src.find("}", start)
        body = src[start:end] if end >= 0 else ""
        types = sorted({t.lower() for t in re.findall(r"T_([A-Z0-9_]+)", body)})
        out[key] = types
        out[key + "_line"] = src.count("\n", 0, start) + 1
    return out


def parse_setup_py(src: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m = re.search(r"CUDA_SM120_SUSPECT = \((\d+),\s*(\d+)\)", src)
    if m:
        out["suspect"] = [int(m.group(1)), int(m.group(2))]
        out["suspect_line"] = src.count("\n", 0, m.start()) + 1
    m = re.search(r"CUDA_SM120_FIXED_BUILD = (\d+)", src)
    if m:
        out["fixed_build"] = int(m.group(1))
        out["fixed_build_line"] = src.count("\n", 0, m.start()) + 1
    return out


def parse_settings_register(src: str) -> set[str]:
    if not src:
        return set()
    try:
        data = json.loads(src)
    except json.JSONDecodeError:
        return set()
    settings = data.get("settings") if isinstance(data, dict) else None
    if isinstance(settings, list):
        return {e.get("name", "") for e in settings if isinstance(e, dict)}
    if isinstance(settings, dict):
        return set(settings)
    return set()


# ---------------------------------------------------------------------------
# feature catalog (static knowledge of what to look for; all facts are live)
# ---------------------------------------------------------------------------

def _catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": "STRATA_PF_MXFP8_MOE",
            "name": "MXFP8 MoE fused prompt experts (Blackwell mxf8f6f4 TC, strata_pf_fp4)",
            "engine_target": "strata", "env_switches": ["STRATA_PF_MXFP8_MOE"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "coverage",
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "silent_fallback",
            "default_behavior": ("moe_fp8_mxf_tc.cu is compiled inside the strata_pf_fp4 static library "
                                 "(engine/cmake/backends/cuda.cmake), so it inherits that target's gates: "
                                 "CMake CUDA >= 13.0 and 120a-real/121a-real only. Any other toolchain or "
                                 "arch links the moe_fp8_mxf_tc_absent.cpp stubs and the env value does "
                                 "nothing (silent fallback). The cuBLASLt STRATA_CUBLASLT_MXFP8 define "
                                 "belongs to the dense path (STRATA_PF_MXFP8 / gemm_mxfp8.cuh), not to "
                                 "this file. Coverage is the live gu_covered_base/d_covered_base type "
                                 "lists in moe_fp8_mxf_tc.cu; NVFP4 is not covered."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": True, "cudart_min": [13, 0],
                             "target": "strata_pf_fp4",
                             "cmake_option": "strata_pf_fp4 target (CUDA_ARCHITECTURES 120a-real/121a-real, CMake CUDA >= 13.0)"},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None,
                             "driver_min": None, "driver_gate": None},
            "wire": "fp4",
            "probe_files": ["engine/src/prefill/moe_fp8_mxf_tc.cu", "engine/src/prefill/prefill.cpp"],
            "evidence": [
                ("engine/cmake/backends/cuda.cmake", r"add_library\(strata_pf_fp4 STATIC"),
                ("engine/src/prefill/moe_fp8_mxf_tc.cu", r"getenv\(\"STRATA_PF_MXFP8_MOE\"\)"),
                ("engine/src/prefill/prefill.cpp", r"STRATA_PF_MXFP8_MOE=0 disables"),
                ("engine/cmake/backends/cuda.cmake", r"moe_fp8_mxf_tc_absent\.cpp"),
            ],
        },
        {
            "id": "STRATA_PF_MXFP8",
            "name": "MXFP8 dense prefill GEMM (cuBLASLt VEC32_UE8M0)",
            "engine_target": "strata", "env_switches": ["STRATA_PF_MXFP8"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "disabled",
            "default_behavior": ("opt-in dense-path cuBLASLt MXFP8 (engine/src/prefill/gemm_mxfp8.cuh): "
                                 "compiled in only when CMake sees CUDA >= 12.8 with cuBLASLt "
                                 "(STRATA_CUBLASLT_MXFP8=1), and a runtime compute-capability check "
                                 "admits sm_120/sm_121 only. The E4M3 3-bit mantissa can perturb greedy "
                                 "logits on Q8_0/BF16 dense layers, so it stays opt-in."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [12, 8],
                             "target": None,
                             "cmake_option": "STRATA_CUBLASLT_MXFP8 (cuBLASLt, CMake CUDA >= 12.8)"},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": [120, 121], "driver_api": None,
                             "driver_min": None, "driver_gate": None},
            "wire": "mxfp8",
            "probe_files": ["engine/src/prefill/gemm_mxfp8.cuh"],
            "evidence": [
                ("engine/src/prefill/gemm_mxfp8.cuh", r"getenv\(\"STRATA_PF_MXFP8\"\)"),
                ("engine/cmake/backends/cuda.cmake", r"add_compile_definitions\(STRATA_CUBLASLT_MXFP8=1\)"),
            ],
        },
        {
            "id": "STRATA_PREFILL_NVFP4",
            "name": "native sm_120/121a mxf4nvf4 NVFP4 prefill (w4a4)",
            "engine_target": "strata", "env_switches": ["STRATA_PREFILL_NVFP4"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "silent_fallback",
            "tier2_values": ["w4a4"],
            "quant_family": ["nvfp4"],
            # only the resolved value w4a4 selects the strata_pf_fp4 W4A4 path;
            # w4a8 (and unset) run through the sm_80+ moe_fused_iq int8 kernels
            "value_gates": ["w4a4"],
            "default_behavior": ("nv_defaults.cpp auto-injects STRATA_PREFILL_NVFP4=w4a4 on the sm_100, "
                                 "sm_120 and sm_121 tables (gated by STRATA_SM100_PERF/STRATA_SM120_PERF/"
                                 "STRATA_SM121_PERF and STRATA_DEFAULTS=026). Per "
                                 "nvfp4_prefill_mode.hpp only the resolved value w4a4 selects the quality-gated "
                                 "FusedW4A4 path; w4a8 (and unset) resolve to FusedW4A8 and fp16 to "
                                 "LegacyMmqOrF16, which avoid W4A4. The auto-injection only matters on "
                                 "NVFP4-family quants; on other quants it is inert. The strata_pf_fp4 "
                                 "library only compiles the real kernels for 120a-real/121a-real with "
                                 "CMake CUDA >= 13.0; anything else links the *_absent.cpp stubs and the "
                                 "env value does nothing (silent fallback)."),
            "compile_gate": {"arch_min": 120, "requires_a_suffix": True, "cudart_min": [13, 0],
                             "target": "strata_pf_fp4",
                             "cmake_option": "strata_pf_fp4 target (CUDA_ARCHITECTURES 120a-real/121a-real, CMake CUDA >= 13.0)"},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None,
                             "driver_min": None, "driver_gate": None},
            "wire": "fp4",
            "probe_files": ["engine/cmake/backends/cuda.cmake", "engine/src/core/nv_defaults.cpp"],
            "evidence": [
                ("engine/cmake/backends/cuda.cmake", r"add_library\(strata_pf_fp4 STATIC"),
                ("engine/src/core/nv_defaults.cpp", r"\{\"STRATA_PREFILL_NVFP4\", \"w4a4\"\}"),
                ("engine/include/strata/prefill/nvfp4_prefill_mode.hpp", r"strcmp\(env, \"w4a4\"\)"),
            ],
        },
        {
            "id": "STRATA_HC_UPMIX",
            "name": "hyper-connection read fused up projection + mix (gr_upmix)",
            "engine_target": "strata", "env_switches": ["STRATA_HC_UPMIX"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": "auto-injected ON in the nv_defaults.cpp tables of sm_80/86/89/90/100/120/121 (per-arch perf gate applies).",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/core/nv_defaults.cpp"],
            "evidence": [("engine/src/core/nv_defaults.cpp", r"\{\"STRATA_HC_UPMIX\", \"1\"\}")],
        },
        {
            "id": "STRATA_DMA_BATCH",
            "name": "batched H2D copy mode (cudaMemcpyBatchAsync)",
            "engine_target": "strata", "env_switches": ["STRATA_DMA_BATCH"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "silent_fallback",
            "default_behavior": ("compile-time in the CUDA header engine/include/strata/core/dma_batch.hpp: "
                                 "mode 1 (any nonzero batch_mode) needs CUDART_VERSION >= 13000 and mode 2 "
                                 "(the overlap flag) needs >= 13040 plus driver >= 615 (policy constant; "
                                 "the header has no driver reference). A build below a mode's floor never "
                                 "compiles that mode's path, so at 13.0.x STRATA_DMA_BATCH=2 silently runs "
                                 "the mode-1 batch path with no overlap flag. The engine/sycl/ tree has its "
                                 "own header; a CUDA plan must not cite it."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [13, 0], "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "wire": "dma",
            "probe_files": ["engine/include/strata/core/dma_batch.hpp", "engine/src/program/generate.cpp"],
            "evidence": [
                ("engine/include/strata/core/dma_batch.hpp", r"CUDART_VERSION >= 13000"),
                ("engine/include/strata/core/dma_batch.hpp", r"CUDART_VERSION >= 13040"),
            ],
        },
        {
            "id": "STRATA_PLE_BATCH",
            "name": "prompt-path batched PLE post-ops",
            "engine_target": "strata", "env_switches": ["STRATA_PLE_BATCH"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": "ple_batch_default() in engine/include/strata/core/sm120_series.hpp: on everywhere except one toolchain, an engine built with CUDA 12.8 (CUDART_VERSION 12080..12089) on sm_120 (issues #220, #224); there it auto-disables. CUDART_VERSION is a compile-time constant of the toolkit that built the engine, never a runtime query.",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "default_fn": "ple_batch_default",
            "probe_files": ["engine/include/strata/core/sm120_series.hpp"],
            "evidence": [("engine/include/strata/core/sm120_series.hpp", r"inline bool ple_batch_default\(")],
        },
        {
            "id": "STRATA_DF_PLE",
            "name": "windowed PLE post-ops + history snapshot on verify layer 1",
            "engine_target": "strata", "env_switches": ["STRATA_DF_PLE"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": ("df_ple_default() in engine/include/strata/core/sm120_series.hpp "
                                 "(!hip && CUDART_VERSION >= 13000 && sm_120); nv_defaults.cpp auto-injects "
                                 "STRATA_DF_PLE=1 on sm_120 only when that holds AND nv8211_main_card_flag() "
                                 "!= 0 (nv_defaults.cpp:254), which is opt-in via the nv8211.hpp rules. "
                                 "Distinct from STRATA_PLE_BATCH: different function, different gate, "
                                 "different switch."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [13, 0], "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "default_fn": "df_ple_default",
            "wire": "df_ple",
            "probe_files": ["engine/include/strata/core/sm120_series.hpp", "engine/src/core/nv_defaults.cpp"],
            "evidence": [
                ("engine/include/strata/core/sm120_series.hpp", r"inline bool df_ple_default\("),
                ("engine/src/core/nv_defaults.cpp", r"df_ple_default\(cudart_version"),
            ],
        },
        {
            "id": "STRATA_Q4_MONOMOE",
            "name": "Q4 monomoe routing (q4-lite engine only)",
            "engine_target": "strata-q4-lite", "env_switches": ["STRATA_Q4_MONOMOE"],
            "geometry_gate": "q4_lite", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "disabled",
            "default_behavior": "belongs to the separate strata-q4-lite engine (engine/src/q4lite/CMakeLists.txt add_executable(strata-q4-lite ...), the .strata v1.1 Qwen4-35B-A3B engine); passing it to --engine strata is a wrong-engine-target flag. q4_engine.cu branches on CUDART_VERSION >= 13000 for the WHILE-loop conditional graph node.",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/q4lite/q4_arch_switches.hpp", "engine/src/q4lite/CMakeLists.txt"],
            "evidence": [
                ("engine/src/q4lite/q4_arch_switches.hpp", r"STRATA_Q4_MONOMOE"),
                ("engine/src/q4lite/CMakeLists.txt", r"add_executable\(strata-q4-lite\b"),
            ],
        },
        {
            "id": "STRATA_GREEN_PREFILL_SMS",
            "name": "green-context prefill SM budget",
            "engine_target": "strata", "env_switches": ["STRATA_GREEN_PREFILL_SMS"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "stderr_warning",
            "default_behavior": "needs the CUDA driver green-context APIs (dlsym cuGreenCtx*), driver >= 550 and CUDART_VERSION >= 12040 at compile time; unset or <= 0 disables. No arithmetic change (scheduling only).",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [12, 4], "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": "cuGreenCtx* (dlsym libcuda)", "driver_min": 550, "driver_gate": None},
            "wire": "green",
            "probe_files": ["engine/include/strata/core/green_ctx.hpp", "engine/src/program/generate.cpp"],
            "evidence": [
                ("engine/include/strata/core/green_ctx.hpp", r"CUDART_VERSION >= 12040"),
                ("engine/include/strata/core/green_ctx.hpp", r"driver >= 550"),
                ("engine/include/strata/core/green_ctx.hpp", r"load_sym\([^)]*\"cuGreenCtxCreate\"\)|GetProcAddress\([^)]*\"cuGreenCtxCreate\"\)"),
            ],
        },
        {
            "id": "STRATA_SLOT_KV_ELASTIC",
            "name": "elastic per-slot KV via driver VMM",
            "engine_target": "strata", "env_switches": ["STRATA_SLOT_KV_ELASTIC"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": "opt-in; one of the two driver-VMM-gated paths (the other is --vram-elastic). Resolves cuMemMap/cuMemCreate through engine/src/core/vmm.cpp; without the driver VMM APIs it stays off.",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": "cuMemMap VMM (vmm.cpp)", "driver_min": None, "driver_gate": True},
            "probe_files": ["engine/include/strata/core/slot_kv_vmm.hpp", "engine/src/core/vmm.cpp", "engine/src/program/generate.cpp"],
            "evidence": [
                ("engine/include/strata/core/slot_kv_vmm.hpp", r"STRATA_SLOT_KV_ELASTIC"),
                ("engine/src/core/vmm.cpp", r"cuMemMap|cuMemCreate"),
            ],
        },
        {
            "id": "STRATA_SLOT_SLIM",
            "name": "slim batch-slot session state",
            "engine_target": "strata", "env_switches": ["STRATA_SLOT_SLIM"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": "strictly opt-in memory layout switch (engine/include/strata/program/slot_slim.hpp). NOT driver-VMM-gated: driver_gate must stay null.",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/include/strata/program/slot_slim.hpp", "engine/src/program/generate.cpp"],
            "evidence": [("engine/include/strata/program/slot_slim.hpp", r"STRATA_SLOT_SLIM")],
        },
        {
            "id": "STRATA_SHARED_KV_POOL",
            "name": "shared KV pool with prefix COW",
            "engine_target": "strata", "env_switches": ["STRATA_SHARED_KV_POOL"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": "opt-in pool switch (engine/include/strata/core/shared_kv_pool.hpp). NOT driver-VMM-gated: driver_gate must stay null.",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/include/strata/core/shared_kv_pool.hpp", "engine/src/program/generate.cpp"],
            "evidence": [("engine/include/strata/core/shared_kv_pool.hpp", r"STRATA_SHARED_KV_POOL=1")],
        },
        {
            "id": "STRATA_CUDA_STACK_BYTES",
            "name": "per-thread CUDA ABI call stack limit",
            "engine_target": "strata", "env_switches": ["STRATA_CUDA_STACK_BYTES"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "stderr_warning",
            "default_behavior": "opt-in integer bytes; parsed once at context creation in engine/src/program/generate.cpp, non-integer values are ignored with a stderr line. No arithmetic effect.",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/program/generate.cpp"],
            "evidence": [("engine/src/program/generate.cpp", r"getenv\(\"STRATA_CUDA_STACK_BYTES\"\)")],
        },
        {
            "id": "STRATA_DF2_SM120_GEMM",
            "name": "DFlash2 sm_120 GEMM path",
            "engine_target": "strata", "env_switches": ["STRATA_DF2_SM120_GEMM"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": ("opt-in sm_120 GEMM path in engine/src/kernels/cuda/dflash2.cu; the "
                                 "dispatch comments document 0-ULP bitwise identity (v17/v1), and the "
                                 "runtime gate is strictly sm_120 (df2_dev_is_sm120_hw excludes sm_86, "
                                 "sm_89 and sm_121), so arch_exact_or_min 120 must be enforced."),
            "compile_gate": {"arch_min": 120, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": 120, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/kernels/cuda/dflash2.cu"],
            "evidence": [
                ("engine/src/kernels/cuda/dflash2.cu", r"STRATA_DF2_SM120_GEMM"),
                ("engine/src/kernels/cuda/dflash2.cu", r"0-ULP bitwise identical to v17"),
                ("engine/src/kernels/cuda/dflash2.cu", r"0-ULP bitwise identical to v1,"),
                ("engine/src/kernels/cuda/dflash2.cu", r"strictly sm_120 .* excludes sm_86, sm_89, sm_121"),
            ],
        },
        {
            "id": "STRATA_SM120_PERF",
            "name": "master opt-out for the sm_120 nv_defaults table",
            "engine_target": "strata", "env_switches": ["STRATA_SM120_PERF"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "n/a", "on_gate_failure": "disabled",
            "default_behavior": "STRATA_SM120_PERF=0 removes the whole sm_120 nv_defaults.cpp table (as does STRATA_DEFAULTS=026).",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/core/nv_defaults.cpp"],
            "evidence": [("engine/src/core/nv_defaults.cpp", r"off\(\"STRATA_SM120_PERF\"\)")],
        },
        {
            "id": "STRATA_NVFP4_DEC_SM120",
            "name": "native sm_120 hardware FP4 decode kernels",
            "engine_target": "strata", "env_switches": ["STRATA_NVFP4_DEC_SM120"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            # the NVFP4 decode kernels only ever run on NVFP4 weights, so the
            # switch is inert on any other quant family
            "quant_family": ["nvfp4"],
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "silent_fallback",
            "default_behavior": ("nvfp4_decode_sm120.cu is compiled inside the strata_pf_fp4 static "
                                 "library (same gates as STRATA_PF_MXFP8_MOE: CMake CUDA >= 13.0, "
                                 "120a-real/121a-real only); other toolchains link the "
                                 "nvfp4_decode_sm120_absent.cpp stubs and the env value does nothing."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": True, "cudart_min": [13, 0],
                             "target": "strata_pf_fp4",
                             "cmake_option": "strata_pf_fp4 target (CUDA_ARCHITECTURES 120a-real/121a-real, CMake CUDA >= 13.0)"},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "wire": "fp4",
            "probe_files": ["engine/src/kernels/cuda/nvfp4_decode_sm120.cu"],
            "evidence": [
                ("engine/src/kernels/cuda/nvfp4_decode_sm120.cu", r"getenv\(\"STRATA_NVFP4_DEC_SM120\"\)"),
                ("engine/cmake/backends/cuda.cmake", r"nvfp4_decode_sm120_absent\.cpp"),
            ],
        },
        {
            "id": "STRATA_HC_SOA128",
            "name": "hyper-connection SoA-128 q8 repack + fused K1/K1b kernels",
            "engine_target": "strata", "env_switches": ["STRATA_HC_SOA128"],
            "geometry_gate": "q4_lite", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "disabled",
            "default_behavior": ("opt-in STRATA_HC_SOA128=1, compiled only when STRATA_Q4_OPT is defined "
                                 "(q4_lite geometry); additionally needs hc_q8_tc_mode()==1 and a device "
                                 "with cc major >= 8 whose kernels report ptx/binary version >= 80. The "
                                 "K1/K1b path is documented 0-ULP bitwise identical to the origin/main "
                                 "default in fused_gr.cu."),
            "compile_gate": {"arch_min": 80, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/kernels/cuda/fused_gr.cu"],
            "evidence": [
                ("engine/src/kernels/cuda/fused_gr.cu", r"getenv\(\"STRATA_HC_SOA128\"\)"),
                ("engine/src/kernels/cuda/fused_gr.cu", r"ptxVersion >= 80"),
                ("engine/src/kernels/cuda/fused_gr.cu", r"0-ULP bitwise identical to gr_down_q8_fast_kernel"),
            ],
        },
        {
            "id": "STRATA_BF16_TC_DSM_KS",
            "name": "BF16 tensor-core DSM-cluster split-K GEMM (bf16_gemm_tc_dsm_ks_kernel)",
            "engine_target": "strata", "env_switches": ["STRATA_BF16_TC_KS"],
            "geometry_gate": "any", "verify_max_t_min": 16, "quant": "any",
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "silent_fallback",
            "default_behavior": ("bf16_gemm_tc_dsm_ks_kernel in engine/src/kernels/cuda/native_bf16.cu "
                                 "compiles only with CUDART >= 12000, STRATA_VERIFY_MAX_T >= 16 and "
                                 "__CUDA_ARCH__ >= 900. STRATA_BF16_TC_KS=4|8 picks the cluster split; "
                                 "the reduction order is deterministic but differs from the legacy "
                                 "split-K path, so the tier is quality-gated. With --verify-max-t < 16 "
                                 "the kernel is not compiled and the value is inert."),
            "compile_gate": {"arch_min": 90, "requires_a_suffix": False, "cudart_min": [12, 0], "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/kernels/cuda/native_bf16.cu"],
            "evidence": [
                ("engine/src/kernels/cuda/native_bf16.cu", r"getenv\(\"STRATA_BF16_TC_KS\"\)"),
                ("engine/src/kernels/cuda/native_bf16.cu", r"\(CUDART_VERSION >= 12000\) && \(STRATA_VERIFY_MAX_T >= 16\)"),
                ("engine/src/kernels/cuda/native_bf16.cu", r"bf16_gemm_tc_dsm_ks_kernel"),
            ],
        },
        {
            "id": "STRATA_MTP_COND_GRAPH",
            "name": "MTP conditional CUDA-graph chain (single-card opt-in)",
            "engine_target": "strata", "env_switches": ["STRATA_MTP_COND_GRAPH"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier1_exact", "on_gate_failure": "stderr_warning",
            "default_behavior": ("engine/src/core/mtp.cpp compiles mtp_cond_graph_env() only with "
                                 "CUDART >= 12040; it hoists MTP step/pos rows and gate thresholds into "
                                 "one coalesced mapped read (data movement, same values). A capture "
                                 "failure prints a stderr line and keeps the per-step graphs."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [12, 4], "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/core/mtp.cpp"],
            "evidence": [
                ("engine/src/core/mtp.cpp", r"#if CUDART_VERSION >= 12040"),
                ("engine/src/core/mtp.cpp", r"getenv\(\"STRATA_MTP_COND_GRAPH\"\)"),
                ("engine/src/core/mtp.cpp", r"STRATA_MTP_COND_GRAPH fallback at %s"),
            ],
        },
        {
            "id": "STRATA_INK_FAST_KERNELS",
            "name": "strata-inkling opt-in fast kernel set",
            "engine_target": "strata-inkling", "env_switches": ["STRATA_INK_FAST_KERNELS"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "tier2_quality_gated", "on_gate_failure": "disabled",
            "default_behavior": ("strata-inkling (engine/src/inkling2, add_executable(strata-inkling)) "
                                 "opt-in fast kernel set; the engine documents 'answers differ slightly' "
                                 "for the faster mode, so the tier is quality-gated. Verified from source "
                                 "only; no runtime hardware gate was traced for this switch."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/inkling2/ink_main.cpp"],
            "evidence": [
                ("engine/src/inkling2/ink_main.cpp", r"STRATA_INK_FAST_KERNELS=1"),
                ("engine/src/inkling2/ink_main.cpp", r"answers differ slightly"),
                ("engine/src/inkling2/CMakeLists.txt", r"add_executable\(strata-inkling\b"),
            ],
        },
        {
            "id": "STRATA_CPUEXP_KERNEL",
            "name": "strata-hy4 CPU expert kernel ISA selection",
            "engine_target": "strata-hy4", "env_switches": ["STRATA_CPUEXP_KERNEL"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "n/a", "on_gate_failure": "stderr_warning",
            "default_behavior": ("strata-hy4 (add_executable(strata-hy4) in engine/CMakeLists.txt) CPU "
                                 "expert kernel ISA pick: avx512|avx2-vnni|avx2|lib; an unsupported or "
                                 "unavailable value prints a stderr line and the best supported kernel "
                                 "is used. Precision tier is not documented in source: the ISA variants "
                                 "may round differently (limitation noted)."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/src/hy4flash/run/hy4_cpu_experts.cpp"],
            "evidence": [
                ("engine/src/hy4flash/run/hy4_cpu_experts.cpp", r"getenv\(\"STRATA_CPUEXP_KERNEL\"\)"),
                ("engine/src/hy4flash/run/hy4_cpu_experts.cpp", r"is not supported by this CPU/OS"),
                ("engine/CMakeLists.txt", r"add_executable\(strata-hy4\b"),
            ],
        },
        {
            "id": "STRATA_BW_Q4_BUILD",
            "name": "opt-in Blackwell sm_120a-real build additions",
            "engine_target": "strata", "env_switches": [], "build_options": ["STRATA_BW_Q4_BUILD"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "n/a", "on_gate_failure": "disabled",
            "default_behavior": ("CMake option in engine/cmake/backends/cuda.cmake (default OFF); adds "
                                 "the STRATA_BW_Q4=1 build additions. A CMake build option, not a runtime "
                                 "env switch: --env STRATA_BW_Q4_BUILD=1 is not evaluated."),
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None,
                             "cmake_option": "STRATA_BW_Q4_BUILD (CMake option, default OFF)"},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/cmake/backends/cuda.cmake"],
            "evidence": [("engine/cmake/backends/cuda.cmake", r"option\(STRATA_BW_Q4_BUILD\b")],
        },
        {
            "id": "STRATA_EXPERIMENTAL_SM60",
            "name": "community Pascal/Volta (sm_60/sm_70) build",
            "engine_target": "strata", "env_switches": [], "build_options": ["STRATA_EXPERIMENTAL_SM60"],
            "geometry_gate": "any", "verify_max_t_min": None, "quant": "any",
            "precision_tier": "n/a", "on_gate_failure": "hard_error",
            "default_behavior": ("CMake option in engine/cmake/backends/cuda.cmake (default OFF); without "
                                 "it, arch below sm_75 is a FATAL_ERROR. Needs a CUDA 12.x toolkit (CUDA "
                                 "13 dropped sm_60/sm_70). A CMake build option, not a runtime env "
                                 "switch: --env STRATA_EXPERIMENTAL_SM60=1 is not evaluated."),
            "compile_gate": {"arch_min": 60, "requires_a_suffix": False, "cudart_min": None, "target": None,
                             "cmake_option": "STRATA_EXPERIMENTAL_SM60 (CMake option, default OFF)"},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": None},
            "probe_files": ["engine/cmake/backends/cuda.cmake"],
            "evidence": [("engine/cmake/backends/cuda.cmake", r"option\(STRATA_EXPERIMENTAL_SM60\b")],
        },
    ]


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------

def _live_gates(wire: str | None, cmake_facts: dict, dma_facts: dict,
                green_facts: dict, sm120_facts: dict) -> dict[str, Any] | None:
    """Parsed live gate values for a wired feature; None when parsing failed."""
    if wire == "fp4":
        v = cmake_facts.get("fp4_cudart_min")
        if v and cmake_facts.get("fp4_archs_cuda13_gate_line"):
            return {"cudart_min": list(v), "requires_a_suffix": True}
        return None
    if wire == "mxfp8":
        v = cmake_facts.get("mxfp8_cudart_min")
        if v and cmake_facts.get("mxfp8_gate_line"):
            return {"cudart_min": list(v)}
        return None
    if wire == "dma":
        m1 = next((m for m in dma_facts.get("modes", []) if m.get("mode") == 1 and m.get("cudart_min")), None)
        if m1:
            return {"cudart_min": _cudart_pairs(m1["cudart_min"])}
        return None
    if wire == "df_ple":
        v = (sm120_facts.get("df_ple_default") or {}).get("cudart_min")
        if v:
            return {"cudart_min": _cudart_pairs(v)}
        return None
    if wire == "green":
        out: dict[str, Any] = {}
        if green_facts.get("cudart_min"):
            out["cudart_min"] = _cudart_pairs(green_facts["cudart_min"])
        if green_facts.get("driver_min"):
            out["driver_min"] = green_facts["driver_min"]
        return out or None
    return None


def extract_capability_matrix(repo_root: str | Path) -> dict[str, Any]:
    repo = Path(repo_root)
    cuda_cmake = _read(repo, "engine/cmake/backends/cuda.cmake")
    nv_defaults = _read(repo, "engine/src/core/nv_defaults.cpp")
    sm120 = _read(repo, "engine/include/strata/core/sm120_series.hpp")
    dma = _read(repo, "engine/include/strata/core/dma_batch.hpp")
    green = _read(repo, "engine/include/strata/core/green_ctx.hpp")
    moe = _read(repo, "engine/src/prefill/moe_fp8_mxf_tc.cu")
    gemm = _read(repo, "engine/src/prefill/gemm_mxfp8.cuh")
    nvfp4_dec = _read(repo, "engine/src/kernels/cuda/nvfp4_decode_sm120.cu")
    native_bf16 = _read(repo, "engine/src/kernels/cuda/native_bf16.cu")
    mtp = _read(repo, "engine/src/core/mtp.cpp")
    ink_main = _read(repo, "engine/src/inkling2/ink_main.cpp")
    hy4_cpu = _read(repo, "engine/src/hy4flash/run/hy4_cpu_experts.cpp")
    defaults026_src = _read(repo, "engine/include/strata/core/defaults_026.hpp")
    setup_py = _read(repo, "terminal/setup.py")
    settings_src = _read(repo, "terminal/data/settings-register.json")
    q4_cmake = _read(repo, "engine/src/q4lite/CMakeLists.txt")
    generate = _read(repo, "engine/src/program/generate.cpp")

    sources = {
        "engine/cmake/backends/cuda.cmake": cuda_cmake,
        "engine/src/core/nv_defaults.cpp": nv_defaults,
        "engine/include/strata/core/sm120_series.hpp": sm120,
        "engine/include/strata/core/dma_batch.hpp": dma,
        "engine/include/strata/core/green_ctx.hpp": green,
        "engine/src/prefill/moe_fp8_mxf_tc.cu": moe,
        "engine/src/prefill/gemm_mxfp8.cuh": gemm,
        "engine/src/kernels/cuda/nvfp4_decode_sm120.cu": nvfp4_dec,
        "engine/src/kernels/cuda/native_bf16.cu": native_bf16,
        "engine/src/core/mtp.cpp": mtp,
        "engine/src/inkling2/ink_main.cpp": ink_main,
        "engine/src/hy4flash/run/hy4_cpu_experts.cpp": hy4_cpu,
        "engine/include/strata/core/defaults_026.hpp": defaults026_src,
        "terminal/setup.py": setup_py,
        "terminal/data/settings-register.json": settings_src,
        "engine/src/q4lite/CMakeLists.txt": q4_cmake,
        "engine/src/program/generate.cpp": generate,
    }
    missing = sorted(p for p, s in sources.items() if not s)

    cmake_facts = parse_cuda_cmake(cuda_cmake)
    nv_tables = parse_nv_defaults(nv_defaults)
    sm120_facts = parse_sm120_series(sm120)
    dma_facts = parse_dma_batch(dma)
    green_facts = parse_green_ctx(green)
    moe_facts = parse_moe_fp8_coverage(moe)
    setup_facts = parse_setup_py(setup_py)
    defaults026_facts = parse_defaults_026(defaults026_src)
    setting_names = parse_settings_register(settings_src)

    fused = _read(repo, "engine/src/kernels/cuda/fused_gr.cu")
    gr_facts = parse_gr_lock(fused)
    q4_engine = _read(repo, "engine/src/q4lite/q4_engine.cu")
    build_facts: dict[str, Any] = {
        "strata_pf_fp4_sources": cmake_facts["strata_pf_fp4_sources"],
        "strata_pf_fp4_line": cmake_facts["strata_pf_fp4_line"],
        "strata_pf_fp4_absent_fallback": bool(re.search(r"moe_fp4_tc_absent\.cpp", cuda_cmake)),
        "mxfp8_cublaslt_min_cuda": (".".join(map(str, cmake_facts["mxfp8_cudart_min"])) if cmake_facts["mxfp8_cudart_min"] else "12.8"),
        "mxfp8_gate_line": cmake_facts["mxfp8_gate_line"],
        "sm120_cuda_below_13_warning_line": cmake_facts["sm120_cuda13_warning_line"],
        "dma_batch_modes": dma_facts["modes"],
        "green_ctx": green_facts or None,
        "moe_fp8_coverage": {"gu": moe_facts.get("gu", []), "d": moe_facts.get("d", []),
                             "dev_state_line": moe_facts.get("dev_state_line")},
        "gr_ssp4_locked": gr_facts["gr_ssp4_locked"],
        "gr_ssp4_locked_line": gr_facts["gr_ssp4_locked_line"],
        "gr_down_q8_fast_kernel_line": gr_facts["gr_down_q8_fast_kernel_line"],
        "gr_down_q8_fast_kernel_locked": gr_facts["gr_down_q8_fast_kernel_locked"],
        "q4lite_executable_line": _line_of(q4_cmake, r"add_executable\(strata-q4-lite\b"),
        "q4_engine_conditional_graph_line": _line_of(q4_engine, r"CUDART_VERSION >= 13000"),
        "settings_register_keys": len(setting_names),
    }

    known_bad: list[dict[str, Any]] = []
    if setup_facts.get("suspect") and setup_facts.get("fixed_build"):
        known_bad.append({
            "id": "ERR_CUDA_132_SM120_MISCOMPILE",
            "cuda": f"{setup_facts['suspect'][0]}.{setup_facts['suspect'][1]}",
            "arch_base": 120, "fixed_build": setup_facts["fixed_build"],
            "evidence": [{"path": "terminal/setup.py", "line": setup_facts["suspect_line"]},
                         {"path": "terminal/setup.py", "line": setup_facts["fixed_build_line"]}],
            "message": "nvcc 13.2.x with build < fixed_build on sm_120 produced miscompiled sm_120 kernels",
        })
    known_bad.append({
        "id": "WARN_CUDA_128_SM120_PROMPT_CRASH",
        "cuda": "12.8", "arch_base": 120,
        "evidence": ([{"path": "engine/cmake/backends/cuda.cmake", "line": cmake_facts["sm120_cuda13_warning_line"]}]
                     if cmake_facts["sm120_cuda13_warning_line"] else []),
        "message": "CUDA 12.8 engines on sm_120 crashed on long prompts (issues #220, #224); STRATA_PLE_BATCH auto-disables there",
    })
    known_bad.append({
        "id": "WARN_CUDA_132_133_CONTRACTION_DRIFT",
        "cuda": ["13.2", "13.3"], "arch_min": 80,
        "evidence": ([{"path": "engine/src/kernels/cuda/fused_gr.cu", "line": build_facts["gr_down_q8_fast_kernel_line"]}]
                     if build_facts["gr_down_q8_fast_kernel_locked"] else []),
        "message": ("contraction drift when the scanned fused_gr.cu lacks gr_ssp4_locked inside "
                    "gr_down_q8_fast_kernel (a bare helper elsewhere in the file does not count; "
                    "commit 3a91848c1 had the helper while the kernel was still unlocked)"),
    })
    known_bad.append({
        "id": "DRIVER_PTX_JIT_FLOOR",
        "policy": True,
        "floors": {f"{mj}.{mn}": f for (mj, mn), f in _DRIVER_PTX_FLOOR},
        "dma_batch_mode2_driver_min": _DMA_BATCH_MODE2_DRIVER_MIN,
        "evidence": [],
        "message": "policy constant (not repo truth): PTX JIT of CUDA 13.x needs driver >= floor; -real cubins only need the 13.0 floor",
    })

    features: dict[str, Any] = {}
    for spec in _catalog():
        envs = list(spec["env_switches"])
        tokens = envs + list(spec.get("build_options") or [])
        present = False
        for pf in spec["probe_files"]:
            text = sources[pf] if pf in sources else _read(repo, pf)
            if any(tok in text for tok in tokens):
                present = True
                break
        if not present:
            continue
        feat: dict[str, Any] = {
            "id": spec["id"],
            "name": spec["name"],
            "engine_target": spec["engine_target"],
            "env_switches": envs,
            "build_options": list(spec.get("build_options") or []),
            # build options are CMake knobs: no settings membership is computed for them
            "registered_in_settings": (any(e in setting_names for e in envs) if envs else None),
            "geometry_gate": spec["geometry_gate"],
            "verify_max_t_min": spec["verify_max_t_min"],
            "quant_formats": "any",
            "precision_tier": spec["precision_tier"],
            "compile_gate": dict(spec["compile_gate"]),
            "runtime_gate": dict(spec["runtime_gate"]),
            "default_behavior": spec["default_behavior"],
            "on_gate_failure": spec["on_gate_failure"],
            "gate_source": "catalog",
            "evidence": [],
        }
        if "default_fn" in spec:
            feat["default_fn"] = spec["default_fn"]
        if "tier2_values" in spec:
            feat["tier2_values"] = list(spec["tier2_values"])
        if "quant_family" in spec:
            feat["quant_family"] = list(spec["quant_family"])
        if "value_gates" in spec:
            feat["value_gates"] = list(spec["value_gates"])
        if spec["quant"] == "coverage":
            allowed = sorted(set(moe_facts.get("gu", [])) | set(moe_facts.get("d", [])))
            feat["quant_formats"] = {"allowed": allowed, "excluded": ["nvfp4"]} if allowed else "unknown"
        wire = spec.get("wire")
        if wire is not None:
            live = _live_gates(wire, cmake_facts, dma_facts, green_facts, sm120_facts)
            if live:
                for k, val in live.items():
                    if k == "driver_min":
                        feat["runtime_gate"]["driver_min"] = val
                    else:
                        feat["compile_gate"][k] = val
                feat["gate_source"] = "live"
            else:
                feat["gate_source"] = "fallback"
            if wire == "dma":
                feat["dma_modes"] = dma_facts["modes"] or None
        ev: list[dict[str, Any]] = []
        for rel, pat in spec["evidence"]:
            ln = _line_of(sources.get(rel, ""), pat) if rel in sources else _line_of(_read(repo, rel), pat)
            if ln is not None:
                ev.append({"path": rel, "line": ln})
        feat["evidence"] = ev
        features[spec["id"]] = feat

    return {
        "schema": SCHEMA_VERSION,
        "features": features,
        "known_bad_toolchains": known_bad,
        "nv_defaults_by_arch": nv_tables,
        "sm120_series": sm120_facts,
        "defaults_026": defaults026_facts,
        "build_facts": build_facts,
        "extraction": {"files_missing": missing},
    }


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _env_on(env: dict[str, str], key: str) -> bool:
    v = env.get(key)
    return v is not None and v.strip() not in ("", "0")


def _tier2_hit(feat: dict[str, Any], value: Any) -> bool:
    """A tier2 feature leaks only when the resolved value selects its tier2 path.

    Features without tier2_values leak on any nonzero value; STRATA_PREFILL_NVFP4
    only on w4a4 (nvfp4_prefill_mode.hpp: w4a8/fp16/unset avoid W4A4)."""
    if feat.get("precision_tier") != "tier2_quality_gated":
        return False
    tv = feat.get("tier2_values")
    if tv is not None and str(value or "").strip() not in tv:
        return False
    return True


def _quant_in_family(feat: dict[str, Any], quant: str) -> bool:
    fam = feat.get("quant_family")
    if not fam:
        return True
    return any(quant == f or quant.startswith(f + "_") for f in fam)


def _nv8211_possible(env: dict[str, str], cc_base: int) -> bool:
    """Can nv8211_main_card_flag() be 1 for this plan? Encodes nv8211_rule() (nv8211.hpp):
    HIP false; all=='0' or arch=='0' false; all=='1' true; sm_120 has SKU opt-ins;
    otherwise the arch env must be '1'. The card SKU is unknown at plan time, so the
    SKU-dependent branches (measured desktop, 5070, unmeasured) are all offered."""
    def tri(name: str) -> str:
        return (env.get(name) or "").strip()

    all_env = tri("STRATA_NV8211")
    arch_name = _NV8211_ARCH_ENV.get(cc_base)
    arch_env = tri(arch_name) if arch_name else ""
    if all_env == "0" or arch_env == "0":
        return False
    if all_env == "1":
        return True
    if cc_base == 120:
        return (arch_env == "1" or tri("STRATA_SM120_5070") == "1" or tri("STRATA_SM120_UNMEASURED") == "1")
    return arch_env == "1"


def evaluate_plan(matrix: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    engine = plan.get("engine", "strata")
    geometry = plan.get("geometry", "any")
    quant = str(plan.get("quant", "")).strip().lower()
    tier = plan.get("tier", "tier1_exact")
    env = dict(plan.get("env") or {})
    cuda = parse_cuda(plan.get("cuda", "13.0.0"))
    driver = parse_driver(plan.get("driver", "580.0"))
    arch = parse_arch(plan.get("arch", "120a-real"))
    verify_max_t = plan.get("verify_max_t")

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    active: list[str] = []
    ignored: list[dict[str, Any]] = []
    wrong_engine: list[dict[str, Any]] = []
    feature_status: dict[str, Any] = {}
    features: dict[str, Any] = matrix.get("features", {})

    for fid, feat in sorted(features.items()):
        if not feat.get("env_switches"):
            continue  # CMake build option, not a runtime env switch
        env_key = feat["env_switches"][0]
        status = {"status": "inactive", "reason": "not set"}
        if _env_on(env, env_key):
            value = env[env_key]
            if feat["engine_target"] != engine:
                status = {"status": "wrong_engine",
                          "reason": f"belongs to {feat['engine_target']}, plan engine is {engine}"}
                wrong_engine.append({"id": fid, "value": value, "engine_target": feat["engine_target"],
                                     "plan_engine": engine})
            else:
                reasons: list[str] = []
                if feat["geometry_gate"] == "q4_lite" and geometry != "q4_lite":
                    reasons.append("feature needs --geometry q4_lite")
                cg = feat["compile_gate"]
                if cg.get("target") and not matrix.get("build_facts", {}).get("strata_pf_fp4_line"):
                    reasons.append(f"{cg['target']} target absent from engine/cmake/backends/cuda.cmake; "
                                   f"the *_absent.cpp stubs are linked and the env value does nothing")
                if cg.get("cudart_min") and cuda[:2] < tuple(cg["cudart_min"]):
                    reasons.append(f"needs CUDART >= {'.'.join(map(str, cg['cudart_min']))}, plan cuda {'.'.join(map(str, cuda[:2]))}")
                if cg.get("requires_a_suffix") and not (arch["base"] in (120, 121) and arch["a"]):
                    # only the W4A4 path selects the strata_pf_fp4 library. Other resolved
                    # values (e.g. STRATA_PREFILL_NVFP4=w4a8) ride the sm_80+ moe_fused_iq
                    # int8 kernels (nvfp4_prefill_mode.hpp: w4a8/unset resolve to FusedW4A8),
                    # so the a-suffix gate must not flag them
                    vg = feat.get("value_gates")
                    if not vg or str(value).strip() in vg:
                        reasons.append("strata_pf_fp4 only builds for 120a-real/121a-real; arch lacks the a suffix or is out of range")
                if cg.get("arch_min") and arch["base"] < cg["arch_min"]:
                    # like the a-suffix rule, the sm_120 floor only applies to the
                    # strata_pf_fp4 W4A4 path; other resolved values run on the
                    # sm_80+ moe_fused_iq int8 kernels (moe_fused_iq.cu dev_info)
                    vg = feat.get("value_gates")
                    if not vg or str(value).strip() in vg:
                        reasons.append(f"needs arch >= sm_{cg['arch_min']}")
                if feat["verify_max_t_min"] is not None and verify_max_t is not None and verify_max_t < feat["verify_max_t_min"]:
                    reasons.append(f"needs --verify-max-t >= {feat['verify_max_t_min']}")
                qf = feat["quant_formats"]
                if isinstance(qf, dict) and quant and quant not in qf.get("allowed", []):
                    reasons.append(f"MXFP8 coverage (gu_covered_base/d_covered_base in moe_fp8_mxf_tc.cu) excludes {quant}")
                rg = feat["runtime_gate"]
                aem = rg.get("arch_exact_or_min")
                if aem is not None and arch["base"] != aem:
                    reasons.append(f"needs exactly sm_{aem} (arch_exact_or_min, strict runtime cc check); "
                                   f"plan arch sm_{arch['base']} does not match")
                ccx = rg.get("cc_exact_any")
                if ccx and arch["base"] not in ccx:
                    reasons.append(f"runtime compute-capability check admits sm_{ccx[0]} and sm_{ccx[1]} only; "
                                   f"plan arch sm_{arch['base']} does not match")
                if rg.get("driver_min") and driver[0] < rg["driver_min"]:
                    reasons.append(f"needs driver >= {rg['driver_min']}")
                dm = feat.get("dma_modes")
                if dm:
                    try:
                        vint = int(str(value).strip())
                    except ValueError:
                        vint = None
                    if vint is not None and vint > 0:
                        # only mode 2 has its own overlap-flag path; any other nonzero value
                        # rides the mode-1 batch path (dma_batch.hpp: batch_mode != 0)
                        mode = 2 if vint == 2 else 1
                        entry = next((m for m in dm if m.get("mode") == mode), None)
                        if entry and entry.get("cudart_min"):
                            fl = _cudart_pairs(entry["cudart_min"])
                            if cuda[:2] < tuple(fl):
                                reasons.append(f"STRATA_DMA_BATCH={vint} (mode {mode}) needs CUDART >= "
                                               f"{fl[0]}.{fl[1]} (dma_batch.hpp:{entry['line']}); a build "
                                               f"below that never compiles the mode-{vint} path (mode "
                                               f"{vint} degrades to mode 1, no overlap flag)")
                        if mode == 2 and driver[0] < _DMA_BATCH_MODE2_DRIVER_MIN:
                            reasons.append(f"mode 2 needs driver >= {_DMA_BATCH_MODE2_DRIVER_MIN} "
                                           f"(policy constant; dma_batch.hpp carries no driver reference)")
                if reasons:
                    status = {"status": "unavailable", "reason": "; ".join(reasons)}
                    ignored.append({"id": fid, "value": value, "reason": status["reason"]})
                else:
                    if _tier2_hit(feat, value) and not _quant_in_family(feat, quant):
                        status["note"] = (f"inert on quant {quant or 'unset'} "
                                          f"({'/'.join(feat['quant_family'])}-family switch)")
                    status = {"status": "active", "value": value, **({"note": status["note"]} if "note" in status else {})}
                    active.append(fid)
        feature_status[fid] = status

    auto_injected = _auto_injected_defaults(matrix, plan, cuda, arch, env)

    tier2_leaks: list[dict[str, Any]] = []
    if tier == "tier1_exact":
        for fid in active:
            feat = features[fid]
            if _tier2_hit(feat, env.get(feat["env_switches"][0])) and _quant_in_family(feat, quant):
                tier2_leaks.append({"id": fid, "source": "env"})
        for entry in auto_injected:
            feat = features.get(entry["key"])
            if feat and _tier2_hit(feat, entry["value"]):
                if _quant_in_family(feat, quant):
                    tier2_leaks.append({"id": entry["key"], "source": "auto_injected"})
                else:
                    entry["note"] = (f"inert on quant {quant or 'unset'} "
                                     f"({'/'.join(feat['quant_family'])}-family switch)")

    _toolchain_errors(matrix, errors, warnings, cuda, driver, arch)

    ok = not errors and not tier2_leaks and not wrong_engine
    return {
        "schema": "PlanReport_v1",
        "ok": ok,
        "engine": engine, "geometry": geometry, "arch": arch, "cuda": cuda,
        "driver": driver, "quant": quant, "tier": tier,
        "active_features": sorted(active),
        "feature_status": feature_status,
        "silently_ignored_flags": ignored,
        "wrong_engine_target_flags": wrong_engine,
        "auto_injected_defaults": auto_injected,
        "tier2_leaks": tier2_leaks,
        "toolchain_errors": errors,
        "toolchain_warnings": warnings,
        "summary": ("PASS" if ok else "FAIL") + f" ({len(errors)} error(s), {len(tier2_leaks)} tier2 leak(s), "
                   f"{len(wrong_engine)} wrong-engine flag(s), {len(ignored)} silently ignored, "
                   f"{len(auto_injected)} auto-injected, {len(warnings)} warning(s))",
    }


def _auto_injected_defaults(matrix, plan, cuda, arch, env) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cc = arch["base"]
    mj, mn = cc // 10, cc % 10
    tokens = (matrix.get("defaults_026") or {}).get("tokens") or list(_DEFAULTS_026_TOKENS_FALLBACK)
    sd = (env.get("STRATA_DEFAULTS") or "").strip()
    for name, table in matrix.get("nv_defaults_by_arch", {}).items():
        if table["mj"] != mj or mn not in table["mn"]:
            continue
        gate = table.get("gate")
        if gate:
            gv = env.get(gate)
            if table.get("gate_polarity") == "off_zero" and (gv or "").strip() == "0":
                continue
            if table.get("gate_polarity") == "require_one" and (gv or "").strip() != "1":
                continue
        if table.get("respects_defaults026") and sd in tokens:
            continue
        for entry in table.get("entries", []):
            if entry["key"] in env:
                continue
            out.append({"key": entry["key"], "value": entry["value"], "arch": name,
                        "source": "nv_defaults.cpp", "line": entry["line"],
                        "gate": gate, "condition": None})
        for cond in table.get("conditionals", []):
            if cond["key"] in env:
                continue
            text = cond.get("condition") or ""
            if "df_ple_default" in text:
                # nv_defaults.cpp:254: df_ple_default(cudart, !hip, sm_120) AND nv8211_main_card_flag() != 0
                dfmin = ((matrix.get("sm120_series") or {}).get("df_ple_default") or {}).get("cudart_min") or 13000
                cudart_ok = cuda[0] * 1000 + cuda[1] * 10 >= dfmin
                if cudart_ok and arch["base"] == 120 and _nv8211_possible(env, arch["base"]):
                    out.append({"key": cond["key"], "value": cond["value"], "arch": name,
                                "source": "nv_defaults.cpp", "line": cond["line"],
                                "gate": gate,
                                "condition": f"df_ple_default(cudart>={dfmin}, !hip, sm_120) + nv8211_main_card_flag()!=0"})
                # when the nv8211 flag cannot be 1 the injection does not happen; other
                # conditionals (q4_opt, adapt_fetch) are not evaluated here
    return out


def _toolchain_errors(matrix, errors, warnings, cuda, driver, arch) -> None:
    known = {k.get("id"): k for k in matrix.get("known_bad_toolchains", []) if k.get("id")}
    # 1. CUDA 13.2.x sm_120 miscompile (suspect/fixed build extracted from terminal/setup.py)
    kb = known.get("ERR_CUDA_132_SM120_MISCOMPILE")
    if kb:
        mj, mn = (int(x) for x in kb["cuda"].split("."))
        if cuda[:2] == (mj, mn) and arch["base"] == kb["arch_base"] and cuda[2] is not None and cuda[2] < kb["fixed_build"]:
            errors.append({"id": "ERR_CUDA_132_SM120_MISCOMPILE",
                           "message": f"nvcc {cuda[0]}.{cuda[1]}.{cuda[2]} on sm_120: builds below {kb['fixed_build']} "
                                      f"miscompile sm_120 kernels (terminal/setup.py CUDA_SM120_SUSPECT/CUDA_SM120_FIXED_BUILD); "
                                      f"use {cuda[0]}.{cuda[1]}.{kb['fixed_build']} or newer"})
    # 2. driver vs PTX JIT (and the real-cubin advisory)
    floor = _driver_ptx_floor(cuda)
    ptx = arch["mode"] == "virtual"
    if floor is not None and cuda[:2] >= (13, 1) and ptx and driver[0] < floor:
        errors.append({"id": "ERR_DRIVER_PTX_JIT_INCOMPATIBLE",
                       "message": f"driver {driver[0]} is below the {cuda[0]}.{cuda[1]} PTX JIT floor ({floor}); "
                                  f"a -virtual (PTX) arch will not JIT on this driver. Build -real cubins or use a newer driver."})
    elif floor is not None and driver[0] < floor:
        warnings.append({"id": "WARN_DRIVER_OLDER_THAN_TOOLKIT",
                         "message": f"driver {driver[0]} is below the {cuda[0]}.{cuda[1]} feature floor ({floor}); "
                                    f"-real cubins run (CUDA {cuda[0]}.{cuda[1]}.{cuda[2] if cuda[2] is not None else 0} "
                                    f"compiles to cubins for sm_{arch['base']}{'a' if arch['a'] else ''}), but newer-driver "
                                    f"features stay unavailable. Minor-version-compat advisory only."})
    # 3. CUDA 12.8 on sm_120 prompt crash (#220, #224)
    if cuda[:2] == (12, 8) and arch["base"] == 120:
        warnings.append({"id": "WARN_CUDA_128_SM120_PROMPT_CRASH",
                         "message": "CUDA 12.8-built engines crashed in the prompt path on sm_120 (issues #220, #224); "
                                    "STRATA_PLE_BATCH auto-disables on this toolchain. Use CUDA 13.0 or newer."})
    # 4. contraction drift when gr_down_q8_fast_kernel itself lacks the locked FMA.
    # A bare gr_ssp4_locked helper elsewhere in fused_gr.cu does NOT count: commit
    # 3a91848c1 had the helper while this kernel was still unlocked (8f9a4a315 locked it).
    kb = known.get("WARN_CUDA_132_133_CONTRACTION_DRIFT")
    if kb and cuda[0] == 13 and cuda[1] in (2, 3) and arch["base"] >= kb.get("arch_min", 80):
        if not matrix.get("build_facts", {}).get("gr_down_q8_fast_kernel_locked"):
            warnings.append({"id": "WARN_CUDA_132_133_CONTRACTION_DRIFT",
                             "message": f"CUDA {cuda[0]}.{cuda[1]} on sm_{arch['base']}: the scanned fused_gr.cu has no "
                                        f"gr_ssp4_locked inside gr_down_q8_fast_kernel, so NVVM contraction order can "
                                        f"drift between toolkits (0-ULP parity at risk)."})


# ---------------------------------------------------------------------------
# invariant audit
# ---------------------------------------------------------------------------

def audit_matrix_invariants(matrix: dict[str, Any], repo_root: str | Path | None = None) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    repo = Path(repo_root) if repo_root else None

    def finding(fid: str, msg: str, feature: str | None = None) -> None:
        findings.append({"id": fid, "message": msg, "feature": feature})

    if matrix.get("schema") != SCHEMA_VERSION:
        finding("BAD_SCHEMA", f"schema is {matrix.get('schema')!r}, expected {SCHEMA_VERSION}")
    for key in ("features", "known_bad_toolchains", "nv_defaults_by_arch"):
        if key not in matrix:
            finding("MISSING_TOP_LEVEL", f"matrix lacks top-level '{key}'")
    features = matrix.get("features", {})
    for fid, feat in features.items():
        for field in REQUIRED_FEATURE_FIELDS:
            if field not in feat:
                finding("MISSING_FEATURE_FIELD", f"feature {fid} lacks '{field}'", fid)
        if feat.get("engine_target") not in ENGINE_TARGETS:
            finding("BAD_ENGINE_TARGET", f"feature {fid}: engine_target {feat.get('engine_target')!r}", fid)
        if feat.get("precision_tier") not in PRECISION_TIERS:
            finding("BAD_PRECISION_TIER", f"feature {fid}: precision_tier {feat.get('precision_tier')!r}", fid)
        if feat.get("geometry_gate") not in GEOMETRY_GATES:
            finding("BAD_GEOMETRY_GATE", f"feature {fid}: geometry_gate {feat.get('geometry_gate')!r}", fid)
        if feat.get("on_gate_failure") not in ON_GATE_FAILURES:
            finding("BAD_ON_GATE_FAILURE", f"feature {fid}: on_gate_failure {feat.get('on_gate_failure')!r}", fid)
        if not feat.get("env_switches") and not feat.get("build_options"):
            finding("EMPTY_ENV_SWITCHES", f"feature {fid} has neither env_switches nor build_options", fid)
        if feat.get("build_options") and feat.get("env_switches"):
            finding("BUILD_OPTION_AS_ENV", f"feature {fid}: CMake build option also listed as env_switches", fid)
        if feat.get("gate_source") == "fallback":
            warnings.append({"id": "FALLBACK_GATE_USED",
                             "message": f"feature {fid}: live parsing failed, hardcoded gate values kept as fallback"})
        ev = feat.get("evidence", [])
        if not ev:
            warnings.append({"id": "NO_EVIDENCE", "message": f"feature {fid} has no evidence citations"})
        for cite in ev:
            path, line = cite.get("path", ""), cite.get("line")
            if not path or path.startswith("/") or ".." in path.split("/"):
                finding("BROKEN_CITATION", f"feature {fid}: citation path {path!r} is not repo-relative", fid)
                continue
            if not isinstance(line, int) or line < 1:
                finding("BROKEN_CITATION", f"feature {fid}: citation {path}:{line!r} has no valid line", fid)
                continue
            if repo is not None:
                p = repo / path
                if not p.is_file():
                    finding("BROKEN_CITATION", f"feature {fid}: cited path {path} does not exist", fid)
                    continue
                try:
                    with p.open("r", encoding="utf-8", errors="replace") as fh:
                        n = sum(1 for _ in fh)
                except OSError:
                    n = 0
                if line > n:
                    finding("BROKEN_CITATION", f"feature {fid}: cited {path}:{line} is past end of file ({n} lines)", fid)

    # VMM truth: only --vram-elastic and STRATA_SLOT_KV_ELASTIC are driver-VMM-gated.
    for fid in ("STRATA_SLOT_SLIM", "STRATA_SHARED_KV_POOL"):
        feat = features.get(fid)
        if feat and feat.get("runtime_gate", {}).get("driver_gate"):
            finding("VMM_GATE_CONFLATION",
                    f"{fid} is tagged driver-VMM-gated; only --vram-elastic and STRATA_SLOT_KV_ELASTIC are VMM-gated", fid)

    # CUDA STRATA_DMA_BATCH must cite the CUDA header, never the engine/sycl/ twin.
    dma = features.get("STRATA_DMA_BATCH")
    if dma:
        cited = [c.get("path", "") for c in dma.get("evidence", [])]
        if any(p.startswith("engine/sycl/") for p in cited):
            finding("SYCL_PATH_FOR_CUDA_FEATURE",
                    f"STRATA_DMA_BATCH cites an engine/sycl/ path: {cited}", "STRATA_DMA_BATCH")
        elif not any(p == "engine/include/strata/core/dma_batch.hpp" for p in cited):
            finding("MISSING_CUDA_DMA_CITATION",
                    "STRATA_DMA_BATCH does not cite engine/include/strata/core/dma_batch.hpp", "STRATA_DMA_BATCH")

    # STRATA_PLE_BATCH and STRATA_DF_PLE are different switches over different gates.
    ple, df = features.get("STRATA_PLE_BATCH"), features.get("STRATA_DF_PLE")
    if ple and df:
        if ple.get("default_fn") == df.get("default_fn"):
            finding("PLE_CONFLATION",
                    f"STRATA_PLE_BATCH default_fn is {ple.get('default_fn')!r}, same as STRATA_DF_PLE", "STRATA_PLE_BATCH")
        elif ple.get("default_fn") != "ple_batch_default":
            finding("PLE_CONFLATION",
                    f"STRATA_PLE_BATCH default_fn is {ple.get('default_fn')!r}, expected 'ple_batch_default'", "STRATA_PLE_BATCH")
        if df.get("default_fn") != "df_ple_default":
            finding("PLE_CONFLATION",
                    f"STRATA_DF_PLE default_fn is {df.get('default_fn')!r}, expected 'df_ple_default'", "STRATA_DF_PLE")
    elif ple or df:
        warnings.append({"id": "PLE_FEATURE_PARTIAL", "message": "only one of STRATA_PLE_BATCH / STRATA_DF_PLE present"})

    ok = not findings
    return {
        "ok": ok,
        "findings": findings,
        "warnings": warnings,
        "summary": (f"PASS ({len(features)} features, {len(warnings)} warning(s))" if ok
                    else f"FAIL ({len(findings)} finding(s), {len(warnings)} warning(s))"),
    }


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

def diff_matrices(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    fa, fb = a.get("features", {}), b.get("features", {})
    added = sorted(set(fb) - set(fa))
    removed = sorted(set(fa) - set(fb))
    setting_changes = []
    for k in sorted(set(fa) & set(fb)):
        av, bv = fa[k].get("registered_in_settings"), fb[k].get("registered_in_settings")
        if av != bv:
            setting_changes.append({"id": k, "a": av, "b": bv})
    ta, tb = a.get("nv_defaults_by_arch", {}), b.get("nv_defaults_by_arch", {})
    return {
        "added_features": added,
        "removed_features": removed,
        "registered_in_settings_changes": setting_changes,
        "nv_defaults_tables_added": sorted(set(tb) - set(ta)),
        "nv_defaults_tables_removed": sorted(set(ta) - set(tb)),
    }


# ---------------------------------------------------------------------------
# synthetic fixture for unit tests
# ---------------------------------------------------------------------------

def synthetic_matrix() -> dict[str, Any]:
    """A small schema-complete matrix for unit negative controls."""
    def feat(fid, name, env, target="strata", tier="tier1_exact", default_fn=None,
             driver_gate=None, quant="any", evidence=("engine/src/core/nv_defaults.cpp", 1)):
        f = {
            "id": fid, "name": name, "engine_target": target, "env_switches": [env] if env else [],
            "build_options": [] if env else [fid],
            "registered_in_settings": False if env else None, "geometry_gate": "any", "verify_max_t_min": None,
            "quant_formats": quant, "precision_tier": tier, "gate_source": "catalog",
            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None, "target": None, "cmake_option": None},
            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": None, "driver_api": None, "driver_min": None, "driver_gate": driver_gate},
            "default_behavior": "synthetic fixture", "on_gate_failure": "disabled",
            "evidence": [{"path": evidence[0], "line": evidence[1]}],
        }
        if default_fn:
            f["default_fn"] = default_fn
        return f

    features = {
        "STRATA_PF_MXFP8_MOE": {**feat("STRATA_PF_MXFP8_MOE", "MXFP8 MoE", "STRATA_PF_MXFP8_MOE",
                                       tier="tier2_quality_gated"),
                                "quant_formats": {"allowed": ["q8_0", "q4_k", "q5_k", "q6_k"], "excluded": ["nvfp4"]},
                                "compile_gate": {"arch_min": None, "requires_a_suffix": True, "cudart_min": [13, 0],
                                                 "target": "strata_pf_fp4", "cmake_option": "strata_pf_fp4 target"}},
        "STRATA_PF_MXFP8": {**feat("STRATA_PF_MXFP8", "MXFP8 dense", "STRATA_PF_MXFP8", tier="tier2_quality_gated"),
                            "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [12, 8],
                                             "target": None, "cmake_option": "STRATA_CUBLASLT_MXFP8"},
                            "runtime_gate": {"arch_exact_or_min": None, "cc_exact_any": [120, 121], "driver_api": None,
                                             "driver_min": None, "driver_gate": None}},
        "STRATA_PREFILL_NVFP4": {**feat("STRATA_PREFILL_NVFP4", "NVFP4 prefill", "STRATA_PREFILL_NVFP4",
                                        tier="tier2_quality_gated"),
                                 "tier2_values": ["w4a4"], "quant_family": ["nvfp4"],
                                 "value_gates": ["w4a4"],
                                 "compile_gate": {"arch_min": 120, "requires_a_suffix": True, "cudart_min": [13, 0],
                                                  "target": "strata_pf_fp4", "cmake_option": "strata_pf_fp4 target"}},
        "STRATA_NVFP4_DEC_SM120": {**feat("STRATA_NVFP4_DEC_SM120", "nvfp4 dec sm120", "STRATA_NVFP4_DEC_SM120",
                                          tier="tier2_quality_gated"),
                                   "quant_family": ["nvfp4"],
                                   "compile_gate": {"arch_min": None, "requires_a_suffix": True, "cudart_min": [13, 0],
                                                    "target": "strata_pf_fp4", "cmake_option": "strata_pf_fp4 target"}},
        "STRATA_Q4_MONOMOE": feat("STRATA_Q4_MONOMOE", "q4-lite monomoe", "STRATA_Q4_MONOMOE",
                                  target="strata-q4-lite", tier="tier2_quality_gated"),
        "STRATA_SLOT_SLIM": feat("STRATA_SLOT_SLIM", "slot slim", "STRATA_SLOT_SLIM"),
        "STRATA_DMA_BATCH": {**feat("STRATA_DMA_BATCH", "dma batch", "STRATA_DMA_BATCH",
                                    evidence=("engine/include/strata/core/dma_batch.hpp", 68)),
                             "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": [13, 0],
                                              "target": None, "cmake_option": None},
                             "dma_modes": [{"mode": 1, "cudart_min": 13000, "line": 68},
                                           {"mode": 2, "cudart_min": 13040, "line": 78}]},
        "STRATA_DF2_SM120_GEMM": {**feat("STRATA_DF2_SM120_GEMM", "df2 sm120 gemm", "STRATA_DF2_SM120_GEMM"),
                                  "compile_gate": {"arch_min": 120, "requires_a_suffix": False, "cudart_min": None,
                                                   "target": None, "cmake_option": None},
                                  "runtime_gate": {"arch_exact_or_min": 120, "cc_exact_any": None, "driver_api": None,
                                                   "driver_min": None, "driver_gate": None}},
        "STRATA_PLE_BATCH": feat("STRATA_PLE_BATCH", "ple batch", "STRATA_PLE_BATCH",
                                 default_fn="ple_batch_default"),
        "STRATA_DF_PLE": feat("STRATA_DF_PLE", "df ple", "STRATA_DF_PLE",
                              default_fn="df_ple_default"),
        "STRATA_SM120_PERF": feat("STRATA_SM120_PERF", "sm120 perf gate", "STRATA_SM120_PERF"),
        "STRATA_BW_Q4_BUILD": {**feat("STRATA_BW_Q4_BUILD", "bw q4 build option", "",
                                      evidence=("engine/cmake/backends/cuda.cmake", 1)),
                               "compile_gate": {"arch_min": None, "requires_a_suffix": False, "cudart_min": None,
                                                "target": None, "cmake_option": "STRATA_BW_Q4_BUILD"}},
    }
    def nv_entry(env_name: str, value: str, line: int) -> dict[str, Any]:
        return {"key": env_name, "value": value, "line": line}

    return {
        "schema": SCHEMA_VERSION,
        "features": features,
        "known_bad_toolchains": [
            {"id": "ERR_CUDA_132_SM120_MISCOMPILE", "cuda": "13.2", "arch_base": 120, "fixed_build": 86,
             "evidence": [], "message": "synthetic"},
            {"id": "WARN_CUDA_132_133_CONTRACTION_DRIFT", "cuda": ["13.2", "13.3"], "arch_min": 80,
             "evidence": [], "message": "synthetic"},
        ],
        "nv_defaults_by_arch": {
            "sm_120": {"mj": 12, "mn": [0], "gate": "STRATA_SM120_PERF", "gate_polarity": "off_zero",
                       "respects_defaults026": True, "guard_line": 209,
                       "entries": [nv_entry("STRATA_PREFILL_NVFP4", "w4a4", 233),
                                   nv_entry("STRATA_HC_UPMIX", "1", 224)],
                       "conditionals": []},
        },
        "sm120_series": {"ple_batch_default": None, "df_ple_default": {"cudart_min": 13000, "line": 1}},
        "defaults_026": {"tokens": ["026", "0.2.6", "v0.2.6"], "line": 23},
        "build_facts": {"gr_ssp4_locked": True, "gr_down_q8_fast_kernel_locked": True,
                        "gr_ssp4_locked_line": 2217, "gr_down_q8_fast_kernel_line": 2564,
                        "strata_pf_fp4_line": 127, "strata_pf_fp4_sources": ["src/prefill/moe_fp4_tc.cu"],
                        "dma_batch_modes": [{"mode": 1, "cudart_min": 13000, "line": 68},
                                            {"mode": 2, "cudart_min": 13040, "line": 78}]},
        "extraction": {"files_missing": []},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _plan_from_args(args: argparse.Namespace) -> dict[str, Any]:
    env: dict[str, str] = {}
    for item in args.env or []:
        if "=" not in item:
            raise SystemExit(f"--env expects K=V, got {item!r}")
        k, _, v = item.partition("=")
        env[k] = v
    return {"engine": args.engine, "geometry": args.geometry, "arch": args.arch,
            "cuda": args.cuda, "driver": args.driver, "quant": args.quant,
            "tier": args.tier, "verify_max_t": args.verify_max_t, "env": env}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static Strata CUDA capability gate (extract, audit, evaluate).")
    ap.add_argument(
        "--repo",
        type=Path,
        default=DEFAULT_REPO,
        help="Path to a Strata checkout (read-only; default: repository root)",
    )
    ap.add_argument("--audit", action="store_true", help="extract matrix and audit all invariants")
    ap.add_argument("--emit-json", action="store_true", help="print the CapabilityMatrix_v1 JSON only")
    ap.add_argument("--diff-repo", type=Path, default=None, help="second checkout to diff against --repo")
    ap.add_argument("--check-plan", action="store_true", help="evaluate a launch plan against --repo")
    ap.add_argument("--engine", default="strata", choices=list(ENGINE_TARGETS))
    ap.add_argument("--geometry", default="any",
                    help="geometry name; free-form (any, q4_lite, q4_big, flash_next, ...); "
                         "only the q4_lite gate is evaluated, unknown names evaluate, not error")
    ap.add_argument("--arch", default="120a-real")
    ap.add_argument("--cuda", default="13.0.88", help="toolkit version, e.g. 13.2.86")
    ap.add_argument("--driver", default="580.65", help="driver version, e.g. 580.126.09")
    ap.add_argument("--quant", default="q4_k")
    ap.add_argument("--tier", default="tier1_exact", choices=["tier1_exact", "tier2_quality_gated"])
    ap.add_argument("--verify-max-t", type=int, default=None)
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--json", action="store_true", help="print the full JSON result")
    args = ap.parse_args(argv)

    if not args.repo.is_dir():
        print(f"cuda_capability_gate: --repo {args.repo} is not a directory", file=sys.stderr)
        return 2

    try:
        matrix = extract_capability_matrix(args.repo)
    except Exception as exc:  # extraction must never crash silently
        print(f"cuda_capability_gate: extraction failed: {exc}", file=sys.stderr)
        return 2

    if args.audit:
        audit = audit_matrix_invariants(matrix, args.repo)
        if args.json:
            print(json.dumps(audit, indent=2))
        else:
            print(f"cuda_capability_gate [{args.repo.resolve().name} audit]: {audit['summary']}")
            for f in audit["findings"]:
                print(f"  [ERROR] {f['id']}: {f['message']}")
            for w in audit["warnings"]:
                print(f"  [WARN]  {w['id']}: {w['message']}")
        return 0 if audit["ok"] else 1

    if args.emit_json:
        audit = audit_matrix_invariants(matrix, args.repo)
        print(json.dumps(matrix, indent=2))
        return 0 if audit["ok"] else 1

    if args.diff_repo is not None:
        if not args.diff_repo.is_dir():
            print(f"cuda_capability_gate: --diff-repo {args.diff_repo} is not a directory", file=sys.stderr)
            return 2
        other = extract_capability_matrix(args.diff_repo)
        diff = diff_matrices(matrix, other)
        if args.json:
            print(json.dumps(diff, indent=2))
        else:
            print(f"cuda_capability_gate diff [{args.repo.resolve().name} -> {args.diff_repo.resolve().name}]:")
            for k in diff["added_features"]:
                print(f"  + {k} (added)")
            for k in diff["removed_features"]:
                print(f"  - {k} (removed)")
            for sc in diff["registered_in_settings_changes"]:
                print(f"  ~ {sc['id']}: registered_in_settings {sc['a']} -> {sc['b']}")
            for k in diff["nv_defaults_tables_added"]:
                print(f"  + nv_defaults table {k} (added)")
            for k in diff["nv_defaults_tables_removed"]:
                print(f"  - nv_defaults table {k} (removed)")
            if not any((diff["added_features"], diff["removed_features"],
                        diff["registered_in_settings_changes"], diff["nv_defaults_tables_added"],
                        diff["nv_defaults_tables_removed"])):
                print("  (no differences)")
        return 0

    if not args.check_plan:
        ap.error("one of --audit, --emit-json, --diff-repo, --check-plan is required")

    try:
        plan = _plan_from_args(args)
        report = evaluate_plan(matrix, plan)
    except ValueError as exc:
        print(f"cuda_capability_gate: bad plan input: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"cuda_capability_gate [{args.repo.resolve().name} check-plan {args.engine} sm_{parse_arch(args.arch)['base']}"
              f"{'a' if parse_arch(args.arch)['a'] else ''} cuda {args.cuda} driver {args.driver} "
              f"quant {args.quant} tier {args.tier}]: {report['summary']}")
        for e in report["toolchain_errors"]:
            print(f"  [ERROR] {e['id']}: {e['message']}")
        for l in report["tier2_leaks"]:
            print(f"  [LEAK]  {l['id']} ({l['source']}): tier2_quality_gated switch active under tier1_exact")
        for w in report["wrong_engine_target_flags"]:
            print(f"  [WRONG_ENGINE] {w['id']}={w['value']}: belongs to {w['engine_target']}, plan engine is {w['plan_engine']}")
        for i in report["silently_ignored_flags"]:
            print(f"  [IGNORED] {i['id']}={i['value']}: {i['reason']}")
        for a in report["auto_injected_defaults"]:
            note = f" [{a['note']}]" if a.get("note") else ""
            print(f"  [AUTO] {a['key']}={a['value']} ({a['arch']}, {a['source']}:{a['line']}){note}")
        for w in report["toolchain_warnings"]:
            print(f"  [WARN]  {w['id']}: {w['message']}")
        if report["ok"]:
            print("  PASS")
        else:
            print("  FAIL")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
