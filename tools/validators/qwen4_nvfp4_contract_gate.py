#!/usr/bin/env python3
"""Fast offline contract gate for Qwen4 + NVFP4 EngineBuilder invariants."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


EM_DASH = "\u2014"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _strip_cpp_function_body(text: str, signature_substr: str) -> str:
    idx = text.find(signature_substr)
    if idx < 0:
        return text
    brace = text.find("{", idx)
    if brace < 0:
        return text
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[:brace] + text[i + 1:]
    return text


def _extract_cpp_function_body(text: str, signature_substr: str) -> str | None:
    idx = text.find(signature_substr)
    if idx < 0:
        return None
    brace = text.find("{", idx)
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i]
    return None


def _count_call_args(arg_text: str) -> int:
    s = arg_text.strip()
    if not s:
        return 0
    depth = 0
    count = 1
    for ch in s:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count


def audit(repo: Path) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    stage1b_warnings: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    def check_stage1b(cond: bool, msg: str) -> None:
        if not cond:
            stage1b_warnings.append(msg)

    # 1. No mxf4nvf4 MoE decode path in Nvfp4DecodePath or routed_launch.cuh.
    eb_path = repo / "engine/include/strata/execution/engine_builder.hpp"
    eb_text = read_text(eb_path)
    m_dec = re.search(r"enum\s+class\s+Nvfp4DecodePath\s*:\s*std::uint8_t\s*\{([^}]*)\}", eb_text)
    check(m_dec is not None, "engine_builder.hpp missing Nvfp4DecodePath enum")
    if m_dec is not None:
        body = m_dec.group(1)
        check("w4a8_dp4a" in body, "Nvfp4DecodePath missing w4a8_dp4a")
        check("w4a4" not in body.lower() and "mxf4" not in body.split("//")[0].lower(),
              "Nvfp4DecodePath must not expose W4A4/mxf4nvf4 MoE decode (PR #9314)")

    rl_path = repo / "engine/src/backends/cuda/routed_launch.cuh"
    rl_text = read_text(rl_path)
    check("mxf4nvf4" not in rl_text, "routed_launch.cuh must not launch mxf4nvf4 for MoE decode")

    # 2. No sm_100 bw_mxf4 leak in cuda/provider.hpp.
    cp_path = repo / "engine/src/backends/cuda/provider.hpp"
    cp_text = read_text(cp_path)
    m_bw = re.search(r"const\s+bool\s+bw_mxf4\s*=\s*([^;]+);", cp_text)
    check(m_bw is not None, "cuda/provider.hpp missing bw_mxf4 flag")
    if m_bw is not None:
        expr = m_bw.group(1)
        check("120" in expr and "121" in expr, "bw_mxf4 must allow sm_120 and sm_121")
        check("100" not in expr and "103" not in expr, "bw_mxf4 must not enable sm_100/sm_103")

    # 3. No !f.tail_off guard on fp4_ok or fp4_l in prefill.cpp.
    pf_path = repo / "engine/src/prefill/prefill.cpp"
    pf_text = read_text(pf_path)
    for var_name in ("fp4_ok", "fp4_l"):
        m_var = re.search(rf"const\s+bool\s+{var_name}\s*=\s*([^;]+);", pf_text)
        check(m_var is not None, f"prefill.cpp missing {var_name}")
        if m_var is not None:
            check("!f.tail_off" not in m_var.group(1),
                  f"prefill.cpp {var_name} must not reject tail_off != 0")

    # 4. moe_fused_iq.cu binds fp4_tc::model_has_input_scale() and passes has_input_scale to nvfp4_fused_covers(.
    mf_path = repo / "engine/src/prefill/moe_fused_iq.cu"
    mf_text = read_text(mf_path)
    check("fp4_tc::model_has_input_scale()" in mf_text,
          "moe_fused_iq.cu must read fp4_tc::model_has_input_scale()")
    m_cov = re.search(r"nvfp4_fused_covers\s*\(([^;]+)\)", mf_text)
    check(m_cov is not None, "moe_fused_iq.cu missing nvfp4_fused_covers(...) call")
    if m_cov is not None:
        args = [a.strip() for a in m_cov.group(1).split(",")]
        check(len(args) >= 5 and ("has_input_scale" in args[4] or "model_has_input_scale" in args[4]),
              "moe_fused_iq.cu nvfp4_fused_covers call must pass has_input_scale as 5th argument")

    # 5. dense_fp4_tc.hpp declares weight_scale_2.
    df_path = repo / "engine/include/strata/prefill/dense_fp4_tc.hpp"
    check("weight_scale_2" in read_text(df_path),
          "dense_fp4_tc.hpp must declare weight_scale_2 parameter")

    # 6. generate.cpp calls compile_engine( and nvfp4_layer_is_sensitive(.
    gen_path = repo / "engine/src/program/generate.cpp"
    gen_text = read_text(gen_path)
    check("compile_engine(" in gen_text, "generate.cpp must call compile_engine(")
    check("nvfp4_layer_is_sensitive(" in gen_text, "generate.cpp must guard nvfp4_layer_is_sensitive(")

    # 7. qwen4/descriptor.hpp enables supports_nvfp4 = true and gguf-pack.
    qd_path = repo / "engine/include/strata/models/qwen4/descriptor.hpp"
    qd_text = read_text(qd_path)
    check("supports_nvfp4" in qd_text and "true" in qd_text,
          "qwen4/descriptor.hpp must set supports_nvfp4 = true")
    check("gguf-pack" in qd_text, "qwen4/descriptor.hpp must declare gguf-pack")

    # 8. converter/conversion/__init__.py registers Qwen4Moe*.
    cv_path = repo / "engine/third_party/strata-gguf-py/converter/conversion/__init__.py"
    cv_text = read_text(cv_path)
    check("Qwen4Moe" in cv_text, "converter/conversion/__init__.py must register Qwen4Moe*")

    # 9. Zero em-dashes in new Qwen4/NVFP4 files.
    new_files = [
        "engine/include/strata/quant/nvfp4_math.hpp",
        "engine/include/strata/execution/qwen4_engine.hpp",
        "engine/include/strata/execution/cpu_nvfp4_adapter.hpp",
        "engine/tests/core/qwen4_nvfp4_e2e_cpu_test.cpp",
        "tools/validators/qwen4_nvfp4_contract_gate.py",
        "validators.toml",
    ]
    for rel in new_files:
        p = repo / rel
        if p.exists():
            check(EM_DASH not in read_text(p), f"{rel} contains forbidden em-dash (U+2014)")

    # 10. Metal kStubManifest matches engine/metal/src/engine/stubs*.cpp 1:1.
    mp_path = repo / "engine/src/backends/metal/provider.hpp"
    mp_text = read_text(mp_path)
    m_man = re.search(r"kStubManifest\s*\{\{(.*?)\}\};", mp_text, re.S)
    check(m_man is not None, "metal/provider.hpp missing kStubManifest array")
    if m_man is not None:
        manifest_paths = set(re.findall(r'"(engine/metal/src/engine/stubs[^"]*\.cpp)"', m_man.group(1)))
        disk_paths = {
            f"engine/metal/src/engine/{p.name}"
            for p in (repo / "engine/metal/src/engine").glob("stubs*.cpp")
        }
        missing_in_manifest = sorted(disk_paths - manifest_paths)
        missing_on_disk = sorted(manifest_paths - disk_paths)
        check(
            not missing_in_manifest and not missing_on_disk,
            f"Metal kStubManifest out of sync with disk: missing_in_manifest={missing_in_manifest} "
            f"missing_on_disk={missing_on_disk}",
        )

    # 11. Every header under backends/ and execution/ mentioning DeviceCapabilities pushes the macro.
    dc_headers = sorted(
        list((repo / "engine/include/strata/backends").glob("*.hpp"))
        + list((repo / "engine/include/strata/execution").glob("*.hpp"))
    )
    for hdr in dc_headers:
        htext = read_text(hdr)
        if "DeviceCapabilities" in htext:
            rel = hdr.relative_to(repo).as_posix()
            check(
                'push_macro("DeviceCapabilities")' in htext,
                f"{rel} references DeviceCapabilities without #pragma push_macro(\"DeviceCapabilities\")",
            )

    # 12. nvfp4_recipe.hpp classify_nvfp4_tensor must not allow sm_100/sm_103 via sm_major >= 10.
    nr_path = repo / "engine/include/strata/quant/nvfp4_recipe.hpp"
    nr_body = _extract_cpp_function_body(read_text(nr_path), "classify_nvfp4_tensor(")
    check(nr_body is not None, "nvfp4_recipe.hpp missing classify_nvfp4_tensor")
    if nr_body is not None:
        check("sm_major >= 10" not in nr_body, "classify_nvfp4_tensor must not use sm_major >= 10")
        check(re.search(r">=\s*10\b", nr_body) is None, "classify_nvfp4_tensor must not guard on >= 10 (sm_100/sm_103)")

    # 13. nv_defaults.cpp BwDc block must not emit STRATA_PREFILL_NVFP4=w4a4.
    nd_path = repo / "engine/src/core/nv_defaults.cpp"
    nd_text = read_text(nd_path)
    m_bwdc = re.search(r"ac\s*==\s*NvArchClass::BwDc\s*\)\s*\{(.*?)\}\s*else\s+if\s*\(", nd_text, re.S)
    check(m_bwdc is not None, "nv_defaults.cpp missing NvArchClass::BwDc block")
    if m_bwdc is not None:
        check(
            re.search(r'"STRATA_PREFILL_NVFP4"\s*,\s*"w4a4"', m_bwdc.group(1)) is None,
            "nv_defaults.cpp BwDc block must not set STRATA_PREFILL_NVFP4 to w4a4",
        )

    # 14. Zero em-dashes (U+2014) across Qwen4/NVFP4 headers, tests, and validator files.
    em_dash_files = [
        "engine/include/strata/execution/engine_builder.hpp",
        "engine/include/strata/execution/qwen4_engine.hpp",
        "engine/include/strata/execution/cpu_nvfp4_adapter.hpp",
        "engine/include/strata/execution/capabilities.hpp",
        "engine/include/strata/backends/provider.hpp",
        "engine/include/strata/scheduler/admission.hpp",
        "engine/include/strata/quant/nvfp4_math.hpp",
        "engine/include/strata/quant/nvfp4_recipe.hpp",
        "engine/src/backends/metal/provider.hpp",
        "engine/src/core/metal_provider_test.cpp",
        "engine/src/core/nv_defaults.cpp",
        "engine/src/core/nv_defaults_test.cpp",
        "engine/tests/core/nvfp4_recipe_test.cpp",
        "engine/tests/core/qwen4_nvfp4_e2e_cpu_test.cpp",
        "engine/include/strata/prefill/nvfp4_dispatch_ctx.hpp",
        "engine/tests/core/nvfp4_dispatch_ctx_test.cpp",
        "terminal/tools/nvfp4_verify_gguf.py",
        "terminal/tools/test_nvfp4_verify_gguf_ple.py",
        "tools/validators/qwen4_nvfp4_contract_gate.py",
        "validators.toml",
    ]
    for rel in em_dash_files:
        p = repo / rel
        if p.exists():
            check(EM_DASH not in read_text(p), f"{rel} contains forbidden em-dash (U+2014)")

    # Stage 1B strict wiring checks (mandatory by default; 17/17 checks total).
    gemm_path = repo / "engine/src/prefill/gemm.cu"
    if gemm_path.exists():
        gemm_text = read_text(gemm_path)
        gemm_arg_counts: list[int] = []
        for m in re.finditer(r"gemm_f16_nvfp4\s*\(", gemm_text):
            start = m.end()
            depth = 1
            i = start
            while i < len(gemm_text) and depth > 0:
                if gemm_text[i] == "(":
                    depth += 1
                elif gemm_text[i] == ")":
                    depth -= 1
                i += 1
            if depth == 0:
                gemm_arg_counts.append(_count_call_args(gemm_text[start:i - 1]))
        check(
            bool(gemm_arg_counts) and all(n == 10 for n in gemm_arg_counts),
            f"gemm.cu must call gemm_f16_nvfp4( with 10 args (explicit weight_scale_2), found {gemm_arg_counts}",
        )

    pf_outside_compiled = _strip_cpp_function_body(pf_text, "Prefill::compiled_nvfp4_w4a4_for(")
    wanted_hits = [
        idx for idx, line in enumerate(pf_outside_compiled.splitlines(), start=1)
        if "fp4_tc::wanted()" in line
    ]
    check(
        not wanted_hits,
        f"prefill.cpp has {len(wanted_hits)} fp4_tc::wanted() call(s) outside compiled_nvfp4_w4a4_for",
    )

    want_dm_hits = [
        idx for idx, line in enumerate(pf_text.splitlines(), start=1)
        if "want_dm_f16(" in line and not re.search(r"\bvoid\s+want_dm_f16\s*\(", line)
    ]
    check(
        not want_dm_hits,
        f"prefill.cpp has {len(want_dm_hits)} want_dm_f16( call(s) (first lines: {want_dm_hits[:5]})",
    )

    # 18. Zero orphaned deep-module headers: every campaign header must be included in engine/src/.
    src_files = list((repo / "engine/src").rglob("*.cpp")) + list((repo / "engine/src").rglob("*.cu")) + list((repo / "engine/src").rglob("*.cuh")) + list((repo / "engine/src").rglob("*.hpp"))
    src_blob = "\n".join(
        read_text(p) for p in src_files
        if "_test." not in p.name and "/tests/" not in p.as_posix()
    )
    campaign_headers = [
        "strata/prefill/workspace_plan.hpp",
        "strata/prefill/dispatch_plan.hpp",
        "strata/prefill/moe_runner.hpp",
        "strata/spec/speculative_controller.hpp",
        "strata/execution/window_width_contract.hpp",
    ]
    for hdr in campaign_headers:
        check(
            f'#include "{hdr}"' in src_blob,
            f"Orphaned deep-module header: {hdr} is not #include'd in any non-test file under engine/src/",
        )

    return failures, stage1b_warnings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".", help="Path to repository root")
    ap.add_argument("--strict-stage1b", action="store_true",
                    help="Accepted for compatibility (Stage 1B checks are mandatory by default)")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    failures, warnings = audit(repo)
    for w in warnings:
        print(f"WARN [stage1b]: {w}", file=sys.stderr)
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("qwen4_nvfp4_contract_gate: 18/18 checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
