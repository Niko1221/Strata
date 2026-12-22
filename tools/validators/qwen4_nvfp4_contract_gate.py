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


def audit(repo: Path) -> list[str]:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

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

    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".", help="Path to repository root")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    failures = audit(repo)
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("qwen4_nvfp4_contract_gate: 9/9 checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
