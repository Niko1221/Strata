#!/usr/bin/env python3
"""Static contract validator for in-place Q8_0 SoA128 repacking and 0-ULP FMA locks in fused_gr.cu.

Checks four regression classes in engine/src/kernels/cuda/fused_gr.cu and
engine/src/kernels/gr_parity.cpp:
  1. BUG A (BUG_A_UNCONSTRAINED_SSP_FMA): Any 0-ULP HC down kernel
     (`gr_down_q8_soa128_kernel`, `gr_down_q8_q4_kernel`, `gr_down_q8_nospill_kernel`)
     using unconstrained `ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w`
     instead of an explicit `__fmul_rn` + `fmaf` tree, which lets NVVM re-associate
     FMA order across T=1 vs T>1 and across CUDA versions (13.0 vs 13.3).
  2. BUG B (BUG_B_WIDE_READS_SOA128_AS_AOS): `fused_gr_q8_wide` (n_tok > 8) missing
     an `hc_soa128_lookup(...)` rejection guard when `fused_gr_hc_soa128_repack_inplace`
     exists, causing AoS Q8_0 wide kernels to silently read SoA128 bytes as FP16 scales.
  3. BUG C (BUG_C_SOA128_REPACK_MISSING_TC_MODE_GUARD): `fused_gr_hc_soa128_enabled()`
     failing to require `hc_q8_tc_mode() == 1`, allowing `STRATA_HC_Q8_TC=0|2` to fall
     through to AoS kernels on SoA128-repacked buffers.
  4. PARITY COVERAGE (MISSING_GR_PARITY_SOA128_COVERAGE): `gr_parity.cpp` missing
     explicit SoA128 bit-identity test coverage (`T=1`, `T=2..8`, and wide `T>8`
     fallback) when SoA128 exists.

Exit codes:
  0  contract satisfied
  1  contract violations detected
  2  invalid repository path or git error
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_REPO = Path(__file__).resolve().parents[2]

_UNCONSTRAINED_SSP_RE = re.compile(
    r"ssp\s*\[\s*k\s*\]\s*\+=\s*r\.x\s*\*\s*r\.x\s*\+\s*r\.y\s*\*\s*r\.y\s*\+\s*r\.z\s*\*\s*r\.z\s*\+\s*r\.w\s*\*\s*r\.w"
)
_LOCKED_SSP_RE = re.compile(
    r"fmaf\s*\(\s*r\.[xyzw]\s*,\s*r\.[xyzw]\s*,.*__fmul_rn\s*\(\s*r\.[xyzw]\s*,\s*r\.[xyzw]\s*\)"
)


def _extract_function_body(src: str, func_name: str) -> tuple[str, int]:
    """Return (function_body_text, 1_based_start_line) for the definition of func_name."""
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
        brace = j
        depth = 0
        end = brace
        for i in range(brace, len(src)):
            ch = src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        line_no = src.count("\n", 0, m.start()) + 1
        return src[m.start() : end], line_no
    return "", 0


def audit_sources(
    fused_gr_src: str,
    gr_parity_src: str = "",
    *,
    strict_base_fast_kernel: bool = False,
) -> dict[str, Any]:
    """Audit fused_gr.cu and gr_parity.cpp text for SoA128 layout and 0-ULP FMA contract bugs."""
    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    has_soa128 = "fused_gr_hc_soa128_repack_inplace" in fused_gr_src and "hc_soa128_lookup" in fused_gr_src
    if not has_soa128:
        return {
            "ok": True,
            "has_soa128": False,
            "findings": [],
            "warnings": [],
            "summary": "No in-place HC SoA128 repack present; contract vacuously satisfied.",
        }

    # Check 1 (BUG A): 0-ULP down kernels must lock ssp[k] contraction explicitly (inline or via gr_ssp4_locked).
    helper_body, _ = _extract_function_body(fused_gr_src, "gr_ssp4_locked")
    helper_locked = bool(helper_body and _LOCKED_SSP_RE.search(helper_body))
    for kname in ("gr_down_q8_soa128_kernel", "gr_down_q8_q4_kernel", "gr_down_q8_nospill_kernel"):
        body, line_no = _extract_function_body(fused_gr_src, kname)
        if not body:
            continue
        uses_locked = bool(_LOCKED_SSP_RE.search(body)) or (helper_locked and "gr_ssp4_locked(" in body)
        unconstrained = _UNCONSTRAINED_SSP_RE.search(body)
        if unconstrained or not uses_locked:
            rel_line = body[: unconstrained.start()].count("\n") if unconstrained else 0
            findings.append(
                {
                    "id": "BUG_A_UNCONSTRAINED_SSP_FMA",
                    "severity": "error",
                    "kernel": kname,
                    "line": line_no + rel_line,
                    "message": (
                        f"{kname} uses unconstrained `ssp[k] += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w` "
                        f"(or omits explicit locked FMA) which NVVM re-associates across T and CUDA versions (13.0 vs 13.3); "
                        f"lock explicit fmaf(..., __fmul_rn(...)) order via gr_ssp4_locked(r)."
                    ),
                }
            )

    # Advisory / optional strict check on base gr_down_q8_fast_kernel (T=1 vs T>1 serial-vs-window drift).
    fast_body, fast_line = _extract_function_body(fused_gr_src, "gr_down_q8_fast_kernel")
    if fast_body:
        fast_unconstrained = _UNCONSTRAINED_SSP_RE.search(fast_body)
        fast_locked = bool(_LOCKED_SSP_RE.search(fast_body)) or (helper_locked and "gr_ssp4_locked(" in fast_body)
        if fast_unconstrained and not fast_locked:
            rel_line = fast_body[: fast_unconstrained.start()].count("\n")
            entry = {
                "id": "BASE_FAST_KERNEL_SSP_UNCONSTRAINED",
                "severity": "error" if strict_base_fast_kernel else "warning",
                "kernel": "gr_down_q8_fast_kernel",
                "line": fast_line + rel_line,
                "message": (
                    "gr_down_q8_fast_kernel uses unconstrained `ssp[k] += r.x*r.x + ...` inside an unrolled T-loop "
                    "(RPW=1 at T=1 vs RPW=4 at T>1), allowing NVVM contraction to drift between T=1 and T>1."
                ),
            }
            (findings if strict_base_fast_kernel else warnings).append(entry)

    # Check 2 (BUG B): fused_gr_q8_wide must reject SoA128-repacked q8_down/q8_up pointers.
    wide_body, wide_line = _extract_function_body(fused_gr_src, "fused_gr_q8_wide")
    if wide_body and "hc_soa128_lookup" not in wide_body:
        findings.append(
            {
                "id": "BUG_B_WIDE_READS_SOA128_AS_AOS",
                "severity": "error",
                "kernel": "fused_gr_q8_wide",
                "line": wide_line,
                "message": (
                    "fused_gr_q8_wide (n_tok > 8) never checks hc_soa128_lookup(a[0].q8_down / q8_up): "
                    "AoS wide kernels silently interpret SoA128-repacked weights as Q8_0 (NaN/Inf FP16 scales). "
                    "Return false when hc_soa128_lookup != 0 so fused_gr_read_multi falls back to 8-token SoA128 slices."
                ),
            }
        )

    # Check 3 (BUG C): fused_gr_hc_soa128_enabled() must require hc_q8_tc_mode() == 1.
    en_body, en_line = _extract_function_body(fused_gr_src, "fused_gr_hc_soa128_enabled")
    if en_body and "hc_q8_tc_mode" not in en_body:
        findings.append(
            {
                "id": "BUG_C_SOA128_REPACK_MISSING_TC_MODE_GUARD",
                "severity": "error",
                "kernel": "fused_gr_hc_soa128_enabled",
                "line": en_line,
                "message": (
                    "fused_gr_hc_soa128_enabled() does not check hc_q8_tc_mode() == 1: setting STRATA_HC_SOA128=1 "
                    "with STRATA_HC_Q8_TC=0|2 repacks weights in-place and then falls through to AoS kernels."
                ),
            }
        )

    # Check 4: gr_parity.cpp must cover STRATA_HC_SOA128 when SoA128 exists.
    if gr_parity_src and "SOA128" not in gr_parity_src and "soa128" not in gr_parity_src:
        findings.append(
            {
                "id": "MISSING_GR_PARITY_SOA128_COVERAGE",
                "severity": "error",
                "kernel": "gr_parity.cpp",
                "line": 1,
                "message": (
                    "engine/src/kernels/gr_parity.cpp has zero STRATA_HC_SOA128 coverage; add bit-exact parity "
                    "tests for T=1, T=2..8, and T=16 (wide fallback) comparing AoS vs SoA128."
                ),
            }
        )

    ok = len(findings) == 0
    return {
        "ok": ok,
        "has_soa128": True,
        "findings": findings,
        "warnings": warnings,
        "summary": (
            f"PASS (0 contract errors, {len(warnings)} advisory warning(s))"
            if ok
            else f"FAIL ({len(findings)} contract error(s), {len(warnings)} advisory warning(s))"
        ),
    }


def _read_repo_file(repo: Path, rel_path: str, git_ref: str = "") -> str:
    if git_ref:
        proc = subprocess.run(
            ["git", "-C", str(repo), "show", f"{git_ref}:{rel_path}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git show {git_ref}:{rel_path} failed: {(proc.stderr or proc.stdout).strip()[:200]}")
        return proc.stdout
    full = repo / rel_path
    return full.read_text(encoding="utf-8", errors="replace") if full.is_file() else ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static STRATA_HC_SOA128 layout and 0-ULP FMA contract validator.")
    ap.add_argument(
        "--repo",
        type=Path,
        default=DEFAULT_REPO,
        help="Path to Strata repository checkout (default: repository root).",
    )
    ap.add_argument("--git-ref", default="", help="Optional git commit/branch ref (reads via git show).")
    ap.add_argument("--strict-base", action="store_true", help="Also fail on unconstrained gr_down_q8_fast_kernel.")
    ap.add_argument("--json", action="store_true", help="Print full JSON result.")
    args = ap.parse_args(argv)

    if not args.repo.is_dir():
        print(f"hc_soa128_contract_gate: --repo {args.repo} is not a directory", file=sys.stderr)
        return 2

    try:
        fused_src = _read_repo_file(args.repo, "engine/src/kernels/cuda/fused_gr.cu", args.git_ref)
        parity_src = _read_repo_file(args.repo, "engine/src/kernels/gr_parity.cpp", args.git_ref)
    except RuntimeError as exc:
        print(f"hc_soa128_contract_gate: {exc}", file=sys.stderr)
        return 2

    res = audit_sources(fused_src, parity_src, strict_base_fast_kernel=args.strict_base)

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        ref_tag = f"@{args.git_ref}" if args.git_ref else ""
        print(f"hc_soa128_contract_gate [{args.repo.resolve().name}{ref_tag}]: {res['summary']}")
        for f in res["findings"]:
            print(f"  [ERROR] {f['id']} ({f['kernel']}:{f['line']}): {f['message']}")
        for w in res["warnings"]:
            print(f"  [WARN]  {w['id']} ({w['kernel']}:{w['line']}): {w['message']}")

    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
