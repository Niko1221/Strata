"""Static contract tests for per-device GPU scratch allocations in Strata's main engine.

Prevents singleton `static T* p = nullptr;` cudaMalloc/hipMalloc buffers from aliasing
across GPUs in multi-GPU layer splits. Pass STRATA_CONTRACT_ROOT=<worktree> to audit another tree.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_CONTRACT_ROOT") or Path(__file__).resolve().parent.parent)

ALLOWLISTED_SINGLETONS: set[tuple[str, str]] = {
    ("engine/src/kernels/cuda/qsa.cu", "d_step"),
    ("engine/src/prefill/prefill.cpp", "pooled16"),
    ("engine/src/prefill/prefill.cpp", "dead16"),
    ("engine/src/prefill/prefill.cpp", "ids16"),
}

_STATIC_PTR_DECL_RE = re.compile(
    r"\bstatic\s+(?!const\b|constexpr\b|thread_local\b|inline\b)"
    r"([\w:<>]+(?:\s+[\w:<>]+)*)\s*\*+\s*([A-Za-z_]\w*)(?:\s*=\s*nullptr)?"
    r"(\s*,\s*\*+\s*[A-Za-z_]\w*(?:\s*=\s*nullptr)?)*\s*;"
)


def _find_singleton_device_allocs(rel_path: str, src: str) -> list[tuple[str, int, str]]:
    lines = src.splitlines()
    hits: list[tuple[str, int, str]] = []
    for idx, line in enumerate(lines):
        if "static " not in line or "thread_local" in line or "[" in line:
            continue
        m = _STATIC_PTR_DECL_RE.search(line.split("//", 1)[0])
        if not m:
            continue
        window = "\n".join(lines[max(0, idx - 5) : min(len(lines), idx + 40)])
        for name in re.findall(r"\*+\s*([A-Za-z_]\w*)", m.group(0)):
            if re.search(rf"(?:cudaMalloc|hipMalloc)\s*\([^;]*&\s*{re.escape(name)}\b", window):
                hits.append((rel_path, idx + 1, name))
    return hits


def audit_per_device_scratch_sources(root: Path) -> list[str]:
    errors: list[str] = []
    qsa_path = root / "engine" / "src" / "kernels" / "cuda" / "qsa_select.cu"
    if not qsa_path.is_file():
        return [f"MISSING_FILE:{qsa_path}"]
    qsa_src = qsa_path.read_text(encoding="utf-8")

    for var_name, dev_var in (("s_pf16", "dev"), ("s_h16_pf", "h16_dev"), ("s_lsa_pf16", "lsa_dev")):
        decl = f"static strata::core::PerDeviceScratch<_Float16> {var_name};"
        pos = qsa_src.find(decl)
        if pos < 0:
            errors.append(f"QSA_MISSING_PER_DEVICE_SCRATCH:{var_name}")
            continue
        block = qsa_src[pos : pos + 1200]
        if not re.search(rf"\b{re.escape(var_name)}\.ensure\s*\(\s*{re.escape(dev_var)}\s*,", block):
            errors.append(f"QSA_ENSURE_WRONG_DEV_VAR:{var_name}:{dev_var}")
        if f"cudaGetDevice(&{dev_var})" not in qsa_src[max(0, pos - 700) : pos]:
            errors.append(f"QSA_MISSING_GET_DEVICE:{var_name}:{dev_var}")

    h16_pos = qsa_src.find("static strata::core::PerDeviceScratch<_Float16> s_h16_pf;")
    if h16_pos >= 0 and "pooled_prep_blocks >= 0 || h16_res.allocated" not in qsa_src[h16_pos : h16_pos + 1400]:
        errors.append("QSA_H16_UNINITIALIZED_AFTER_OOM_RETRY")

    pf_path = root / "engine" / "src" / "prefill" / "prefill.cpp"
    if not pf_path.is_file():
        errors.append(f"MISSING_FILE:{pf_path}")
    else:
        pf_src = pf_path.read_text(encoding="utf-8")
        hc_pos = pf_src.find("static strata::core::PerDeviceScratch<uint16_t> s_hc_req8;")
        if hc_pos < 0:
            errors.append("PREFILL_HC_REQ8_MISSING_PER_DEVICE_SCRATCH")
        else:
            hc_pre = pf_src[max(0, hc_pos - 600) : hc_pos]
            if "cudaGetDevice(&hc_dev)" not in hc_pre:
                errors.append("PREFILL_HC_REQ8_MISSING_GET_DEVICE")
            lease_pos = hc_pre.find("strata::core::PerDeviceScratch<uint16_t>::Lease hc_lease;")
            if_pos = hc_pre.find("if (w->q8_scale != nullptr)")
            if lease_pos < 0 or (if_pos >= 0 and lease_pos > if_pos):
                errors.append("PREFILL_HC_REQ8_LEASE_NOT_FUNCTION_SCOPE")
            if "cudaStreamSynchronize" not in pf_src[hc_pos : hc_pos + 900]:
                errors.append("PREFILL_HC_REQ8_MISSING_STREAM_SYNC")

    for sub in ("engine/src/kernels/cuda", "engine/src/prefill", "engine/src/core"):
        base = root / sub
        if not base.is_dir():
            continue
        for fpath in sorted(base.rglob("*")):
            if fpath.suffix not in {".cu", ".cuh", ".cpp", ".hpp", ".h", ".inc"}:
                continue
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            if "cudaMalloc" not in text and "hipMalloc" not in text:
                continue
            rel = fpath.relative_to(root).as_posix()
            for rel_path, line_no, var_name in _find_singleton_device_allocs(rel, text):
                if (rel_path, var_name) not in ALLOWLISTED_SINGLETONS:
                    errors.append(f"SINGLETON_STATIC_DEVICE_ALLOC:{rel_path}:{line_no}:{var_name}")
    return errors


class PerDeviceScratchContractTest(unittest.TestCase):
    def test_scanner_catches_synthetic_singleton_and_allows_per_device(self):
        bad = "static _Float16* s_pf16 = nullptr;\nif (cudaMalloc((void**) &s_pf16, 1024) == cudaSuccess) {}\n"
        self.assertEqual(_find_singleton_device_allocs("fake.cu", bad), [("fake.cu", 1, "s_pf16")])
        good = "static strata::core::PerDeviceScratch<_Float16> s_pf16;\nstatic void* g[64] = {};\ncudaMalloc(&g[d], 8);\n"
        self.assertEqual(_find_singleton_device_allocs("fake.cu", good), [])

    def test_scanner_catches_multi_declarator_singleton(self):
        bad = "static float *pooled16 = nullptr, *dead16 = nullptr;\ncudaMalloc(&pooled16, 16); cudaMalloc(&dead16, 16);\n"
        self.assertEqual(
            _find_singleton_device_allocs("fake.cpp", bad),
            [("fake.cpp", 1, "pooled16"), ("fake.cpp", 1, "dead16")],
        )

    def test_live_repo_has_no_unallowlisted_singleton_device_scratch(self):
        self.assertEqual(audit_per_device_scratch_sources(ROOT), [])


if __name__ == "__main__":
    unittest.main()
