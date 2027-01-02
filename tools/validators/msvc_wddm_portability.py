#!/usr/bin/env python3
"""Static portability validator for Windows MSVC, WDDM, and non-5090 CUDA GPUs.

Runs offline on CPU using the Python standard library only. Scans C/C++/CUDA
source files, directories, or unified `.patch`/`.diff` files and flags
Linux/5090-only assumptions before a change reaches CI or community hardware.

From the candidate root, compare the same relative directories in two checkouts:
  python3 tools/validators/msvc_wddm_portability.py --baseline ../main engine/src engine/include --strict
Both trees use this scanner. Only added findings affect comparison status. Omit
--baseline to audit every finding, including existing platform-specific code.

Exit codes:
  0  no errors (and no warnings when --strict is set)
  1  portability findings detected
  2  invalid arguments or comparison inputs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

SOURCE_EXTS = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh"})
CUDA_EXTS = frozenset({".cu", ".cuh"})


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # "error" | "warning"
    file: str
    line: int
    message: str
    snippet: str


_WIN_GUARD_RE = re.compile(r"\b(_WIN32|_MSC_VER|WIN32|__linux__|__unix__|__APPLE__)\b")
_ARCH_GUARD_RE = re.compile(
    r"(__CUDA_ARCH__\s*>=\s*1200|__CUDA_ARCH_FEAT_SM12\w*|SM120A|SM121A|__CUDA_ARCH__\s*==\s*1200|__CUDA_ARCH__\s*==\s*1210)"
)
_POSIX_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*<\s*(unistd\.h|sys/mman\.h|dlfcn\.h|pthread\.h|sys/ioctl\.h|fcntl\.h)\s*>"
)
_POSIX_API_RE = re.compile(r"\b(O_DIRECT|posix_memalign|posix_fadvise|madvise|mmap|munmap)\s*\(?\b")
_GNU_EXT_RE = re.compile(r"(__attribute__\s*\(\(|__builtin_(?:expect|unreachable|clz|ctz|popcount)|#\s*pragma\s+GCC\b)")
_GNU_STMT_EXPR_RE = re.compile(r"=\s*\(\s*\{")
_SM120A_PTX_RE = re.compile(
    r"\b(mxf8f6f4|mxf4nvf4|tcgen05|mma\.sync\.aligned\.[^;\n]*e2m1|fence\.proxy\.tensormap)\b"
)
_HARDCODED_5090_SM_RE = re.compile(
    r"\b(?:sm_count|num_sms|total_sms|green_sms|split_sms|sm_budget)\s*(?:=|==|>=|<=|<|>)\s*170\b"
    r"|\b170\s*(?:/\s*0|,\s*0\s*\)|//\s*5090\s*SM)"
)
_MULTIPROC_QUERY_RE = re.compile(r"\b(multiProcessorCount|CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)\b")
_WDDM_ADV_CUDA_RE = re.compile(
    r"\b(cuMemAddressReserve|cuMemCreate|cuGreenCtxCreate|cuDevSmResourceSplitByCount)\s*\("
)
_WDDM_SUPPORT_PROBE_RE = re.compile(
    r"CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED|CUDA_ERROR_NOT_SUPPORTED|"
    r"cuDeviceGetAttribute|CUDA_SUCCESS|fallback|wddm|green_ctx_supported|vmm_supported",
    re.I,
)
_WINDOWS_H_RE = re.compile(r"^\s*#\s*include\s*<\s*windows\.h\s*>", re.I)
_NOMINMAX_RE = re.compile(r"\bNOMINMAX\b")
_RAW_STD_MINMAX_RE = re.compile(r"(?<!\()\bstd::(?:min|max)\s*(?:<[^>]+>)?\s*\(")
_STR_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"')


def _strip_line_comment(line: str) -> tuple[str, str]:
    idx = line.find("//")
    no_comment = line if idx == -1 else line[:idx]
    no_strings = _STR_LITERAL_RE.sub('""', no_comment)
    return no_strings, no_comment


Numbered = list[tuple[int, str]]
SourceUnit = tuple[str, Numbered, str, Numbered | None]


def _parse_unified_diff(path: Path) -> list[SourceUnit]:
    """Retain context for branch checks, but only diagnose additions."""
    text = path.read_text(encoding="utf-8", errors="replace")
    files: dict[str, list[tuple[int, str]]] = {}
    context_lines: dict[str, Numbered] = {}
    cur_file: str | None = None
    cur_line = 0

    for raw in text.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip().split("\t", 1)[0]
            if target.startswith("b/"):
                target = target[2:]
            if target == "/dev/null":
                cur_file = None
            else:
                cur_file = target
                files.setdefault(cur_file, [])
                context_lines.setdefault(cur_file, [])
            continue
        if raw.startswith("@@ ") and cur_file is not None:
            m = re.search(r"\+(\d+)", raw)
            cur_line = int(m.group(1)) if m else 1
            continue
        if cur_file is None:
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            content = raw[1:]
            files[cur_file].append((cur_line, content))
            context_lines[cur_file].append((cur_line, content))
            cur_line += 1
        elif raw.startswith(" "):
            context_lines[cur_file].append((cur_line, raw[1:]))
            cur_line += 1

    out: list[SourceUnit] = []
    for fname, added in files.items():
        if Path(fname).suffix.lower() in SOURCE_EXTS and added:
            ctx = context_lines[fname]
            out.append((fname, added, "\n".join(line for _, line in ctx), ctx))
    return out


def _collect_source_units(targets: Iterable[Path]) -> list[SourceUnit]:
    units: list[SourceUnit] = []
    for raw_target in targets:
        p = Path(raw_target)
        if not p.exists():
            continue
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in {".git", "build", "target", "node_modules", "__pycache__"} for part in child.parts):
                    continue
                if child.is_file() and child.suffix.lower() in SOURCE_EXTS:
                    text = child.read_text(encoding="utf-8", errors="replace")
                    numbered = list(enumerate(text.splitlines(), start=1))
                    units.append((str(child), numbered, text, None))
        elif p.suffix.lower() in {".patch", ".diff"}:
            units.extend(_parse_unified_diff(p))
        elif p.suffix.lower() in SOURCE_EXTS:
            text = p.read_text(encoding="utf-8", errors="replace")
            numbered = list(enumerate(text.splitlines(), start=1))
            units.append((str(p), numbered, text, None))
    return units


_WINDOWS = {"_WIN32", "_MSC_VER", "WIN32"}
_HIP = {"__HIPCC__", "STRATA_USE_HIP"}
_BRANCH = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)")
# Tokenize comments before looking for APIs. Keep line numbers for diagnostics.
_NON_CODE = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.S)


def _condition(kind: str, expr: str, macros: set[str]) -> bool | None:
    """Only infer definite preprocessor outcomes. Unknown macros permit either arm."""
    expr = re.sub(r"\s+", "", expr)
    if kind in ("ifdef", "ifndef"):
        return kind == "ifdef" if expr in macros else None
    if expr in macros:
        return True
    if expr.startswith("!") and expr[1:] in macros:
        return False
    if expr in ("0", "1"):
        return expr == "1"
    # Recognize common guards. Do not evaluate arbitrary source expressions.
    positive = {term for name in macros for term in ("defined(" + name + ")", "defined" + name)}
    if "||" not in expr and not expr.startswith("!("):
        if any(term.startswith("!") and term[1:] in positive for term in expr.split("&&")):
            return False
    if "&&" not in expr and not expr.startswith("!("):
        if any(term in positive for term in expr.split("||")):
            return True
    return None


def _target_checks(label: str, lines: Numbered, context: Numbered | None) -> list[Finding]:
    """Flag APIs observed to break shared builds. These are advisory source checks."""
    out: list[Finding] = []
    added = {n for n, _ in lines}
    rows = lines if context is None else context
    source = "\n".join(line for _, line in rows)
    clean = _NON_CODE.sub(lambda m: " " + "\n" * m[0].count("\n"), source).split("\n")
    checks = [
        (_WINDOWS, r"\b(?:setenv|unsetenv)\s*\(", "msvc_environment", "Use a Windows environment wrapper."),
        (_WINDOWS, r"\b__atomic_load_n\s*\(", "msvc_atomic", "Check the MSVC atomic-load implementation."),
    ]
    if Path(label).suffix.lower() in CUDA_EXTS:
        checks.append(
            (
                _HIP,
                r"\b(?:cudaFuncAttributes|cudaFuncGetAttributes)\b",
                "hip_cuda_attributes",
                "Check HIP compilation of the CUDA function query.",
            )
        )
    for macros, pattern, rule, message in checks:
        stack: list[tuple[bool, bool]] = []
        active = True
        previous = 0
        for (n, raw), code in zip(rows, clean):
            if n != previous + 1:  # Never borrow guards from another hunk.
                stack.clear()
                active = True
            previous = n
            branch = _BRANCH.match(code)
            if branch:
                kind, expr = branch.groups()
                if kind == "endif":
                    if stack:
                        active = stack.pop()[0]
                    continue
                if kind in ("else", "elif"):
                    parent, eligible = stack.pop() if stack else (True, True)
                else:
                    parent = eligible = active
                value = True if kind == "else" else _condition(kind, expr, macros)
                stack.append((parent, eligible and value is not True))
                active = eligible and value is not False
            elif active and n in added and re.search(pattern, code):
                out.append(Finding(rule, "warning", label, n, message, raw.strip()[:120]))
    if context is None and not re.search(r"(?m)^\s*#\s*include\s*<initializer_list>", "\n".join(clean)):
        for (n, raw), code in zip(rows, clean):
            if re.search(r"\bfor\s*\([^;()]*:\s*\{", code):
                out.append(
                    Finding(
                        "msvc_initializer_list",
                        "warning",
                        label,
                        n,
                        "Include <initializer_list> directly for a braced range.",
                        raw.strip()[:120],
                    )
                )
                break
    return out


def scan_unit(file_label: str, lines: Numbered, full_context: str, context: Numbered | None = None) -> list[Finding]:
    findings = _target_checks(file_label, lines, context)
    suffix = Path(file_label).suffix.lower()
    is_cuda = suffix in CUDA_EXTS

    has_win_guard_global = bool(_WIN_GUARD_RE.search(full_context))
    has_multiproc_query = bool(_MULTIPROC_QUERY_RE.search(full_context))
    has_wddm_probe = bool(_WDDM_SUPPORT_PROBE_RE.search(full_context))
    has_windows_h = bool(_WINDOWS_H_RE.search(full_context))
    has_nominmax = bool(_NOMINMAX_RE.search(full_context))

    # Track lightweight preprocessor guard depth for _WIN32/_MSC_VER and __CUDA_ARCH__.
    win_guard_depth = 0
    arch_guard_depth = 0
    pp_stack: list[tuple[bool, bool]] = []

    for lineno, raw_line in lines:
        stripped = raw_line.strip()
        code, code_with_strings = _strip_line_comment(raw_line)

        if stripped.startswith("#"):
            if re.match(r"#\s*if(def|ndef)?\b", stripped):
                is_win = bool(_WIN_GUARD_RE.search(stripped))
                is_arch = bool(_ARCH_GUARD_RE.search(stripped))
                pp_stack.append((is_win, is_arch))
                if is_win:
                    win_guard_depth += 1
                if is_arch:
                    arch_guard_depth += 1
            elif re.match(r"#\s*elif\b", stripped) and pp_stack:
                prev_win, prev_arch = pp_stack.pop()
                if prev_win:
                    win_guard_depth = max(0, win_guard_depth - 1)
                if prev_arch:
                    arch_guard_depth = max(0, arch_guard_depth - 1)
                is_win = bool(_WIN_GUARD_RE.search(stripped))
                is_arch = bool(_ARCH_GUARD_RE.search(stripped))
                pp_stack.append((is_win, is_arch))
                if is_win:
                    win_guard_depth += 1
                if is_arch:
                    arch_guard_depth += 1
            elif re.match(r"#\s*endif\b", stripped) and pp_stack:
                prev_win, prev_arch = pp_stack.pop()
                if prev_win:
                    win_guard_depth = max(0, win_guard_depth - 1)
                if prev_arch:
                    arch_guard_depth = max(0, arch_guard_depth - 1)

        # 1. Unguarded POSIX headers
        if _POSIX_INCLUDE_RE.match(raw_line) and win_guard_depth == 0:
            findings.append(
                Finding(
                    rule="msvc_posix_header",
                    severity="error",
                    file=file_label,
                    line=lineno,
                    message="POSIX header included without #ifndef _WIN32 / #ifdef _WIN32 guard (breaks MSVC).",
                    snippet=stripped[:120],
                )
            )

        # 2. Unguarded POSIX memory/IO calls
        if _POSIX_API_RE.search(code) and win_guard_depth == 0 and not has_win_guard_global:
            findings.append(
                Finding(
                    rule="msvc_posix_api",
                    severity="error",
                    file=file_label,
                    line=lineno,
                    message="Linux/POSIX IO or mmap symbol used without any _WIN32 fallback in file.",
                    snippet=stripped[:120],
                )
            )

        # 3. Unguarded GNU compiler extensions
        if _GNU_EXT_RE.search(code) and win_guard_depth == 0 and not re.search(r"defined\s*\(\s*__GNUC__", full_context):
            findings.append(
                Finding(
                    rule="msvc_gnu_ext",
                    severity="error",
                    file=file_label,
                    line=lineno,
                    message="GNU compiler extension used without _MSC_VER / __GNUC__ guard (breaks MSVC).",
                    snippet=stripped[:120],
                )
            )

        if _GNU_STMT_EXPR_RE.search(code) and win_guard_depth == 0:
            findings.append(
                Finding(
                    rule="msvc_gnu_stmt_expr",
                    severity="error",
                    file=file_label,
                    line=lineno,
                    message="GNU statement expression `({ ... })` is rejected by MSVC.",
                    snippet=stripped[:120],
                )
            )

        # 4. Windows <windows.h> min/max macro collision
        if has_windows_h and not has_nominmax and _RAW_STD_MINMAX_RE.search(code):
            findings.append(
                Finding(
                    rule="msvc_windows_minmax",
                    severity="warning",
                    file=file_label,
                    line=lineno,
                    message="File includes <windows.h> without NOMINMAX; parenthesize (std::min)/(std::max).",
                    snippet=stripped[:120],
                )
            )

        # 5. Unguarded sm_120a / sm_121a inline PTX (lives inside asm string literals)
        if is_cuda and _SM120A_PTX_RE.search(code_with_strings) and arch_guard_depth == 0 and not _ARCH_GUARD_RE.search(full_context):
            findings.append(
                Finding(
                    rule="cuda_unguarded_arch_ptx",
                    severity="error",
                    file=file_label,
                    line=lineno,
                    message="Blackwell arch-accelerated PTX used without __CUDA_ARCH__>=1200 / SM120A/SM121A guard (breaks sm_86/sm_89/121-real).",
                    snippet=stripped[:120],
                )
            )

        # 6. Hardcoded 5090 SM count (170) without dynamic multiProcessorCount query
        if _HARDCODED_5090_SM_RE.search(code) and not has_multiproc_query:
            findings.append(
                Finding(
                    rule="cuda_hardcoded_5090_sms",
                    severity="error",
                    file=file_label,
                    line=lineno,
                    message="Hardcoded 170 SM count (RTX 5090) without querying multiProcessorCount (breaks 5060 Ti 36-SM, GB10 48-SM, 5080 84-SM, 3090 82-SM).",
                    snippet=stripped[:120],
                )
            )

        # 7. WDDM CUDA VMM / Green Context API without runtime capability probe or fallback
        if _WDDM_ADV_CUDA_RE.search(code) and not has_wddm_probe:
            findings.append(
                Finding(
                    rule="wddm_cuda_no_fallback",
                    severity="warning",
                    file=file_label,
                    line=lineno,
                    message="CUDA VMM / Green Context driver call without visible runtime capability check or WDDM fallback.",
                    snippet=stripped[:120],
                )
            )

    return findings


def run_validator(targets: list[Path], *, strict: bool = False) -> tuple[int, dict[str, object]]:
    units = _collect_source_units(targets)
    all_findings: list[Finding] = []
    if strict:
        for target in targets:
            if not target.exists():
                all_findings.append(Finding("missing_source", "error", str(target), 0, "Source is missing.", ""))
        if not any(numbered for _, numbered, _, _ in units) and not all_findings:
            all_findings.append(Finding("empty_scan", "error", "", 0, "No supported source lines to check.", ""))
    lines_scanned = 0
    for label, numbered, full_ctx, context in units:
        lines_scanned += len(numbered)
        all_findings.extend(scan_unit(label, numbered, full_ctx, context))

    return _report(all_findings, len(units), lines_scanned, strict)


def _scan_tree(root: Path, targets: list[Path]) -> tuple[int, int, list[tuple[Finding, str]]]:
    """Preserve full source lines for matching. Diagnostic snippets can be truncated."""
    rows: list[tuple[Finding, str]] = []
    files = lines = 0
    for target in targets:
        directory = root / target
        previous_lines = lines
        for label, numbered, text, _ in _collect_source_units([directory]):
            name = Path(label).relative_to(root).as_posix()
            files += 1
            lines += len(numbered)
            for finding in scan_unit(name, numbered, text):
                rows.append((finding, numbered[finding.line - 1][1].strip()))
        if previous_lines == lines:
            raise ValueError(f"No supported source lines in {directory}")
    return files, lines, rows


def _compare_trees(baseline: Path, targets: list[Path], strict: bool) -> tuple[int, dict[str, object]]:
    """Match occurrences within each file before applying the display limit."""
    baseline = baseline.resolve()
    candidate = Path.cwd()
    directories: set[Path] = set()
    for target in targets:
        if target.anchor or ".." in target.parts:
            raise ValueError("Comparison requires relative directory paths without '..'")
        if any(target.is_relative_to(d) or d.is_relative_to(target) for d in directories):
            raise ValueError(f"Overlapping comparison target {target}")
        directories.add(target)
        before, after = baseline / target, candidate / target
        if not before.is_dir() or not after.is_dir() or before.samefile(after):
            raise ValueError(f"Expected distinct directories on both sides for {target}")

    _, _, old = _scan_tree(baseline, targets)
    files, lines, current = _scan_tree(candidate, targets)
    remaining = Counter((f.file, f.rule, f.severity, text) for f, text in old)
    added: list[Finding] = []
    for f, text in current:
        key = (f.file, f.rule, f.severity, text)
        if remaining[key]:
            remaining[key] -= 1
        else:
            added.append(f)

    status, report = _report(added, files, lines, strict)
    before_counts = Counter(f.severity for f, _ in old)
    after_counts = Counter(f.severity for f, _ in current)
    new_counts = Counter(f.severity for f in added)
    inherited = after_counts - new_counts
    groups = {
        "baseline": before_counts,
        "candidate": after_counts,
        "inherited": inherited,
        "added": new_counts,
        "resolved": before_counts - inherited,
    }
    report["comparison"] = {
        group: {"error": counts["error"], "warning": counts["warning"]} for group, counts in groups.items()
    }
    return status, report

def _report(all_findings: list[Finding], files: int, lines_scanned: int, strict: bool) -> tuple[int, dict[str, object]]:
    errors = [f for f in all_findings if f.severity == "error"]
    warnings = [f for f in all_findings if f.severity == "warning"]
    failed = len(errors) > 0 or (strict and len(warnings) > 0)

    by_rule: dict[str, int] = {}
    for f in all_findings:
        by_rule[f.rule] = by_rule.get(f.rule, 0) + 1

    primary_failure = errors[0].rule if errors else (warnings[0].rule if (strict and warnings) else None)

    metrics = {
        "files_scanned": float(files),
        "lines_scanned": float(lines_scanned),
        "error_count": float(len(errors)),
        "warning_count": float(len(warnings)),
    }
    for rule_name, cnt in sorted(by_rule.items()):
        metrics[f"rule_{rule_name}"] = float(cnt)

    payload: dict[str, object] = {
        "passed": not failed,
        "failure_class": primary_failure,
        "metrics": metrics,
        "findings": [asdict(f) for f in all_findings[:50]],
    }
    return (1 if failed else 0), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static validator for Windows MSVC, WDDM, and non-5090 CUDA portability."
    )
    parser.add_argument("targets", nargs="+", help="Source files, directories, or .patch/.diff files to scan.")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report instead of concise lines.")
    parser.add_argument("--baseline", type=Path, help="Compare relative directories against a separate source tree.")
    args = parser.parse_args(argv)

    targets = [Path(t) for t in args.targets]
    if args.baseline is None:
        exit_code, payload = run_validator(targets, strict=args.strict)
    else:
        try:
            exit_code, payload = _compare_trees(args.baseline, targets, args.strict)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        findings = payload["findings"]
        assert isinstance(findings, list)
        m = payload["metrics"]
        assert isinstance(m, dict)
        if "comparison" in payload:
            print("Comparison (errors/warnings). Status and diagnostics cover added findings only.")
            for group, counts in payload["comparison"].items():
                print(f"  {group}: {counts['error']}/{counts['warning']}")
        for item in findings:
            print(
                f"[{item['severity'].upper()}] {item['rule']} {item['file']}:{item['line']}: "
                f"{item['message']} | {item['snippet']}"
            )
        status = "PASS" if payload["passed"] else "FAIL"
        print(
            f"{status}: msvc-wddm-portability scanned {int(m['files_scanned'])} file(s), "
            f"{int(m['lines_scanned'])} line(s), {int(m['error_count'])} error(s), "
            f"{int(m['warning_count'])} warning(s)."
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
