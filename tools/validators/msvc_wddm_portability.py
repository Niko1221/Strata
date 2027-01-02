#!/usr/bin/env python3
"""Static portability validator for Windows MSVC, WDDM, and non-5090 CUDA GPUs.

Runs offline on CPU using the Python standard library only. Scans C/C++/CUDA
source files, directories, or unified `.patch`/`.diff` files and flags
Linux/5090-only assumptions before a change reaches CI or community hardware.

From the candidate root, compare the same relative directories in two checkouts:
  python3 tools/validators/msvc_wddm_portability.py --baseline ../main engine/src engine/include --strict
Both trees use this scanner. Only added findings affect comparison status. Omit
--baseline to audit every finding, including existing platform-specific code.

With --json --compile-commands build/compile_commands.json, list the CMake
targets for reported translation units in this checkout. Generate the database
with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON. Headers, other platforms and unavailable
target metadata can all be unmapped. Never treat absence as an exemption or
the existence of a build command as proof of compilation.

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


_POSIX_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*<\s*(unistd\.h|sys/mman\.h|dlfcn\.h|pthread\.h|sys/ioctl\.h)\s*>"
)
_POSIX_API_RE = re.compile(r"\b(O_DIRECT|posix_memalign|posix_fadvise|madvise|mmap|munmap)\s*\(?\b")
_GNU_EXT_RE = re.compile(r"(__attribute__\s*\(\(|__builtin_(?:expect|unreachable|clz|ctz|popcount)|#\s*pragma\s+GCC\b)")
_GNU_STMT_EXPR_RE = re.compile(r"=\s*\(\s*\{")
_SM120A_PTX_RE = re.compile(
    r"\b(mxf8f6f4|mxf4nvf4|tcgen05|mma\.sync\.aligned\.[^;\n]*e2m1|fence\.proxy\.tensormap)\b"
)
_HARDCODED_5090_SM_RE = re.compile(
    r"\b(?:sm_count|num_sms|total_sms|green_sms|split_sms|sm_budget)\s*=\s*170\b"
)
_ENV_RE = re.compile(r"\b(?:setenv|unsetenv)\s*\(")
_ATTR_RE = re.compile(r"\b(?:cudaFuncAttributes|cudaFuncGetAttributes)\b")
_RANGE_RE = re.compile(r"\bfor\s*\([^;()]*:\s*\{")
_WDDM_ADV_CUDA_RE = re.compile(
    r"\b(cuMemAddressReserve|cuMemCreate|cuGreenCtxCreate|cuDevSmResourceSplitByCount)\s*\("
)
_WDDM_SUPPORT_PROBE_RE = re.compile(
    r"\b(?:CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED|CUDA_ERROR_NOT_SUPPORTED|"
    r"green_ctx_supported|vmm_supported)\b"
)
_WINDOWS_H_RE = re.compile(r"^\s*#\s*include\s*<\s*windows\.h\s*>", re.I)
_RAW_STD_MINMAX_RE = re.compile(r"(?<!\()\bstd::(?:min|max)\s*\(")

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


# Only suppress a finding if the target cannot take this branch. In particular,
# a Windows build can use a HIP compiler, while native MSVC cannot use HIP syntax.
_WINDOWS = dict.fromkeys(("_WIN32", "_MSC_VER", "WIN32"), True)
_WINDOWS.update(dict.fromkeys(("__linux__", "__unix__", "__APPLE__", "__CUDA_ARCH__", "__HIP_DEVICE_COMPILE__"), False))
_MSVC = {**_WINDOWS, **dict.fromkeys(("__HIPCC__", "__HIP_PLATFORM_AMD__", "__GNUC__", "__clang__"), False)}
_HIP = {"__HIPCC__": True, "STRATA_USE_HIP": True, "__CUDACC__": False}
_OLDER_CUDA = {"__CUDA_ARCH__": True, "__CUDACC__": True, "__HIPCC__": False,
               "__CUDA_ARCH_FEAT_SM120_ALL": False, "__CUDA_ARCH_FEAT_SM121_ALL": False}
_BRANCH = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)")
_MACRO = re.compile(r"^\s*#\s*(define|undef)\s+(\w+)(.*)")
_MAY_CHANGE_MACROS = re.compile(r"^\s*#\s*(?:include|include_next|import|pragma\s+pop_macro)\b")
_DEFINED = re.compile(r"defined\s*(?:\(\s*(\w+)\s*\)|\s+(\w+))")
_TOKENS = re.compile(
    r'//[^\n]*|/\*.*?(?:\*/|\Z)|R"(?P<sep>[^\s()\\]{0,16})\(.*?\)(?P=sep)"'
    r'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S
)
_ASM = re.compile(r"\b(?:asm|__asm__?)\s*(?:(?:volatile|__volatile__?)\s*)?\(\s*\Z")


def _mask(source: str, cuda: bool) -> tuple[list[str], set[int]]:
    """Keep offsets intact. Only strings in an asm template can contain inline PTX."""
    ptx: list[tuple[int, int]] = []

    def blank(m: re.Match[str]) -> str:
        text = m[0]
        if cuda and text.startswith(('"', 'R"')):
            ptx.extend((m.start(), m.start() + hit.start()) for hit in _SM120A_PTX_RE.finditer(text))
        return " " * len(text) if "\n" not in text else re.sub(r"[^\n]+", lambda s: " " * len(s[0]), text)

    code = _TOKENS.sub(blank, source)
    # Adjacent string literals, comments, and line breaks are whitespace after masking.
    asm_lines = {code.count("\n", 0, at) for start, at in ptx if _ASM.search(code, 0, start)}
    return code.split("\n"), asm_lines


def _condition(expr: str, target: dict[str, bool], literals: dict[str, bool], depth: int = 0) -> bool | None:
    """Three-valued evaluation of simple project guards. Unsupported expressions stay unknown."""
    expr = expr.strip()
    if depth > 32 or not expr or "?" in expr:
        return None
    if expr in ("0", "1"):
        return expr == "1"
    if expr.isidentifier():
        return literals.get(expr, target.get(expr))
    defined = _DEFINED.fullmatch(expr)
    if defined:
        name = defined[1] or defined[2]
        return name in literals or target.get(name)
    if target is _OLDER_CUDA:
        match = re.fullmatch(r"__CUDA_ARCH__\s*(>=|==|<|!=)\s*(?:1200|1210)", expr)
        if match:
            return match[1] in ("<", "!=")
    # Split at top-level || before &&. A nested expression may itself have either.
    level = 0
    split = -1
    for token in re.finditer(r"\(|\)|\|\||&&", expr):
        if token[0] == "(":
            level += 1
        elif token[0] == ")":
            level -= 1
        elif level == 0:
            split = token.start()
            if token[0] == "||":
                break
    if split >= 0:
        a = _condition(expr[:split], target, literals, depth + 1)
        b = _condition(expr[split + 2:], target, literals, depth + 1)
        decisive = expr[split:split + 2] == "||"
        return decisive if decisive in (a, b) else (None if None in (a, b) else not decisive)
    if expr.startswith("(") and expr.endswith(")"):
        return _condition(expr[1:-1], target, literals, depth + 1)
    if expr.startswith("!"):
        inner = _condition(expr[1:], target, literals, depth + 1)
        return None if inner is None else not inner
    return None


def _branches(code: list[str], target: dict[str, bool]) -> list[bool | None]:
    """True = active, False = excluded, None = possible. A later arm needs all earlier arms to miss."""
    active: bool | None = True
    pending: list[tuple[bool | None, bool | None]] = []
    states: list[bool | None] = []
    literals: dict[str, bool] = {}
    for i, line in enumerate(code):
        if "#" not in line or (i and code[i - 1].endswith("\\")):
            states.append(active)
            continue
        # A possible mutation invalidates the fact. Never guess the value
        # of an external switch or treat a defined zero as undefined.
        if active is not False and (macro := _MACRO.match(line)):
            op, name, body = macro.groups()
            if active is True and op == "define" and body.strip() in ("0", "1"):
                literals[name] = body.strip() == "1"
            else:
                literals.pop(name, None)
        elif active is not False and _MAY_CHANGE_MACROS.match(line):
            literals.clear()
        elif directive := _BRANCH.match(line):
            kind, expr = directive.groups()
            if kind == "endif":
                active = pending.pop()[0] if pending else True
            else:
                if kind in ("else", "elif") and pending:
                    parent, eligible = pending.pop()
                else:
                    parent = eligible = active
                while expr.endswith("\\") and i + 1 < len(code):
                    i += 1
                    expr = expr[:-1] + code[i]
                if kind in ("ifdef", "ifndef"):
                    expr = ("!" if kind == "ifndef" else "") + "defined(" + expr.strip() + ")"
                value = _condition(expr, target, literals) if kind != "else" else True
                active = False if value is False else eligible and value
                remaining = False if value is True else eligible if value is False else eligible and None
                pending.append((parent, remaining))
        states.append(active)
    return states


def _scan_block(label: str, rows: Numbered, added: set[int], full_file: bool) -> list[Finding]:
    """Inspect one file or one contiguous diff hunk. Never borrow evidence across gaps."""
    cuda = Path(label).suffix.lower() in CUDA_EXTS
    code, ptx = _mask("\n".join(text for _, text in rows), cuda)
    win = _branches(code, _WINDOWS)
    msvc = _branches(code, _MSVC)
    hip = _branches(code, _HIP) if cuda else []
    older = _branches(code, _OLDER_CUDA) if ptx else []
    findings: list[Finding] = []
    has_list = minmax_risk = False
    nominmax = [False]
    probe_depth: int | None = None
    depth = 0
    generic = _branches(code, {}) if any("170" in line for line in code) else []

    def flag(rule: str, message: str, severity: str = "error") -> None:
        findings.append(Finding(rule, severity, label, number, message, raw.strip()[:120]))

    for i, (number, raw) in enumerate(rows):
        line = code[i]
        # An unknown arm may protect its own include, never an unrelated sibling.
        if "#" in line and (directive := _BRANCH.match(line)):
            kind = directive[1]
            if kind in ("else", "elif", "endif") and len(nominmax) > 1:
                nominmax.pop()
            if kind != "endif":
                nominmax.append(nominmax[-1])
        if win[i] is not False:
            if "#" in line:
                if re.match(r"\s*#\s*define\s+NOMINMAX\b", line):
                    # Either path through ifndef/define/endif leaves NOMINMAX defined.
                    guarded = (i > 0 and i + 1 < len(code) and len(nominmax) > 1
                               and re.fullmatch(r"\s*#\s*ifndef\s+NOMINMAX\s*", code[i - 1])
                               and re.fullmatch(r"\s*#\s*endif\s*", code[i + 1]))
                    nominmax[-1] = True
                    if guarded:
                        nominmax[-2] = True
                    if win[i] is True or (guarded and (i == 1 or win[i - 2] is True)):
                        nominmax[0] = True
                if re.match(r"\s*#\s*undef\s+NOMINMAX\b", line):
                    nominmax = [False] * len(nominmax)
                if _WINDOWS_H_RE.match(line) and not any(nominmax):
                    minmax_risk = True
                if win[i] is True and re.match(r"\s*#\s*include\s*<initializer_list>", line):
                    has_list = True
            # A support probe cannot protect a call outside its lexical block.
            depth = max(0, depth + line.count("{") - line.count("}"))
            if probe_depth is not None and depth < probe_depth:
                probe_depth = None
            if depth and win[i] is True and _WDDM_SUPPORT_PROBE_RE.search(line):
                probe_depth = depth
            if number in added:
                if _POSIX_INCLUDE_RE.match(line):
                    flag("msvc_posix_header", "POSIX header visible on a possible Windows path.")
                if _POSIX_API_RE.search(line):
                    flag("msvc_posix_api", "Check POSIX I/O on this Windows path.")
                if _ENV_RE.search(line):
                    flag("msvc_environment", "Use a Windows environment wrapper.", "warning")
                if "__atomic_load_n" in line and re.search(r"\b__atomic_load_n\s*\(", line):
                    flag("msvc_atomic", "Check the MSVC atomic-load implementation.", "warning")
                if full_file and not has_list and _RANGE_RE.search(line):
                    flag("msvc_initializer_list", "Include <initializer_list> directly for a braced range.", "warning")
                    has_list = True  # One diagnostic per file.
                if minmax_risk and _RAW_STD_MINMAX_RE.search(line):
                    flag("msvc_windows_minmax", "Define NOMINMAX before windows.h or parenthesize std::min/max.", "warning")
                if probe_depth is None and _WDDM_ADV_CUDA_RE.search(line):
                    flag("wddm_cuda_no_fallback", "Check WDDM support or handle unsupported driver calls.", "warning")
        if number not in added:
            continue
        if msvc[i] is not False:
            if _GNU_EXT_RE.search(line):
                flag("msvc_gnu_ext", "Check compiler extension on a possible MSVC path.")
            if _GNU_STMT_EXPR_RE.search(line):
                flag("msvc_gnu_stmt_expr", "GNU statement expression on a possible MSVC path.")
        if cuda and hip[i] is not False and _ATTR_RE.search(line):
            flag("hip_cuda_attributes", "Check HIP compilation of the CUDA function query.", "warning")
        if i in ptx and older[i] is not False:
            flag("cuda_unguarded_arch_ptx", "Check the inline PTX target for architectures below sm_120.")
        if generic and generic[i] is not False and _HARDCODED_5090_SM_RE.search(line):
            flag("cuda_hardcoded_5090_sms", "Check assignment of 170 SMs against the actual device.")
    return findings


def scan_unit(file_label: str, lines: Numbered, full_context: str, context: Numbered | None = None) -> list[Finding]:
    """Keep line numbers and context for additions, including guards outside the changed lines."""
    rows = lines if context is None else context
    added = {n for n, _ in lines}
    findings: list[Finding] = []
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i][0] != rows[i - 1][0] + 1:
            findings.extend(_scan_block(file_label, rows[start:i], added, context is None))
            start = i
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
        "findings": [asdict(f) for f in all_findings],
    }
    return (1 if failed else 0), payload


def _compilation(database: Path, findings: list[dict]) -> dict[str, object]:
    """Map exact translation units to generated targets without executing build commands."""
    entries = json.loads(database.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Expected a CMake compile_commands.json array")
    by_source: dict[Path, set[str]] = {}
    for entry in entries:
        if (not isinstance(entry, dict)
                or not all(isinstance(entry.get(k), str) and entry[k] for k in ("directory", "file"))
                or not isinstance(entry.get("output", ""), str)):
            raise ValueError("Invalid compilation database entry")
        match = re.search(r"(?:^|/)CMakeFiles/([^/]+)\.dir/", entry.get("output", "").replace("\\", "/"))
        if match:
            source = (Path(entry["directory"]) / entry["file"]).resolve()
            by_source.setdefault(source, set()).add(match[1])

    targets = {}
    unmapped = []
    for name in sorted({f["file"] for f in findings if f["file"]}):
        owners = by_source.get(Path(name).resolve())
        if owners:
            targets[name] = sorted(owners)
        else:
            unmapped.append(name)
    return {"status": "unverified", "targets": targets, "unmapped": unmapped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static validator for Windows MSVC, WDDM, and non-5090 CUDA portability."
    )
    parser.add_argument("targets", nargs="+", help="Source files, directories, or .patch/.diff files to scan.")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report instead of concise lines.")
    parser.add_argument("--baseline", type=Path, help="Compare relative directories against a separate source tree.")
    parser.add_argument("--compile-commands", type=Path, help="Annotate JSON findings with configured CMake targets.")
    args = parser.parse_args(argv)
    if args.compile_commands and not args.json:
        parser.error("--compile-commands requires --json")

    targets = [Path(t) for t in args.targets]
    if args.baseline is None:
        exit_code, payload = run_validator(targets, strict=args.strict)
    else:
        try:
            exit_code, payload = _compare_trees(args.baseline, targets, args.strict)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    findings = payload["findings"]
    assert isinstance(findings, list)
    if args.compile_commands:
        try:
            payload["compilation"] = _compilation(args.compile_commands, findings)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        m = payload["metrics"]
        assert isinstance(m, dict)
        if "comparison" in payload:
            print("Comparison (errors/warnings). Status and diagnostics cover added findings only.")
            for group, counts in payload["comparison"].items():
                print(f"  {group}: {counts['error']}/{counts['warning']}")
        if len(findings) > 50:
            print(f"Showing the first 50 of {len(findings)} findings. Use --json for the complete list.")
        for item in findings[:50]:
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
