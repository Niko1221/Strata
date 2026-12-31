#!/usr/bin/env python3
"""
check_triggers.py — finds every PDL trigger that has no fence directly in front of it.

  tools\\lab_py.cmd tasks\\21_strata_dropin_parity_pack\\check_triggers.py [folder]      default: pack\\; exit code 1 if a place is open

sync_headers.py runs it after every pull, publish and check.

Why: a kernel of a PDL chain has to wait, fence and then trigger, so that a later kernel may read the same inputs before its own wait (the comment
"Programmatic Dependent Launch" in sm120_common.cuh). A trigger without the fence can go unnoticed in every test: old data showed up on one card and not on
another. So this reads the source.

The rule: the statement in front of `pdl_trigger();` is `__threadfence();`. An `if (...)` around the trigger is looked through, a block that starts
between the two is not. Everything else is an open place, unless ALLOWED names it with a reason. An entry of ALLOWED that no longer fits the source is an error too, so
that a changed header is read again.

Two more rules. In front of every fence that belongs to a trigger, the same function has to call pdl_wait(): a fence without a wait orders nothing against the
kernel in front. And the safe order has to be the default: DEFAULTS lists every setting that chooses the order, with the value that it must have.

What it does not prove: that the thread that waits or fences is the one that triggers. It reads text and does not know C++.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, NamedTuple, Tuple

PACK = Path(__file__).resolve().parent / "pack"
UNLINKED = "the launch has no PDL attribute, so everything in front has completed"


class Allowed(NamedTuple):
    file: str
    before: str   # regular expression for the code directly in front of the trigger: comments removed, every run of white space one space
    count: int    # how often it occurs
    reason: str


ALLOWED: List[Allowed] = [
    Allowed("act_quant_sm120.cuh", r"if constexpr \(kEarly\) \{ $", 1, "early trigger, chosen by the caller; its condition is in the notes, section 5"),
    Allowed("glue_sm120.cuh", r"if constexpr \(kEarly\) \{ $", 1, "Trigger::kEarly, chosen by the caller"),
    Allowed("iq_sm120.cuh", r"if \(p\.trigger == 1\) $", 2, "Trigger::kStart, chosen by the caller, or " + UNLINKED),
    Allowed("iq_groups_sm120.cuh", r"if \(!p\.guard\) $", 1, "Trigger::kStart, chosen by the caller, or " + UNLINKED),
    Allowed("iq_single_sm120.cuh", r"if \(!p\.guard\) $", 2, "Trigger::kStart, chosen by the caller, or " + UNLINKED),
    Allowed("q4_sm120.cuh", r"if \(a\.trigger_first\) $", 3, "Config::early_trigger, chosen by the caller, or " + UNLINKED),
    Allowed("dense_sm120.cuh", r"if \(a\.order == Order::kSolo\) \{ if \(!a\.late\) $", 2, "Order::kSolo, chosen by the caller, or " + UNLINKED),
    Allowed("tma_fp_gemm.cuh", r"if \(!g\.late_trigger\) $", 1, "early trigger; default_config() takes it only with allow_early = true, and the pack passes false"),
    Allowed("tma_quant_gemm.cuh", r"if \(!g\.late_trigger\) $", 1, "early trigger, chosen by the caller; Config::late_trigger is true by default"),
    Allowed("moe_overlap_sm120.cuh", r"if \(!pdl\) \{ $", 1, UNLINKED),
    Allowed("moe_overlap_sm120.cuh", r"else pdl_wait\(\); \} else \{ pdl_wait\(\); $", 1, "block (0, 0) waits, fences and triggers; the next kernel starts only when every block has triggered"),
]


class Default(NamedTuple):
    file: str
    setting: str  # regular expression for the setting without its value; every occurrence counts
    value: str    # what it has to be
    count: int


# Every setting whose default decides between "wait, fence, trigger" and an early trigger.
DEFAULTS: List[Default] = [
    Default("act_quant_sm120.cuh", r"\bbool early_trigger = ", "false", 1),
    Default("dense_sm120.cuh", r"\bOrder order = ", "Order::kFirstReader", 1),
    Default("glue_sm120.cuh", r"\bTrigger trigger = ", "Trigger::kAfterWait", 13),
    Default("iq_sm120.cuh", r"\bTrigger trigger = ", "Trigger::kAfterWait", 1),
    Default("iq_groups_sm120.cuh", r"\bTrigger trigger = ", "Trigger::kAfterWait", 1),
    Default("iq_single_sm120.cuh", r"\bTrigger trigger = ", "Trigger::kAfterWait", 1),
    Default("q4_sm120.cuh", r"\bbool early_trigger = ", "false", 2),
    Default("tma_fp_gemm.cuh", r"\bbool late_trigger = ", "true", 1),
    Default("tma_fp_gemm.cuh", r"\bbool allow_early = ", "false", 1),
    Default("tma_quant_gemm.cuh", r"\bbool late_trigger = ", "true", 1),
    Default("mxfp4_sm120.cuh", r"\bbool early_trigger = ", "false", 1),
    Default("hy41_sm120.cuh", r"\bglue::Trigger trigger = ", "glue::Trigger::kAfterWait", 2),
    Default("nemochonk_sm120.cuh", r"\bglue::Trigger trigger = ", "glue::Trigger::kAfterWait", 3),
    Default("qwen4_sm120.cuh", r"\bglue::Trigger trigger = ", "glue::Trigger::kAfterWait", 2),
    Default("dsv41_sm120.cuh", r"\bglue::Trigger trigger = ", "glue::Trigger::kAfterWait", 2),
    # "early" in this header is still wait, fence, trigger, only before the work instead of after it. The wait rule checks that.
    Default("zeroskip_sm120.cuh", r"\bbool early_trigger = ", "true", 2),
]
ORDER_SETTING = r"\b(?:(?:\w+::)*Trigger trigger|(?:\w+::)*Order order|bool (?:early_trigger|allow_early|late_trigger)) = "
# Settings of the same names that do not choose between a safe and an unsafe order, with the number of places.
HARMLESS = {"allreduce_sm120.cuh": 1, "dense_sm120.cuh": 1, "kv_fp8_sm120.cuh": 1, "moe_overlap_sm120.cuh": 1}


def without_comments(text: str) -> str:
    """Comments become spaces, so that line numbers stay. Strings and characters are left alone."""
    def blank(m: "re.Match[str]") -> str:
        s = m.group(0)
        return s if s[0] in "\"'" else re.sub(r"[^\n]", " ", s)
    return re.sub(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", blank, text, flags=re.S)


def strip_if(before: str) -> str:
    """Removes one `if (...)`, `if constexpr (...)` or `else` at the end."""
    b = before.rstrip()
    if b.endswith("else"):
        return b[:-4].rstrip()
    if not b.endswith(")"):
        return b
    depth = 0
    for i in range(len(b) - 1, -1, -1):
        depth += (b[i] == ")") - (b[i] == "(")
        if depth == 0:
            head = re.search(r"\bif(?: constexpr)? $", b[:i])
            return b[: head.start()].rstrip() if head else b
    return b


def find(name: str, text: str) -> Tuple[int, List[Tuple[int, str]]]:
    """Number of triggers, and (line, code in front) of those without a fence."""
    code = without_comments(text)
    total, bare = 0, []
    for m in re.finditer(r"\bpdl_trigger\s*\(\s*\)|griddepcontrol\s*\.\s*launch_dependents", code):
        if m.group(0).startswith("pdl_trigger") and re.search(r"\bvoid\s+$", code[: m.start()]):
            continue  # the definition
        if name == "sm120_common.cuh" and m.group(0).startswith("grid") and re.search(r"\bvoid\s+pdl_trigger\s*\(\s*\)\s*\{\s*asm\s+volatile\s*\(\s*\"$", code[: m.start()]):
            continue  # its body
        total += 1
        before = re.sub(r"\s+", " ", code[max(0, m.start() - 1500): m.start()])
        if not strip_if(before).endswith("__threadfence();"):
            bare.append((code.count("\n", 0, m.start()) + 1, before))
    return total, bare


def fences_without_wait(text: str) -> List[int]:
    """Lines of the fences that stand in front of a trigger although their function has not waited before. A function starts with the last line that is not indented, #pragma aside."""
    code = without_comments(text)
    lines = []
    for m in re.finditer(r"__threadfence\(\);(?=\s*(?:if (?:constexpr )?\([^;{}]*\)\s*)?(?:pdl_trigger\(\)|asm volatile\(\"griddepcontrol\.launch))", code):
        start = max(s.start() for s in re.finditer(r"^[^\s#]", code[: m.start()], flags=re.M))
        if not re.search(r"\bpdl_wait\s*\(\s*\)|griddepcontrol\s*\.\s*wait", code[start: m.start()]):
            lines.append(code.count("\n", 0, m.start()) + 1)
    return lines


def defaults(files: List[Tuple[str, str]]) -> List[str]:
    """Settings whose default is not the safe order, and settings that DEFAULTS does not know yet."""
    problems = []
    for name, text in files:
        code = re.sub(r"[ \t]+", " ", without_comments(text))
        known = HARMLESS.get(name, 0)
        for d in (d for d in DEFAULTS if d.file == name):
            places = [code[m.end():] for m in re.finditer(d.setting, code)]
            known += len(places)
            right = sum(re.match(re.escape(d.value) + r"\s*[;,)]", p) is not None for p in places)
            if right != d.count or len(places) != d.count:
                problems.append(f"{name}: {right} of {len(places)} defaults are {d.value}, expected {d.count} of {d.count}: an unsafe order may be the default")
        found = len(re.findall(ORDER_SETTING, code))
        if found != known:
            problems.append(f"{name}: {found} settings for the order, {known} known; read the header again and update DEFAULTS")
    return problems


def check(files: List[Tuple[str, str]]) -> Tuple[List[str], List[str], int]:
    """(open places, notes on allowed places, number of triggers)"""
    problems, notes, triggers = [], [], 0
    for name, text in files:
        total, bare = find(name, text)
        triggers += total
        rules = [a for a in ALLOWED if a.file == name]
        hits = [0] * len(rules)
        for line, before in bare:
            fits = [i for i, a in enumerate(rules) if re.search(a.before, before)]
            if len(fits) == 1:
                hits[fits[0]] += 1
                notes.append(f"{name}:{line}: allowed: {rules[fits[0]].reason}")
            else:
                problems.append(f"{name}:{line}: no fence in front of the trigger: ...{before[-90:].strip()} pdl_trigger();")
        problems += [f"{name}:{line}: a fence and a trigger, but no pdl_wait() in front of them in this function" for line in fences_without_wait(text)]
        for a, n in zip(rules, hits):
            if n != a.count:
                problems.append(f"{name}: expected {a.count} place(s) with the reason \"{a.reason}\", found {n}; read the header again and update ALLOWED")
    return problems + defaults(files), notes, triggers


def self_test(files: List[Tuple[str, str]]) -> List[str]:
    """Takes away every fence in front of a trigger, one at a time: each has to be found."""
    faults, tried = [], 0
    clean = {name: len(find(name, text)[1]) for name, text in files}
    for name, text in files:
        code = without_comments(text)
        for m in re.finditer(r"__threadfence\(\);(?=\s*(?:if (?:constexpr )?\([^;{}]*\)\s*)?pdl_trigger\(\))", code):
            tried += 1
            if len(find(name, code[: m.start()] + code[m.end():])[1]) != clean[name] + 1:
                faults.append(f"self-test: a fence taken away from {name}:{code.count(chr(10), 0, m.start()) + 1} went unnoticed")
    for name, text in files:  # every wait taken away: each function with a fence has to be found; every default turned around: likewise
        fenced = len(re.findall(r"__threadfence\(\);\s*(?:if (?:constexpr )?\([^;{}]*\)\s*)?pdl_trigger\(\)", without_comments(text)))
        if len(fences_without_wait(re.sub(r"\bpdl_wait\s*\(\s*\)", "no_wait()", text))) < fenced:
            faults.append(f"self-test: {name} without any pdl_wait() went unnoticed")
        for d in (d for d in DEFAULTS if d.file == name):
            wrong = re.sub(d.setting + re.escape(d.value), lambda m: m.group(0)[: -len(d.value)] + "kOther", text, count=1)
            if wrong == text or not defaults([(name, wrong)]):
                faults.append(f"self-test: another default for {d.setting} in {name} went unnoticed")
    if tried == 0:
        faults.append("self-test: no fence in front of any trigger; is this the right folder?")
    snippets = {"void f() { pdl_wait(); __threadfence(); pdl_trigger(); }": 0, "void f() { pdl_wait(); pdl_trigger(); }": 1, "void f() { __threadfence(); if (a && (b || c)) pdl_trigger(); }": 0,
                "void f() { pdl_wait(); // __threadfence();\n pdl_trigger(); }": 1, "void f() { __threadfence(); x = 1; pdl_trigger(); }": 1, "void f() { __threadfence(); if (a) { pdl_trigger(); } }": 1,
                "void f() { asm volatile(\"griddepcontrol.launch_dependents;\"); }": 1, "// pdl_trigger();\nvoid pdl_trigger() { }": 0}
    faults += [f"self-test: wrong answer for: {s!r}" for s, want in snippets.items() if len(find("x.cuh", s)[1]) != want]
    return faults


def run(folder: Path, names: List[str] = (), quiet: bool = False) -> int:
    paths = [folder / n for n in names] if names else sorted(p for p in folder.iterdir() if p.suffix in (".cuh", ".hpp"))
    wanted = {a.file for a in ALLOWED}
    if not names:  # test headers and Wave-1 baselines are not shipped
        paths = [p for p in paths if not re.match(r"parity_|baseline_|wave2_|joint_|pack_bench", p.name)]
    files = [(p.name, p.read_text(encoding="utf-8")) for p in paths if p.is_file()]
    problems, notes, triggers = check(files)
    problems += [f"{n}: missing in {folder}" for n in sorted(wanted - {name for name, _ in files})]
    problems += self_test(files)
    if not quiet:
        for n in notes:
            print(f"  {n}")
    for p in problems:
        print(f"OPEN {p}")
    print(f"triggers: {triggers} in {len(files)} headers, {len(notes)} without a fence for a listed reason, {len(problems)} open")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else PACK))
