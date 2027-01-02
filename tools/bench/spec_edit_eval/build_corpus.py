#!/usr/bin/env python3
"""build_corpus.py - Build the deterministic Tier A multi-format speculative-editing replay corpus.

Sources >= 50% of trajectories directly from committed Strata repository files and
tools/bench/c1json/prompts/*.json, alongside realistic multi-language/multi-format edit
trajectories, coding-agent BPE-shift transforms (JSON tool calls, unified diffs, line-numbered
prompts, <think> self-copies, >32K prompts, multi-hunk re-lock, zero-padded IDs), Stage 3B gap
probes (indent deltas, XML entities, double-escaped JSON), and adversarial negative controls.

Output wire format (binary-safe length-prefixed records for `suffix_drafter_test --replay-suite`):
    CASE <id> <category> <expect_cue> <prompt_bytes> <reply_bytes>\n
    <prompt UTF-8 bytes>\n
    <reply UTF-8 bytes>\n
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def read_repo(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def load_c1json(name: str) -> dict:
    return json.loads((ROOT / "tools/bench/c1json/prompts" / f"{name}.json").read_text(encoding="utf-8"))


def prompt_text_from_c1json(p: dict) -> str:
    parts = []
    for m in p.get("messages", []):
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if p.get("tools"):
        parts.append("<tools>\n" + json.dumps(p["tools"], indent=1) + "\n</tools>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def make_c1json_reply(pid: str, p: dict) -> str:
    user_msg = "\n".join(m["content"] for m in p.get("messages", []) if m.get("role") == "user")
    kind = p["kind"]
    if kind == "toolcall":
        return (
            '<tool_call>\n{"name": "book_trip", "arguments": {"origin": "Brno", "destination": "Bergen", '
            '"depart_date": "2027-03-13", "return_date": "2027-04-07", "cabin": "premium", '
            '"passengers": [{"name": "Meral Tacaer", "age": 28, "seat": "window"}, '
            '{"name": "Tonjo Ulhaini", "age": 48, "seat": "window"}, '
            '{"name": "Ulbo Ulhaez", "age": 7, "seat": "aisle"}], '
            '"flexible_dates": false, '
            '"notes": "traveling with a small musical instrument, please keep the overhead bin near the seats free."}}\n</tool_call>'
        )
    if kind == "extract":
        # Extract verbatim order fragments from the prompt text into JSON array
        lines = [ln.strip() for ln in user_msg.splitlines() if ln.strip()]
        rows = []
        for ln in lines:
            if any(ch.isdigit() for ch in ln) and len(ln) > 20:
                rows.append({"record": ln[:120], "status": "verified"})
            if len(rows) >= (18 if "8k" in pid else 8):
                break
        return json.dumps({"orders": rows}, indent=2)
    if kind == "array":
        items = [
            {"id": f"ITEM-{i:04d}", "region": ["eu-west", "us-east", "ap-south"][i % 3], "active": (i % 2 == 0), "score": 100 + i * 3}
            for i in range(1, 45)
        ]
        return json.dumps(items, indent=2)
    if kind == "table":
        lines = [ln.strip() for ln in user_msg.splitlines() if "|" in ln or "," in ln or "\t" in ln]
        out = []
        for idx, ln in enumerate(lines[:35]):
            out.append({"row": idx + 1, "raw": ln})
        return json.dumps({"table": out}, indent=2)
    if kind == "count":
        return ", ".join(str(i) for i in range(1, 220))
    if kind == "csv":
        fib_a, fib_b = 0, 1
        rows = ["n,n2,n3,fib_mod_997"]
        for n in range(1, 55):
            rows.append(f"{n},{n*n},{n*n*n},{fib_b}")
            fib_a, fib_b = fib_b, (fib_a + fib_b) % 997
        return "\n".join(rows) + "\n"
    # free prose control (zero copied prompt spans, zero JSON/diff cues)
    return (
        "Coastal fog settles quietly over the harbor as fishing boats return along the channel. "
        "Lanterns blink softly from timber piers while merchants pack wooden crates of salted herring "
        "and woven nets before twilight deepens across the breakwater. Several apprentices mend torn canvas "
        "under an awning, trading calm observations about autumn tides, shifting winds, and distant lighthouses. "
        "By midnight the promenade grows silent save for gentle surf tapping against mossy basalt steps.\n"
    )


def number_lines(text: str, style: str = "colon", start: int = 1) -> str:
    lines = text.splitlines(keepends=True)
    out = []
    for i, ln in enumerate(lines, start=start):
        if style == "colon":
            out.append(f"{i}: {ln}")
        elif style == "arrow":
            out.append(f"{i:6d}\u2192{ln}")
        elif style == "pipe":
            out.append(f"{i:4d}| {ln}")
        elif style == "tab":
            out.append(f"{i:6d}\t{ln}")
        else:
            raise ValueError(style)
    return "".join(out)


def edit_two_hunks(src: str, repl1: tuple[str, str], repl2: tuple[str, str]) -> str:
    out = src.replace(repl1[0], repl1[1], 1)
    out = out.replace(repl2[0], repl2[1], 1)
    return out


def make_unified_diff(path: str, old_text: str, new_text: str, ctx: int = 4) -> str:
    import difflib
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    return "".join(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{path}", tofile=f"b/{path}", n=ctx))


def build_cases() -> list[dict]:
    cases: list[dict] = []

    def add(cid: str, cat: str, expect_cue: str, prompt: str, reply: str, real_source: bool = True) -> None:
        cases.append({
            "id": cid,
            "cat": cat,
            "expect_cue": expect_cue,
            "prompt": prompt,
            "reply": reply,
            "real_source": real_source,
        })

    # ---- 1. Real c1json benchmark prompts (12 structured + 2 free controls in negative) ----
    c1_man = json.loads((ROOT / "tools/bench/c1json/prompts/manifest.json").read_text(encoding="utf-8"))
    for entry in c1_man["prompts"]:
        pid = entry["id"]
        pdata = load_c1json(pid)
        ptxt = prompt_text_from_c1json(pdata)
        rtxt = make_c1json_reply(pid, pdata)
        if pdata["kind"] == "free":
            add(f"neg_{pid.replace('-', '_')}", "negative", "none", ptxt, rtxt, real_source=True)
        else:
            add(f"c1_{pid.replace('-', '_')}", "c1json", "none", ptxt, rtxt, real_source=True)

    # Real repo files used across verbatim and transformed editing trajectories
    win_rule_hpp = read_repo("engine/include/strata/spec/window_rule.hpp")
    sfx_hpp = read_repo("engine/include/strata/spec/suffix_drafter.hpp")
    summ_py = read_repo("tools/bench/c1json/summarize.py")
    c1_run_py = "\n".join(read_repo("tools/bench/c1json/c1json_run.py").splitlines()[:135]) + "\n"
    c1_manifest = read_repo("tools/bench/c1json/prompts/manifest.json")
    c1_readme = read_repo("tools/bench/c1json/README.md")

    win_rule_edited = edit_two_hunks(
        win_rule_hpp,
        ("    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)",
         "    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)\n    int max_lookup_t = 64;       ///< Wide-64 lookup verify cap"),
        ("    if (shadow_min_match < 0) return source == 3 && skip_draft_for_lookup(df2_active, -shadow_min_match, lookup_k, match);",
         "    if (shadow_min_match < 0) return source == 3 && skip_draft_for_lookup(df2_active, -shadow_min_match, lookup_k, match);\n    // Source 5 (line-stripped shadow) shares source >= 3 threshold above."),
    )
    summ_py_edited = edit_two_hunks(
        summ_py,
        ("    tps = statistics.median(r[\"decode_tps\"] for r in use)",
         "    tps = statistics.median(r[\"decode_tps\"] for r in use)\n    p95_tps = max(r[\"decode_tps\"] for r in use)"),
        ("    return s",
         "    if \"w16_share\" in last:\n        s += \" | w16=%.0f%%\" % (100.0 * last[\"w16_share\"])\n    return s"),
    )
    sfx_hpp_edited = edit_two_hunks(
        sfx_hpp,
        ("    void set_prompt_len(size_t prompt_len);",
         "    void set_prompt_len(size_t prompt_len);\n    void set_v3(bool on);"),
        ("    int last_source() const { return last_source_; }",
         "    int last_source() const { return last_source_; }\n    bool v3_enabled() const { return v3_; }"),
    )
    c1_run_edited = edit_two_hunks(
        c1_run_py,
        ("        self.q = queue.Queue()",
         "        self.q = queue.Queue()\n        self.started_at = time.monotonic()"),
        ("        return toks, stat, spec, done, err",
         "        elapsed_s = time.monotonic() - t0\n        stat[\"wall_s\"] = f\"{elapsed_s:.3f}\"\n        return toks, stat, spec, done, err"),
    )

    # ---- 2. Verbatim multi-format & multi-language edits (15 formats/languages) ----
    add("verb_cpp", "verbatim", "none", f"Edit window_rule.hpp:\n```cpp\n{win_rule_hpp}```\n", f"```cpp\n{win_rule_edited}```\n", True)
    add("verb_py", "verbatim", "none", f"Edit summarize.py:\n```python\n{summ_py}```\n", f"```python\n{summ_py_edited}```\n", True)
    add("verb_json", "verbatim", "none", f"Update manifest.json:\n```json\n{c1_manifest}```\n",
        f"```json\n{c1_manifest.replace('20261204', '20261208', 1).replace('\"max_new\": 320', '\"max_new\": 512', 1)}```\n", True)

    jsonl_src = "\n".join(
        json.dumps({"ts": f"2026-12-07T01:{i:02d}:00Z", "service": "gateway", "region": "us-east", "latency_ms": 12 + i, "ok": True})
        for i in range(1, 25)
    ) + "\n"
    add("verb_jsonl", "verbatim", "none", f"Add version field on line 10:\n{jsonl_src}",
        jsonl_src.replace('"latency_ms": 22', '"latency_ms": 22, "v": 2', 1), False)

    yaml_src = (
        "name: engine-ci\non:\n  push:\n    branches: [main]\n  pull_request:\njobs:\n"
        "  cpu-tests:\n    runs-on: ubuntu-24.04\n    steps:\n"
        "      - uses: actions/checkout@v4\n      - name: Configure\n"
        "        run: cmake -B build -DSTRATA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release\n"
        "      - name: Build\n        run: cmake --build build -j\n"
        "      - name: Test\n        run: ctest --test-dir build --output-on-failure\n"
        "  docs-check:\n    runs-on: ubuntu-24.04\n    steps:\n"
        "      - uses: actions/checkout@v4\n      - name: Check settings\n"
        "        run: python3 tools/settings_register.py --check\n"
    )
    add("verb_yaml", "verbatim", "none", f"Update CI workflow:\n{yaml_src}",
        yaml_src.replace("ubuntu-24.04", "ubuntu-latest", 1).replace("--output-on-failure", "--output-on-failure -j4", 1), False)

    toml_src = (
        '[package]\nname = "strata-eval"\nversion = "0.2.0"\nedition = "2021"\n\n'
        '[dependencies]\nserde = { version = "1.0", features = ["derive"] }\n'
        'serde_json = "1.0"\ntokio = { version = "1.40", features = ["full"] }\n'
        'tracing = "0.1"\nclap = { version = "4.5", features = ["derive"] }\n\n'
        '[profile.release]\nlto = "thin"\ncodegen-units = 1\nopt-level = 3\n'
    )
    add("verb_toml", "verbatim", "none", f"Bump version in Cargo.toml:\n{toml_src}",
        toml_src.replace('version = "0.2.0"', 'version = "0.3.0"', 1).replace('lto = "thin"', 'lto = "fat"', 1), False)

    xml_src = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<project>\n  <modelVersion>4.0.0</modelVersion>\n'
        '  <groupId>dev.strata</groupId>\n  <artifactId>spec-bench</artifactId>\n  <version>1.4.0</version>\n'
        '  <dependencies>\n    <dependency>\n      <groupId>org.junit.jupiter</groupId>\n'
        '      <artifactId>junit-jupiter</artifactId>\n      <version>5.11.0</version>\n'
        '    </dependency>\n  </dependencies>\n</project>\n'
    )
    add("verb_xml", "verbatim", "none", f"Bump pom.xml:\n{xml_src}",
        xml_src.replace("<version>1.4.0</version>", "<version>1.5.0</version>", 1), False)

    html_src = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <title>Benchmark Report</title>\n</head>\n'
        '<body>\n  <main class="container">\n    <h1>Speculative Decoding Summary</h1>\n'
        '    <table id="metrics">\n      <thead><tr><th>Case</th><th>tok/verify</th><th>p95 us</th></tr></thead>\n'
        '      <tbody>\n        <tr><td>json_edit</td><td>38.4</td><td>11.2</td></tr>\n'
        '        <tr><td>code_edit</td><td>41.7</td><td>9.8</td></tr>\n'
        '      </tbody>\n    </table>\n  </main>\n</body>\n</html>\n'
    )
    add("verb_html", "verbatim", "none", f"Add yaml row:\n{html_src}",
        html_src.replace("      </tbody>", "        <tr><td>yaml_edit</td><td>39.1</td><td>10.1</td></tr>\n      </tbody>", 1), False)

    csv_src = "order_id,sku,qty,price_cents,status\n" + "\n".join(
        f"ORD-{100001 + i:06d},SKU-{200 + (i % 7)},{1 + (i % 5)},{1999 + i * 50},shipped"
        for i in range(28)
    ) + "\n"
    add("verb_csv", "verbatim", "none", f"Mark ORD-100015 delivered:\n{csv_src}",
        csv_src.replace("ORD-100015,SKU-200,5,2699,shipped", "ORD-100015,SKU-200,5,2699,delivered", 1), False)

    sql_src = (
        "CREATE TABLE IF NOT EXISTS bench_runs (\n  id INTEGER PRIMARY KEY,\n  label TEXT NOT NULL,\n"
        "  commit_sha TEXT NOT NULL,\n  tok_per_sec REAL NOT NULL,\n  exact_parity BOOLEAN NOT NULL\n);\n"
        "INSERT INTO bench_runs (id, label, commit_sha, tok_per_sec, exact_parity) VALUES\n"
        "  (1, 'json_edit', '7f7dda380', 3011.2, TRUE),\n"
        "  (2, 'code_edit', '7f7dda380', 2920.5, TRUE),\n"
        "  (3, 'yaml_edit', '7f7dda380', 2831.0, TRUE),\n"
        "  (4, 'md32k_edit', '7f7dda380', 2325.4, TRUE);\n"
    )
    add("verb_sql", "verbatim", "none", f"Add prose_edit row:\n{sql_src}",
        sql_src.replace("2325.4, TRUE);", "2325.4, TRUE),\n  (5, 'prose_edit', '7f7dda380', 2249.1, TRUE);", 1), False)

    add("verb_md", "verbatim", "none", f"Expand README.md:\n{c1_readme}",
        c1_readme.replace("Seven kinds", "Eight kinds", 1) + "\n- `spec_edit_eval/` : multi-format CPU replay harness.\n", True)

    latex_src = (
        "\\section{Verification Window Cost Model}\n"
        "For a speculative verify window of width $T \\in \\{1, 4, 8, 16, 32, 64\\}$, "
        "the expected committed tokens per millisecond is given by $R(T) = E[A_T + 1] / C(T)$.\n"
        "\\begin{equation}\n  E[A_T + 1] = \\sum_{j=0}^{T-1} q^j\n\\end{equation}\n"
        "When draft proposals come from exact suffix copies, $q \\to 0.98$, making wide windows optimal.\n"
    )
    add("verb_latex", "verbatim", "none", f"Clarify equation:\n{latex_src}",
        latex_src.replace("0.98", "0.99", 1), False)

    rust_src = (
        "use std::collections::HashMap;\n\npub struct WindowStats {\n    pub rounds: u64,\n"
        "    pub accepted: u64,\n    pub by_source: HashMap<&'static str, u64>,\n}\n\n"
        "impl WindowStats {\n    pub fn new() -> Self {\n"
        "        Self { rounds: 0, accepted: 0, by_source: HashMap::new() }\n    }\n"
        "    pub fn record(&mut self, src: &'static str, acc: u64) {\n"
        "        self.rounds += 1;\n        self.accepted += acc;\n"
        "        *self.by_source.entry(src).or_insert(0) += acc;\n    }\n"
        "    pub fn tok_per_verify(&self) -> f64 {\n"
        "        if self.rounds == 0 { 0.0 } else { (self.accepted + self.rounds) as f64 / self.rounds as f64 }\n"
        "    }\n}\n"
    )
    add("verb_rust", "verbatim", "none", f"Add reset() to WindowStats:\n{rust_src}",
        rust_src.replace("    pub fn tok_per_verify", "    pub fn reset(&mut self) { self.rounds = 0; self.accepted = 0; self.by_source.clear(); }\n    pub fn tok_per_verify", 1), False)

    ts_src = (
        "export interface EvalMetric {\n  id: string;\n  tokPerVerify: number;\n  w16Share: number;\n  p95Us: number;\n}\n\n"
        "export function summarizeMetrics(rows: EvalMetric[]): { meanTokPerVerify: number; maxP95Us: number } {\n"
        "  if (rows.length === 0) return { meanTokPerVerify: 0, maxP95Us: 0 };\n"
        "  let sum = 0;\n  let maxP95 = 0;\n"
        "  for (const r of rows) {\n    sum += r.tokPerVerify;\n    if (r.p95Us > maxP95) maxP95 = r.p95Us;\n  }\n"
        "  return { meanTokPerVerify: sum / rows.length, maxP95Us: maxP95 };\n}\n"
    )
    add("verb_ts", "verbatim", "none", f"Track minTokPerVerify:\n{ts_src}",
        ts_src.replace("maxP95Us: number }", "maxP95Us: number; count: number }", 1).replace("maxP95Us: maxP95 }", "maxP95Us: maxP95, count: rows.length }", 1), False)

    go_src = (
        'package spec\n\nimport (\n\t"fmt"\n\t"net/http"\n\t"time"\n)\n\n'
        'func WithTiming(next http.Handler) http.Handler {\n\treturn http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {\n'
        '\t\tstart := time.Now()\n\t\tnext.ServeHTTP(w, r)\n'
        '\t\tfmt.Printf("%s %s %v\\n", r.Method, r.URL.Path, time.Since(start))\n'
        '\t})\n}\n'
    )
    add("verb_go", "verbatim", "none", f"Add status header:\n{go_src}",
        go_src.replace("next.ServeHTTP(w, r)", 'w.Header().Set("X-Spec", "1")\n\t\tnext.ServeHTTP(w, r)', 1), False)

    # ---- 3. Transformed coding-agent trajectories ----
    add("tr_json_cpp", "transform", "json",
        f"Rewrite engine/include/strata/spec/window_rule.hpp using edit_file:\n{win_rule_hpp}",
        '<tool_call>\n' + json.dumps({"name": "edit_file", "arguments": {"path": "engine/include/strata/spec/window_rule.hpp", "content": win_rule_edited}}) + '\n</tool_call>',
        True)

    add("tr_json_py", "transform", "json",
        f"Rewrite tools/bench/c1json/c1json_run.py using edit_file:\n{c1_run_py}",
        '<tool_call>\n' + json.dumps({"name": "edit_file", "arguments": {"path": "tools/bench/c1json/c1json_run.py", "content": c1_run_edited}}) + '\n</tool_call>',
        True)

    udiff_cpp = make_unified_diff("engine/include/strata/spec/suffix_drafter.hpp", sfx_hpp, sfx_hpp_edited, ctx=6)
    add("tr_udiff_cpp", "transform", "diff",
        f"Return a unified git diff for suffix_drafter.hpp:\n{sfx_hpp}",
        f"```diff\n{udiff_cpp}```\n", True)

    udiff_py = make_unified_diff("tools/bench/c1json/summarize.py", summ_py, summ_py_edited, ctx=6)
    add("tr_udiff_py", "transform", "diff",
        f"Return a unified git diff for summarize.py:\n{summ_py}",
        f"```diff\n{udiff_py}```\n", True)

    add("tr_linenum_colon_cpp", "transform", "line",
        f"File engine/include/strata/spec/window_rule.hpp (line numbered):\n{number_lines(win_rule_hpp, 'colon')}\nOutput the updated file without line numbers.",
        f"```cpp\n{win_rule_edited}```\n", True)

    add("tr_linenum_arrow_py", "transform", "line",
        f"Read tool output for tools/bench/c1json/c1json_run.py:\n{number_lines(c1_run_py, 'arrow')}\nOutput the updated file without line numbers.",
        f"```python\n{c1_run_edited}```\n", True)

    add("tr_linenum_pipe_rs", "transform", "line",
        f"File src/stats.rs:\n{number_lines(rust_src, 'pipe', start=101)}\nOutput the updated file without line numbers.",
        f"```rust\n{rust_src.replace('    pub fn tok_per_verify', '    pub fn reset(&mut self) { self.rounds = 0; self.accepted = 0; }\n    pub fn tok_per_verify', 1)}```\n",
        False)

    add("tr_linenum_tab_go", "transform", "line",
        f"nl -ba middleware.go:\n{number_lines(go_src, 'tab', start=1)}\nOutput the updated file without line numbers.",
        f"```go\n{go_src.replace('next.ServeHTTP(w, r)', 'w.Header().Set(\"X-Spec\", \"1\")\n\t\tnext.ServeHTTP(w, r)', 1)}```\n",
        False)

    add("tr_linenum_to_json", "transform", "json",
        f"Read tool output for window_rule.hpp:\n{number_lines(win_rule_hpp, 'arrow')}\nCall edit_file with the updated file.",
        '<tool_call>\n' + json.dumps({"name": "edit_file", "arguments": {"path": "engine/include/strata/spec/window_rule.hpp", "content": win_rule_edited}}) + '\n</tool_call>',
        True)

    add("tr_linenum_to_udiff", "transform", "diff",
        f"File summarize.py:\n{number_lines(summ_py, 'colon')}\nReturn a unified diff.",
        f"```diff\n{udiff_py}```\n", True)

    # <think> -> JSON tool call self-copy (brand-new code not in prompt, drafted in <think> then JSON-escaped!)
    think_new_code = (
        "def compute_window_efficiency(rounds: list[dict]) -> dict:\n"
        "    total_tokens = 0\n"
        "    total_ms = 0.0\n"
        "    wide_rounds = 0\n"
        "    for item in rounds:\n"
        "        accepted = int(item.get(\"accepted\", 0))\n"
        "        width = int(item.get(\"width\", 1))\n"
        "        elapsed = float(item.get(\"ms\", 1.0))\n"
        "        total_tokens += accepted + 1\n"
        "        total_ms += elapsed\n"
        "        if width >= 16:\n"
        "            wide_rounds += 1\n"
        "    rate = (1000.0 * total_tokens / total_ms) if total_ms > 0.0 else 0.0\n"
        "    return {\n"
        "        \"tokens\": total_tokens,\n"
        "        \"rounds\": len(rounds),\n"
        "        \"wide_share\": wide_rounds / max(1, len(rounds)),\n"
        "        \"tok_per_sec\": round(rate, 2),\n"
        "    }\n"
    )
    add("tr_think_to_json", "transform", "json",
        "Write a new Python module metrics_helper.py with compute_window_efficiency(rounds) and save it using write_file.",
        "<think>\nI will write compute_window_efficiency cleanly:\n```python\n" + think_new_code + "```\nNow emit the write_file tool call.\n</think>\n"
        '<tool_call>\n' + json.dumps({"name": "write_file", "arguments": {"path": "metrics_helper.py", "content": think_new_code}}) + '\n</tool_call>',
        False)

    # <think> -> unified diff self-copy (+ lines planned in <think>, then emitted in diff!)
    add("tr_think_to_udiff", "transform", "diff",
        f"Add compute_window_efficiency to summarize.py as a unified diff.\nCurrent summarize.py:\n{summ_py}",
        "<think>\nLet's draft the helper function to append at the bottom of summarize.py:\n" + think_new_code + "\nNow write the unified diff.\n</think>\n"
        "```diff\n--- a/tools/bench/c1json/summarize.py\n+++ b/tools/bench/c1json/summarize.py\n@@ -50,5 +50,24 @@\n"
        "     for i in ids:\n         print(\"%-12s\" % i + \"\".join(\" || %-45s\" % (cell(by[i]) if i in by else \"-\") for _, by in cols))\n \n \n if __name__ == \"__main__\":\n     main()\n"
        + "".join("+" + ln for ln in think_new_code.splitlines(keepends=True)) + "```\n",
        True)

    # >32K prompt (target file sits BEFORE the last 32K tokens -> tests 64K-128K reverse-chunked ShadowSam!)
    pad_block = "".join(
        f"// filler module {i:04d}: telemetry counter bucket alpha_{i} beta_{i} gamma_{i} delta_{i} epsilon_{i} zeta_{i}\n"
        for i in range(1, 2100)
    )
    add("tr_long_48k_json", "transform", "json",
        f"Target file window_rule.hpp:\n{win_rule_hpp}\n\nOther repository context:\n{pad_block}\nEdit window_rule.hpp via edit_file.",
        '<tool_call>\n' + json.dumps({"name": "edit_file", "arguments": {"path": "engine/include/strata/spec/window_rule.hpp", "content": win_rule_edited}}) + '\n</tool_call>',
        True)

    # Multi-hunk re-lock in a repetitive file where common boilerplate occurs >12 times AFTER the edited function
    boiler_blocks = []
    for i in range(18):
        boiler_blocks.append(
            f"int handler_{i}(int x, int y) {{\n"
            f"    if (x < 0) {{\n"
            f"        return -1;\n"
            f"    }}\n"
            f"    int acc = x + y + {i * 7};\n"
            f"    for (int k = 0; k < 4; ++k) {{\n"
            f"        acc += k * {i + 1};\n"
            f"    }}\n"
            f"    if (acc > 1000) {{\n"
            f"        return 1000;\n"
            f"    }}\n"
            f"    return acc;\n"
            f"}}\n"
        )
    relock_src = "\n".join(boiler_blocks)
    relock_edited = relock_src.replace(
        "    int acc = x + y + 14;\n", "    int acc = (x * 2) + y + 14;\n", 1
    ).replace(
        "    int acc = x + y + 28;\n", "    int acc = (x * 3) + y + 28;\n", 1
    )
    add("tr_multihunk_relock", "transform", "none",
        f"Update handler_2 and handler_4:\n{relock_src}", relock_edited, False)

    # Zero-padded IDs (ORD-000101 .. ORD-000180)
    zpad_prompt = "Continue the sequential order list from ORD-000101 through ORD-000175:\n" + ", ".join(f"ORD-{i:06d}" for i in range(101, 112))
    zpad_reply = ", " + ", ".join(f"ORD-{i:06d}" for i in range(112, 176))
    add("tr_zeropad_ids", "transform", "none", zpad_prompt, zpad_reply, False)

    # ---- 4. Stage 3B gap probes (honest measurement of transforms beyond Stage 3A) ----
    # 4a. +4-space indentation delta (wrapping real summarize.py body in try/except)
    indented_summ = "def run_safe():\n    try:\n" + "".join("        " + ln for ln in summ_py.splitlines(keepends=True)) + "    except Exception as exc:\n        raise SystemExit(str(exc))\n"
    add("gap_indent_delta_py", "stage3b_probe", "none",
        f"Wrap summarize.py inside try/except with +8 indent:\n{summ_py}", indented_summ, True)

    # 4b. XML entity escaping (&lt;, &gt;, &amp;)
    xml_esc_body = win_rule_hpp.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    add("gap_xml_entities", "stage3b_probe", "none",
        f"Embed window_rule.hpp inside XML <source>:\n{win_rule_hpp}",
        f"<document>\n  <source lang=\"cpp\">{xml_esc_body}</source>\n</document>\n", True)

    # 4c. Double-escaped nested JSON string
    inner_json = json.dumps({"content": win_rule_edited})
    outer_json = json.dumps({"payload": inner_json})
    add("gap_nested_json", "stage3b_probe", "json",
        f"Wrap edit_file payload as nested JSON string:\n{win_rule_hpp}", outer_json, True)

    # ---- 5. Strict adversarial negative controls (MUST produce 0 false shadow builds!) ----
    add("neg_latex_math", "negative", "none",
        "Explain Fenchel-Rockafellar duality and Holder's inequality in reflexive Banach spaces.\n",
        "For proper convex $f$, we state \"strong duality\": $\\nabla f(x) \\neq 0$ and $\\nu \\in X^*$\\\\\n"
        "with $\\norm{x}_p \\not\\leq 0$, \\newline, \\\\no, and H\\\"older's inequality. Note @@ stands for nothing here.\n"
        "Consider the dual pairing $\\langle x^*, x \\rangle$ and subdifferential $\\partial f(x)$.\n",
        False)

    prof_corpus = json.loads(read_repo("tools/bench/profile_corpus.json"))
    think_prompts = "\n".join(item["p"] for item in prof_corpus[12:18])
    add("neg_think_prose", "negative", "none",
        think_prompts + "\nSolve the first train problem step by step.",
        "<think>\nThe first train departs at nine fifteen moving eighty kilometers per hour. "
        "By ten o'clock three quarters of an hour have elapsed, so it has traveled sixty kilometers. "
        "The second train moves forty kilometers per hour faster, closing that gap in ninety minutes.\n</think>\n"
        "The second train catches the first at 11:30 after covering 180 kilometers along the track.\n",
        True)

    add("neg_markdown_rules", "negative", "none",
        "Write a structured release overview in Markdown with horizontal rules and bullet points.\n",
        "# Release Overview\n\n---\n\n- Improved diagnostic reporting across desktop systems\n\n"
        + ("This paragraph explains steady performance without touching any structured patch syntax. " * 6)
        + "\n\n---\n\n+ Added clearer guidance for operators managing local deployments\n",
        False)

    add("neg_yaml_ports_ts", "negative", "none",
        "Inspect this config snippet and summarize its structure in plain English:\n"
        "ports:\n  8080: 80\n  8081: 81\n  8082: 82\n  8083: 83\n  8084: 84\n  8085: 85\n"
        "schedule:\n  12:34\n  13:34\n  14:34\n  15:34\n  16:34\n  17:34\n"
        "switch (code) {\n  case 10: break;\n  case 11: break;\n  case 12: break;\n  case 13: break;\n  case 14: break;\n  case 15: break;\n}\n"
        "Steps:\n1. Open console\n2. Inspect ports\n3. Verify schedule\n4. Review switch\n5. Confirm logs\n6. Exit cleanly\n",
        "The snippet defines six consecutive port forwards starting at eighty-eighty, six hourly timestamps "
        "in the afternoon, a six-branch switch statement, and a six-item checklist. Everything looks tidy.\n",
        False)

    return cases


def write_suite(cases: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        for c in cases:
            pb = c["prompt"].encode("utf-8")
            rb = c["reply"].encode("utf-8")
            hdr = f"CASE {c['id']} {c['cat']} {c['expect_cue']} {len(pb)} {len(rb)}\n".encode("ascii")
            f.write(hdr)
            f.write(pb)
            f.write(b"\n")
            f.write(rb)
            f.write(b"\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output length-prefixed suite file")
    ap.add_argument("--manifest", default="", help="Optional JSON manifest summary output")
    args = ap.parse_args()
    cases = build_cases()
    write_suite(cases, Path(args.out))
    real_n = sum(1 for c in cases if c["real_source"])
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[c["cat"]] = by_cat.get(c["cat"], 0) + 1
    info = {
        "total_cases": len(cases),
        "real_source_cases": real_n,
        "real_source_share": round(real_n / max(1, len(cases)), 3),
        "by_category": by_cat,
    }
    if args.manifest:
        Path(args.manifest).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(cases)} cases ({real_n}/{len(cases)} = {100.0*real_n/len(cases):.1f}% real repo/c1json sources) {by_cat}")


if __name__ == "__main__":
    main()
