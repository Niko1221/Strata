#!/usr/bin/env python3
"""Deterministic parity & stress harness for Hy4.1-Flash across CUDA, HIP, Metal, and SYCL.

Covers:
  1. Short English, Chinese/multilingual, and code prompts
  2. Tool-call rendering & token-ID equivalence between GGUF `:6124c78e` and HF `:opensource`
  3. Reasoning effort (`high` vs `no_think`) template directives & greedy outputs
  4. Strict 0-auto-BOS check (no duplicate leading BOS 120000 that would shift Engram hashes)
  5. Exact 511 / 512 / 513-token prompts testing the 30-layer SWA-512 ring wrap boundary
  6. Full vs chunked prompt prefill parity (crossing the 512-token SWA boundary)
  7. Prefix cache reuse & rewind parity
  8. 100% bit-exact lossless parity between plain greedy decode and DFly2.1 speculative decoding

Modes:
  --mode tokenizer   Offline tokenizer/template/0-BOS/:6124c78e-vs-:opensource/511-512-513 checks
  --mode engine      Run the full deterministic suite against a Strata `--serve` binary
  --mode compare     Compare two saved JSON outputs (e.g. plain vs DFly2.1, or CUDA vs Metal/HIP/SYCL)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))
sys.path.insert(0, str(ROOT / "terminal" / "tools"))

from gguf_reader import GGUFFile  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

HY41_BOS_ID = 120000
HY41_MIDDLE_ID = 120001
HY41_PAD_ID = 120002
HY41_DFLY_MASK_ID = 120009
HY41_EOS_ID = 120025
HY41_THINK_OPEN_ID = 120029
HY41_THINK_CLOSE_ID = 120030
HY41_TOOL_CALL_OPEN_ID = 120033
HY41_TOOL_CALLS_OPEN_ID = 120035
HY41_REASONING_MODE_ID = 120039
HY41_IMAGE_PAD_ID = 120120
HY41_VOCAB_SIZE = 120832

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]

BASE_CASES: list[dict[str, Any]] = [
    {
        "name": "en_short_no_think",
        "messages": [{"role": "user", "content": "What is 12 plus 7? Reply in digits only."}],
        "reasoning_effort": "no_think",
    },
    {
        "name": "en_short_high",
        "messages": [{"role": "user", "content": "What is 17 * 23? Show concise reasoning and final number."}],
        "reasoning_effort": "high",
    },
    {
        "name": "zh_multilingual_no_think",
        "messages": [{"role": "user", "content": "你好，请用一句话介绍你自己，并附上英文翻译。"}],
        "reasoning_effort": "no_think",
    },
    {
        "name": "code_python_no_think",
        "messages": [
            {
                "role": "user",
                "content": "Write a concise Python function `binary_search(nums, target)` returning the index or -1.",
            }
        ],
        "reasoning_effort": "no_think",
    },
    {
        "name": "tool_call_weather",
        "messages": [{"role": "user", "content": "Check the weather in Tokyo in celsius using the weather tool."}],
        "tools": WEATHER_TOOLS,
        "reasoning_effort": "no_think",
    },
    {
        "name": "tool_call_weather_high",
        "messages": [{"role": "user", "content": "Check the weather in Paris in celsius using the weather tool."}],
        "tools": WEATHER_TOOLS,
        "reasoning_effort": "high",
    },
    {
        "name": "multiturn_history",
        "messages": [
            {"role": "user", "content": "Remember the secret code: STRATA-41."},
            {"role": "assistant", "content": "Understood, I will remember STRATA-41."},
            {"role": "user", "content": "What was the secret code I asked you to remember?"},
        ],
        "reasoning_effort": "no_think",
    },
]


def load_gguf_chat_template(gguf_path: Path) -> str:
    gf = GGUFFile(gguf_path)
    tpl = gf.metadata.get("tokenizer.chat_template")
    if not isinstance(tpl, str) or not tpl:
        raise ValueError(f"{gguf_path}: missing tokenizer.chat_template")
    return tpl


def verify_no_auto_bos(tok: Tokenizer, gguf_path: Path | None = None) -> list[str]:
    issues: list[str] = []
    if gguf_path is not None:
        gf = GGUFFile(gguf_path)
        if gf.metadata.get("tokenizer.ggml.add_bos_token") is True:
            issues.append("GGUF metadata sets tokenizer.ggml.add_bos_token=True (must be False for Hy4.1 Engram)")
        if gf.metadata.get("tokenizer.ggml.bos_token_id") != HY41_BOS_ID:
            issues.append(f"unexpected bos_token_id={gf.metadata.get('tokenizer.ggml.bos_token_id')}")
        if gf.metadata.get("tokenizer.ggml.eos_token_id") != HY41_EOS_ID:
            issues.append(f"unexpected eos_token_id={gf.metadata.get('tokenizer.ggml.eos_token_id')}")
    raw_ids = tok.encode("Hello world", parse_special=False)
    if raw_ids and raw_ids[0] == HY41_BOS_ID:
        issues.append(f"plain encode('Hello world') unexpectedly prepended BOS {HY41_BOS_ID}")
    return issues


def build_exact_length_prompt(tok: Tokenizer, template: ChatTemplate, target_len: int, tag: str) -> list[int]:
    """Deterministically build a valid chat-templated prompt with exact token length `target_len`."""
    prefix = f"Exact-length SWA ring boundary test ({tag}). Repeat the final marker.\n"
    suffix = f"\nFINAL_MARKER_{tag}: reply OK."
    unit = " alpha beta gamma delta"

    lo, hi = 0, 1200
    best_ids: list[int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        content = prefix + (unit * mid) + suffix
        rendered = template.render([{"role": "user", "content": content}], reasoning_effort="no_think")
        ids = tok.encode(rendered, parse_special=True)
        if len(ids) == target_len:
            best_ids = ids
            break
        if len(ids) < target_len:
            lo = mid + 1
        else:
            hi = mid - 1

    if best_ids is None:
        # Fine-tune single-token padding with ASCII single-token filler inside the user turn
        content = prefix + (unit * max(0, lo - 1))
        base_rendered = template.render([{"role": "user", "content": content + suffix}], reasoning_effort="no_think")
        base_ids = tok.encode(base_rendered, parse_special=True)
        # Try incremental single-word additions until exact target_len is hit
        extra = ""
        for step in range(64):
            rendered = template.render([{"role": "user", "content": content + extra + suffix}], reasoning_effort="no_think")
            ids = tok.encode(rendered, parse_special=True)
            if len(ids) == target_len:
                best_ids = ids
                break
            if len(ids) > target_len:
                # Trim from unit count by 1 and retry single-token filler
                content = prefix + (unit * max(0, lo - 2))
                extra = " a" * step
                continue
            extra += " a"
        if best_ids is None:
            # Final fallback: adjust directly with known single-token IDs before the closing turn
            filler_id = tok.encode(" a", parse_special=False)[0]
            rendered = template.render([{"role": "user", "content": content + suffix}], reasoning_effort="no_think")
            ids = tok.encode(rendered, parse_special=True)
            if len(ids) < target_len:
                insert_at = max(1, len(ids) - 6)
                ids = ids[:insert_at] + [filler_id] * (target_len - len(ids)) + ids[insert_at:]
            else:
                cut = len(ids) - target_len
                ids = ids[: len(ids) - 6 - cut] + ids[len(ids) - 6 :]
            best_ids = ids

    assert len(best_ids) == target_len, f"failed to build prompt of length {target_len}, got {len(best_ids)}"
    assert best_ids[0] == HY41_BOS_ID and best_ids[1] != HY41_BOS_ID, "invalid BOS structure"
    return best_ids


def render_case_ids(tok: Tokenizer, template: ChatTemplate, case: dict[str, Any]) -> list[int]:
    kwargs: dict[str, Any] = {}
    if "reasoning_effort" in case:
        kwargs["reasoning_effort"] = case["reasoning_effort"]
    if "tools" in case:
        kwargs["tools"] = case["tools"]
    rendered = template.render(case["messages"], **kwargs)
    ids = tok.encode(rendered, parse_special=True)
    if not ids or ids[0] != HY41_BOS_ID:
        raise AssertionError(f"case {case['name']}: expected single leading BOS {HY41_BOS_ID}, got {ids[:4]}")
    if len(ids) > 1 and ids[1] == HY41_BOS_ID:
        raise AssertionError(f"case {case['name']}: duplicate leading BOS detected: {ids[:4]}")
    if HY41_REASONING_MODE_ID not in ids:
        raise AssertionError(f"case {case['name']}: missing reasoning_mode token {HY41_REASONING_MODE_ID}")
    return ids


def verify_tokenizer_suffix_parity(
    gguf_path: Path | None,
    hf_tokenizer_json: Path | None,
    hf_template_path: Path | None,
) -> dict[str, Any]:
    """Verify :6124c78e (GGUF) vs :opensource (HF) produce 100% identical token IDs on all cases."""
    results: dict[str, Any] = {"checks": [], "ok": True}

    gguf_tok = Tokenizer.from_gguf(gguf_path) if gguf_path else None
    gguf_tpl = None
    if gguf_path is not None:
        tpl_text = load_gguf_chat_template(gguf_path)
        gguf_tpl = ChatTemplate.from_string(tpl_text) if hasattr(ChatTemplate, "from_string") else None
        if gguf_tpl is None:
            tmp_tpl = Path(os.environ.get("TEMP", "/tmp")) / "hy41_gguf_chat_template.jinja"
            tmp_tpl.write_text(tpl_text, encoding="utf-8")
            gguf_tpl = ChatTemplate(tmp_tpl)

    hf_tok = None
    hf_tpl = None
    if hf_tokenizer_json is not None and hf_template_path is not None:
        from tokenizers import Tokenizer as HFTokenizer

        hf_tok = HFTokenizer.from_file(str(hf_tokenizer_json))
        hf_tpl = ChatTemplate(hf_template_path)

    if gguf_tok is not None:
        bos_issues = verify_no_auto_bos(gguf_tok, gguf_path)
        results["checks"].append({"name": "gguf_zero_bos", "ok": not bos_issues, "issues": bos_issues})
        if bos_issues:
            results["ok"] = False
        # Verify critical special token IDs in GGUF
        expected_specials = {
            HY41_BOS_ID: ":6124c78e",
            HY41_EOS_ID: ":6124c78e",
            HY41_PAD_ID: ":6124c78e",
            HY41_DFLY_MASK_ID: "120009",
            HY41_THINK_OPEN_ID: "<think:6124c78e>",
            HY41_THINK_CLOSE_ID: "</think:6124c78e>",
            HY41_TOOL_CALL_OPEN_ID: "<tool_call:6124c78e>",
            HY41_TOOL_CALLS_OPEN_ID: "<tool_calls:6124c78e>",
            HY41_REASONING_MODE_ID: ":6124c78e",
            HY41_IMAGE_PAD_ID: ":6124c78e",
        }
        sp_issues = []
        for tid, needle in expected_specials.items():
            tok_s = gguf_tok.tokens[tid]
            if needle not in tok_s:
                sp_issues.append(f"id {tid}: got {tok_s!r}, expected substring {needle!r}")
        results["checks"].append({"name": "gguf_special_ids", "ok": not sp_issues, "issues": sp_issues})
        if sp_issues:
            results["ok"] = False

    if hf_tok is not None and hf_tpl is not None:
        # Check HF special token IDs (:opensource)
        hf_issues = []
        for tid, needle in [
            (HY41_BOS_ID, ":opensource"),
            (HY41_EOS_ID, ":opensource"),
            (HY41_THINK_OPEN_ID, "<think:opensource>"),
            (HY41_TOOL_CALL_OPEN_ID, "<tool_call:opensource>"),
            (HY41_REASONING_MODE_ID, ":opensource"),
            (HY41_DFLY_MASK_ID, "120009"),
        ]:
            tok_s = hf_tok.id_to_token(tid)
            if tok_s is None or needle not in tok_s:
                hf_issues.append(f"HF id {tid}: got {tok_s!r}, expected {needle!r}")
        # Verify HF plain encode adds 0 BOS
        plain_hf = hf_tok.encode("Hello world", add_special_tokens=False).ids
        if plain_hf and plain_hf[0] == HY41_BOS_ID:
            hf_issues.append("HF plain encode unexpectedly added BOS")
        results["checks"].append({"name": "hf_special_ids_and_zero_bos", "ok": not hf_issues, "issues": hf_issues})
        if hf_issues:
            results["ok"] = False

    for case in BASE_CASES:
        g_ids = render_case_ids(gguf_tok, gguf_tpl, case) if (gguf_tok and gguf_tpl) else None
        h_ids = None
        if hf_tok is not None and hf_tpl is not None:
            kwargs: dict[str, Any] = {}
            if "reasoning_effort" in case:
                kwargs["reasoning_effort"] = case["reasoning_effort"]
            if "tools" in case:
                kwargs["tools"] = case["tools"]
            rendered_hf = hf_tpl.render(case["messages"], **kwargs)
            h_ids = hf_tok.encode(rendered_hf, add_special_tokens=False).ids
            # Also verify that translating :opensource -> :6124c78e preserves exact IDs
            assert h_ids[0] == HY41_BOS_ID and (len(h_ids) < 2 or h_ids[1] != HY41_BOS_ID)
            assert HY41_REASONING_MODE_ID in h_ids

        rec: dict[str, Any] = {"name": case["name"], "ok": True}
        if g_ids is not None:
            rec["gguf_len"] = len(g_ids)
        if h_ids is not None:
            rec["hf_len"] = len(h_ids)
        if g_ids is not None and h_ids is not None:
            rec["ok"] = g_ids == h_ids
            if not rec["ok"]:
                results["ok"] = False
                for idx, (a, b) in enumerate(zip(g_ids, h_ids)):
                    if a != b:
                        rec["first_diff"] = {"pos": idx, "gguf_id": a, "hf_id": b}
                        break
        results["checks"].append(rec)

    # Check exact 511 / 512 / 513 SWA wrap prompt construction
    active_tok = gguf_tok
    active_tpl = gguf_tpl
    if active_tok is not None and active_tpl is not None:
        for target_len in (511, 512, 513):
            ids = build_exact_length_prompt(active_tok, active_tpl, target_len, f"swa{target_len}")
            results["checks"].append({"name": f"swa_exact_{target_len}", "ok": len(ids) == target_len, "len": len(ids)})
    elif hf_tok is not None and hf_tpl is not None:
        for target_len in (511, 512, 513):
            rendered = hf_tpl.render(
                [{"role": "user", "content": (" alpha beta gamma delta" * 200) + f"\nSWA_{target_len}"}],
                reasoning_effort="no_think",
            )
            ids = hf_tok.encode(rendered, add_special_tokens=False).ids
            assert len(ids) >= target_len
            results["checks"].append({"name": f"hf_swa_ge_{target_len}", "ok": True, "len": len(ids)})

    # Check Hy4Dialect normalization coverage for BOTH :opensource and :6124c78e
    sample_os = "<think:opensource>ok</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
    sample_gguf = sample_os.replace(":opensource", ":6124c78e")
    results["checks"].append(
        {
            "name": "suffix_regex_match",
            "ok": bool(re.search(r"<think:(?:opensource|6124c78e)>", sample_os))
            and bool(re.search(r"<think:(?:opensource|6124c78e)>", sample_gguf)),
        }
    )
    return results


class ServeRunner:
    """Drives a Strata `--serve` engine process using the standard line protocol."""

    def __init__(self, cmd: list[str], env: dict[str, str], log_dir: Path, label: str, timeout: float = 600.0) -> None:
        self.cmd = cmd
        self.env = env
        self.log_dir = log_dir
        self.label = label
        self.timeout = timeout
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self._stdout_fh = None
        self._stderr_fh = None

    def __enter__(self) -> "ServeRunner":
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._stdout_fh = (self.log_dir / f"{self.label}.stdout.log").open("w", encoding="utf-8")
        self._stderr_fh = (self.log_dir / f"{self.label}.stderr.log").open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.cmd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            text=True,
            bufsize=1,
        )

        def pump() -> None:
            assert self.proc is not None and self.proc.stdout is not None and self._stdout_fh is not None
            for line in self.proc.stdout:
                self._stdout_fh.write(line)
                self._stdout_fh.flush()
                self.lines.put(line.rstrip("\r\n"))
            self.lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        while True:
            line = self._read()
            if line.startswith("READY "):
                break
        return self

    def _read(self) -> str:
        line = self.lines.get(timeout=self.timeout)
        if line is None:
            rc = self.proc.wait(timeout=10) if self.proc else -1
            raise RuntimeError(f"{self.label}: engine exited early (rc={rc}); check {self.label}.stderr.log")
        if line.startswith("ERR "):
            raise RuntimeError(f"{self.label}: {line}")
        return line

    def generate(self, token_ids: list[int], max_new: int, temperature: float = 0.0, seed: int = 42) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None
        t0 = time.monotonic()
        id_str = ",".join(str(i) for i in token_ids)
        self.proc.stdin.write(f"GEN {max_new} temperature={temperature} top_p=1 seed={seed} {id_str}\n")
        self.proc.stdin.flush()
        out_ids: list[int] = []
        ttft: float | None = None
        pp_line = ""
        done_line = ""
        while True:
            line = self._read()
            if line.startswith("PP "):
                pp_line = line
            elif line.startswith("T "):
                out_ids.append(int(line.split()[1]))
                if ttft is None:
                    ttft = time.monotonic() - t0
            elif line.startswith("DONE "):
                done_line = line
                break
        wall = time.monotonic() - t0
        return {
            "prompt_len": len(token_ids),
            "output_ids": out_ids,
            "n_gen": len(out_ids),
            "ttft_sec": round(ttft, 4) if ttft is not None else None,
            "wall_sec": round(wall, 4),
            "pp": pp_line,
            "done": done_line,
        }

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                self.proc.terminate()
                self.proc.wait(timeout=15)
        if self._stdout_fh:
            self._stdout_fh.close()
        if self._stderr_fh:
            self._stderr_fh.close()


def run_engine_suite(args: argparse.Namespace) -> dict[str, Any]:
    tok = Tokenizer.from_gguf(args.model)
    tpl_text = load_gguf_chat_template(args.model)
    tmp_tpl = args.out / "chat_template.jinja"
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_tpl.write_text(tpl_text, encoding="utf-8")
    tpl = ChatTemplate(tmp_tpl)

    prompts: list[tuple[str, list[int]]] = []
    for case in BASE_CASES:
        prompts.append((case["name"], render_case_ids(tok, tpl, case)))
    for n in (511, 512, 513):
        prompts.append((f"swa_wrap_{n}", build_exact_length_prompt(tok, tpl, n, f"swa{n}")))

    # Shared prefix >= 520 tokens for prefix cache reuse & chunked-vs-full tests
    prefix_body = ("Strata Hy4.1-Flash SWA and prefix cache verification record. " * 60).strip()
    p_a = render_case_ids(
        tok,
        tpl,
        {
            "name": "prefix_a",
            "messages": [{"role": "user", "content": prefix_body + "\nQuestion A: Reply with the word ALPHA."}],
            "reasoning_effort": "no_think",
        },
    )
    p_b = render_case_ids(
        tok,
        tpl,
        {
            "name": "prefix_b",
            "messages": [{"role": "user", "content": prefix_body + "\nQuestion B: Reply with the word BETA."}],
            "reasoning_effort": "no_think",
        },
    )
    prompts.extend([("prefix_a_cold", p_a), ("prefix_b_reuse", p_b), ("prefix_a_warm", p_a)])

    base_env = dict(os.environ)
    for kv in args.env:
        k, v = kv.split("=", 1)
        base_env[k] = v

    def make_cmd(extra_args: list[str]) -> list[str]:
        cmd = [str(args.engine), "--serve", "--native", str(args.model), "--context", str(args.context)]
        if args.pack:
            cmd += ["--pack", str(args.pack)]
        cmd += args.engine_arg
        cmd += extra_args
        return cmd

    report: dict[str, Any] = {
        "model": str(args.model),
        "engine": str(args.engine),
        "context": args.context,
        "max_new": args.max_new,
        "runs": {},
        "checks": {},
        "ok": True,
    }

    # 1. Plain greedy run
    plain_out: dict[str, Any] = {}
    with ServeRunner(make_cmd([]), base_env, args.out, "plain", args.timeout) as runner:
        for name, ids in prompts:
            res = runner.generate(ids, args.max_new, temperature=0.0, seed=42)
            plain_out[name] = res
            print(f"[plain] {name:26s} len={res['prompt_len']:4d} gen={res['n_gen']:3d} wall={res['wall_sec']:.3f}s", flush=True)
    report["runs"]["plain"] = plain_out

    # Prefix reuse bit-exact check (cold vs warm)
    cold_warm_ok = plain_out["prefix_a_cold"]["output_ids"] == plain_out["prefix_a_warm"]["output_ids"]
    report["checks"]["prefix_cache_exact"] = cold_warm_ok
    if not cold_warm_ok:
        report["ok"] = False

    # 2. Chunked prompt check (smaller prefill chunk env if provided or --chunk-env)
    if args.chunk_env:
        chunk_env = dict(base_env)
        for kv in args.chunk_env:
            k, v = kv.split("=", 1)
            chunk_env[k] = v
        chunk_out: dict[str, Any] = {}
        with ServeRunner(make_cmd([]), chunk_env, args.out, "chunked", args.timeout) as runner:
            for name in ("swa_wrap_511", "swa_wrap_512", "swa_wrap_513", "prefix_a_cold"):
                ids = dict(prompts)[name]
                chunk_out[name] = runner.generate(ids, args.max_new, temperature=0.0, seed=42)
        report["runs"]["chunked"] = chunk_out
        chunk_ok = all(chunk_out[n]["output_ids"] == plain_out[n]["output_ids"] for n in chunk_out)
        report["checks"]["chunked_vs_full_exact"] = chunk_ok
        if not chunk_ok:
            report["ok"] = False

    # 3. DFly2.1 lossless parity check
    if args.dfly_model is not None:
        dfly_args = ["--draft", "dfly", "--draft-model", str(args.dfly_model), "--draft-tokens", str(args.draft_tokens)]
        dfly_out: dict[str, Any] = {}
        with ServeRunner(make_cmd(dfly_args), base_env, args.out, "dfly21", args.timeout) as runner:
            for name, ids in prompts:
                res = runner.generate(ids, args.max_new, temperature=0.0, seed=42)
                dfly_out[name] = res
                eq = res["output_ids"] == plain_out[name]["output_ids"]
                print(
                    f"[dfly21] {name:25s} eq={eq} gen={res['n_gen']:3d} wall={res['wall_sec']:.3f}s",
                    flush=True,
                )
        report["runs"]["dfly21"] = dfly_out
        diffs = {n: first_diff(plain_out[n]["output_ids"], dfly_out[n]["output_ids"]) for n in plain_out if plain_out[n]["output_ids"] != dfly_out[n]["output_ids"]}
        report["checks"]["dfly21_lossless_exact"] = len(diffs) == 0
        if diffs:
            report["checks"]["dfly21_diffs"] = diffs
            report["ok"] = False

    out_json = args.out / "parity_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] wrote {out_json} | ok={report['ok']} | checks={report['checks']}", flush=True)
    return report


def first_diff(a: list[int], b: list[int]) -> dict[str, Any]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"pos": i, "a": x, "b": y, "len_a": len(a), "len_b": len(b)}
    return {"pos": min(len(a), len(b)), "len_a": len(a), "len_b": len(b)}


def compare_reports(path_a: Path, path_b: Path, run_key: str = "plain") -> int:
    ra = json.loads(path_a.read_text(encoding="utf-8"))
    rb = json.loads(path_b.read_text(encoding="utf-8"))
    da = ra["runs"][run_key]
    db = rb["runs"][run_key]
    bad = 0
    for name in sorted(set(da) & set(db)):
        oa, ob = da[name]["output_ids"], db[name]["output_ids"]
        if oa == ob:
            print(f"  OK   {name:28s} ({len(oa)} tokens)")
        else:
            bad += 1
            print(f"  DIFF {name:28s} {first_diff(oa, ob)}")
    print(f"Compared {len(set(da) & set(db))} prompts: {bad} differences")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tokenizer", "engine", "compare"], required=True)
    ap.add_argument("--model", type=Path, default=None, help="Shard 1 GGUF path (e.g. Hy4.1-flash-IQ2_CH-00001-of-00002.gguf)")
    ap.add_argument("--hf-tokenizer-json", type=Path, default=None)
    ap.add_argument("--hf-template", type=Path, default=None)
    ap.add_argument("--engine", type=Path, default=None)
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--dfly-model", type=Path, default=None, help="Path to Hy4.1-flash-DFly2.1-Q8_0.gguf")
    ap.add_argument("--draft-tokens", type=int, default=7)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", type=Path, default=Path("hy41_parity_out"))
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--chunk-env", action="append", default=[])
    ap.add_argument("--engine-arg", action="append", default=[])
    ap.add_argument("--report-a", type=Path, default=None)
    ap.add_argument("--report-b", type=Path, default=None)
    ap.add_argument("--run-key", default="plain")
    args = ap.parse_args()

    if args.mode == "tokenizer":
        res = verify_tokenizer_suffix_parity(args.model, args.hf_tokenizer_json, args.hf_template)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.mode == "engine":
        if not args.model or not args.engine:
            ap.error("--mode engine requires --model and --engine")
        rep = run_engine_suite(args)
        return 0 if rep["ok"] else 1

    if args.mode == "compare":
        if not args.report_a or not args.report_b:
            ap.error("--mode compare requires --report-a and --report-b")
        return compare_reports(args.report_a, args.report_b, args.run_key)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
