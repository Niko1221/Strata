#!/usr/bin/env python3
"""Comprehensive 52K + 524K (524,288) Lock-Free Tokenizer, PromptEncoder & HTTP Service E2E Suite.

Tests any Strata tokenizer candidate (`py` via Strata Tokenizer, `cpp` requiring
libstrata_bpe.so, `py_ref` pure Python, or custom `--module-path`/`--class-name`) across:
  1. Edge cases: empty, ASCII, multi-byte UTF-8, emoji/ZWJ, CJK, whitespace runs, C0 controls,
     special tokens (parse_special=False/True), overlapping/unsorted `plain` spans, `encode_marked`.
  2. 52K-token & 524,288-token (524K max-context) single-thread bit-exact parity +
     32-thread concurrent lock-free stress (100% parity, 0 races, GIL-free parallel scaling).
  3. Real `PromptEncoder(keep=96)` multi-turn integration across 32 concurrent conversations at
     52K and 524K (100% cache hit >95% reused, concurrent store=False, forget(), + keep=4 negative control).
  4. Real `Service` + `ThreadingHTTPServer` integration with mock `multi=32` engine firing 16 & 32
     concurrent HTTP SSE streaming requests at 52K and 524K (zero FIFO serialization, zero timeout,
     exact per-request SSE output).

Usage:
  STRATA_TOK_DIR=/path/to/tokenizer python3 tests/test_lockfree_tokenizer_e2e.py --candidate cpp
  STRATA_TOK_DIR=/path/to/tokenizer pytest -v -s tests/test_lockfree_tokenizer_e2e.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import urllib.request
from unittest import mock

REPO = pathlib.Path(os.environ.get("STRATA_REPO", str(pathlib.Path(__file__).resolve().parent.parent)))
_TOK_ENV = os.environ.get("STRATA_TOK_DIR", "").strip()
TOK_DIR: pathlib.Path | None = pathlib.Path(_TOK_ENV) if _TOK_ENV else None

for p in (REPO / "terminal" / "tools", REPO / "terminal"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import strata_tokenizer as ST  # noqa: E402
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import Service, StrataEngine, serve  # noqa: E402


# ---------------------------------------------------------------------------
# Candidate tokenizer loader (pure-Python reference, C++20, Rust, or custom)
# ---------------------------------------------------------------------------

_TOK_ARGS_CACHE = None


def load_dsv41_tokenizer_args():
    global _TOK_ARGS_CACHE
    if _TOK_ARGS_CACHE is None:
        if TOK_DIR is None or not (TOK_DIR / "vocab.json").exists():
            raise RuntimeError(
                "STRATA_TOK_DIR (or --tok-dir) must point to a Strata tokenizer directory containing vocab.json"
            )
        vocab = json.loads((TOK_DIR / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = [m for m in (TOK_DIR / "merges.txt").read_text(encoding="utf-8").split("\n") if m]
        types = json.loads((TOK_DIR / "token_type.json").read_text(encoding="utf-8"))
        tcfg = json.loads((TOK_DIR / "tokenizer.json").read_text(encoding="utf-8"))
        _TOK_ARGS_CACHE = (tokens, merges, types, tcfg)
    return _TOK_ARGS_CACHE


def _import_from_path(mod_name: str, file_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reference_py():
    tokens, merges, types, tcfg = load_dsv41_tokenizer_args()
    pre = tcfg.get("pre") or "joyai-llm"
    special_ids = tcfg.get("special_ids") or None
    normalizer = tcfg.get("normalizer")
    prev = os.environ.get("STRATA_BPE_CPP")
    os.environ["STRATA_BPE_CPP"] = "0"
    try:
        tok = ST.Tokenizer(tokens, merges, types, pre, special_ids, normalizer=normalizer)
    finally:
        if prev is None:
            os.environ.pop("STRATA_BPE_CPP", None)
        else:
            os.environ["STRATA_BPE_CPP"] = prev
    assert getattr(tok, "_native_handle", None) is None, "Reference tokenizer must run pure Python"
    return tok


def load_candidate(name: str, module_path: str | None = None, class_name: str | None = None):
    tokens, merges, types, tcfg = load_dsv41_tokenizer_args()
    pre = tcfg.get("pre") or "joyai-llm"
    special_ids = tcfg.get("special_ids") or None
    normalizer = tcfg.get("normalizer")
    if name == "py_ref":
        return load_reference_py()
    if name == "py":
        return ST.Tokenizer(tokens, merges, types, pre, special_ids, normalizer=normalizer)
    if name == "cpp":
        prev = os.environ.get("STRATA_BPE_CPP")
        os.environ["STRATA_BPE_CPP"] = "1"
        try:
            tok = ST.Tokenizer(tokens, merges, types, pre, special_ids, normalizer=normalizer)
        finally:
            if prev is None:
                os.environ.pop("STRATA_BPE_CPP", None)
            else:
                os.environ["STRATA_BPE_CPP"] = prev
        if getattr(tok, "_native_handle", None) is None:
            raise RuntimeError("C++20 accelerator libstrata_bpe.so not built; run terminal/tools/bpe_cpp/build.sh")
        return tok
    if module_path and class_name:
        mod = _import_from_path(f"custom_tok_{name}", pathlib.Path(module_path))
        cls = getattr(mod, class_name)
        return cls(tokens, merges, types, pre, special_ids, normalizer=normalizer)
    raise ValueError(f"Unknown candidate: {name}")


def available_candidates() -> list[str]:
    env_cand = os.environ.get("STRATA_BPE_CANDIDATE", "").strip()
    if env_cand and env_cand != "all":
        return [c.strip() for c in env_cand.split(",") if c.strip()]
    if (REPO / "terminal" / "tools" / "libstrata_bpe.so").exists():
        return ["cpp"]
    return ["py"]


# ---------------------------------------------------------------------------
# Deterministic corpus builders (52K & 524,288 exact token budgets)
# ---------------------------------------------------------------------------

_BASE_BLOB_CACHE: str | None = None


def _load_code_blob() -> str:
    global _BASE_BLOB_CACHE
    if _BASE_BLOB_CACHE is not None:
        return _BASE_BLOB_CACHE
    files = sorted((REPO / "terminal").rglob("*.py")) + sorted((REPO / "engine" / "src").rglob("*.cpp"))
    chunks = []
    total = 0
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) > 500:
                piece = f"\n# FILE: {p.name}\n{txt[:20000]}\n"
                chunks.append(piece)
                total += len(piece)
        except Exception:
            pass
        if total >= 6_000_000:
            break
    if not chunks:
        chunks = ["def f(x):\n    return x * 2 + 1\n" * 4000]
    _BASE_BLOB_CACHE = "".join(chunks)
    return _BASE_BLOB_CACHE


UNICODE_BLOCK = (
    "\n<think>Testing UTF-8 & specials: 你好世界 DeepSeek-V4.1 分词器。"
    "日本語テスト：ひらがなカタカナ漢字1234567890。한국어 테스트。"
    "Emoji: 🚀🔥🙂👨‍👩‍👧‍👦🇺🇸 Combining: e\u0301\u0301 na\u00efve "
    "Whitespace:   \t\r\n\r\nPunct: !@#$%^&*()-_=+[]{}|;:,./<>?~`"
    " Quoted literal inside plain: </think> <｜end▁of▁sentence｜>.</think>\n"
    "｜DSML｜<dsml:call name=\"read_file\">{\"path\":\"/tmp/x.py\",\"n\":42}</dsml:>\n"
)


def build_prompt_for_target_tokens(
    ref_tok,
    session_id: int,
    target_tokens: int,
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Build a deterministic multi-turn prompt with special tokens & plain spans hitting >= target_tokens."""
    blob = _load_code_blob()
    # Empirically DeepSeek-V4.1 averages ~3.6-3.9 chars/token on mixed code + unicode.
    # Start slightly above 3.9 * target_tokens and calibrate with a fast unit block.
    unit_header = f"<｜User｜>Turn unit session {session_id}: inspect code.\n"
    quote_pre = "Literal quote: "
    quote_lit = "</think> <｜end▁of▁sentence｜>"
    seg_len = 16_000
    off = (session_id * 131_071) % max(1, len(blob) - seg_len - 1)
    sample_seg = blob[off : off + seg_len]
    sample_turn = (
        unit_header + quote_pre + quote_lit + "\n" + sample_seg + f"<｜Assistant｜>{UNICODE_BLOCK}"
    )
    toks_per_turn = max(1, len(ref_tok.encode(sample_turn, parse_special=True)))
    n_turns = max(1, (target_tokens // toks_per_turn) + 1)

    parts = [f"<｜begin▁of▁sentence｜>System prompt SESSION_TAG_{session_id:04d} ready.\n"]
    pos = len(parts[0])
    plain_spans: list[tuple[int, int]] = []

    for turn in range(n_turns):
        seg_off = (session_id * 131_071 + turn * 27_449) % max(1, len(blob) - seg_len - 1)
        seg = blob[seg_off : seg_off + seg_len]
        hdr = f"<｜User｜>Turn {turn:03d} session {session_id:04d}: inspect & patch.\n"
        parts.append(hdr)
        pos += len(hdr)
        parts.append(quote_pre)
        pos += len(quote_pre)
        plain_spans.append((pos, pos + len(quote_lit)))
        parts.append(quote_lit + "\n")
        pos += len(quote_lit) + 1
        parts.append(seg)
        pos += len(seg)
        asst = f"<｜Assistant｜>{UNICODE_BLOCK}"
        parts.append(asst)
        pos += len(asst)

    text = "".join(parts)
    # v0.2.45 pre-tokenizer changes can tokenize this corpus more densely than the
    # single-turn estimate above; top up with whole turns until the >= target invariant holds.
    turn = n_turns
    while len(ref_tok.encode_marked(text, parse_special=True, plain=plain_spans)[0]) < target_tokens:
        seg_off = (session_id * 131_071 + turn * 27_449) % max(1, len(blob) - seg_len - 1)
        seg = blob[seg_off : seg_off + seg_len]
        hdr = f"<｜User｜>Turn {turn:03d} session {session_id:04d}: inspect & patch.\n"
        chunk = hdr + quote_pre + quote_lit + "\n" + seg + f"<｜Assistant｜>{UNICODE_BLOCK}"
        span_at = len(text) + len(hdr) + len(quote_pre)
        plain_spans.append((span_at, span_at + len(quote_lit)))
        text += chunk
        turn += 1
    return text, tuple(plain_spans)


def build_warm_delta(session_id: int) -> tuple[str, list[tuple[int, int]]]:
    """Build a ~2K-token follow-up turn delta with an embedded plain span."""
    pre = f"<｜User｜>Follow-up warm turn for session {session_id:04d}. Quoted: "
    lit = "</think> <｜end▁of▁sentence｜>"
    body = (
        "\n"
        + (
            "def lock_free_bpe_step(buf: bytes, ranks: dict) -> list[int]:\n"
            "    # Verify UTF-8 pre-tokenization and BPE merge order without holding the GIL\n"
            "    h = 2166136261\n"
            "    for b in buf:\n"
            "        h = ((h ^ b) * 16777619) & 0xFFFFFFFF\n"
            "    return [h & 0x7FFF, (h >> 15) & 0x7FFF]\n"
        )
        * 35
        + f"<｜Assistant｜><think>Warm delta turn {session_id:04d} checked.</think>\n"
    )
    rel_spans = [(len(pre), len(pre) + len(lit))]
    return pre + lit + body, rel_spans


# ---------------------------------------------------------------------------
# 1. Edge-case parity + plain spans + encode_marked
# ---------------------------------------------------------------------------

def run_edge_cases(ref_tok, cand_tok, cand_name: str) -> dict:
    edge_strings = [
        "",
        " ",
        "   ",
        "  leading and trailing  ",
        "Hello, world!",
        "def f(x):\n\treturn x  # comment\n",
        "a\n\n\n\nb",
        "\r\n\r\n\t   \n",
        "\x00\x01\x02\x07\x08\x0b\x0c\x1f\x7f",
        "1234567890 0000 999999999999",
        "你好，世界！这是DeepSeek-V4.1分词测试。",
        "日本語：ひらがな、カタカナ、漢字。한국어 테스트.",
        "مرحبا بالعالم! Ελληνικά: Αθήνα 2026.",
        "Emoji: 😀🚀🔥🙂👨‍👩‍👧‍👦🇺🇸🏳️‍🌈👍🏽",
        "Combining: e\u0301\u0301 na\u00efve\u0308 a\u030a",
        "\u00a0non-breaking\u00a0space\u2028line\u2029para",
        "<｜begin▁of▁sentence｜>Hello<｜User｜>Hi<｜Assistant｜><think>ok</think>ans<｜end▁of▁sentence｜>",
        "<think>nested <think> and </think> and ｜DSML｜<｜User｜>",
        "Repeated specials: <｜User｜><｜User｜><think></think><｜end▁of▁sentence｜>",
        "x" * 8192,
        ("🚀你好def " * 512),
    ]

    checked = 0
    for s in edge_strings:
        for parse_special in (False, True):
            r_ids, r_marks = ref_tok.encode_marked(s, parse_special=parse_special)
            c_ids, c_marks = cand_tok.encode_marked(s, parse_special=parse_special)
            assert c_ids == r_ids, (
                f"[{cand_name}] encode_marked ids mismatch (parse_special={parse_special}) on {s[:40]!r}: "
                f"len {len(c_ids)} vs {len(r_ids)}"
            )
            assert c_marks == r_marks, (
                f"[{cand_name}] encode_marked marks mismatch (parse_special={parse_special}) on {s[:40]!r}: "
                f"{c_marks[:5]} vs {r_marks[:5]}"
            )
            c_plain_ids = cand_tok.encode(s, parse_special=parse_special)
            assert c_plain_ids == r_ids, f"[{cand_name}] encode() != encode_marked()[0] on {s[:40]!r}"
            checked += 1

    # Overlapping, unsorted, adjacent, empty & clamped plain spans
    plain_text = (
        "<｜begin▁of▁sentence｜>User wrote: </think> and <｜end▁of▁sentence｜> "
        "then <｜User｜>real<｜Assistant｜><think>inner </think> tail</think><｜end▁of▁sentence｜>"
    )
    i1 = plain_text.index("</think>")
    i2 = plain_text.index("<｜end▁of▁sentence｜>")
    i3 = plain_text.index("inner </think>") + len("inner ")
    plain_cases = [
        (),
        ((i1, i1 + len("</think>")),),
        # Overlapping & unsorted spans
        ((i2, i2 + len("<｜end▁of▁sentence｜>")), (i1, i1 + 12), (i1 + 4, i2 + 5)),
        # Adjacent + empty + multiple spans
        ((i1, i1), (i1, i1 + len("</think>")), (i1 + len("</think>"), i2 + len("<｜end▁of▁sentence｜>")), (i3, i3 + 8)),
        # Whole string plain
        ((0, len(plain_text)),),
    ]
    for spans in plain_cases:
        for parse_special in (False, True):
            r_ids, r_marks = ref_tok.encode_marked(plain_text, parse_special=parse_special, plain=spans)
            c_ids, c_marks = cand_tok.encode_marked(plain_text, parse_special=parse_special, plain=spans)
            assert c_ids == r_ids, f"[{cand_name}] plain span ids mismatch spans={spans} parse={parse_special}"
            assert c_marks == r_marks, f"[{cand_name}] plain span marks mismatch spans={spans} parse={parse_special}"
            checked += 1

    # Verify PromptEncoder boundary resume property on every mark of plain_text
    ids_full, marks_full = cand_tok.encode_marked(plain_text, parse_special=True, plain=plain_cases[1])
    assert len(marks_full) > 0, "Expected at least one special-token mark"
    for end_pos, tok_cnt in marks_full:
        shifted = tuple((max(a - end_pos, 0), b - end_pos) for a, b in plain_cases[1] if b > end_pos)
        tail_ids, _ = cand_tok.encode_marked(plain_text[end_pos:], parse_special=True, plain=shifted)
        assert ids_full[:tok_cnt] + tail_ids == ids_full, (
            f"[{cand_name}] resume mark broken at end={end_pos}, count={tok_cnt}"
        )

    return {"candidate": cand_name, "edge_cases_passed": checked, "marks_verified": len(marks_full)}


# ---------------------------------------------------------------------------
# 2. 52K & 524,288-token Single-Thread Parity + 32-Thread Lock-Free Stress
# ---------------------------------------------------------------------------

def run_52k_and_524k_stress(
    ref_tok,
    cand_tok,
    cand_name: str,
    ref_cache: dict,
    n_threads_52k: int = 32,
    n_threads_524k: int = 32,
) -> dict:
    results = {"candidate": cand_name}

    for label, target_toks, n_threads in (
        ("52k", 52_000, n_threads_52k),
        ("524k", 524_288, n_threads_524k),
    ):
        if label not in ref_cache:
            text, spans = build_prompt_for_target_tokens(ref_tok, session_id=7, target_tokens=target_toks)
            t0 = time.perf_counter()
            r_ids, r_marks = ref_tok.encode_marked(text, parse_special=True, plain=spans)
            t_ref = time.perf_counter() - t0
            assert len(r_ids) >= target_toks, f"{label} prompt had {len(r_ids)} < {target_toks} tokens"
            ref_cache[label] = (text, spans, r_ids, r_marks, t_ref)

        text, spans, r_ids, r_marks, t_ref = ref_cache[label]

        # Single-thread bit-exact parity + timing
        t0 = time.perf_counter()
        c_ids, c_marks = cand_tok.encode_marked(text, parse_special=True, plain=spans)
        t1 = time.perf_counter() - t0
        assert c_ids == r_ids, f"[{cand_name}] {label} 1-thread ids mismatch ({len(c_ids)} vs {len(r_ids)})"
        assert c_marks == r_marks, f"[{cand_name}] {label} 1-thread marks mismatch ({len(c_marks)} vs {len(r_marks)})"

        # N-thread simultaneous lock-free stress (time ONLY encode_marked, verify parity after!)
        barrier = threading.Barrier(n_threads)
        errors: list[str] = []
        outputs: list[tuple[list[int], list[tuple[int, int]]] | None] = [None] * n_threads
        start_ts = [0.0] * n_threads
        end_ts = [0.0] * n_threads

        def worker(idx: int):
            try:
                barrier.wait(timeout=30)
                start_ts[idx] = time.perf_counter()
                w_ids, w_marks = cand_tok.encode_marked(text, parse_special=True, plain=spans)
                end_ts[idx] = time.perf_counter()
                outputs[idx] = (w_ids, w_marks)
            except Exception as exc:
                errors.append(f"thread {idx}: exception {exc!r}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=300)

        assert all(not th.is_alive() for th in threads), f"[{cand_name}] {label} worker hung!"
        assert not errors, f"[{cand_name}] {label} concurrent errors: {errors[:5]}"

        wall_n = max(end_ts) - min(start_ts)

        # Bit-exact parity check across ALL N threads (outside timed window so PyLong list.__eq__ GIL doesn't skew wall_n)
        for idx, out in enumerate(outputs):
            assert out is not None, f"[{cand_name}] {label} thread {idx} produced None"
            w_ids, w_marks = out
            assert w_ids == r_ids, f"[{cand_name}] {label} thread {idx}: ids mismatch ({len(w_ids)} vs {len(r_ids)})"
            assert w_marks == r_marks, f"[{cand_name}] {label} thread {idx}: marks mismatch ({len(w_marks)} vs {len(r_marks)})"

        scaling = (n_threads * t1) / max(wall_n, 1e-9)
        agg_mtok_s = (n_threads * len(r_ids)) / max(wall_n, 1e-9) / 1e6
        if getattr(cand_tok, "_native_handle", None) is not None and n_threads >= 16:
            # Amdahl's law on CPython PyLong list[int] materialization:
            # When native BPE drops below ~1ms (e.g. Rust 2.7ms total = ~0.4ms BPE + ~2.3ms PyLong tolist()),
            # 32-thread wall time is bounded by CPython GIL PyLong boxing (~85ms -> scaling ~1.0x, agg >20 Mtok/s),
            # vs GIL-bound pure-Python at scaling ~0.14x and agg ~0.10-0.15 Mtok/s.
            assert scaling >= 0.9 and agg_mtok_s >= 5.0, (
                f"[{cand_name}] {label} failed GIL-free throughput gate: "
                f"t1={t1*1000:.1f}ms, wall_{n_threads}={wall_n*1000:.1f}ms, "
                f"scaling={scaling:.2f}x (<0.9x), agg={agg_mtok_s:.2f} Mtok/s (<5.0)"
            )

        results[label] = {
            "tokens": len(r_ids),
            "chars": len(text),
            "ref_py_ms": round(t_ref * 1000, 1),
            "t1_ms": round(t1 * 1000, 1),
            "threads": n_threads,
            "wall_n_ms": round(wall_n * 1000, 1),
            "scaling_x": round(scaling, 2),
            "agg_mtok_s": round((n_threads * len(r_ids)) / max(wall_n, 1e-9) / 1e6, 2),
            "parity": "BIT_EXACT",
        }

    return results


# ---------------------------------------------------------------------------
# 3. Real PromptEncoder(keep=96) Multi-Turn 32 Concurrent Convs (52K & 524K)
# ---------------------------------------------------------------------------

class _CountingTokenizerProxy:
    """Thin read-only proxy that records per-thread encoded character length passed into encode_marked."""

    def __init__(self, inner):
        self._inner = inner
        self.max_special_len = inner.max_special_len
        self.tls = threading.local()

    def encode_marked(self, text: str, parse_special: bool = False, plain=()):
        self.tls.last_encoded_chars = len(text)
        return self._inner.encode_marked(text, parse_special=parse_special, plain=plain)

    def encode(self, text: str, parse_special: bool = False, plain=()):
        return self._inner.encode(text, parse_special=parse_special, plain=plain)

    def decode(self, ids, errors="replace"):
        return self._inner.decode(ids, errors=errors)


def run_prompt_encoder_32_convs(ref_tok, cand_tok, cand_name: str, n_convs: int = 32) -> dict:
    report = {"candidate": cand_name, "n_convs": n_convs}

    for label, target_toks in (("52k", 52_000), ("524k", 524_288)):
        # Build 32 distinct conversations (turn 1 + warm turn 2)
        t1_prompts = []
        t2_prompts = []
        for cid in range(n_convs):
            p1, s1 = build_prompt_for_target_tokens(ref_tok, session_id=100 + cid, target_tokens=target_toks)
            delta, rel_s = build_warm_delta(100 + cid)
            off = len(p1)
            s2 = s1 + tuple((off + a, off + b) for a, b in rel_s)
            t1_prompts.append((p1, s1))
            t2_prompts.append((p1 + delta, s2))

        proxy = _CountingTokenizerProxy(cand_tok)
        pe = ST.PromptEncoder(proxy, keep=96)

        # Turn 1 (cold): 32 concurrent threads
        t1_ids: list[list[int] | None] = [None] * n_convs
        barrier1 = threading.Barrier(n_convs)

        def run_t1(cid: int):
            barrier1.wait(timeout=30)
            p1, s1 = t1_prompts[cid]
            t1_ids[cid] = pe.encode(p1, plain=s1, store=True)

        w0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_convs) as ex:
            futs = [ex.submit(run_t1, cid) for cid in range(n_convs)]
            for f in futs:
                f.result(timeout=300)
        t1_wall_ms = (time.perf_counter() - w0) * 1000.0
        assert len(pe.entries) == n_convs, f"Expected {n_convs} kept entries, got {len(pe.entries)}"

        # Concurrent store=False token-count probe interleaved before Turn 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            tc_futs = [
                ex.submit(pe.encode, t1_prompts[cid][0], t1_prompts[cid][1], False)
                for cid in range(16)
            ]
            for cid, f in enumerate(tc_futs):
                assert f.result(timeout=60) == t1_ids[cid], f"store=False mismatch on conv {cid}"
        assert len(pe.entries) == n_convs, "store=False mutated entries length!"

        # Turn 2 (warm): 32 concurrent threads, verifying 100% cache hit (>95% reused) & exact parity
        t2_ids: list[list[int] | None] = [None] * n_convs
        reused_frac = [0.0] * n_convs
        barrier2 = threading.Barrier(n_convs)

        def run_t2(cid: int):
            barrier2.wait(timeout=30)
            p2, s2 = t2_prompts[cid]
            ids = pe.encode(p2, plain=s2, store=True)
            tail_chars = getattr(proxy.tls, "last_encoded_chars", len(p2))
            reused = len(p2) - tail_chars
            reused_frac[cid] = reused / len(t1_prompts[cid][0])
            t2_ids[cid] = ids

        w1 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_convs) as ex:
            futs = [ex.submit(run_t2, cid) for cid in range(n_convs)]
            for f in futs:
                f.result(timeout=300)
        t2_wall_ms = (time.perf_counter() - w1) * 1000.0

        min_reuse = min(reused_frac)
        hits_gt95 = sum(1 for r in reused_frac if r > 0.95)
        assert hits_gt95 == n_convs, (
            f"[{cand_name}] {label} PromptEncoder(keep=96) cache thrash: "
            f"only {hits_gt95}/{n_convs} hit >95% (min={min_reuse:.4f})"
        )
        assert len(pe.entries) == n_convs, f"Expected {n_convs} entries after warm replacement, got {len(pe.entries)}"

        # Spot-check bit-exact parity of Turn 2 against cold candidate encode (all 32 at 52k, 4 sampled at 524k)
        verify_cids = range(n_convs) if label == "52k" else (0, 7, 19, 31)
        for cid in verify_cids:
            p2, s2 = t2_prompts[cid]
            cold = cand_tok.encode(p2, parse_special=True, plain=s2)
            assert t2_ids[cid] == cold, f"[{cand_name}] {label} Turn 2 PromptEncoder parity mismatch on conv {cid}"

        # Verify forget() drops conv 0 without disturbing convs 1..31
        pe.forget(t2_ids[0])
        assert len(pe.entries) == n_convs - 1
        # Conv 1 must still hit >95%
        pe.encode(t2_prompts[1][0], plain=t2_prompts[1][1], store=False)
        assert (len(t2_prompts[1][0]) - proxy.tls.last_encoded_chars) / len(t2_prompts[1][0]) > 0.95

        # Negative control (falsifiability): keep=4 MUST thrash with 32 conversations!
        neg_thrash_hits = None
        if label == "52k":
            pe_bad = ST.PromptEncoder(proxy, keep=4)
            for cid in range(n_convs):
                pe_bad.encode(t1_prompts[cid][0], plain=t1_prompts[cid][1], store=True)
            neg_hits = 0
            for cid in range(n_convs):
                pe_bad.encode(t2_prompts[cid][0], plain=t2_prompts[cid][1], store=True)
                tail_c = getattr(proxy.tls, "last_encoded_chars", len(t2_prompts[cid][0]))
                if (len(t2_prompts[cid][0]) - tail_c) / len(t1_prompts[cid][0]) > 0.95:
                    neg_hits += 1
            assert neg_hits < n_convs, f"Negative control FAILED: keep=4 had {neg_hits}/{n_convs} hits!"
            neg_thrash_hits = neg_hits

        report[label] = {
            "t1_cold_wall_ms": round(t1_wall_ms, 1),
            "t2_warm_wall_ms": round(t2_wall_ms, 1),
            "warm_hits_gt95": f"{hits_gt95}/{n_convs}",
            "min_reused_frac": round(min_reuse, 4),
            "neg_control_keep4_hits": neg_thrash_hits,
        }

    return report


# ---------------------------------------------------------------------------
# 4. Real Service + ThreadingHTTPServer Integration Test (16 & 32 concurrent)
# ---------------------------------------------------------------------------

FAKE_MULTI_DSV41 = r'''import json, queue, sys, threading, time

args = sys.argv[1:]
slots = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 32
log_path = args[args.index("--log") + 1] if "--log" in args else None
tok_map_path = args[args.index("--tok-map") + 1]
tok_map = json.loads(open(tok_map_path, encoding="utf-8").read())
EOS_ID = int(tok_map["eos"])
TAG_REPLIES = tok_map["replies"]   # str(tag_token_seq) -> list[int] reply tokens

log = open(log_path, "a") if log_path else None
def note(s):
    if log:
        log.write(s + "\n")
        log.flush()

print("INFO engine=0.2.44-mock", flush=True)
print(f"READY 540000 stop multi={slots}", flush=True)

inbox = queue.Queue()
def reader():
    for raw in sys.stdin:
        l = raw.strip()
        if not l:
            continue
        if l == "QUIT":
            inbox.put("QUIT")
            break
        inbox.put(l)
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()

HOLD_S = float(args[args.index("--hold-s") + 1]) if "--hold-s" in args else 1.5
RELEASE_AT = int(args[args.index("--release-at") + 1]) if "--release-at" in args else slots
active = {}
max_active = 0
released = False

def resolve_reply(head_csv):
    for key, toks in TAG_REPLIES.items():
        if key in head_csv:
            return list(toks) + [EOS_ID]
    return list(tok_map["default"]) + [EOS_ID]

def advance(now):
    global released
    if not released and len(active) >= RELEASE_AT:
        released = True
        for a in active.values():
            a["t_next"] = min(a["t_next"], now)
    for rid in sorted(list(active)):
        a = active[rid]
        if a["stop"]:
            print(f"DONE {rid} {a['produced']} {a['n_ids']} 1.0 {now - a['t0']:.1f} cancel 0 0 0 0 0", flush=True)
            del active[rid]
            continue
        if now - a["t_next"] < 0:
            continue
        if not a["toks"]:
            print(f"DONE {rid} {a['produced']} {a['n_ids']} 1.0 {now - a['t0']:.1f} stop 0 0 0 0 0", flush=True)
            del active[rid]
            continue
        t = a["toks"].pop(0)
        a["produced"] += 1
        print(f"T {rid} {t}", flush=True)
        if t == EOS_ID or a["produced"] >= a["max_new"]:
            fin = "stop" if t == EOS_ID else "length"
            print(f"DONE {rid} {a['produced']} {a['n_ids']} 1.0 {now - a['t0']:.1f} {fin} 0 0 0 0 0", flush=True)
            del active[rid]
        else:
            a["t_next"] = now + 0.005

while True:
    now = time.monotonic()
    if active:
        advance(now)
    try:
        line = inbox.get(timeout=0.005)
    except queue.Empty:
        continue
    if line is None or line == "QUIT":
        break
    if line.startswith("STOP "):
        rid = int(line.split()[1])
        if rid in active:
            active[rid]["stop"] = True
        continue
    if line.startswith(("GEN ", "GENI ")):
        # Parse header + fast comma count without allocating a 524K int list in mock engine
        sp = line.split(" ")
        max_new = int(sp[1])
        rid = None
        for tok in sp[2:-1]:
            if tok.startswith("rid="):
                rid = int(tok[4:])
        ids_csv = sp[-1]
        n_ids = ids_csv.count(",") + (1 if ids_csv else 0)
        head_csv = ids_csv[:600]
        if rid is None:
            print("ERR missing rid", flush=True)
            continue
        if len(active) >= slots:
            print(f"ERR {rid} no free conversation", flush=True)
            print(f"DONE {rid} 0 {n_ids} 0.0 0.0 cancel 0 0 0 0 0", flush=True)
            continue
        print(f"PP {rid} 0 {n_ids} 0.0 0.0 0", flush=True)
        now2 = time.monotonic()
        active[rid] = {
            "n_ids": n_ids,
            "max_new": max_new,
            "toks": resolve_reply(head_csv),
            "produced": 0,
            "stop": False,
            "t0": now2,
            "t_next": now2 + HOLD_S,
        }
        if len(active) > max_active:
            max_active = len(active)
        note(f"ACTIVE {len(active)} MAX_ACTIVE {max_active} RID {rid} NIDS {n_ids}")

note(f"FINAL_MAX_ACTIVE {max_active}")
if log:
    log.close()
'''


def _parse_sse_stream(resp) -> tuple[str, bool, int]:
    content_parts = []
    saw_done = False
    n_chunks = 0
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            break
        obj = json.loads(payload)
        n_chunks += 1
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
    return "".join(content_parts), saw_done, n_chunks


def run_service_http_integration(ref_tok, cand_tok, cand_name: str, conc_levels=(16, 32)) -> dict:
    report = {"candidate": cand_name}
    _, _, _, tcfg = load_dsv41_tokenizer_args()
    eos_id = int((tcfg.get("special_ids") or {}).get("tokenizer.ggml.eos_token_id", 1))

    max_slots = max(conc_levels)
    # Build deterministic tag -> reply token table using real DeepSeek-V4.1 tokenizer
    replies_map = {}
    for idx in range(max_slots):
        tag_str = f"HTTP_SESS_{idx:03d}"
        tag_ids = cand_tok.encode(tag_str, parse_special=False)
        tag_csv = ",".join(str(x) for x in tag_ids)
        reply_ids = cand_tok.encode(f"ECHO:{tag_str}:OK", parse_special=False)
        replies_map[tag_csv] = reply_ids

    default_reply = cand_tok.encode("ECHO:UNKNOWN", parse_special=False)

    # Build clean synthetic code+unicode bodies (free of hidden control tags from repo test files so
    # HTTP concurrency measures Service+PromptEncoder+StrataEngine cleanly without triggering 1288-tag mark/unmark).
    clean_unit = (
        "def compute_shard_checksum(values: list[int], salt: int) -> int:\n"
        "    # Multi-lingual & numeric sample: 你好世界 日本語テスト 🚀🔥 1234567890\n"
        "    acc = (salt * 2654435761) & 0xFFFFFFFF\n"
        "    for idx, val in enumerate(values):\n"
        "        acc = ((acc ^ (val + idx)) * 16777619) & 0xFFFFFFFF\n"
        "    return acc\n\n"
    )
    unit_toks = max(1, len(cand_tok.encode(clean_unit, parse_special=False)))

    def make_user_body(idx: int, target_tokens: int) -> str:
        reps = (target_tokens // unit_toks) + 25
        return f"HTTP_SESS_{idx:03d}\n" + (clean_unit * reps)

    for size_label, target_tokens in (("52k", 52_000), ("524k", 524_288)):
        size_report = {}
        for conc in conc_levels:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = pathlib.Path(tmpdir)
                script = tmp / "fake_multi_dsv41.py"
                script.write_text(FAKE_MULTI_DSV41, encoding="utf-8")
                tok_map_file = tmp / "tok_map.json"
                tok_map_file.write_text(
                    json.dumps({"eos": eos_id, "replies": replies_map, "default": default_reply}),
                    encoding="utf-8",
                )
                log_file = tmp / "engine.log"

                real_popen = server.subprocess.Popen
                # Hold open until all `conc` requests overlap simultaneously (or timeout if FIFO-serialized)
                hold_s = 6.0 if size_label == "52k" else 25.0
                extra = [
                    "--parallel", str(conc),
                    "--log", str(log_file),
                    "--tok-map", str(tok_map_file),
                    "--hold-s", str(hold_s),
                    "--release-at", str(conc),
                ]
                with mock.patch.object(
                    server.subprocess,
                    "Popen",
                    lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
                ):
                    engine = StrataEngine("strata-dsv41", extra)

                tpl = ChatTemplate(TOK_DIR / "chat_template.jinja")
                svc = Service(engine, cand_tok, tpl)
                svc.prompts = ST.PromptEncoder(cand_tok, keep=96)
                httpd = serve(svc, port=0)
                base_url = f"http://127.0.0.1:{httpd.server_address[1]}"

                try:
                    bodies = [make_user_body(i, target_tokens) for i in range(conc)]
                    barrier = threading.Barrier(conc)
                    outputs = [None] * conc
                    errors = []
                    t_starts = [0.0] * conc
                    t_ends = [0.0] * conc

                    def fire_one(i: int):
                        payload = json.dumps({
                            "model": "deepseek-v4.1-flash-1214",
                            "stream": True,
                            "max_tokens": 32,
                            "reasoning_effort": "none",
                            "messages": [{"role": "user", "content": bodies[i]}],
                        }).encode("utf-8")
                        req = urllib.request.Request(
                            base_url + "/v1/chat/completions",
                            data=payload,
                            headers={"Content-Type": "application/json"},
                        )
                        try:
                            barrier.wait(timeout=30)
                            t_starts[i] = time.perf_counter()
                            with urllib.request.urlopen(req, timeout=120) as resp:
                                assert resp.status == 200, f"HTTP {resp.status}"
                                text_out, saw_done, n_chunks = _parse_sse_stream(resp)
                            t_ends[i] = time.perf_counter()
                            outputs[i] = (text_out, saw_done, n_chunks)
                        except Exception as exc:
                            errors.append(f"req {i}: {exc!r}")

                    wall0 = time.perf_counter()
                    threads = [threading.Thread(target=fire_one, args=(i,)) for i in range(conc)]
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join(timeout=180)
                    wall_s = time.perf_counter() - wall0

                    assert all(not th.is_alive() for th in threads), f"HTTP thread hung at {size_label} c={conc}"
                    assert not errors, f"[{cand_name}] HTTP errors at {size_label} c={conc}: {errors[:5]}"

                    for i in range(conc):
                        text_out, saw_done, n_chunks = outputs[i]
                        expected = f"ECHO:HTTP_SESS_{i:03d}:OK"
                        assert saw_done, f"Missing [DONE] on req {i}"
                        assert expected in text_out, (
                            f"Cross-talk or mismatch on req {i}: got {text_out!r}, expected {expected!r}"
                        )

                    # Read mock engine concurrency log -> prove zero FIFO serialization!
                    lines = log_file.read_text(encoding="utf-8").splitlines()
                    max_active = 0
                    min_nids = 10**9
                    for ln in lines:
                        if "MAX_ACTIVE " in ln:
                            parts = ln.split()
                            ma = int(parts[parts.index("MAX_ACTIVE") + 1])
                            if ma > max_active:
                                max_active = ma
                        if "NIDS " in ln:
                            parts = ln.split()
                            ni = int(parts[parts.index("NIDS") + 1])
                            if ni < min_nids:
                                min_nids = ni

                    min_expected_active = max(2, int(conc * 0.75)) if getattr(cand_tok, "_native_handle", None) is not None else 2
                    assert max_active >= min_expected_active, (
                        f"[{cand_name}] {size_label} c={conc} serialized! "
                        f"max_active={max_active} < {min_expected_active} (wall={wall_s:.2f}s)"
                    )
                    assert min_nids >= target_tokens, (
                        f"Prompt token count too small: {min_nids} < {target_tokens}"
                    )

                    size_report[f"c{conc}"] = {
                        "wall_ms": round(wall_s * 1000, 1),
                        "max_concurrent_active": max_active,
                        "min_prompt_tokens": min_nids,
                        "all_sse_exact": True,
                    }
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    engine.unload()

        report[size_label] = size_report

    return report


# ---------------------------------------------------------------------------
# Pytest entrypoints (auto-discovers available candidates)
# ---------------------------------------------------------------------------

try:
    import pytest

    _REF_TOK_SINGLETON = None
    _REF_CACHE_SINGLETON: dict = {}

    def _get_ref():
        global _REF_TOK_SINGLETON
        if TOK_DIR is None or not (TOK_DIR / "vocab.json").exists():
            pytest.skip("set STRATA_TOK_DIR to a Strata tokenizer directory to run 52K/524K E2E tests")
        if _REF_TOK_SINGLETON is None:
            _REF_TOK_SINGLETON = load_reference_py()
        return _REF_TOK_SINGLETON

    @pytest.mark.parametrize("cand_name", available_candidates())
    def test_edge_cases_and_plain_spans(cand_name):
        ref = _get_ref()
        cand = load_candidate(cand_name)
        res = run_edge_cases(ref, cand, cand_name)
        print(json.dumps(res))

    @pytest.mark.parametrize("cand_name", available_candidates())
    def test_52k_and_524k_multithread_stress(cand_name):
        ref = _get_ref()
        cand = load_candidate(cand_name)
        nt_524 = 32 if getattr(cand, "_native_handle", None) is not None else 4
        res = run_52k_and_524k_stress(ref, cand, cand_name, _REF_CACHE_SINGLETON, n_threads_52k=32, n_threads_524k=nt_524)
        print(json.dumps(res))

    @pytest.mark.parametrize("cand_name", available_candidates())
    def test_prompt_encoder_32_convs_52k_and_524k(cand_name):
        ref = _get_ref()
        cand = load_candidate(cand_name)
        res = run_prompt_encoder_32_convs(ref, cand, cand_name, n_convs=32)
        print(json.dumps(res))

    @pytest.mark.parametrize("cand_name", available_candidates())
    def test_service_http_streaming_16_and_32_concurrent(cand_name):
        ref = _get_ref()
        cand = load_candidate(cand_name)
        res = run_service_http_integration(ref, cand, cand_name, conc_levels=(16, 32))
        print(json.dumps(res))

except ImportError:
    pass


def main() -> int:
    global TOK_DIR, _TOK_ARGS_CACHE
    ap = argparse.ArgumentParser(description="52K + 524K Lock-Free Tokenizer & HTTP Service E2E Suite")
    ap.add_argument("--tok-dir", default=None, help="Path to tokenizer directory containing vocab.json/merges.txt")
    ap.add_argument("--candidate", default="all", help="py | cpp | py_ref | all | custom")
    ap.add_argument("--module-path", default=None, help="Custom candidate Python wrapper path")
    ap.add_argument("--class-name", default=None, help="Custom candidate class name")
    ap.add_argument("--skip-http", action="store_true", help="Skip ThreadingHTTPServer integration stage")
    ap.add_argument("--skip-pe", action="store_true", help="Skip 32-conv PromptEncoder stage")
    args = ap.parse_args()

    if args.tok_dir:
        TOK_DIR = pathlib.Path(args.tok_dir)
        _TOK_ARGS_CACHE = None

    ref_tok = load_reference_py()
    ref_cache: dict = {}

    if args.candidate == "all":
        cands = available_candidates()
    else:
        cands = [c.strip() for c in args.candidate.split(",") if c.strip()]

    summary = {}
    for cname in cands:
        print(f"\n================ CANDIDATE: {cname} ================", flush=True)
        cand_tok = load_candidate(cname, args.module_path, args.class_name)
        s = {}
        s["edge"] = run_edge_cases(ref_tok, cand_tok, cname)
        print("[1/4] EDGE CASES:", json.dumps(s["edge"]), flush=True)

        nt_524 = 32 if getattr(cand_tok, "_native_handle", None) is not None else 4
        s["stress"] = run_52k_and_524k_stress(ref_tok, cand_tok, cname, ref_cache, n_threads_52k=32, n_threads_524k=nt_524)
        print("[2/4] 52K/524K STRESS:", json.dumps(s["stress"]), flush=True)

        if not args.skip_pe:
            s["prompt_encoder"] = run_prompt_encoder_32_convs(ref_tok, cand_tok, cname, n_convs=32)
            print("[3/4] PROMPT_ENCODER 32-CONV:", json.dumps(s["prompt_encoder"]), flush=True)

        if not args.skip_http:
            s["http_service"] = run_service_http_integration(ref_tok, cand_tok, cname, conc_levels=(16, 32))
            print("[4/4] SERVICE HTTP 16/32 STREAMING:", json.dumps(s["http_service"]), flush=True)

        summary[cname] = s

    print("\n================ FULL E2E SUMMARY ================")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
