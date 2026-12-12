"""serve/constrain.py - native token-mask constrained decoding for JSON response formats via llguidance.

Protocol with `strata --serve` (`INFO token_mask=1|2`, `mask=1` on GEN / GENI, optional `nospec=1`):
Before each verify window, the engine writes:
    MQ                  (single-token window)
    MQ d1 d2 ...        (multi-token window with drafts d1..d_{T-1}; token_mask=2)
The server answers on stdin with one line:
    MF                  free: window runs unconstrained (e.g. inside thinking)
    MF cut=<id,...>     free, but accepted tokens stop at the first cut id (e.g. </think>)
    MK <base64>         1-row bitmask (little-endian uint32 words, bit v = token v allowed)
    MKN <n> <b0> ...    n-row bitmask: row i masks logits after draft i-1 (only when drafts are provided)
    MA                 abort the current request before sampling; the engine still writes DONE

Works on both text (`GEN`) and vision (`GENI`) requests. Each request gets an isolated Constraint instance.
Unsupported or unsatisfiable JSON schemas raise UnsupportedSchemaError (ValueError -> HTTP 400).
"""
from __future__ import annotations
import base64
import json
import os
import threading

try:
    import llguidance as _llg
except ImportError:
    _llg = None

KEY = "_strata_constraint"
THINK_END = b"</think>"
TOOL_CALL = "<tool_call>"
SPECIAL_MARK = b"\xff"
_noted: set[str] = set()
_note_lock = threading.Lock()


class UnsupportedSchemaError(ValueError):
    """Raised when a response_format json_schema cannot be compiled by the native grammar engine (HTTP 400)."""


def available() -> bool:
    return _llg is not None


def disabled_by_env() -> bool:
    return os.environ.get("STRATA_DISABLE_TOKEN_MASK", "").strip().lower() in ("1", "true", "yes", "on")


def required_by_env() -> bool:
    return os.environ.get("STRATA_REQUIRE_TOKEN_MASK", "").strip().lower() in ("1", "true", "yes", "on")


def disable_spec_by_env() -> bool:
    return os.environ.get("STRATA_MASK_DISABLE_SPEC", "").strip().lower() in ("1", "true", "yes", "on")


def note_once(msg: str) -> None:
    with _note_lock:
        if msg in _noted:
            return
        _noted.add(msg)
    print(f"[strata] {msg}", flush=True)


def _vocab_bytes(tok):
    """Return (bytes per token id, special ids) preserving raw multi-byte and multi-character token bytes."""
    specials_list = getattr(tok, "SPECIALS", None)
    if specials_list is not None and not hasattr(tok, "token_bytes"):
        tokens = [bytes([i]) for i in range(256)] + [SPECIAL_MARK + s.encode() for s in specials_list]
        return tokens, list(range(256, 256 + len(specials_list)))
    if not hasattr(tok, "token_bytes"):
        raise ValueError("this tokenizer has no token_bytes(); constrained decoding needs raw bytes of every token")
    n = None
    for attr in ("n_vocab", "vocab_size"):
        v = getattr(tok, attr, None)
        n = v() if callable(v) else v
        if isinstance(n, int) and n > 0:
            break
    if not isinstance(n, int) or n <= 0:
        toks = getattr(tok, "tokens", None)
        n = len(toks) if toks is not None else None
    if not isinstance(n, int) or n <= 0:
        raise ValueError("cannot determine tokenizer vocabulary size")
    types = getattr(tok, "types", None) or getattr(tok, "token_types", None)
    tokens, specials = [], []
    for i in range(n):
        b = tok.token_bytes(i) or b""
        special = types is not None and i < len(types) and types[i] in (3, 4)
        if special:
            specials.append(i)
            b = SPECIAL_MARK + b
        tokens.append(bytes(b))
    return tokens, specials


class _Wrapper:
    """Adapter for llguidance.TokenizerWrapper."""
    def __init__(self, tok, tokens, specials, eos):
        self.tok, self.tokens, self.special_token_ids = tok, tokens, specials
        self.eos_token_id, self.bos_token_id = eos, None

    def __call__(self, s):
        if isinstance(s, (bytes, bytearray)):
            s = bytes(s).decode("utf-8", errors="replace")
        return list(self.tok.encode(s))


class Vocab:
    """Immutable per-server tokenizer view for llguidance (safe to share across concurrent requests)."""
    def __init__(self, tok, stop_ids):
        if _llg is None:
            raise ValueError("llguidance is not installed")
        self.tok = tok
        self.tokens, self.specials = _vocab_bytes(tok)
        self.n = len(self.tokens)
        im_end = tok.encode("<|im_end|>", parse_special=True)
        eos = im_end[0] if len(im_end) == 1 else min(stop_ids)
        self.eos = sorted(set(stop_ids) | {eos})
        tw = _llg.TokenizerWrapper(_Wrapper(tok, self.tokens, self.specials, eos))
        try:
            self.lltok = _llg.LLTokenizer(tw, eos_token=self.eos)
        except TypeError:
            # llguidance 1.3.x expects a single integer eos_token
            self.lltok = _llg.LLTokenizer(tw, eos_token=eos)
        one = self.single(THINK_END.decode())
        self.cut = [one] if one is not None else [i for i, b in enumerate(self.tokens) if b.endswith(b">")]
        tool = self.single(TOOL_CALL)
        self.cut_ids = list(self.cut) + ([tool] if tool is not None and tool not in self.cut else [])

    def single(self, text: str):
        ids = self.tok.encode(text, parse_special=True)
        if len(ids) == 1 and ids[0] in set(self.specials):
            return ids[0]
        return None

    def literal(self, text: str) -> str:
        one = self.single(text)
        return f"<[{one}]>" if one is not None else json.dumps(text)

    def bytes_of(self, t: int) -> bytes:
        return self.tokens[t] if 0 <= t < self.n else b""


def format_of(sampling: dict):
    """Extract normalized JSON response format from OpenAI / Responses / Anthropic request dict."""
    if not isinstance(sampling, dict):
        return None
    rf = sampling.get("response_format")
    if rf is None and isinstance(sampling.get("text"), dict):
        fmt = sampling["text"].get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            rf = {"type": "json_schema", "json_schema": {k: fmt[k] for k in ("name", "schema", "strict") if k in fmt}}
        elif isinstance(fmt, dict) and fmt.get("type") == "json_object":
            rf = {"type": "json_object"}
    if rf is None and isinstance(sampling.get("output_config"), dict):
        fmt = sampling["output_config"].get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            rf = {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt.get("schema")}}
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return None
    return rf


def grammar(rf: dict, with_tools: bool, vocab: Vocab) -> str:
    """Compile a Lark grammar constraining the output to the JSON schema (or a tool call when tools are offered)."""
    if rf["type"] == "json_object":
        schema = {"type": "object"}
    else:
        schema = (rf.get("json_schema") or {}).get("schema")
        if not isinstance(schema, dict):
            raise UnsupportedSchemaError("response_format.json_schema requires a schema object")
    lines = ["start: WS? answer",
             "WS: /[ \\t\\r\\n]+/",
             "answer: json" + (" | calls" if with_tools else ""),
             "json: %json " + json.dumps(schema, ensure_ascii=False)]
    if with_tools:
        lines += [f"calls: {vocab.literal(TOOL_CALL)} REST",
                  "REST: /[\\s\\S]*/"]
    return _llg.LLMatcher.grammar_from_lark("\n".join(lines) + "\n")


def validate_grammar(vocab: Vocab, rf: dict, with_tools: bool) -> str:
    """Compile and verify a schema with llguidance; raises UnsupportedSchemaError on unsupported/invalid schemas."""
    gtext = grammar(rf, with_tools, vocab)
    m = _llg.LLMatcher(vocab.lltok, gtext, log_level=0)
    if m.is_error():
        msg = (m.get_error() or "unsupported JSON schema").strip().splitlines()[0][:240]
        raise UnsupportedSchemaError(f"unsupported response_format schema for constrained decoding: {msg}")
    return gtext


def masks_for_window(m, drafts, cut_ids):
    """Compute per-row bitmasks for rows 0..k of a speculative verify window and rollback matcher state cleanly."""
    drafts = list(drafts)
    for i, d in enumerate(drafts):
        if d in cut_ids:
            drafts = drafts[:i]
            break
    k = 0
    if drafts:
        probe = m.deep_copy()
        for d in drafts:
            if not probe.consume_tokens([d]):
                break
            k += 1
    masks = [m.compute_bitmask()]
    done = 0
    try:
        for d in drafts[:k]:
            if not m.consume_tokens([d]):
                raise RuntimeError("llguidance refused a previously validated draft")
            done += 1
            if m.is_stopped():
                if done == k and k == len(drafts):
                    masks.append(m.compute_bitmask())
                break
            masks.append(m.compute_bitmask())
    finally:
        if done and not m.rollback(done):
            raise RuntimeError("llguidance rollback failed")
    if len(masks) > 8:
        masks = masks[:8]
    return masks


class Constraint:
    """Request-scoped grammar state for one generation pass."""
    def __init__(self, vocab: Vocab, grammar_text: str, armed: bool):
        self.vocab, self.armed = vocab, armed
        self.m = _llg.LLMatcher(vocab.lltok, grammar_text, log_level=0)
        if self.m.is_error():
            msg = (self.m.get_error() or "unsupported JSON schema").strip().splitlines()[0][:240]
            raise UnsupportedSchemaError(f"unsupported response_format schema for constrained decoding: {msg}")
        self.tail = b""
        self.failed = None
        self.masked = 0
        self.tool_call = vocab.single(TOOL_CALL)
        self.in_tool_call = False

    def fail(self, reason: str) -> None:
        if self.failed is None:
            self.failed = reason

    def mask(self) -> bytes | None:
        if self.failed is not None or self.m.is_error():
            raise RuntimeError(self.failed or "llguidance matcher is in an error state")
        if not self.armed or self.in_tool_call:
            return None
        bits = self.m.compute_bitmask()
        if self.m.is_error():
            raise RuntimeError("llguidance mask computation failed")
        return bits

    def reply(self, drafts=None) -> str:
        if self.failed is not None or self.m.is_error():
            raise RuntimeError(self.failed or "llguidance matcher is in an error state")
        if not self.armed or self.in_tool_call:
            if not self.armed and self.vocab.cut:
                return "MF cut=" + ",".join(str(i) for i in self.vocab.cut)
            return "MF"
        masks = masks_for_window(self.m, drafts, self.vocab.cut_ids) if drafts else [self.m.compute_bitmask()]
        if self.m.is_error():
            raise RuntimeError("llguidance mask computation failed")
        self.masked += len(masks)
        rows = " ".join(base64.b64encode(bits).decode("ascii") for bits in masks)
        return "MK " + rows if len(masks) == 1 else f"MKN {len(masks)} {rows}"

    def feed(self, t: int) -> None:
        if self.failed is not None or self.in_tool_call:
            return
        if not self.armed:
            self.tail = (self.tail + self.vocab.bytes_of(t))[-64:]
            if self.tail.endswith(THINK_END):
                self.armed = True
            return
        if self.tool_call is not None and t == self.tool_call:
            self.in_tool_call = True
            return
        try:
            if not self.m.consume_token(t) or self.m.is_error():
                self.fail("llguidance rejected a generated token")
        except Exception:
            self.fail("llguidance could not consume a generated token")

    def observe(self, ids) -> None:
        for t in ids:
            if self.armed:
                break
            self.feed(t)

    @staticmethod
    def allowed(bits: bytes, t: int) -> bool:
        w = t >> 5
        return 4 * w + 4 <= len(bits) and (int.from_bytes(bits[4 * w:4 * w + 4], "little") >> (t & 31)) & 1 == 1

    def mock_replay(self, script, max_new, cancel, delay=0.0):
        """GPU-free MockEngine replay honoring token masks."""
        import time
        i, out = 0, 0
        while out < max_new and not cancel.is_set():
            if delay:
                time.sleep(delay)
            bits = self.mask()
            if bits is not None:
                self.masked += 1
            t = None
            while i < len(script):
                cand = script[i]
                i += 1
                if bits is None or self.allowed(bits, cand):
                    t = cand
                    break
            if t is None:
                if bits is None:
                    return
                eos = next((e for e in self.vocab.eos if self.allowed(bits, e)), None)
                ff = self.m.compute_ff_tokens()
                t = eos if eos is not None else (ff[0] if ff else None)
                if t is None:
                    return
            self.feed(t)
            out += 1
            yield t
            if t in self.vocab.eos:
                return
