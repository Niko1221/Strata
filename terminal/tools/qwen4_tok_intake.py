#!/usr/bin/env python3
"""Tokenizer and chat-template intake for Qwen/Qwen4-35B-A3B (Hugging Face repo, safetensors side; qwen4_intake.py reads GGUF headers).

    python tools/qwen4_tok_intake.py --dir HF_DIR [--out FILE.json] [--golden FILE.json]

HF_DIR is a local copy of the repo's small files: tiktoken.model, tokenizer_config.json, generation_config.json,
encoding_qwen4.py, tokenizer-compat/{tokenizer.json, chat_template.jinja, ...}.  It answers four questions, each with numbers:

  1. VOCABULARY: tiktoken.model has 248,044 base ranks + 276 special slots = 248,320 ids.  Are they the ids of the vocabulary
     Strata's `Tokenizer` builds from tokenizer-compat/tokenizer.json, and does the pre-tokenizer pattern equal Strata's `qwen35` rule?
     (Strata's encoder is run against tiktoken on a corpus; the report counts the strings whose ids differ.)
  2. CONTROL TOKENS: the ids of <think>, </think>, <tool_call>, <|im_start|>, <|im_end|> and the stop ids (generation_config.json).
  3. TEMPLATE: the Jinja template in tokenizer-compat, rendered by Strata's serve.frontend.ChatTemplate (the same Jinja settings as
     transformers), against the reference encoder's string (encoding_qwen4.py, the protocol of record) on a case suite
     (efforts, tools, tool results, reasoning history, preserve_thinking, images).
  4. TOOL CALLS AND THINK TAGS: model-shaped output through Strata's OutputParser against `parse_assistant_response_ids`.

The reference encoder tokenizes message DATA with allow_special=False (a typed `<think>` is plain text) and only the protocol
delimiters as control tokens.  Strata marks such literals with private-use characters before rendering and encodes the marked
spans as plain text (serve.frontend.mark_think_literals); section 3b checks that route gives the reference's ids.

No weights are read.  `--golden` writes the reference strings and ids of the case suite (what test_qwen4_tok_intake.py compares).
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TERMINAL = HERE.parent
for p in (str(HERE), str(TERMINAL)):
    if p not in sys.path:
        sys.path.insert(0, p)

CONTROL_STRINGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                   "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                   "<|video_pad|>")

#: Strata's `qwen35` rule is the same pattern as Qwen4's `pat_str`: this is the spelling check (`(?i:...)` against the explicit classes).
QWEN4_PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

NUM_BASE_TOKENS = 248044
NUM_RESERVED = 276
VOCAB = 248320

CORPUS = [
    "Hello, world!", "The quick brown fox jumps over the lazy dog. It's 3.14159, isn't it?", "  leading and trailing  ", "tab\tsep\tvalues\n\nnew\r\nlines\r\n",
    "def f(x):\n    return [i**2 for i in range(10) if i % 2 == 0]\n", "#include <stdio.h>\nint main(void){printf(\"%d\\n\", 42);}\n",
    "1234567890 12.5% 0xDEADBEEF 2026-12-04T06:30:00Z", "snake_case camelCase kebab-case SCREAMING_SNAKE", "https://huggingface.co/Qwen/Qwen4-35B-A3B?x=1&y=2#z",
    "你好，世界。今天天气很好。", "こんにちは、世界。", "한국어 텍스트", "Привет, мир! Как дела?",
    "café naïve über straße", "é à combining marks _j́ ẍ", "emoji \U0001f600\U0001f680 \U0001f1e9\U0001f1ea family \U0001f468‍\U0001f469‍\U0001f467", "​ zero-width   nbsp   em-space",
    "{\"a\": [1, 2, {\"b\": null}], \"c\": \"d\\n\"}", "<div class=\"x\">&amp;</div>", "<tool_call> literal tags </tool_call> and <think>x</think>",
    "<|im_start|>user\nhi<|im_end|>", "x = a<<2 | b>>3 && !c || d != e", "\\begin{equation} E = mc^2 \\end{equation}", "a" * 300, " " * 70 + "x", "\n" * 20,
    "ing' ' ''' '' '''s ''d 'S 'RE 'Ve 'LL", "½ ² ٣٤ ①② २३",
]

# message cases: (name, messages, tools, template kwargs)
_TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
          {"type": "function", "function": {"name": "search", "description": "Web search",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}]
_U = {"role": "user", "content": "What is the weather in Paris?"}
_CALL = {"role": "assistant", "content": "", "reasoning_content": "I should call the tool.",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
                        {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "paris 75001", "opts": {"a": [1, 2]}}}}]}
CASES = [
    ("plain", [_U], None, {}),
    ("system", [{"role": "system", "content": "Be brief."}, _U], None, {}),
    ("effort_xhigh", [_U], None, {"reasoning_effort": "xhigh"}),
    ("effort_low", [_U], None, {"reasoning_effort": "low"}),
    ("effort_off", [_U], None, {"reasoning_effort": "off"}),
    ("thinking_false", [_U], None, {"enable_thinking": False}),
    ("thinking_true", [_U], None, {"enable_thinking": True}),
    ("tools", [_U], _TOOLS, {}),
    ("history_reasoning", [_U, {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."}, {"role": "user", "content": "And Rome?"}], None, {}),
    ("history_reasoning_nopreserve", [_U, {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."}, {"role": "user", "content": "And Rome?"}], None,
     {"preserve_thinking": False}),
    ("tool_round", [_U, _CALL, {"role": "tool", "tool_call_id": "c2", "content": "results"}, {"role": "tool", "tool_call_id": "c1", "content": "sunny 21C"}], _TOOLS, {}),
    ("tool_round_off_nothink", [_U, {"role": "assistant", "content": "x", "tool_calls": _CALL["tool_calls"][:1]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}], _TOOLS,
     {"reasoning_effort": "off"}),
    ("literal_tags_in_user", [{"role": "user", "content": "Write <think> and </think> and <|im_end|> verbatim <tool_call>"}], None, {}),
    ("image", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Describe."}]}], None, {}),
    ("developer_role", [{"role": "developer", "content": "Rules."}, _U], None, {}),
]


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_ranks(path: pathlib.Path) -> dict[bytes, int]:
    ranks = {}
    for line in path.read_bytes().splitlines():
        if line:
            tok, rank = line.split()
            ranks[base64.b64decode(tok)] = int(rank)
    return ranks


class RefTokenizer:
    """The reference tokenizer (tokenization_qwen4.Qwen4Tokenizer's tiktoken part, without transformers)."""

    def __init__(self, hf: pathlib.Path):
        import tiktoken
        cfg = json.loads((hf / "tokenizer_config.json").read_text(encoding="utf-8"))
        known = {int(i): t["content"] for i, t in cfg["added_tokens_decoder"].items()}
        self.ranks = load_ranks(hf / "tiktoken.model")
        self.n_base = len(self.ranks)
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(self.n_base, self.n_base + NUM_RESERVED)}
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=QWEN4_PAT, mergeable_ranks=self.ranks, special_tokens=self.special)
        self.cfg = cfg

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        return self.enc.encode(text, allowed_special="all") if allow_special else self.enc.encode(text, disallowed_special=())

    def decode(self, ids, **kw) -> str:
        return self.enc.decode([ids] if isinstance(ids, int) else list(ids))


def vocabulary_report(hf: pathlib.Path, ref: RefTokenizer) -> tuple[dict, object]:
    import strata_tokenizer as ST
    compat = hf / "tokenizer-compat"
    rep: dict = {"n_base": ref.n_base, "n_special_slots": len(ref.special), "n_vocab": ref.enc.n_vocab, "expected_vocab": VOCAB,
                 "vocab_ok": ref.enc.n_vocab == VOCAB and ref.n_base == NUM_BASE_TOKENS}
    rep["pattern_equal_to_strata_qwen35"] = ST.QWEN35_PATTERN.replace("(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])", "(?i:'s|'t|'re|'ve|'m|'ll|'d)") == QWEN4_PAT
    rep["config_pretokenize_regex_equal"] = ref.cfg.get("pretokenize_regex") == QWEN4_PAT
    tok = ST.Tokenizer.from_hf(compat, pre="qwen35")
    rep["strata_builds"] = True
    rep["strata_n_vocab"] = len(tok.tokens) if hasattr(tok, "tokens") else None
    # every id: same bytes in both tokenizers (tiktoken ranks are bytes; Strata's table is GPT-2 byte-mapped unicode)
    bad = 0
    first_bad = None
    for tid in range(min(ref.n_base, len(tok.tokens))):
        if tok.token_bytes(tid) != ref.enc.decode_single_token_bytes(tid):
            bad += 1
            first_bad = first_bad if first_bad is not None else tid
    rep["id_bytes_mismatch"] = bad
    rep["id_bytes_first_mismatch"] = first_bad
    # control-token ids
    specials = {}
    for s in CONTROL_STRINGS:
        specials[s] = {"tiktoken": ref.special.get(s), "strata": next((i for i, t in enumerate(tok.tokens) if t == s), None)}
    rep["control_ids"] = specials
    rep["control_ids_agree"] = all(v["tiktoken"] == v["strata"] for v in specials.values() if v["tiktoken"] is not None)
    # encode corpus, ids with no special parsing
    diffs = []
    for text in CORPUS:
        a = ref.enc.encode(text, disallowed_special=())
        b = tok.encode(text, parse_special=False)
        if a != b:
            diffs.append({"text": text[:60], "ref_len": len(a), "strata_len": len(b)})
    rep["corpus_strings"] = len(CORPUS)
    rep["corpus_id_differences"] = len(diffs)
    rep["corpus_id_difference_samples"] = diffs[:5]
    # the real text of the repo itself as an extra corpus
    extra = [p.read_text(encoding="utf-8", errors="ignore") for p in (hf / "README.md", hf / "encoding_qwen4.py", hf / "README-tokenizer.md") if p.is_file()]
    nx = 0
    for t in extra:
        if ref.enc.encode(t, disallowed_special=()) != tok.encode(t, parse_special=False):
            nx += 1
    rep["repo_text_files_checked"] = len(extra)
    rep["repo_text_files_different"] = nx
    gc = json.loads((hf / "generation_config.json").read_text(encoding="utf-8"))
    rep["stop_ids"] = gc.get("eos_token_id")
    rep["tokenizer_eos"] = ref.cfg.get("eos_token")
    rep["tokenizer_pad"] = ref.cfg.get("pad_token")
    rep["add_bos_token"] = ref.cfg.get("add_bos_token")
    rep["sampling_defaults"] = {k: gc.get(k) for k in ("temperature", "top_k", "top_p")}
    return rep, tok


def _template_path(hf: pathlib.Path) -> pathlib.Path:
    for c in (hf / "chat_template.jinja", hf / "tokenizer-compat" / "chat_template.jinja"):
        if c.is_file():
            return c
    raise FileNotFoundError("no chat_template.jinja in " + str(hf))


def template_report(hf: pathlib.Path, ref: RefTokenizer, tok) -> tuple[dict, dict]:
    from serve import frontend as FE
    enc_mod = _load_module("encoding_qwen4_ref", hf / "encoding_qwen4.py")
    encoder = enc_mod.Qwen4ChatEncoder(ref)
    ct = FE.ChatTemplate(_template_path(hf))
    rows = []
    golden = {}
    for name, msgs, tools, kw in CASES:
        row = {"case": name}
        try:
            import copy
            want = encoder.render_string(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw)
            row["ref_ok"] = True
        except Exception as e:  # noqa: BLE001
            want, row["ref_ok"], row["ref_error"] = None, False, f"{type(e).__name__}: {e}"[:200]
        try:
            got = ct.render(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw)
            row["strata_ok"] = True
        except Exception as e:  # noqa: BLE001
            got, row["strata_ok"], row["strata_error"] = None, False, f"{type(e).__name__}: {e}"[:200]
        row["equal"] = want is not None and want == got
        if want is not None and got is not None and want != got:
            n = next((i for i in range(min(len(want), len(got))) if want[i] != got[i]), min(len(want), len(got)))
            row["first_diff_at"] = n
            row["ref_around"], row["strata_around"] = want[max(0, n - 30):n + 40], got[max(0, n - 30):n + 40]
        rows.append(row)
        if want is not None:
            ids = encoder.render_tokens(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw)
            golden[name] = {"string": want, "ids": ids}
    # 3b: the marked-literal route (what the server does) against the reference ids, on the cases that carry literal control text
    route = []
    for name, msgs, tools, kw in CASES:
        if name not in golden:
            continue
        try:
            import copy
            m2 = copy.deepcopy(msgs)
            marks = FE.literal_tags([c for c in CONTROL_STRINGS])
            m3, t3, _changed = FE.mark_think_literals(m2, copy.deepcopy(tools), marks)
            text = ct.render(m3, t3, add_generation_prompt=True, **kw)
            text, spans = FE.unmark_think_literals(text, marks)
            ids = tok.encode(text, parse_special=True, plain=spans)
            route.append({"case": name, "ids_equal_reference": ids == golden[name]["ids"], "n": len(ids), "n_ref": len(golden[name]["ids"])})
        except Exception as e:  # noqa: BLE001
            route.append({"case": name, "error": f"{type(e).__name__}: {e}"[:200]})
    return {"cases": rows, "all_equal": all(r["equal"] for r in rows), "token_route": route,
            "token_route_all_equal": all(r.get("ids_equal_reference") for r in route)}, golden


def parse_report(hf: pathlib.Path, ref: RefTokenizer) -> dict:
    from serve import frontend as FE
    enc_mod = sys.modules["encoding_qwen4_ref"]
    tools = [t["function"] for t in _TOOLS]
    outs = {
        "reasoning_answer": "Let me think.</think>The answer is 4.<|im_end|>",
        "call_one": "Need weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>",
        "call_two_text": "Hmm.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\n75001\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=search>\n<parameter=q>\nx y\n</parameter>\n<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call><|im_end|>",
        "multiline_value": "ok</think><tool_call>\n<function=search>\n<parameter=q>\nline1\nline2 </parameter> not end\n</parameter>\n</function>\n</tool_call><|im_end|>",
    }
    rows = []
    for name, body in outs.items():
        row = {"case": name}
        try:
            ids = ref.tokenize_segment("<think>" + body, allow_special=True)
            r = enc_mod.parse_assistant_response_ids(ids, ref)
            row["ref"] = {"reasoning": r["reasoning_content"], "content": r["content"], "calls": [(c["name"], c["arguments"]) for c in r["tool_calls"]]}
        except Exception as e:  # noqa: BLE001
            row["ref_error"] = f"{type(e).__name__}: {e}"[:160]
        text = body.replace("<|im_end|>", "")
        p = FE.OutputParser(thinking=True, tools=tools)
        ev = p.feed(text) + p.finish()
        reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
        content = "".join(e.text for e in ev if e.kind == "content")
        calls = [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]
        row["strata"] = {"reasoning": reasoning, "content": content, "calls": calls}
        if "ref" in row:
            r = row["ref"]
            row["equal"] = (r["reasoning"] or "") == reasoning and (r["content"] or "").strip() == content.strip() and \
                [(n, json.loads(json.dumps(a))) for n, a in r["calls"]] == [(n, json.loads(json.dumps(a))) for n, a in calls]
        rows.append(row)
    return {"cases": rows, "all_equal": all(r.get("equal") for r in rows)}


def effort_report() -> dict:
    """serve.frontend.effort_kwargs(value) for each word a client may send, against the words the Qwen4 template accepts."""
    from serve import frontend as FE
    FE.use_family(None)
    accepted = {"xhigh", "high", "low", "off"}
    out = {}
    for w in ("none", "low", "medium", "high", "xhigh", "max"):
        try:
            kw = FE.effort_kwargs(w)
        except ValueError as e:
            out[w] = {"error": str(e)}
            continue
        re_ = kw.get("reasoning_effort")
        out[w] = {"kwargs": kw, "template_accepts": ("enable_thinking" in kw) or re_ in accepted}
    return out


def run(hf: pathlib.Path) -> tuple[dict, dict]:
    ref = RefTokenizer(hf)
    voc, tok = vocabulary_report(hf, ref)
    tpl, golden = template_report(hf, ref, tok)
    return {"vocabulary": voc, "template": tpl, "parse": parse_report(hf, ref), "efforts": effort_report()}, golden


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="qwen4_tok_intake.json")
    ap.add_argument("--golden")
    a = ap.parse_args(argv)
    rep, golden = run(pathlib.Path(a.dir))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    if a.golden:
        with open(a.golden, "w", encoding="utf-8", newline="\n") as f:
            json.dump(golden, f, indent=1, ensure_ascii=False)
    v, t, p = rep["vocabulary"], rep["template"], rep["parse"]
    print(f"vocab {v['n_vocab']} ok={v['vocab_ok']}  pattern==qwen35 {v['pattern_equal_to_strata_qwen35']}  id bytes mismatch {v['id_bytes_mismatch']}  "
          f"corpus diffs {v['corpus_id_differences']}/{v['corpus_strings']}  control ids agree {v['control_ids_agree']}")
    print(f"template string == reference: {sum(r['equal'] for r in t['cases'])}/{len(t['cases'])}   token route == reference ids: "
          f"{sum(bool(r.get('ids_equal_reference')) for r in t['token_route'])}/{len(t['token_route'])}")
    print(f"parse == reference: {sum(bool(r.get('equal')) for r in p['cases'])}/{len(p['cases'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
