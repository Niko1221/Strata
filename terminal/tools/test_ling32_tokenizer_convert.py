"""The serve-form tokenizer directory of a Ling-3.2-Air file (tools/ling32_tokenizer.py convert*), against the REAL tokenizer.json of the SQ-96 file and the Hugging Face
`tokenizers` package: ids must be the same for plain text, mixed scripts, digits, contractions, newlines, combining marks (the file's normalizer is NFC), added tags and the
chat template's own output."""
import json
import os
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
import sys

if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import ling32_tokenizer as L

REAL = Path(os.environ.get("LING32_TOKENIZER_JSON") or r"C:\Users\AI-Server\Desktop\Strata\phaseA-tests\ling32\manifest\tokenizer.json")
TEMPLATE = Path(__file__).resolve().parents[1] / "tests" / "data" / "ling32" / "chat_template.jinja"

needs_real = pytest.mark.skipif(not REAL.is_file(), reason="the real tokenizer.json of the SQ-96 file is not on this machine (LING32_TOKENIZER_JSON)")


def small_tokenizer_json(norm=True, split=None):
    """A tiny byte-level BPE in the file's shape: the one Split + ByteLevel, NFC, three added tags and two special ones."""
    from strata_tokenizer import BYTE_TO_UNICODE, LING32_PATTERN
    base = {BYTE_TO_UNICODE[b]: i for i, b in enumerate(range(256))}
    vocab = dict(base)
    merges = []
    for a, b in (("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")):
        merges.append(f"{a} {b}")
        vocab[a + b] = len(vocab)
    n = len(vocab)
    added = [{"id": n, "content": "<|endoftext|>", "special": True}, {"id": n + 1, "content": "<|role_end|>", "special": True},
             {"id": n + 2, "content": "<think>", "special": False}, {"id": n + 3, "content": "</think>", "special": False},
             {"id": n + 4, "content": "<tool_call>", "special": False}]
    return {"version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"} if norm else None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": split or LING32_PATTERN}, "behavior": "Isolated", "invert": False},
                                                                      {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
            "post_processor": None, "decoder": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocab, "merges": merges, "byte_fallback": False}}


def test_convert_writes_the_directory_and_types(tmp_path):
    cfg = L.convert(small_tokenizer_json(), "TEMPLATE", tmp_path, eos=265, pad=264)
    assert cfg["pre"] == "ling32" and cfg["normalizer"] == "nfc" and cfg["special_ids"] == {"eos": 265, "pad": 264}
    types = json.loads((tmp_path / "token_type.json").read_text())
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    assert types[vocab["<|endoftext|>"]] == 3 and types[vocab["<|role_end|>"]] == 3
    assert types[vocab["<think>"]] == 4 and types[vocab["</think>"]] == 4 and types[vocab["<tool_call>"]] == 4 and types[0] == 1
    assert (tmp_path / "chat_template.jinja").read_text() == "TEMPLATE"
    assert (tmp_path / "merges.txt").read_text().split("\n")[0] == "h e"


def test_convert_refuses_another_rule(tmp_path):
    with pytest.raises(L.NotLing32Tokenizer, match="split"):
        L.convert(small_tokenizer_json(split=r"\p{N}+"), "T", tmp_path)
    with pytest.raises(L.NotLing32Tokenizer, match="NFC"):
        L.convert(small_tokenizer_json(norm=False), "T", tmp_path)


def test_small_tokenizer_nfc_and_literals(tmp_path):
    import strata_tokenizer as ST
    L.convert(small_tokenizer_json(), "T", tmp_path)
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    cfg = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(tokens, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tmp_path / "token_type.json").read_text()), cfg["pre"],
                       cfg["special_ids"], normalizer=cfg["normalizer"])
    composed, decomposed = "caf\u00e9", "cafe\u0301"
    assert tok.encode(composed) == tok.encode(decomposed)                  # NFC
    plain = ST.Tokenizer(tokens, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tmp_path / "token_type.json").read_text()), cfg["pre"],
                         cfg["special_ids"])
    assert plain.encode(composed) != plain.encode(decomposed)               # without the switch they differ: the switch is what matters
    ids = tok.encode("hello<think>x</think>")
    assert vocab["<think>"] in ids and vocab["</think>"] in ids and vocab["hello"] in ids
    with pytest.raises(ValueError):
        ST.Tokenizer(tokens, [], None, "ling32", None, normalizer="nfkc")


SAMPLES = [
    "Hello, world!", "The quick brown fox jumps over the lazy dog.", "I'm sure they've said we'll go; you'd like it, isn't it?", "I'M HERE AND WE'LL GO",
    "1234567890 and 3.14159, 2026-12-01", "def f(x):\n    return x**2  # square\n\n\n", "line one\r\nline two\r\n\r\nline three", "   leading and trailing   ",
    "tabs\tand\t\ttabs", "naïve café résumé coöperate", "cafe\u0301 and e\u0301 plus A\u030a", "日本語のテキストと中文文本，还有한국어", "Привет, мир! Это тест.", "emoji 😀🎉 and symbols ©®™ → ← ∑",
    "<think>reason</think>answer", "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>", "<|role_end|>done<|endoftext|>",
    "<role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role>\n<think></think>", "a.b_c-d/e\\f", "https://example.com/path?q=1&r=2#frag", "}}}{{{ ((( ))) [[[ ]]] ;;; :::",
    "x" * 300, "  ", "\n", "", "A\u0338B >\u0338 ", "حروف عربية وأرقام ١٢٣", "ไทยภาษา", "\u00a0nbsp and \u2003em space and \u200bzero width",
]


@needs_real
def test_real_tokenizer_matches_the_hugging_face_package(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    import strata_tokenizer as ST
    text = REAL.read_text(encoding="utf-8")
    hf = tokenizers.Tokenizer.from_str(text)
    cfg = L.convert(text, TEMPLATE.read_text(encoding="utf-8"), tmp_path, eos=156895, pad=156892)
    assert cfg["vocab_size"] == 157179 and cfg["n_merges"] == 156635   # (the engine pads the vocabulary to 157184 rows)
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    types = json.loads((tmp_path / "token_type.json").read_text())
    # the ids the model's stop tokens and the template's tags have
    assert vocab["<|role_end|>"] == 156895 and vocab["<|endoftext|>"] == 156892 and types[156895] == 3 and types[156892] == 3
    for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_response>", "</tool_response>"):
        assert types[vocab[tag]] == 4, tag
    assert types[vocab["<role>"]] == 3
    tok = ST.Tokenizer(tokens, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"), types, cfg["pre"], cfg["special_ids"], normalizer=cfg["normalizer"])
    bad = []
    for s in SAMPLES:
        want = hf.encode(s, add_special_tokens=False).ids
        got = tok.encode(s, parse_special=True)
        if got != want:
            bad.append((s[:40], want[:12], got[:12]))
        assert tok.decode(want) == __import__("unicodedata").normalize("NFC", s)          # the round trip (the file's NFC is the only change to the text)
    assert not bad, bad


@needs_real
def test_real_template_prompt_ids_equal_hf_and_end_with_the_generation_prompt(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    import strata_tokenizer as ST
    text = REAL.read_text(encoding="utf-8")
    hf = tokenizers.Tokenizer.from_str(text)
    cfg = L.convert(text, TEMPLATE.read_text(encoding="utf-8"), tmp_path, eos=156895, pad=156892)
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tok = ST.Tokenizer(tokens, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tmp_path / "token_type.json").read_text()), cfg["pre"],
                       cfg["special_ids"], normalizer=cfg["normalizer"])
    codec = L.ChatCodec(TEMPLATE.read_text(encoding="utf-8"), text)
    msgs = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Weather in Paris? Précis, s'il vous plaît."}]
    tools = [{"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    for thinking in (False, True):
        for tl in (None, tools):
            prompt = codec.render(msgs, tl, enable_thinking=thinking)
            assert prompt.endswith("<role>ASSISTANT</role>\n<think>" if thinking else "<role>ASSISTANT</role>\n<think></think>")
            assert tok.encode(prompt, parse_special=True) == hf.encode(prompt, add_special_tokens=False).ids == codec.encode(prompt)


VISION_PROMPTS = Path(os.environ.get("LING32_VISION_PROMPTS") or r"C:\Users\AI-Server\Desktop\Strata\phaseA-tests\ling32\vision\prompts")
PICTURE_QUESTIONS = {"circle": (1, "What color is the circle in this picture?"), "right": (1, "Which shape is on the right side of the picture, and what color is it?"),
                     "text": (1, "What does the large text at the top of this picture say?"), "two": (2, "Describe the two pictures in one sentence each."),
                     "triangle": (1, "Which shape is at the bottom of the picture and what color is it?")}


@needs_real
def test_picture_prompts_equal_the_ids_the_engine_was_gated_with(tmp_path):
    """The prompt serve sends for a picture question (the template's `<|vision_start|><|image_pad|><|vision_end|>`, ONE pad per picture, thinking off) is the id list L32-VISION's real-model
    serve test used (`vision/prompts/*.single.ids`, built by ling32_vision_prompt.py): the pad id is 157157 and the engine's expansion starts from exactly these."""
    if not (VISION_PROMPTS / "circle.single.ids").is_file():
        pytest.skip("L32-VISION's prompt ids are not on this machine (LING32_VISION_PROMPTS)")
    pytest.importorskip("tokenizers")                          # the codec below builds the Hugging Face tokenizer, as the two tests above do
    import strata_tokenizer as ST
    text = REAL.read_text(encoding="utf-8")
    cfg = L.convert(text, TEMPLATE.read_text(encoding="utf-8"), tmp_path, eos=156895, pad=156892)
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tok = ST.Tokenizer(tokens, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tmp_path / "token_type.json").read_text()), cfg["pre"],
                       cfg["special_ids"], normalizer=cfg["normalizer"])
    codec = L.ChatCodec(TEMPLATE.read_text(encoding="utf-8"), text)
    for name, (n, question) in PICTURE_QUESTIONS.items():
        want = [int(x) for x in (VISION_PROMPTS / f"{name}.single.ids").read_text().strip().split(",")]
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in range(n)] + [{"type": "text", "text": question}]}]
        prompt = codec.render(msgs, enable_thinking=False)
        assert prompt.count("<|vision_start|><|image_pad|><|vision_end|>") == n
        got = tok.encode(prompt, parse_special=True)
        assert got == want, name
        assert got.count(157157) == n and got.count(157158) == n and got.count(157159) == n
