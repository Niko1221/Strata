"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import bisect
import json
import pathlib
import sys
import threading

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.

QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# The `deepseek-v3` pre-tokenizer (DeepSeek-V3 / V4.1; llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, the same regex list as
# JoyAI and Hunyuan-dense).  UNLIKE the single-pattern families it is a SEQUENCE: each pattern splits the pieces the
# one before it left (a span a pattern does not match stays a piece of its own), so digits (runs of 1..3) and CJK
# runs are cut out before the general word / punctuation / whitespace pattern sees the rest.
# Hy4-Flash (GGUF tokenizer.ggml.pre "hy_v4") and DeepSeek-V4.1-Flash-1214 GGUFs ("joyai-llm") split like the
# deepseek3 sequence; any other unknown pre-tokenizer name is still refused with its name.
DEEPSEEK3_PRES = ("hy_v4", "joyai-llm")

DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# Mistral's Tekken pre-tokenizer, transcribed from llama.cpp master src/llama-vocab.cpp,
# case LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 (fetched 2026-12-19): Tekken's case-run arms, and digits split into
# RIGHT-ALIGNED groups of three ("...|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}|...").
# NemoChonk-Nano-95B-A7B's GGUF says tokenizer.ggml.pre = "tekken-num3".  The oracle's capturing groups are
# written non-capturing here (same matches; findall would return group tuples otherwise).
TEKKEN_NUM3_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])*(?:(?=[\p{L}\p{M}])[^A-Z])+"
    r"|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])+(?:(?=[\p{L}\p{M}])[^A-Z])*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Inkling-2-Mini pre-tokenizer: o200k regex before byte-level BPE with ignore_merges.
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
O200K_PRES = ("o200k", "o200k_base", "gpt-4o", "inkling", "inkling2")
# Muse Glimmer's `tokenizer.ggml.pre` is "llama4": llama.cpp maps it to the GPT4O rule and leaves ignore_merges OFF
# (src/llama-vocab.cpp: the llama4 arm sets clean_spaces = false only), unlike the o200k names above.
LLAMA4_PRES = ("llama4",)
# Qwen4 (`tokenizer.ggml.pre = "qwen4"`) uses the qwen35 splitting rule with ignore_merges=true (llama.cpp src/llama-vocab.cpp).
IGNORE_MERGES_PRES = O200K_PRES + ("qwen4",)


# The GLM pre-tokenizer (GLM-5.4 / GLM-5 / ChatGLM; GGUF `tokenizer.ggml.pre` "glm4", also "glm5"
# and "chatglm-bpe"), transcribed from the ORACLE, not from the family name: llama.cpp master
# src/llama-vocab.cpp maps all three names onto LLAMA_VOCAB_PRE_TYPE_CHATGLM4, which shares the
# LLAMA3 case — the llama3 pattern, and for "glm4"/"glm5" additionally ignore_merges = true and
# clean_spaces = false.  The llama3 pattern differs from qwen35 in exactly two arms: letters carry
# NO combining marks (`\p{L}+` where qwen35 has `[\p{L}\p{M}]+`) and digits run in groups of 1..3
# (`\p{N}{1,3}` where qwen35 has one digit per piece).  The contraction classes are spelled out
# (the oracle's `(?i:...)` is behaviourally the same), as the qwen35 pattern above does.
GLM4_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
GLM4_PRES = ("glm4", "glm5", "chatglm-bpe")
IGNORE_MERGES_PRES = IGNORE_MERGES_PRES + ("glm4", "glm5")


# The `qwen2` pre-tokenizer (Qwen2 / Qwen3-Next; llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2,
# `.ref`-equivalent src/llama-vocab.cpp L391-398, fetched master 2026-11-12).  It is the `qwen35` pattern
# WITHOUT `p{M}`: same contraction classes, same digit/punctuation/whitespace arms.  The two families differ
# only in how combining marks group, which is exactly the difference the qwen35 note above says is invisible
# to round-tripping on ASCII-shaped text - so the rule is transcribed, not inferred, and the pack's own
# tokenizer is checked against the HF oracle's ids.  llama.cpp maps the names `qwen2`, `deepseek-r1-qwen`,
# `kormo` and `f2llmv2` to this one rule; only names we have round-tripped are claimed here.
QWEN2_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# Ling-3.2-Air's pre-tokenizer: ONE Split, copied from the model's tokenizer.json (Section 0 of the .strata file).  It is the qwen2 rule spelled with possessive quantifiers
# (`?+`, `++`) and a single `[\r\n]` after `\s*`: the same pieces (the possessive forms only forbid a backtrack that could not match anyway).  Checked piece for piece against
# the Hugging Face `tokenizers` package (terminal/tools/test_ling32_tokenizer_convert.py).  The tokenizer.json's normalizer is NFC: Tokenizer(normalizer="nfc").
LING32_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)


# NemoChonk-Nano-95B-A7B's pre-tokenizer: the Tekken v15 `config.pattern` of the model's own tekken.json (and the one Split of the pack's tokenizer.json), copied as written.  It is the o200k
# shape WITHOUT the contraction arms, with the digit rule `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` (numbers are cut into groups of three from the right) and a `[\r\n/]*` tail on
# the punctuation arm.  Checked id for id against mistral_common 1.13 (terminal/serve/test_nemochonk_tokenizer.py).  Byte-level BPE, ignore_merges False; ids 0..999 are control tokens.
NEMOCHONK_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
NEMOCHONK_PRES = ("nemochonk",)       # only the name Strata's own tokenizer directory writes: a GGUF's `tekken-*` pre names are NOT claimed (their digit rule has not been checked against this one)


def _sequence_findall(patterns, text: str) -> list[str]:
    """llama.cpp's unicode_regex_split: the pieces of `text` after each pattern in turn splits every piece into its
    matches and the unmatched spans between them."""
    pieces = [text]
    for pat in patterns:
        nxt = []
        for piece in pieces:
            pos = 0
            for m in pat.finditer(piece):
                if m.start() > pos:
                    nxt.append(piece[pos:m.start()])
                nxt.append(m.group())
                pos = m.end()
            if pos < len(piece):
                nxt.append(piece[pos:])
        pieces = nxt
    return pieces


class UnknownPreTokenizer(ValueError):
    """The model names a pre-tokenizer type this file has no splitting rule for."""


def pre_tokenizer_kind(pre) -> str | None:
    """The splitting rule `pre` (the GGUF's tokenizer.ggml.pre, or a pack's tokenizer.json "pre") stands for: "qwen35", "qwen4", "qwen2", "ling32", "deepseek3", "o200k", or
    None for a type this file does not know.  An empty or missing value is the qwen35 default, as it always was."""
    p = "qwen35" if pre is None or pre == "" else str(pre)
    if p in ("qwen35", "qwen4"):
        # llama.cpp maps "qwen4" to the same LLAMA_VOCAB_PRE_TYPE_QWEN35 rule as "qwen35" (src/llama-vocab.cpp,
        # tokenizer_pre == "qwen4"); only ignore_merges differs, and Tokenizer sets that from `pre`.
        return "qwen35"
    if p == "qwen4":
        # Qwen4-35B-A3B-Uncensored's GGUF `tokenizer.ggml.pre` value.  Transcribed from the ORACLE, not from the
        # family name: mousewurx/lamplight commit 8465b72 src/llama-vocab.cpp L2575-2578 maps "qwen4" onto
        # LLAMA_VOCAB_PRE_TYPE_QWEN35 - the SAME splitting pattern as qwen35 - but additionally sets
        # ignore_merges.  So a qwen4 piece that is one whole vocab token is emitted as that token and no BPE merge
        # runs over it, which is the whole difference from qwen35.  Upstream llama.cpp master has no "qwen4"
        # branch at all, so the converter this model was quantised with is the only primary source.
        return "qwen4"
    if p == "qwen2":
        return "qwen2"
    if p == "ling32":
        return "ling32"
    if p in NEMOCHONK_PRES:
        return "nemochonk"
    if p.startswith("deepseek") or p in DEEPSEEK3_PRES:
        return "deepseek3"
    if p in ("tekken", "tekken-num3"):
        return "tekken"
    if p in O200K_PRES or p in LLAMA4_PRES:
        return "o200k"
    if p in GLM4_PRES:
        return "glm4"
    return None


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None, normalizer: str | None = None):
        self.tokens = tokens
        self.pre = pre
        # the tokenizer.json's text normalizer: "nfc" (Ling-3.2-Air) composes the text between special tokens before it is split; None applies none
        if normalizer not in (None, "", "nfc"):
            raise ValueError("this tokenizer names a text normalizer Strata does not have (%r)" % (normalizer,))
        self.nfc = normalizer == "nfc"
        # Qwen4-35B-A3B's "qwen4" pre-tokenizer is qwen35's split rule with ignore_merges on, as llama.cpp reads it
        # (src/llama-vocab.cpp: pre_type = QWEN35; ignore_merges = true).
        self.ignore_merges = pre in IGNORE_MERGES_PRES
        if pre_tokenizer_kind(pre) is None:
            # Not a fallback: another model's pre-tokenizer splits text differently, so encoding with the qwen35 rule would
            # change every prompt without any error (llama.cpp has one rule per `tokenizer.ggml.pre` type for the same reason).
            raise UnknownPreTokenizer("This model splits text with a rule Strata doesn't have yet (%r), so it isn't loaded: "
                                      "running it with the wrong rule would change what it reads." % (pre,))
        self.token_types = token_types
        self.special_ids = special_ids or {}
        if pre == "hy_v4":
            # Hy4-Flash packs and GGUF metadata keep fully qualified token-id keys; both entry points present the same EOS/BOS contract
            # to the server (scoped to this family: every other model keeps the dict it was given).
            self.special_ids = dict(self.special_ids)
            for name in ("bos", "eos", "padding"):
                value = self.special_ids.get(f"tokenizer.ggml.{name}_token_id")
                if value is not None:
                    self.special_ids.setdefault(name, int(value))
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        ids_get = self.ids.get
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            p0, p1 = parts[0], parts[1]
            i0 = ids_get(p0)
            i1 = ids_get(p1)
            if i0 is None or i1 is None:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            p0 = self.tokens[i0] if i0 is not None else sys.intern(p0)
            p1 = self.tokens[i1] if i1 is not None else sys.intern(p1)
            self.ranks[(p0, p1)] = i
        if pre_tokenizer_kind(pre) == "deepseek3":
            seq = [regex.compile(x) for x in DEEPSEEK3_PATTERNS]
            self._split = lambda text: _sequence_findall(seq, text)
        elif pre_tokenizer_kind(pre) == "o200k":
            self._re = regex.compile(O200K_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "qwen2":
            self._re = regex.compile(QWEN2_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "ling32":
            self._re = regex.compile(LING32_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "tekken":
            self._re = regex.compile(TEKKEN_NUM3_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "nemochonk":
            self._re = regex.compile(NEMOCHONK_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "inkling2":
            self._re = regex.compile(O200K_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "qwen4":
            # qwen4's pattern IS qwen35's (see pre_tokenizer_kind); only the merge treatment differs.
            self._re = regex.compile(QWEN35_PATTERN)
            self._split = self._re.findall
        elif pre_tokenizer_kind(pre) == "glm4":
            # GLM-5.4 / GLM-5 / ChatGLM: the llama3 pattern (llama.cpp CHATGLM4 arm);
            # "glm4"/"glm5" additionally set ignore_merges (handled from `pre` above).
            self._re = regex.compile(GLM4_PATTERN)
            self._split = self._re.findall
        else:
            self._re = regex.compile(QWEN35_PATTERN)
            self._split = self._re.findall
        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        self.control_tokens = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 3]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))
        # Initialize once, rather than allocating a default dict and looking it up
        # through __dict__.setdefault on each encoded segment or decoded token.
        self._piece_ids: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}
        # How far a special-token match can look ahead of where it starts (PromptEncoder's margin).
        self.max_special_len = max((len(t) for t in self.special_tokens), default=1)

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        pre = md.get("tokenizer.ggml.pre", "qwen35")
        if pre == "llama4" and md.get("general.architecture") == "muse-glimmer":
            # The Muse 1.5 HF tokenizer at 4bc2b405 uses the o200k split with
            # ignore_merges=true. Its Q8 GGUF calls the split llama4, whereas
            # the matching Q4 uses inkling2. Do not change Llama's own rules.
            tokens = md["tokenizer.ggml.tokens"]
            controls = {200000: "<|begin_of_text|>", 200001: "<|end_of_text|>",
                        200008: "<|eot|>", 200018: "<|finetune_right_pad|>"}
            if (len(tokens) != 202048 or len(md["tokenizer.ggml.merges"]) != 439802
                    or any(tokens[i] != value for i, value in controls.items())
                    or any(special.get(f"tokenizer.ggml.{name}_token_id") != idx for name, idx in
                           (("bos", 200000), ("eos", 200001), ("eot", 200008), ("padding", 200018)))):
                raise UnknownPreTokenizer("Unrecognized Muse-Glimmer llama4 vocabulary or control IDs")
            pre = "inkling2"
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None, pre, special)

    @classmethod
    def from_hf(cls, tokenizer_json, pre: str = "gpt-4o", special_ids: dict[str, int] | None = None) -> "Tokenizer":
        """Load a Hugging Face `tokenizer.json` (or HF directory containing `tokenizer.json`)."""
        p = pathlib.Path(tokenizer_json)
        if p.is_dir():
            p = p / "tokenizer.json"
        t = json.loads(p.read_text(encoding="utf-8"))
        m = t["model"]
        if m.get("type") != "BPE":
            raise ValueError("expected a BPE tokenizer.json, got %r" % m.get("type"))
        ids = dict(m["vocab"])
        types: dict[int, int] = {}
        for a in t.get("added_tokens", []):
            ids[a["content"]] = a["id"]
            types[a["id"]] = 3 if a.get("special") else 4
        n = max(ids.values()) + 1
        tokens: list[str | None] = [None] * n
        for tok, i in ids.items():
            tokens[i] = tok
        holes = [i for i, x in enumerate(tokens) if x is None]
        if holes:
            raise ValueError("tokenizer.json leaves %d ids without a token (first %d)" % (len(holes), holes[0]))
        merges = [mg if isinstance(mg, str) else " ".join(mg) for mg in m["merges"]]
        sp = dict(special_ids or {})
        tok_cfg = p.parent / "tokenizer_config.json"
        if not sp and tok_cfg.is_file():
            try:
                tc = json.loads(tok_cfg.read_text(encoding="utf-8"))
                eos = tc.get("eos_token")
                if isinstance(eos, dict):
                    eos = eos.get("content")
                if isinstance(eos, str) and eos in ids:
                    sp["tokenizer.ggml.eos_token_id"] = int(ids[eos])
            except Exception:
                pass
        tk = cls([str(x) for x in tokens], merges, [types.get(i, 1) for i in range(n)], pre, sp)
        if m.get("ignore_merges") is True:
            tk.ignore_merges = True
        return tk

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.

        A word longer than HEAP_MIN symbols (a long CJK run, a minified blob: one pre-token piece of thousands of
        bytes) goes to _bpe_heap, which applies the same merges in the same order without rescanning every pair
        after each merge (#268: that rescan is O(n^2) and took seconds on an 8K-character CJK run).
        """
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        # `self` is read ONCE, here.  #1385: an interpreter (CPython 3.14.4) was seen handing this frame an int
        # for `self` partway through the scan (`'int' object has no attribute 'ranks'`).  Nothing in this class
        # can do that (no cache, decorator, slots or callback; a thread hammering test cannot make it happen),
        # so the scan below works on a local and no longer re-reads `self` once per symbol pair.
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # words up to this many symbols keep the scan above, unchanged

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): the symbols as a linked list, every adjacent pair with a rank in a heap
        keyed (rank, position).  Popping the lowest rank and then the lowest position is exactly the order the
        scan picks (its strict `<` keeps the leftmost of equal ranks), and a symbol's position is where it starts
        in the word, which only its left neighbour's merge can change - so a popped pair whose two symbols are
        no longer the ones it was pushed with is stale and skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: one of its symbols has merged since
            parts[i] = left + right
            parts[j] = None                             # j is gone: i takes its place in the list
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered (an agent resends its whole history every turn)
    PIECE_CACHE_MAX_LEN = 256    # skip caching giant base64 / minified blobs

    def clear_caches(self) -> None:
        """Drop cached piece encodings when a model unloads."""
        self._piece_ids.clear()

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        if self.nfc:
            import unicodedata
            text = unicodedata.normalize("NFC", text)
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again.  The ids are the ones _bpe gives: this only skips the work.
        cache = self._piece_ids
        for piece in self._split(text):
            got = cache.get(piece)
            if got is None:
                mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                if self.ignore_merges and mapped in self.ids:
                    got = [self.ids[mapped]]
                else:
                    got = []
                    for tok in self._bpe(mapped):
                        i = self.ids.get(tok)
                        if i is None:
                            raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                        got.append(i)
                if len(piece) <= self.PIECE_CACHE_MAX_LEN and len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=(), marks: list | None = None) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is left to the text around it (#537).

        `marks`, when given, receives (end of the match in `text`, ids so far) for every match: the points where
        the encoding of a longer text with the same beginning can resume (PromptEncoder).
        """
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        # Matches arrive in text order. For reusable span sequences, consume each
        # span once instead of scanning the entire list for every literal match.
        # Sorting a copy handles unsorted/overlapping input without mutating it.
        # Other iterables keep the original consumption semantics below.
        span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
        if span_sequence:
            spans = iter(sorted(plain))
            upcoming = next(spans, None)
            plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            if span_sequence:
                while upcoming is not None and upcoming[0] <= start:
                    plain_end = max(plain_end, upcoming[1])
                    upcoming = next(spans, None)
                if start < plain_end:
                    continue
            elif plain and any(a <= start < b for a, b in plain):
                continue
            if start > pos:
                out.extend(self._encode_plain(text[pos:start]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a
        `</think>` quoted in a message (#537) - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        """encode() and its resume points: (end offset in `text`, ids so far) after every special-token match."""
        marks: list[tuple[int, int]] = []
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, marks), marks

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self._bytes_cache
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            if self.token_types and i < len(self.token_types) and self.token_types[i] in (3, 4):
                # a special token's string is the literal text (DeepSeek's `<｜User｜>`, `｜DSML｜` hold characters outside
                # the byte alphabet); for Qwen's ASCII specials it is the same bytes the alphabet would give
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ incremental prompts (#567)
def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, by slices (C speed) rather than a loop over characters."""
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:                                       # whole chunks first, doubling
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:                                  # the first difference is in [lo, hi): bisect it
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def plain_agree_until(a, b, limit: int) -> int:
    """The first position below `limit` where the `plain` spans (#537) of two texts differ - a position inside a
    span in one and not in the other - or `limit`.  Spans are (start, end), sorted and disjoint."""
    def clip(spans):
        return [(x, min(y, limit)) for x, y in spans if x < limit and y > x]
    ca, cb = clip(a), clip(b)
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        return (ca if len(ca) > len(cb) else cb)[min(len(ca), len(cb))][0]
    return limit


class PromptEncoder:
    """`tok.encode(text, parse_special=True, plain=...)` for chat prompts, reusing the ids of an earlier prompt.

    A chat client sends the whole conversation every turn, and the rendered prompt of turn n+1 starts with most of
    turn n's.  Running BPE over all of it again costs hundreds of milliseconds at 100K tokens, even when the engine
    reuses the whole prefix.  So the ids up to a SPECIAL-TOKEN BOUNDARY both prompts share are taken as they were,
    and only the rest is encoded.

    WHY THAT IS EXACT.  Encoding splits the text at special-token matches and BPE-encodes each stretch between two
    matches on its own (`_encode_matching`): nothing crosses a match.  Whether a match is taken at position q
    depends only on text[q : q + max_special_len] and on whether q lies inside a `plain` span (#537: a </think>
    quoted in a message is text).  So if the two texts agree up to L and their plain spans agree below L, every
    decision the scan makes at a position before c = the end of some match, with c + max_special_len - 1 <= L, is
    the same for both - the same matches, the same stretches, the same ids up to c - and from c the scan starts
    afresh, exactly as it does on text[c:] with the spans shifted by c.  Hence encode(new) == ids_old[:ids at c] +
    encode(new[c:]).  The margin matters only for a vocabulary where a literal overlaps another's end; it costs
    re-encoding one short stretch.

    A few recent prompts are kept (one per conversation: a prompt replaces the one it continues, that is, one whose
    text it reuses for more than half; a prompt that shares only the template's head with every entry is a new
    entry), so a second client does not evict the first.  `encode(..., store=False)` reads the kept prompts without
    writing one (a token count is not a conversation's turn).  The tokenizer needs `encode_marked` and
    `max_special_len`.
    """

    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, keep
        # (text, plain spans, ids, mark ends, mark counts)
        self.entries: list[tuple[str, tuple, list[int], list[int], list[int]]] = []
        self.lock = threading.Lock()
        self.last_reused = 0                            # characters taken from an earlier prompt (for tests)

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries                      # replaced, never changed in place
        margin = self.tok.max_special_len - 1
        src, cut_k = None, -1
        for e in entries:
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1   # the last boundary c with c <= same - margin
            if k >= 0 and (src is None or e[3][k] > src[3][cut_k]):
                src, cut_k = e, k
        if src is None:
            ids, marks = self.tok.encode_marked(text, parse_special=True, plain=plain)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            ids = src[2][:n] + tail
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids
        # every rendered prompt starts with the template's header, so sharing a special boundary does not make two
        # prompts one conversation: only the entry whose text is mostly reused is replaced
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            self.entries = [(text, plain, ids, ends, counts)] + [e for e in self.entries if e is not old][:self.keep - 1]
        return list(ids)

    def forget(self, ids: list[int]) -> None:
        """The prompt with these ids was refused: it is not kept."""
        with self.lock:
            self.entries = [e for e in self.entries if e[2] != ids]


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract_dir(gguf_path, tok_dir) -> dict:
    """Write the tokenizer directly into `tok_dir` (e.g. `<pack>/tokenizer` or any explicit serve tokenizer path)."""
    out = pathlib.Path(tok_dir)
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_gguf(gguf_path)
    kind = pre_tokenizer_kind(tk.pre)
    is_o200k = kind == "o200k"
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        "ignore_merges": bool(getattr(tk, "ignore_merges", False)),
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed for the declared `pre` type.
        "pre_pattern": (O200K_PATTERN if is_o200k
                        else list(DEEPSEEK3_PATTERNS) if kind == "deepseek3"
                        else GLM4_PATTERN if kind == "glm4"
                        else QWEN35_PATTERN),
        "pre_pattern_source": ("o200k / Inkling-2-Mini pre_tokenizer" if is_o200k
                               else "deepseek3 sequence pre_tokenizer" if kind == "deepseek3"
                               else ".ref/llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_CHATGLM4 (the llama3 rule; glm4/glm5 add ignore_merges)" if kind == "glm4"
                               else ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"),
    }
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    # the model's own chat template: fine-tunes change it (Swift 1.5 differs from Qwen3.8-Flash-Next's)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    tpl = GGUFFile(pathlib.Path(gguf_path)).metadata.get("tokenizer.chat_template")
    if tpl:
        # write .part then replace: an interrupted run must not leave a half-written chat_template.jinja behind
        # (iq_pack re-exports only when a file is MISSING, so a truncated one would never be repaired)
        part = (out / "chat_template.jinja").with_suffix(".jinja.part")
        part.write_text(tpl, encoding="utf-8", newline="\n")
        part.replace(out / "chat_template.jinja")
    return cfg


def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    return extract_dir(gguf_path, pathlib.Path(out_dir) / "tokenizer")


def extract_hf(model_dir, out_dir, pre: str = "gpt-4o", special_ids: dict[str, int] | None = None) -> dict:
    """extract() for a model shipped as official HF files (tokenizer.json + chat_template.jinja), no GGUF."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    src = pathlib.Path(model_dir)
    tk = Tokenizer.from_hf(src / "tokenizer.json", pre, special_ids or {})
    is_o200k = pre_tokenizer_kind(pre) == "o200k"
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        "ignore_merges": bool(getattr(tk, "ignore_merges", False)),
        "pre_pattern": O200K_PATTERN if is_o200k else QWEN35_PATTERN,
        "pre_pattern_source": "%s/tokenizer.json pre_tokenizer" % src.name,
    }
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    if (src / "chat_template.jinja").exists():
        (out / "chat_template.jinja").write_text((src / "chat_template.jinja").read_text(encoding="utf-8"),
                                                 encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
