"""Prompt material: a large realistic corpus (Strata's own docs and source code), token-length targeting with a
running calibration, unique per-request prefixes (so the conversation cache can never answer from an earlier
request unless a test wants that), and needle insertion.
"""
from __future__ import annotations

import hashlib
import pathlib
import random

from . import common

CODE_EXT = {".cpp", ".hpp", ".h", ".cu", ".py", ".md", ".cmake", ".txt"}


class Corpus:
    def __init__(self, min_chars: int = 4_000_000):
        parts = []
        src = common.STRATA_SRC
        if src.exists():
            files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix in CODE_EXT
                           and ".git" not in p.parts and "bench-results" not in p.parts and p.stat().st_size < 400_000)
            for p in files:
                try:
                    txt = p.read_text(errors="ignore")
                except OSError:
                    continue
                if len(txt) < 200:
                    continue
                parts.append(f"\n\n===== FILE: {p.relative_to(src)} =====\n{txt}")
                if sum(map(len, parts)) > 12_000_000:
                    break
        if sum(map(len, parts)) < 200_000:   # dry run without the Strata checkout
            rnd = random.Random(7)
            words = ("engine kernel expert cache token layer prefill decode tensor memory buffer stream window "
                     "context attention router weight slot batch verify draft scale quant").split()
            parts = [" ".join(rnd.choice(words) for _ in range(200)) + ".\n" for _ in range(3000)]
        text = "".join(parts)
        while len(text) < min_chars:
            text += text
        self.text = text
        self.n = len(text)

    def slice(self, start: int, n_chars: int) -> str:
        start %= self.n
        if start + n_chars <= self.n:
            return self.text[start:start + n_chars]
        out, need, pos = [], n_chars, start
        while need > 0:
            chunk = self.text[pos:pos + need]
            out.append(chunk)
            need -= len(chunk)
            pos = 0
        return "".join(out)


class Sizer:
    """tokens ~= a * chars + b, refit from every observed (chars, prompt_tokens) pair."""

    def __init__(self, a: float = 1 / 3.3, b: float = 30.0):
        self.a, self.b = a, b
        self.obs: list[tuple[int, int]] = []
        self.counter: "TokCounter | None" = None    # exact token counts when the model's tokenizer.json is loadable
        self.overheads: list[int] = []              # prompt_tokens - counted message tokens (chat-template framing)

    @property
    def overhead(self) -> int:
        if not self.overheads:
            return 24
        o = sorted(self.overheads[-40:])
        return o[len(o) // 2]

    def observe_overhead(self, counted: int | None, prompt_tokens: int | None) -> None:
        if counted and prompt_tokens and 0 <= prompt_tokens - counted < 4000:
            self.overheads.append(prompt_tokens - counted)

    def chars_for(self, tokens: int) -> int:
        return max(16, int((tokens - self.b) / self.a))

    def observe(self, chars: int, tokens: int | None) -> None:
        if not tokens or chars <= 0:
            return
        self.obs.append((chars, tokens))
        pts = [o for o in self.obs if o[0] > 2000][-40:]
        if len(pts) >= 2:
            n = len(pts)
            mx = sum(p[0] for p in pts) / n
            my = sum(p[1] for p in pts) / n
            sxx = sum((p[0] - mx) ** 2 for p in pts)
            if sxx > 0:
                a = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx
                if 0.05 < a < 1.0:
                    self.a, self.b = a, my - a * mx
        elif len(pts) == 1:
            self.a = (pts[0][1] - self.b) / pts[0][0]

    def as_dict(self) -> dict:
        return {"tokens_per_char": round(self.a, 5), "offset": round(self.b, 1), "observations": len(self.obs),
                "exact_counter": bool(self.counter), "template_overhead": self.overhead}


class TokCounter:
    """Counts tokens with the model's own tokenizer.json (HF `tokenizers`, installed in the bench venv by preflight)."""

    def __init__(self, tok):
        self.tok = tok

    @classmethod
    def load(cls, tokenizer_dir: str | None) -> "TokCounter | None":
        if not tokenizer_dir:
            return None
        d = pathlib.Path(tokenizer_dir)
        try:
            from tokenizers import Tokenizer
        except Exception:
            return None
        try:
            return cls(Tokenizer.from_file(str(d / "tokenizer.json")))       # a Hugging Face tokenizer.json
        except Exception:
            pass
        try:
            # Strata's pack format: tokenizer.json is metadata (model gpt2, pre_pattern, ignore_merges) beside
            # vocab.json + merges.txt -> the equivalent byte-level BPE
            import json
            from tokenizers import Regex, models, pre_tokenizers
            meta = json.loads((d / "tokenizer.json").read_text())
            bpe = models.BPE.from_file(str(d / "vocab.json"), str(d / "merges.txt"),
                                       ignore_merges=bool(meta.get("ignore_merges", False)))
            tok = Tokenizer(bpe)
            tok.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(meta["pre_pattern"]), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
            return cls(tok)
        except Exception:
            return None

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)


def salt_offset(salt: str, n: int) -> int:
    return int(hashlib.sha256(salt.encode()).hexdigest()[:12], 16) % n


QUESTION_SUMMARY = "Summarise in three short bullet points what the text above is about."


def long_prompt(corpus: Corpus, sizer: Sizer, target_tokens: int, salt: str, needles: list | None = None,
                question: str = QUESTION_SUMMARY, system: str | None = None) -> tuple[list, dict]:
    """A user message of about `target_tokens` tokens of corpus text, unique to `salt`.

    needles: [(fraction 0..1, sentence)] inserted at those positions of the body.
    """
    tail = f"\n\n----\nQuestion: {question}"
    head = f"[document set {salt}]\n"
    start = salt_offset(salt, corpus.n)

    def build(body_chars: int) -> str:
        body = corpus.slice(start, max(0, body_chars))
        for frac, sentence in sorted(needles or [], key=lambda x: -x[0]):
            pos = int(len(body) * frac)
            nl = body.rfind("\n", 0, pos)
            pos = nl + 1 if nl > 0 and pos - nl < 400 else pos
            body = body[:pos] + f"\n{sentence}\n" + body[pos:]
        return head + body + tail

    body_chars = max(0, sizer.chars_for(target_tokens) - len(tail) - len(head))
    text = build(body_chars)
    counted = None
    if sizer.counter is not None:
        # exact sizing: count with the model's tokenizer, rescale the body, repeat (converges in 2-3 rounds)
        sys_tokens = sizer.counter.count(system) if system else 0
        want = target_tokens - sizer.overhead - sys_tokens
        for _ in range(4):
            n = sizer.counter.count(text)
            if abs(n - want) <= max(8, want * 0.002) or n <= 0:
                break
            body_chars = max(0, int(body_chars * want / n) - (8 if n > want else 0))
            text = build(body_chars)
        n = sizer.counter.count(text)
        if abs(n - want) > max(16, want * 0.01):
            # uneven text density (e.g. a dense data file inside the slice) can defeat the linear rescale: bisect
            # the bound comes from the size estimate, never from the (possibly collapsed) rescaled body: attempt 3 of
            # P05 used max(body_chars * 2, 1000) and ended at ~1,200 chars for every 8K needle prompt
            lo, hi = 0, max(body_chars * 2, sizer.chars_for(target_tokens) * 3, 1000)
            for _ in range(30):
                mid = (lo + hi) // 2
                text = build(mid)
                n = sizer.counter.count(text)
                if abs(n - want) <= max(8, want * 0.002):
                    break
                lo, hi = (mid, hi) if n < want else (lo, mid)
        counted = sizer.counter.count(text) + sys_tokens
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    meta = {"target_tokens": target_tokens, "chars": len(text), "salt": salt, "counted_tokens": counted,
            "needles": [(f, s) for f, s in (needles or [])], "sizer": sizer.as_dict()}
    return msgs, meta


def needle(k: int, rnd: random.Random) -> tuple[str, str]:
    word = rnd.choice(["PURPLE", "COBALT", "AMBER", "SILVER", "CRIMSON", "JADE", "ONYX", "SAFFRON"])
    code = f"{word}-{rnd.choice(['HARBOR', 'FALCON', 'GLACIER', 'LANTERN', 'MERIDIAN'])}-{rnd.randint(1000, 9999)}"
    return f"IMPORTANT NOTE {k}: the secret access code for vault {k} is {code}.", code


SHORT_PROMPTS = [
    ("code_py", "Write a Python function that parses an nginx combined-format access log line into a dict. Code only."),
    ("code_bash", "Write a bash one-liner that lists the 5 largest files under /srv/models with human-readable sizes."),
    ("explain", "Explain in about 150 words how a mixture-of-experts language model decides which experts to use."),
    ("prose", "Write a 200-word product description for a rack-mounted home server named Halberd."),
    ("reason", "A train leaves at 09:40 and arrives at 13:15 after two stops of 7 minutes each. How long was it actually moving? Show the steps briefly."),
]

LONG_OUTPUT_PROMPT = ("Write a detailed, well-structured technical guide (at least 3000 words) on hardening an Ubuntu Linux "
                      "home server: SSH, firewall, updates, users and sudo, logging, backups, monitoring. Use headings and "
                      "code blocks. Do not stop early.")
