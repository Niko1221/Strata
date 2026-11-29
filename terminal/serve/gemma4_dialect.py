"""Gemma 4's tokenizer interface, in the shape serve's Service expects.

The tokenizer is the model's own `tokenizer.json` (google/gemma-4-26B-A4B-it),
read with `tokenizers==0.23.3`.  The file already normalizes spaces to `▁`
and decodes `▁` back to a space plus `<0xHH>` byte fallbacks, so this module
only maps that onto the methods Service calls:

- `encode(text, parse_special=False, plain=())`: with `parse_special`, the
  template's control markers (`<bos>`, `<|turn>`, `<turn|>`, ...) are special
  ids -- except inside `plain` spans, where a user-written literal of the
  same spelling stays ordinary text (Service.encode_prompt marks those spans
  via `frontend.literal_tags`).  The `tokenizers` library always splits on
  added tokens, so an id that still lands on a control token inside (or, with
  `parse_special=False`, anywhere) is re-encoded from its spelling split in
  half, until no control id remains.  Splits decode back to the same text.
- `token_bytes(id)`: the token's bytes (`▁` -> space, `<0xHH>` -> one byte),
  for the incremental UTF-8 decoder.
- `special_ids`: `bos`=2, `eos`=1, `pad`=0 (the file's own added tokens).
- `control_tokens`: every special added token's text (the template writes its
  control markers from this set).
- `end_ids()`: `{1, 106}` (`<eos>`, `<turn|>`): the ids that end a reply.
"""
from __future__ import annotations

import re
from pathlib import Path

ARCH = "gemma4"

#: /v1/models when the config names none
MODEL_NAME = "gemma-4-26b-a4b-it"

BOS_ID = 2
EOS_ID = 1
PAD_ID = 0

#: the ids that end a reply: <eos> and the turn end <turn|>
END_IDS = frozenset({EOS_ID, 106})

_BYTE_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def _exe_base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_gemma4(cfg: dict | None) -> bool:
    """A run config for the Gemma 4 native engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("arch") or "") == ARCH:
        return True
    exe = cfg.get("exe")
    return exe == "component:strata-gemma4" or _exe_base(exe).startswith("strata-gemma4")


def end_ids(tokenizer=None) -> set[int]:
    """The ids that end a Gemma reply: <eos> (1) and <turn|> (106)."""
    return set(END_IDS)


def default_model_name(cfg: dict | None) -> str:
    """The API's model name: the config's, else the Gemma family name."""
    return (cfg or {}).get("model_name") or MODEL_NAME


class Gemma4Tokenizer:
    """The model's own tokenizer.json behind Service's tokenizer methods."""

    gemma4_family = True

    def __init__(self, tok_dir: str | Path):
        from tokenizers import Tokenizer as _HFTokenizer

        path = Path(tok_dir) / "tokenizer.json"
        try:
            self._tok = _HFTokenizer.from_file(str(path))
        except Exception as e:  # noqa: BLE001 - a missing/corrupt file stops the start with its reason
            raise ValueError(f"the Gemma tokenizer is missing or unreadable ({path}): {e}") from None
        specials: dict[str, int] = {}
        try:
            for i, a in self._tok.get_added_tokens_decoder().items():
                if getattr(a, "special", False):
                    specials[str(a.content)] = int(i)
        except Exception:  # noqa: BLE001 - fall back to the fixed ids below
            specials = {}
        specials.setdefault("<pad>", PAD_ID)
        specials.setdefault("<eos>", EOS_ID)
        specials.setdefault("<bos>", BOS_ID)
        self._special_ids = dict(specials)
        self._special_set = set(specials.values())
        # Longest first, as the encoder matches them: a literal inside a
        # longer marker must not win before it.
        self._controls = sorted(specials, key=len, reverse=True)

    @property
    def special_ids(self) -> dict[str, int]:
        return {"bos": self._special_ids.get("<bos>", BOS_ID),
                "eos": self._special_ids.get("<eos>", EOS_ID),
                "pad": self._special_ids.get("<pad>", PAD_ID)}

    @property
    def control_tokens(self) -> list[str]:
        return list(self._controls)

    @property
    def max_special_len(self) -> int:
        return max((len(c) for c in self._controls), default=0)

    def _encode_broken(self, piece: str) -> list[int]:
        """Ordinary ids for text that the library reads as a control token:
        split the spelling until no control id remains (Service's plain-span
        rule: a user-written marker is text, never the template's marker)."""
        if len(piece) <= 1:
            # A single character never spells a (multi-character) control
            # token; encode it directly.
            return list(self._tok.encode(piece, add_special_tokens=False).ids)
        mid = len(piece) // 2
        return self._encode_ordinary(piece[:mid]) + self._encode_ordinary(piece[mid:])

    def _encode_ordinary(self, text: str) -> list[int]:
        """Ids for `text` with no control id in them."""
        if not text:
            return []
        enc = self._tok.encode(text, add_special_tokens=False)
        if not any(i in self._special_set for i in enc.ids):
            return list(enc.ids)
        out: list[int] = []
        for tok_id, (s, e) in zip(enc.ids, enc.offsets):
            if tok_id in self._special_set:
                out.extend(self._encode_broken(text[s:e]))
            else:
                out.append(tok_id)
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Token ids for `text`.  With `parse_special`, the control markers
        are special ids, except inside `plain` (char spans) where they stay
        ordinary text."""
        if not parse_special or not self._controls:
            return self._encode_ordinary(text)
        spans = sorted((a, b) for a, b in (plain or ()) if b > a)
        out: list[int] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                out.extend(self._encode_ordinary("".join(buf)))
                buf.clear()

        def in_plain(i: int, n: int) -> bool:
            return any(a <= i and i + n <= b for a, b in spans)

        i, n = 0, len(text)
        while i < n:
            if in_plain(i, 1):
                buf.append(text[i])
                i += 1
                continue
            hit = None
            for c in self._controls:
                if text.startswith(c, i) and not in_plain(i, len(c)):
                    hit = c
                    break
            if hit is None:
                buf.append(text[i])
                i += 1
            else:
                flush()
                out.append(self._special_ids[hit])
                i += len(hit)
        flush()
        return out

    def token_bytes(self, i: int) -> bytes:
        """The token's bytes, for the incremental UTF-8 decoder."""
        s = self._tok.id_to_token(int(i))
        if not s:
            return b""
        m = _BYTE_RE.fullmatch(s)
        if m:
            return bytes([int(m.group(1), 16)])
        return s.replace("▁", " ").encode("utf-8", "replace")

    def decode(self, ids, errors: str = "replace") -> str:
        """The ids back to text (control markers as their text)."""
        try:
            text = self._tok.decode([int(i) for i in ids], skip_special_tokens=False)
        except Exception:  # noqa: BLE001 - an id outside the vocabulary decodes as nothing
            kept = self._tok.get_vocab_size()
            text = self._tok.decode([int(i) for i in ids if 0 <= int(i) < kept],
                                    skip_special_tokens=False)
        return text.replace("▁", " ")


def check_config(cfg: dict | None) -> str | None:
    """A startup refusal for a Gemma 4 config that asks for what the single-session
    text engine cannot do (multi-slot batch, MTP/drafting, thinking budgets or
    levels, a vision section): the reason, or None when the config runs as-is."""
    if not isinstance(cfg, dict):
        return None
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    for flag in ("--batch", "--slots", "--parallel"):
        if flag in args:
            try:
                n = int(args[args.index(flag) + 1])
            except (ValueError, IndexError):
                n = 2
            if n > 1:
                return (f"gemma4: {flag} {n} asks for batch slots, but the Gemma engine "
                        "runs one request at a time; run without it")
    parallel = cfg.get("parallel")
    if isinstance(parallel, int) and not isinstance(parallel, bool) and parallel > 1:
        return ("gemma4: \"parallel\" asks for batch slots, but the Gemma engine runs "
                "one request at a time; run without it")
    if "--mtp" in args or "--draft" in args:
        return "gemma4: this engine has no MTP or drafter; run without --mtp/--draft"
    drafting = cfg.get("drafting")
    if drafting is not None and str(drafting).strip().lower() not in ("off", "none", "auto"):
        return (f"gemma4: this engine has no drafter; \"drafting\": {drafting!r} "
                "is not supported (off only)")
    if isinstance(cfg.get("vision"), dict):
        return "gemma4: this engine does not read images; run without the \"vision\" section"
    if cfg.get("reasoning_budget_tokens") not in (None, 0):
        return "gemma4: this text profile does not think; run without \"reasoning_budget_tokens\""
    effort = cfg.get("reasoning_effort")
    if effort is not None and str(effort).strip().lower() not in ("none",):
        return (f"gemma4: this text profile does not think; \"reasoning_effort\": {effort!r} "
                "is not supported (none only)")
    if cfg.get("layer_split") not in (None, "", "off"):
        return "gemma4: this engine does not split layers across GPUs; run without \"layer_split\""
    return None
