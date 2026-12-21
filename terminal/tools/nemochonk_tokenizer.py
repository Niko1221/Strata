"""tools/nemochonk_tokenizer.py - the tokenizer and the chat template of NemoChonk-Nano-95B-A7B (Mistral Tekken v15, 262,144 ids), in the form serve reads.

The pack's `tokenizer/` folder (strata_control/nemochonk_family.py TOKENIZER_FILES) carries the model's own `tekken.json`, a Hugging Face `tokenizer.json` made from it (byte-level BPE, 260,888
merges, 1000 added control tokens, ONE Split in front of the GPT-2 byte mapping) and the model's `chat_template.jinja`.  As for Ling and Hy4 the PYTHON side owns text <-> ids: the engine's `--serve`
line protocol takes token ids and gives token ids (serve/nemochonk_kind.py).  `convert()` checks that the file says what this module knows (the Tekken v15 split, plain byte-level BPE) and refuses
anything else, then writes the directory serve reads: vocab.json, merges.txt, token_type.json, tokenizer.json (the Strata config: pre, special ids), chat_template.jinja.  NEVER into the pack's own
tokenizer/ folder: its tokenizer.json is the Hugging Face file (`convert` refuses to overwrite one).

Token types (the GGUF convention strata_tokenizer reads): every added token of the file is `special`, so all 1000 ids below 1000 are 3 (CONTROL): matched in text only when the caller asks
(`parse_special=True`, which only the rendered chat template gets: a `[INST]` or `[TOOL_CALLS]` typed into a message is marked as plain text first, frontend.mark_think_literals).

Ids (from the model's tekken.json; the integration pack's text puts [THINK] at 32/33, the file does not): <s> 1, </s> 2, [INST] 3, [/INST] 4, [AVAILABLE_TOOLS] 5, [/AVAILABLE_TOOLS] 6,
[TOOL_RESULTS] 7, [/TOOL_RESULTS] 8, [TOOL_CALLS] 9, [IMG] 10, <pad> 11, [SYSTEM_PROMPT] 17, [/SYSTEM_PROMPT] 18, [ARGS] 32, [CALL_ID] 33, [THINK] 34, [/THINK] 35, [MODEL_SETTINGS] 36,
[/MODEL_SETTINGS] 37.

The chat template (checked against mistral_common 1.13's v15 rendering, serve/test_nemochonk_render.py):
  `<s>` `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]` `[AVAILABLE_TOOLS]<tools json>[/AVAILABLE_TOOLS]` `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` then the turns:
  `[INST]..[/INST]`, an assistant turn `[THINK]reasoning[/THINK]text[TOOL_CALLS]NAME[ARGS]{json}</s>`, a tool turn `[TOOL_RESULTS]..[/TOOL_RESULTS]`.  `reasoning_effort` is low / high / max (default high;
  None leaves the block out).  There is no generation-prompt marker: the reply starts right after the last `[/INST]` or `[/TOOL_RESULTS]`.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import re
from pathlib import Path

PRE = "nemochonk"
_PLACEHOLDER = re.compile(r"<SPECIAL_\d+>")
EOS_ID, BOS_ID, PAD_ID = 2, 1, 11
SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))


class NotNemochonkTokenizer(ValueError):
    """The file's tokenizer is not the byte-level BPE with the one Tekken v15 Split this module knows."""


def _check_pre(tok: dict) -> None:
    from strata_tokenizer import NEMOCHONK_PATTERN
    pre = tok.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not parts or len(parts) != 2:
        raise NotNemochonkTokenizer("the pre-tokenizer is not one split and the byte mapping")
    split = parts[0]
    if split.get("type") != "Split" or (split.get("pattern") or {}).get("Regex") != NEMOCHONK_PATTERN or split.get("behavior") != "Isolated" or split.get("invert"):
        raise NotNemochonkTokenizer("the split of the pre-tokenizer is not the Tekken v15 rule this Strata knows")
    if parts[1].get("type") != "ByteLevel" or parts[1].get("add_prefix_space") or parts[1].get("use_regex"):
        raise NotNemochonkTokenizer("the byte mapping is not the plain GPT-2 one")
    model = tok.get("model") or {}
    if model.get("type") != "BPE" or model.get("byte_fallback") or model.get("ignore_merges"):
        raise NotNemochonkTokenizer("the model is not plain byte-level BPE")
    if tok.get("normalizer"):
        raise NotNemochonkTokenizer("the file names a text normalizer; this tokenizer has none")


def _parse(tokenizer_json) -> dict:
    return json.loads(tokenizer_json) if isinstance(tokenizer_json, (str, bytes)) else tokenizer_json


def _tables(tok: dict):
    """(tokens, merges, token types) of a Hugging Face tokenizer dict, in the form strata_tokenizer.Tokenizer takes."""
    base = tok["model"]["vocab"]
    added = tok.get("added_tokens") or []
    size = max(max(base.values()) if base else -1, max((a["id"] for a in added), default=-1)) + 1
    tokens = [None] * size
    types = [1] * size
    for t, i in base.items():
        tokens[i] = t
    for a in added:
        if tokens[a["id"]] is not None and tokens[a["id"]] != a["content"]:
            raise NotNemochonkTokenizer(f"token id {a['id']} is both {tokens[a['id']]!r} and the added {a['content']!r}")
        tokens[a["id"]] = a["content"]
        # the unused slots (`<SPECIAL_20>` ...) are never written by the template or the model: plain text, so a message that spells one stays text without a mark per slot
        types[a["id"]] = 1 if _PLACEHOLDER.fullmatch(a["content"]) else 3 if a.get("special") else 4
    if any(t is None for t in tokens):
        raise NotNemochonkTokenizer("the vocabulary has holes")
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    return tokens, merges, types


def load_hf(path):
    """The strata_tokenizer.Tokenizer of the pack's own tokenizer/tokenizer.json (checked: the Tekken v15 split, plain byte-level BPE)."""
    import strata_tokenizer as ST
    tok = json.loads(Path(path).read_text(encoding="utf-8"))
    _check_pre(tok)
    tokens, merges, types = _tables(tok)
    return ST.Tokenizer(tokens, merges, types, PRE, {"bos": BOS_ID, "eos": EOS_ID, "pad": PAD_ID})


def _refuse_hf_overwrite(out: Path) -> None:
    existing = out / "tokenizer.json"
    if existing.is_file():                          # never turn the pack's own Hugging Face tokenizer.json into the Strata config
        try:
            if "model" in json.loads(existing.read_text(encoding="utf-8")):
                raise NotNemochonkTokenizer(f"{out} holds a Hugging Face tokenizer.json: write the directory serve reads somewhere else")
        except ValueError as e:
            if isinstance(e, NotNemochonkTokenizer):
                raise


def _write_dir(out: Path, tokens: list, merges: list, types: list, chat_template: str, source: str, bos, eos, pad) -> dict:
    """The directory serve reads: vocab.json, merges.txt (one `a b` per line, NO blank line: the reader skips a blank one, but a writer never leaves one), token_type.json, tokenizer.json (the
    Strata config), chat_template.jinja."""
    merges = [m for m in merges if m]
    special = {k: int(v) for k, v in (("bos", bos), ("eos", eos), ("pad", pad)) if v is not None}
    cfg = {"model": "gpt2", "pre": PRE, "vocab_size": len(tokens), "n_merges": len(merges), "special_ids": special, "add_bos_token": False, "source": source}
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "chat_template.jinja").write_text(chat_template, encoding="utf-8", newline="\n")
    return cfg


def convert(tokenizer_json, chat_template: str, out_dir, *, bos: int | None = BOS_ID, eos: int | None = EOS_ID, pad: int | None = PAD_ID) -> dict:
    """Write the tokenizer directory from the Hugging Face tokenizer JSON (text or dict) and the chat template; returns the tokenizer.json config written."""
    tok = _parse(tokenizer_json)
    _check_pre(tok)
    out = Path(out_dir)
    _refuse_hf_overwrite(out)
    tokens, merges, types = _tables(tok)
    return _write_dir(out, tokens, merges, types, chat_template, "NemoChonk-Nano-95B-A7B tokenizer/tokenizer.json + chat_template.jinja", bos, eos, pad)


def tekken_tables(tekken) -> tuple[list, list, list]:
    """(tokens, merges, token types) of Mistral's own `tekken.json` (a path, text or dict), in the form strata_tokenizer.Tokenizer takes.  Our own derivation, no library:

    * ids: the first `default_num_special_tokens` (1000) ids are the control tokens (their names from `special_tokens`, `<SPECIAL_n>` for a slot with none), a vocabulary token of rank r is id
      1000 + r; its text is its bytes through the GPT-2 byte-to-unicode map (what the byte-level BPE of strata_tokenizer reads);
    * merges (tiktoken's ranks -> BPE merges): for every token of two bytes or more, the two pieces its bytes fall into when only the tokens of LOWER rank are merged (lowest rank first); the
      merge list is in the rank order of the tokens they make, which is the order BPE applies them.  Checked against the pack's own tokenizer.json and against mistral_common's encodings:
      serve/test_nemochonk_tekken.py."""
    from strata_tokenizer import BYTE_TO_UNICODE, NEMOCHONK_PATTERN
    d = tekken
    if isinstance(d, (str, Path)):
        text = Path(d).read_text(encoding="utf-8") if (isinstance(d, Path) or not str(d).lstrip().startswith("{")) else str(d)
        d = json.loads(text)
    cfg = d.get("config") or {}
    if cfg.get("pattern") != NEMOCHONK_PATTERN:
        raise NotNemochonkTokenizer("the tekken.json's split pattern is not the Tekken v15 rule this Strata knows")
    n_special = int(cfg.get("default_num_special_tokens", 1000))
    import base64
    vocab = sorted(d["vocab"], key=lambda v: v["rank"])
    if [v["rank"] for v in vocab] != list(range(len(vocab))):
        raise NotNemochonkTokenizer("the vocabulary ranks are not 0..n-1 in a row")
    raw = [base64.b64decode(v["token_bytes"]) for v in vocab]
    rank_of = {b: r for r, b in enumerate(raw)}
    if len(rank_of) != len(raw):
        raise NotNemochonkTokenizer("the vocabulary has two tokens with the same bytes")
    if not all(bytes([b]) in rank_of for b in range(256)):
        raise NotNemochonkTokenizer("the vocabulary lacks a single-byte token")
    names = {int(sp["rank"]): str(sp["token_str"]) for sp in d.get("special_tokens") or []}
    tokens = [names.get(i) or ("<unk>" if i == 0 else f"<SPECIAL_{i}>") for i in range(n_special)]
    types = [1 if _PLACEHOLDER.fullmatch(t) else 3 for t in tokens]
    mapped = ["".join(BYTE_TO_UNICODE[x] for x in b) for b in raw]
    tokens += mapped
    types += [1] * len(raw)
    merges = []
    for r, b in enumerate(raw):
        if len(b) < 2:
            continue
        # the two parts BPE has when it reaches this token: its bytes merged by the tokens of LOWER rank only (lowest rank first, leftmost on a tie) end in exactly two pieces
        parts = [bytes([x]) for x in b]
        while len(parts) > 2:
            best, best_rank = -1, r
            for i in range(len(parts) - 1):
                k = rank_of.get(parts[i] + parts[i + 1])
                if k is not None and k < best_rank:
                    best, best_rank = i, k
            if best < 0:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        if len(parts) != 2 or parts[0] not in rank_of or parts[1] not in rank_of:
            raise NotNemochonkTokenizer(f"token {r} cannot be made by merging two vocabulary tokens of a lower rank")
        merges.append(f"{mapped[rank_of[parts[0]]]} {mapped[rank_of[parts[1]]]}")
    return tokens, merges, types


def convert_tekken(tekken, out_dir, chat_template: str | None = None, *, bos: int | None = BOS_ID, eos: int | None = EOS_ID, pad: int | None = PAD_ID) -> dict:
    """The directory serve reads, from Mistral's native `tekken.json` alone (the original model folder: params.json + tekken.json, no tokenizer.json).  `chat_template`: the text of the model's
    template; None = the pack's own, bundled with Strata (data/nemochonk-chat_template.jinja)."""
    tokens, merges, types = tekken_tables(tekken)
    if chat_template is None:
        chat_template = bundled_template()
    out = Path(out_dir)
    _refuse_hf_overwrite(out)
    return _write_dir(out, tokens, merges, types, chat_template, "NemoChonk-Nano-95B-A7B tekken.json (merges derived from its ranks) + the pack's chat_template.jinja", bos, eos, pad)


def bundled_template() -> str:
    """The pack's chat template as Strata ships it (sha256 e4e23e1b..., the one nemochonk_dialect.pinned_template knows)."""
    return (Path(__file__).resolve().parents[1] / "data" / "nemochonk-chat_template.jinja").read_text(encoding="utf-8")


def convert_files(hf_json_path, template_path, out_dir, *, bos: int | None = BOS_ID, eos: int | None = EOS_ID, pad: int | None = PAD_ID) -> dict:
    """The pack's tokenizer/tokenizer.json + tokenizer/chat_template.jinja -> the directory serve reads."""
    return convert(Path(hf_json_path).read_text(encoding="utf-8"), Path(template_path).read_text(encoding="utf-8"), out_dir, bos=bos, eos=eos, pad=pad)


def convert_manifest(manifest: dict, out_dir) -> dict:
    """A manifest dict with `tokenizer_json` and `chat_template` (the form Ling / Hy4 keep in Section 0): used only when a pack carries them there."""
    return convert(manifest["tokenizer_json"], manifest["chat_template"], out_dir)


def read_manifest(path) -> dict:
    """The packs of this family do not keep the tokenizer in Section 0: they ship tokenizer/ next to the file (nemochonk_family.TOKENIZER_NEEDED).  Raises, so serve moves on to the folder."""
    raise ValueError("a NemoChonk pack carries no tokenizer in its manifest: use the tokenizer/ folder next to it")


class ChatCodec:
    """The model's chat template and tokenizer (strata_tokenizer's own BPE: no `tokenizers` package needed)."""

    def __init__(self, chat_template: str, tokenizer=None):
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = chat_template
        self._tpl = env.from_string(chat_template)
        self._tok = tokenizer

    @classmethod
    def from_dir(cls, directory, *, with_tokenizer: bool = True) -> "ChatCodec":
        """A pack's tokenizer/ folder (tokenizer.json is the Hugging Face file, chat_template.jinja) or a directory `convert` wrote (vocab.json ...)."""
        d = Path(directory)
        tpl = (d / "chat_template.jinja").read_text(encoding="utf-8")
        tok = None
        if with_tokenizer:
            import strata_tokenizer as ST
            if (d / "vocab.json").is_file():
                tok = load_dir(d)
            elif (d / "tokenizer.json").is_file():
                tok = load_hf(d / "tokenizer.json")
        return cls(tpl, tok)

    def render(self, messages: list[dict], tools: list[dict] | None = None, *, reasoning_effort="high", add_generation_prompt: bool = True, **kwargs) -> str:
        """The prompt text.  `reasoning_effort`: "low" / "high" / "max" (a client word is mapped by nemochonk_family.reasoning_level); None leaves the settings block out."""
        from strata_control import nemochonk_family as fam
        eff = fam.reasoning_level(reasoning_effort) if reasoning_effort is not None else None
        return self._tpl.render(messages=messages, tools=tools, reasoning_effort=eff, bos_token="<s>", eos_token="</s>", add_generation_prompt=add_generation_prompt, **kwargs)  # guardrails-allow PREVENT-003: reviewed match, not a defect (see PR review)
  # guardrails-allow PREVENT-003: reviewed pattern match, see PR
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        """Token ids of a rendered prompt: the template's control tokens are matched, <s> comes from the template."""
        return self._tok.encode(text, parse_special=parse_special)

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids))


def load_dir(directory):
    """The strata_tokenizer.Tokenizer of a directory `convert` wrote (what serve builds at start)."""
    import strata_tokenizer as ST
    d = Path(directory)
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in (d / "merges.txt").read_text(encoding="utf-8").split("\n") if m]       # (a blank line is no merge)
    types = json.loads((d / "token_type.json").read_text())
    cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, cfg.get("pre") or PRE, cfg.get("special_ids") or None, normalizer=cfg.get("normalizer"))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="the pack's tokenizer/ folder (tokenizer.json, chat_template.jinja)")
    ap.add_argument("--out", help="write the directory serve reads here (never the pack's own folder)")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--prompt", help="render and tokenise this user message")
    ap.add_argument("--system", help="system message for --prompt")
    a = ap.parse_args(argv)
    if a.out:
        print(json.dumps(convert_files(Path(a.dir) / "tokenizer.json", Path(a.dir) / "chat_template.jinja", a.out)))
    codec = ChatCodec.from_dir(a.dir)
    if a.prompt:
        msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
        text = codec.render(msgs, reasoning_effort=a.effort)
        print(json.dumps(text, ensure_ascii=False))
        print(",".join(str(i) for i in codec.encode(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
