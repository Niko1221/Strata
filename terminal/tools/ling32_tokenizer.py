"""tools/ling32_tokenizer.py - the tokenizer and the chat template of a Ling-3.2-Air `.strata` file (bailing_moe_v3).

Both live in Section 0 of the file (`tokenizer_json`: the Hugging Face tokenizer.json text, `chat_template`: the Jinja template, 8,582 B).
As for Hy4-Flash, the PYTHON side owns text <-> ids: the engine (`strata-ling32`) takes token ids (`--tokens ids.txt`) and returns ids, and
`strata-ling32 --export-tokenizer FILE.strata DIR` writes DIR/tokenizer.hf.json and DIR/chat_template.jinja so that this module needs no zstd.

What the template does (checked against the upstream modeling repo inclusionAI/Ling-3.2-air @ ff099487 and tests/data/ling32/chat_template.jinja):
  * thinking is OFF unless asked for: `enable_thinking` defaults to False HERE (the template itself defaults to true when the variable is
    undefined, so every render passes it).  Off: the system part ends with `detailed thinking off<|role_end|>` and the generation prompt is
    `<role>ASSISTANT</role>\\n<think></think>`; on: `detailed thinking on` and `<role>ASSISTANT</role>\\n<think>`.
  * tools are declared as `<tools>` JSON lines in the system turn; a call is `<tool_call>NAME\\n<arg_key>K</arg_key>\\n<arg_value>V</arg_value>\\n</tool_call>`
    (XML, not JSON), a tool result is `<role>OBSERVATION</role>\\n<tool_response>\\n...\\n</tool_response><|role_end|>`.
  * the model stops on <|role_end|> (156895) or <|endoftext|> (156892); sampling defaults temperature 0.6, top_p 0.95, top_k 20.

`ChatCodec.render()` uses the settings of Hugging Face's apply_chat_template (sandboxed environment, trim_blocks, lstrip_blocks, a tojson filter
that keeps non-ASCII), the same as serve/frontend.py's ChatTemplate, so serve and this module give the same string.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EOS_IDS = (156895, 156892)       # <|role_end|>, <|endoftext|>
PAD_ID = 156892
SAMPLING_DEFAULTS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0}
IMAGE_TOKEN_ID, VISION_START_ID, VISION_END_ID = 157157, 157158, 157159

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))


def read_manifest(path) -> dict:
    """Section 0 of a `.strata` v1.1 file as a dict (the manifest's first zstd frame; the trailing skippable alignment frame is ignored)."""
    from hy4_tokenizer import _section0     # the header-layout rule shared with the engine's reader
    with open(path, "rb") as f:
        frame = f.read(4096)
        if frame[:8] != b"STRATA\x00\x01":
            raise ValueError(f"{path} is not a .strata file (no STRATA\\x00\\x01 magic)")
        f.seek(0, 2)
        size = f.tell()
        off, length = _section0(frame, size)
        f.seek(off)
        raw = f.read(length)
    try:
        import zstandard
        text = zstandard.ZstdDecompressor().stream_reader(raw).read()    # first frame; the skippable padding frame carries no data
    except ImportError:
        try:
            from compression import zstd as _z                         # Python 3.14
            text = _z.decompress(raw)
        except ImportError:
            raise RuntimeError("this Python cannot read zstd: run `strata-ling32 --export-tokenizer FILE.strata DIR` and use ChatCodec.from_dir()") from None
    return json.loads(text.decode("utf-8"))


class ChatCodec:
    """The model's chat template and tokenizer (the `tokenizers` package is needed only for encode / decode)."""

    def __init__(self, chat_template: str, tokenizer_json: str | dict | None = None):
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
        self._tok = None
        if tokenizer_json:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_str(tokenizer_json if isinstance(tokenizer_json, str) else json.dumps(tokenizer_json))

    @classmethod
    def from_manifest(cls, manifest: dict) -> "ChatCodec":
        return cls(manifest["chat_template"], manifest.get("tokenizer_json") or None)

    @classmethod
    def from_dir(cls, directory) -> "ChatCodec":
        """The engine's export: DIR/chat_template.jinja and DIR/tokenizer.hf.json."""
        d = Path(directory)
        tj = d / "tokenizer.hf.json"
        return cls((d / "chat_template.jinja").read_text(encoding="utf-8"), tj.read_text(encoding="utf-8") if tj.exists() else None)

    def render(self, messages: list[dict], tools: list[dict] | None = None, *, enable_thinking: bool = False,
               add_generation_prompt: bool = True, **kwargs) -> str:
        """The prompt text.  Thinking is OFF by default (`--thinking on` / "enable_thinking": true turns it on)."""
        return self._tpl.render(messages=messages, tools=tools, enable_thinking=bool(enable_thinking),
                                add_generation_prompt=add_generation_prompt, **kwargs)

    def encode(self, text: str) -> list[int]:
        """Token ids of a rendered prompt: the special tokens in the text are matched, no BOS is added."""
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


def export_dir(manifest: dict, out_dir) -> None:
    """DIR/tokenizer.hf.json + DIR/chat_template.jinja + DIR/ling32_tokens.json (what `strata-ling32 --export-tokenizer` writes, minus the last)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.hf.json").write_text(manifest["tokenizer_json"], encoding="utf-8")
    (out / "chat_template.jinja").write_text(manifest["chat_template"], encoding="utf-8", newline="\n")
    tc = (manifest.get("config") or {}).get("text_config") or {}
    (out / "ling32_tokens.json").write_text(json.dumps({"eos": list(EOS_IDS), "pad": tc.get("pad_token_id", PAD_ID),
                                                        "sampling": SAMPLING_DEFAULTS}, indent=1), encoding="utf-8")


# ---- the directory serve reads (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja): the form tools/hy4_tokenizer.py writes for Hy4 ----

PRE = "ling32"              # tools/strata_tokenizer.py pre_tokenizer_kind(): the file's single Split (qwen2-like, possessive quantifiers) after the byte mapping
NORMALIZER = "nfc"          # the file's text normalizer (Unicode NFC), applied by strata_tokenizer.Tokenizer(normalizer="nfc") to the text between special tokens


class NotLing32Tokenizer(ValueError):
    """The file's tokenizer is not the byte-level BPE with the one Split and the NFC normalizer this module knows."""


def _check_pre(tok: dict) -> None:
    from strata_tokenizer import LING32_PATTERN
    pre = tok.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not parts or len(parts) != 2:
        raise NotLing32Tokenizer("the pre-tokenizer is not one split and the byte mapping")
    split = parts[0]
    if split.get("type") != "Split" or (split.get("pattern") or {}).get("Regex") != LING32_PATTERN or split.get("behavior") != "Isolated" or split.get("invert"):
        raise NotLing32Tokenizer("the split of the pre-tokenizer is not the rule this Strata knows")
    if parts[1].get("type") != "ByteLevel" or parts[1].get("add_prefix_space") or parts[1].get("use_regex"):
        raise NotLing32Tokenizer("the byte mapping is not the plain GPT-2 one")
    model = tok.get("model") or {}
    if model.get("type") != "BPE" or model.get("byte_fallback") or model.get("ignore_merges"):
        raise NotLing32Tokenizer("the model is not plain byte-level BPE")
    norm = tok.get("normalizer") or {}
    if norm.get("type") != "NFC":
        raise NotLing32Tokenizer("the text normalizer is not NFC")


def convert(tokenizer_json, chat_template: str, out_dir, *, bos: int | None = None, eos: int | None = None, pad: int | None = None) -> dict:
    """Write the tokenizer directory from the Hugging Face tokenizer JSON (text or dict) and the chat template; returns the tokenizer.json config written.
    Token types follow the GGUF convention strata_tokenizer reads: 3 (CONTROL) for the added tokens the file marks special (`<|role_end|>`, `<|endoftext|>`, `<role>`),
    4 (USER_DEFINED) for the added tokens it does not (`<think>`, `<tool_call>`, `<arg_key>`, ...: matched in text always), 1 for the rest."""
    tok = json.loads(tokenizer_json) if isinstance(tokenizer_json, (str, bytes)) else tokenizer_json
    _check_pre(tok)
    base = tok["model"]["vocab"]
    added = tok.get("added_tokens") or []
    size = max(max(base.values()) if base else -1, max((a["id"] for a in added), default=-1)) + 1
    tokens = [None] * size
    types = [1] * size
    for t, i in base.items():
        tokens[i] = t
    for a in added:
        if tokens[a["id"]] is not None and tokens[a["id"]] != a["content"]:
            raise NotLing32Tokenizer(f"token id {a['id']} is both {tokens[a['id']]!r} and the added {a['content']!r}")
        tokens[a["id"]] = a["content"]
        types[a["id"]] = 3 if a.get("special") else 4
    if any(t is None for t in tokens):
        raise NotLing32Tokenizer("the vocabulary has holes")
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    special = {k: int(v) for k, v in (("bos", bos), ("eos", eos), ("pad", pad)) if v is not None}
    cfg = {"model": "gpt2", "pre": PRE, "normalizer": NORMALIZER, "vocab_size": size, "n_merges": len(merges), "special_ids": special, "add_bos_token": False,
           "source": "Ling-3.2-Air .strata Section 0 (tokenizer_json, chat_template)"}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "chat_template.jinja").write_text(chat_template, encoding="utf-8", newline="\n")
    return cfg


def convert_manifest(manifest: dict, out_dir) -> dict:
    tc = (manifest.get("config") or {}).get("text_config") or {}
    return convert(manifest["tokenizer_json"], manifest["chat_template"], out_dir, bos=tc.get("bos_token_id"), eos=tc.get("eos_token_id", EOS_IDS[0]),
                   pad=tc.get("pad_token_id", PAD_ID))


def convert_files(hf_json_path, template_path, out_dir, *, bos: int | None = None, eos: int = EOS_IDS[0], pad: int = PAD_ID) -> dict:
    """The engine's export (tokenizer.hf.json, chat_template.jinja) -> the directory.  The ids default to the config's (eos 156895 <|role_end|>, pad 156892 <|endoftext|>)."""
    return convert(Path(hf_json_path).read_text(encoding="utf-8"), Path(template_path).read_text(encoding="utf-8"), out_dir, bos=bos, eos=eos, pad=pad)


def convert_gguf(gguf_path, out_dir) -> dict:
    """Extract a Ling-3.2 / WebBrain-LingLoop GGUF's embedded tokenizer (`bailingmoe` / `bailingmoe2` / `bailingmoe3`) and chat template directly into `out_dir`."""
    import strata_tokenizer as st
    from gguf_reader import GGUFFile

    gp = Path(gguf_path)
    tk = st.Tokenizer.from_gguf(gp)
    if st.pre_tokenizer_kind(tk.pre) != PRE:
        raise NotLing32Tokenizer(f"GGUF pre-tokenizer {tk.pre!r} is not a Ling-3.2 / BailingMoE-v3 tokenizer")
    md = GGUFFile(gp).metadata
    special: dict[str, int] = {}
    for key, short in (("tokenizer.ggml.bos_token_id", "bos"), ("tokenizer.ggml.eos_token_id", "eos"), ("tokenizer.ggml.padding_token_id", "pad")):
        if key in tk.special_ids:
            special[short] = int(tk.special_ids[key])
    special.setdefault("eos", EOS_IDS[0])
    special.setdefault("pad", PAD_ID)
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "normalizer": NORMALIZER if tk.nfc else None,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": special,
        "add_bos_token": False,
        "source": f"LingLoop GGUF ({gp.name})",
    }
    if cfg["normalizer"] is None:
        cfg.pop("normalizer")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(f"{a} {b}" for (a, b), _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tpl = md.get("tokenizer.chat_template")
    if isinstance(tpl, str) and tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strata", help="a Ling-3.2-Air .strata file (needs a zstd module)")
    ap.add_argument("--dir", help="the directory written by `strata-ling32 --export-tokenizer`")
    ap.add_argument("--out", help="write tokenizer.hf.json / chat_template.jinja here (with --strata)")
    ap.add_argument("--thinking", choices=("off", "on"), default="off")
    ap.add_argument("--prompt", help="render and tokenise this user message")
    ap.add_argument("--system", help="system message for --prompt")
    a = ap.parse_args(argv)
    if a.strata:
        man = read_manifest(a.strata)
        if a.out:
            export_dir(man, a.out)
        codec = ChatCodec.from_manifest(man)
    elif a.dir:
        codec = ChatCodec.from_dir(a.dir)
    else:
        ap.error("give --strata or --dir")
    if a.prompt:
        msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
        text = codec.render(msgs, enable_thinking=a.thinking == "on")
        print(json.dumps(text, ensure_ascii=False))
        if codec._tok is not None:
            print(",".join(str(i) for i in codec.encode(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
