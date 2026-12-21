"""Compare user-selected Muse GGUF tokenizers to the pinned 1.5 release, offline."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import sys

from muse_weight_io import model_io

ROOT = Path(__file__).resolve().parents[2]
ORACLE = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
TOKENIZER = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
TEMPLATE = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
SPECIAL = {"bos": 200000, "eos": 200001, "eot": 200008, "padding": 200018}
SAMPLES = (
    "日本語のトークン境界。明日は晴れ？\n　次の行。", "1+1は何ですか？", "O'Neill’s 1234567.０１２",
    "Pelican 🚲🐦\n", "令和八年 №42 \t0xAF", "👨‍👩‍👦 か\u3099 ガ 𠮷野家", "  ABC \r\n  \n\n",
    "class X:\n    def run(self):\n        return 42\n", "<svg viewBox=\"0 0 100 100\"/>",
    "prefix👾suffix\n끝", "  ", "Ärger e\u0301 عربي 中文测试 👩‍💻", "𝕏\0\r\n猫",
)


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compare(args):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer as Independent

    sys.path[:0] = [str(args.terminal / "tools"), str(args.terminal)]
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer, O200K_PATTERN
    from strata_cli.muse_chat import prompt_ids

    raw = (args.reference / "tokenizer.json").read_bytes()
    check(sha(raw) == TOKENIZER, "wrong tokenizer revision")
    config = json.loads(raw)
    model = config["model"]
    check(model.get("ignore_merges") is True and
          config["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == O200K_PATTERN,
          "Muse splitting or BPE behavior differs")
    expected_merges = [v if isinstance(v, str) else " ".join(v) for v in model["merges"]]
    special = {r["content"]: r["id"] for r in config["added_tokens"] if r["special"]}
    expected_vocab = dict(model["vocab"], **special)
    del raw, config, model
    oracle = Independent.from_file(str(args.reference / "tokenizer.json"))
    expected_template = (args.reference / "chat_template.jinja").read_bytes()
    check(sha(expected_template) == TEMPLATE, "wrong chat template")
    tmpl = ImmutableSandboxedEnvironment().from_string(
        re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", expected_template.decode()))
    history = [{"role": "user", "content": "日本語で1+1の答えを数字だけで。"},
               {"role": "assistant", "content": "2"},
               {"role": "user", "content": "では次は2+3をPythonで。🐦"}]
    docs = []
    if args.corpus:
        docs = [json.loads(line)["ids"] for line in args.corpus.read_text(encoding="utf8").splitlines()]
    report = {"oracle": ORACLE, "vocabulary": len(expected_vocab), "merges": len(expected_merges),
              "special": len(special), "docs": len(docs), "models": [], "samples": len(SAMPLES)}
    for path in args.models:
        with model_io():
            md = GGUFFile(path).metadata
            raw_pre = md["tokenizer.ggml.pre"]
            check(md["general.architecture"] == "muse-glimmer", "family")
            check(md["tokenizer.chat_template"].encode() == expected_template, "template bytes")
            check(md["tokenizer.ggml.merges"] == expected_merges, "merge order")
            check(md.get("tokenizer.ggml.add_eos_token", False) is False, "unexpected implicit EOS")
            check(md["tokenizer.ggml.add_bos_token"] is True, "unexpected BOS")
            eos = md.get("tokenizer.ggml.add_eos_token")
            del md
            tk = Tokenizer.from_gguf(path)
        check(tk.ids == expected_vocab and tk.special_tokens == special, "vocabulary or control mapping")
        check(tk.ignore_merges and all(tk.special_ids["tokenizer.ggml."+k+"_token_id"] == v
                                       for k, v in SPECIAL.items()), "control IDs")
        seq = hashlib.sha256()
        num = 0

        def match(text, ids=None, expected=None):
            nonlocal num
            ref = oracle.encode(text, add_special_tokens=False).ids
            got = tk.encode(text, parse_special=True) if ids is None else ids
            check(got == ref and (expected is None or expected == ref), f"ID mismatch at input {num}")
            check(tk.decode(got, errors="strict") == text, f"byte mismatch at input {num}")
            check(oracle.decode(got, skip_special_tokens=False) == text, f"reference round trip failed {num}")
            seq.update(json.dumps(got, separators=(",", ":")).encode("ascii") + b"\n")
            num += 1

        for example in SAMPLES:
            match(example)
        for n in (1, 3):
            messages = history[:n]
            text = tmpl.render(bos_token="<|begin_of_text|>", messages=messages, reasoning_effort="low",
                               add_generation_prompt=True) + " to=user<|message|>"
            ids = prompt_ids(tk, tmpl, messages, 32)
            match(text, ids)
            check(ids[0] == SPECIAL["bos"] and ids.count(ids[0]) == 1 and
                  ids[-1] == 200023 and ids[-1] not in (SPECIAL["eos"], SPECIAL["eot"]), "chat boundary")
        for ids in docs:
            match(tk.decode(ids, errors="strict"), expected=ids)
        row = dict(name=path.name, declared_pre=raw_pre, effective_pre=tk.pre, raw_add_eos=eos,
                   controls=SPECIAL, inputs=num, corpus_tokens=sum(map(len, docs)), ids_sha256=seq.hexdigest())
        print(json.dumps(row, ensure_ascii=False), flush=True)
        report["models"].append(row)
        tk = None
        gc.collect()
    check(len({row["ids_sha256"] for row in report["models"]}) == 1, "tokenizers differ")
    report["passed"] = True
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--terminal", type=Path, default=ROOT / "terminal")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    opt = ap.parse_args()
    result = compare(opt)
    with opt.output.open("x", encoding="utf8") as stream:
        print(json.dumps(result, indent=2, ensure_ascii=False), file=stream)
