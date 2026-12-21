"""Prepare public LeanSonic workload IDs offline. No subprocesses, model reads or inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re

REV = "3e10a53df53321b1e312b0a7997aa2d69f386b35"
ROOT = f"https://github.com/tjm8874/LeanSonic/blob/{REV}/"
RECIPE = "docs/MUSE_GLIMMER_16GB_RECIPE.ja.md"
CLI = "crates/leansonic-cli/src/main.rs"
TEMPLATE = "crates/leansonic-cli/src/serve_muse_glimmer.rs"
BLOBS = {
    RECIPE: "3b40123e4550abd7778e124e3a2946c4ccfc554e",
    TEMPLATE: "74a5e74a522eaccd8c5010ef38785c6122456cf3",
}
# Only C has an explicit generation length and repetition count in the recipe.
LONG = {
    "synth16": (16384, None, 3, [41], "131"),
    "synth32": (32768, None, None, [41, 39], "132-L133"),
    "synth64": (65536, 128, 1, [37], "134"),
}
SHORT = {"A": (56, None), "B": (69, 43)}
CONTROL = {"<|begin_of_text|>": 200000, "<|eot|>": 200008, "<|start|>": 200022, "<|message|>": 200023}
# ASCII subset of the pinned Muse pre-tokenizer. Limited to the two fixed examples.
PIECES = re.compile(
    r"[^A-Za-z0-9\r\n]?[A-Za-z]+(?:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[0-9]{1,3}| ?[^A-Za-z0-9\s]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.I | re.ASCII)


def synth(n):
    """CLI parse_bench_tokens. No BOS, chat wrapper, random seed or clipping."""
    return [(100 + 7 * i) % 50000 for i in range(n)]


def small(path, limit):
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"invalid metadata file or size: {path}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("invalid metadata size")
    return data


def source_lines(source, path):
    """Use the pinned text as data. Do not execute or distribute the upstream source."""
    data = small(source / path, 128 << 10).replace(b"\r\n", b"\n")
    git_id = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    if git_id != BLOBS[path]:
        raise ValueError(f"expected {path} at {REV}")
    return [""] + data.decode("utf-8").splitlines()


def quickstart_text(source, case):
    # Rust's backslash-newline removes leading whitespace on the next line.
    rs = source_lines(source, TEMPLATE)
    md = source_lines(source, RECIPE)
    row, _ = SHORT[case]
    user = json.loads(md[row].strip().removeprefix("-p "))
    recipients = re.sub(r"\\\n[ \t]*", "", "\n".join(rs[100:105]).strip())
    system = "\n\n".join([
        json.loads(rs[81].strip()), json.loads(rs[83].strip().removesuffix(".to_string(),")),
        json.loads(rs[95].strip().removesuffix(",")).format(8), json.loads(recipients),
    ])
    if not user.isascii() or not system.isascii() or any(t in user for t in ("<|", "<image>", "<video>")):
        raise ValueError("unsupported template input")
    return system, user


def ascii_bpe(path):
    """Read a separate, already available tokenizer JSON. Never access a GGUF."""
    if path.name != "tokenizer.json":
        raise ValueError("expected a local tokenizer.json")
    raw = small(path, 32 << 20)
    digest = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw)
    model = spec["model"]
    if model["type"] != "BPE" or br"\p{N}{1,3}" not in raw:
        raise ValueError("expected the Muse Llama-3 BPE metadata")
    vocab = model["vocab"]
    special = {s["content"]: s["id"] for s in spec.get("added_tokens", [])}
    if any(special.get(k, vocab.get(k)) != v for k, v in CONTROL.items()):
        raise ValueError("Muse control IDs do not match")
    ranks = {}
    for idx, merge in enumerate(model["merges"]):
        pair = tuple(merge.split(" ", 1) if isinstance(merge, str) else merge)
        if len(pair) != 2 or pair in ranks:
            raise ValueError("bad or duplicate BPE pair")
        ranks[pair] = idx

    def plain(text):
        parts = PIECES.findall(text)
        if not text.isascii() or "".join(parts) != text:
            raise ValueError("unsupported pre-tokenization")
        output = []
        for part in parts:
            # In the ASCII range GPT-2 byte symbols 0..32 are shifted by 256.
            symbols = [chr(256 + b) if b < 33 else chr(b) for b in part.encode("ascii")]
            while len(symbols) > 1:
                adjacent = zip(symbols, symbols[1:])
                best = min((x for x in adjacent if x in ranks), key=ranks.get, default=None)
                if best is None:
                    break
                i, merged = 0, []
                while i < len(symbols):
                    if i + 1 < len(symbols) and (symbols[i], symbols[i+1]) == best:
                        merged.append(symbols[i] + symbols[i+1])
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                symbols = merged
            output.extend(vocab[s] for s in symbols)
        if any(type(t) is not int or not 0 <= t < 200000 for t in output):
            raise ValueError("unexpected control in ordinary text")
        return output
    return plain, digest


def chat_ids(source, case, plain):
    """Pinned single-user template, default effort none. Caller can supply an independent encoder."""
    system, user = quickstart_text(source, case)
    ids = [200000]
    for role, value in (("system", system), ("user", user)):
        ids += [200022] + plain(role) + [200023] + plain(value) + [200008]
    ids += [200022] + plain("assistant")
    return ids, hashlib.sha256(user.encode("utf-8")).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=(*LONG, *SHORT))
    p.add_argument("output", type=Path, help="new local directory")
    p.add_argument("--gen", type=int, help="explicit local generation length for synth16/synth32")
    p.add_argument("--source", type=Path, help="local LeanSonic source directory, A/B only")
    p.add_argument("--tokenizer", type=Path, help="local Muse tokenizer.json, A/B only")
    opts = p.parse_args()
    if opts.output.exists():
        p.error("output must be a new directory")
    report = dict(case=opts.case, revision=REV, input_only=True, direct_speed_claim=False,
                  reference_model="Muse-Glimmer-1.5-30B-NVFP4", reference_spec="auto",
                  reference_assistant="DFlash-2", reference_sequences=1,
                  reference_gpu="RTX 5070 Ti 16 GB", hardware_match_verified=False)
    if opts.case in LONG:
        n, published_gen, repeats, resident, table = LONG[opts.case]
        if opts.source or opts.tokenizer:
            p.error("synth does not use a tokenizer or source checkout")
        if opts.gen is not None and (published_gen or opts.gen < 1):
            p.error("--gen is only for synth16/synth32 and must be positive")
        ids = synth(n)
        gen = published_gen or opts.gen
        report.update(kind="bench-synth", source=ROOT+CLI+"#L1478-L1498",
                      table=ROOT+RECIPE+"#L"+table, resident_layers_reported=resident,
                      recipe_gen=published_gen, recipe_repeat=repeats,
                      local_gen_override=opts.gen, period=50000,
                      prefix_repeated_tokens=max(0, n-50000),
                      lean_ctx_default=max(8192, n + gen + 64) if gen else None,
                      recipe_command=ROOT+RECIPE+"#L72-L82" if published_gen else None)
    else:
        if not opts.source or not opts.tokenizer or opts.gen is not None:
            p.error("A/B require --source and --tokenizer, without --gen")
        encode, digest = ascii_bpe(opts.tokenizer)
        ids, prompt_digest = chat_ids(opts.source, opts.case, encode)
        line, resident = SHORT[opts.case]
        gen = 256
        report.update(kind="quickstart-only", source=ROOT+RECIPE+f"#L{line}",
                      template=ROOT+TEMPLATE+"#L60-L158", effort="none", strength=8,
                      recipe_gen_limit=gen, recipe_repeat=None, lean_ctx_default=16384,
                      configured_resident_layers=resident, user_utf8_sha256=prompt_digest,
                      tokenizer_sha256=digest, table_prompt_verified=False, official_ids_verified=False)

    if not ids or any(type(t) is not int or not 0 <= t < 202048 for t in ids):
        p.error("invalid Muse token sequence")
    csv = ",".join(map(str, ids)).encode("ascii")
    report.update(prompt_tokens=len(ids), csv_sha256=hashlib.sha256(csv).hexdigest(),
                  csv_encoding="ASCII decimal, comma-separated, no trailing newline",
                  strata_max_new=gen, strata_min_ctx=len(ids)+gen if gen else None)
    opts.output.mkdir()
    with (opts.output / "prompt.ids").open("xb") as out:
        out.write(csv)
    if gen:
        # Exactly one request, independent of the number of timed repetitions.
        with (opts.output / "strata-one.input").open("xb") as out:
            out.write(f"GEN {gen} temperature=0 ".encode("ascii") + csv + b"\n")
    with (opts.output / "manifest.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
