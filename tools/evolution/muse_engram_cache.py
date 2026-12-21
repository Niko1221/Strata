"""Build a bounded read-only DSV4.1-1214 Engram feature cache for Muse proposals.

A key is the exact pair of committed Muse token IDs. Decode only those two
tokens, then run the pack's actual DeepSeek3 BPE and DSE1 compressed-ID map.
The address is causal even when the BPEs split a word differently. Incomplete
UTF-8 and control-token boundaries abstain. This local two-token context is
not equivalent to the entire DeepSeek prompt.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from muse_julietta_draft import VOCAB, split_corpus
from muse_weight_io import model_io

ROOT = Path(__file__).resolve().parents[2]
LAYERS = (1, 14)
ROWS = (384006168, 384016682)
OFFSETS = (192, 104449677888)
Q8_BYTES = 272
HEADS = 24
DIM = 256


def require(value, why):
    if not value:
        raise ValueError(why)


def small_digest(path):
    require(0 < path.stat().st_size < 32 << 20, f"unexpected metadata size {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_tokenizer(path):
    from strata_tokenizer import Tokenizer

    cfg = json.loads((path / "tokenizer.json").read_bytes())
    vocab = json.loads((path / "vocab.json").read_bytes())
    kinds = json.loads((path / "token_type.json").read_bytes())
    require(cfg["pre"] == "deepseek3" and len(vocab) == len(kinds) == 129280
            and sorted(vocab.values()) == list(range(129280)), "wrong source vocabulary")
    tokens = [None] * len(vocab)
    for name, idx in vocab.items():
        tokens[idx] = name
    return Tokenizer(tokens, (path / "merges.txt").read_text(encoding="utf8").split("\n"),
                     kinds, cfg["pre"], cfg["special_ids"])


def address(pair, muse, ds, spec):
    if len(pair) != 2 or any(not 0 <= j < VOCAB for j in pair):
        raise ValueError("invalid Muse suffix")
    if any(muse.token_types and muse.token_types[j] in (3, 4) for j in pair):
        return None
    try:
        text = muse.decode(pair, errors="strict")
    except UnicodeDecodeError:
        return None
    token_ids = ds.encode(text, parse_special=False)
    if not token_ids or ds.decode(token_ids, errors="strict") != text:
        return None
    if any(ds.token_types and ds.token_types[j] in (3, 4) for j in token_ids):
        return None
    compressed = spec.compress_tokens(token_ids[-spec.ngram:])
    return np.stack([spec.hash_rows(compressed, i)[-1] for i in range(len(LAYERS))])


def counts(documents):
    # The final pair has no next-token label. Never cross a document boundary.
    return Counter(key for ids in documents for key in zip(ids[:-2], ids[1:-1]))


def keys(train, holdout, limit, unseen):
    # Neither validation labels nor validation frequency can change the train
    # keys. Sample never-observed keys for a separate transfer diagnostic.
    observed = counts(train)
    ranked = sorted(observed, key=lambda k: (-observed[k], k))[:limit]
    novel = sorted(counts(holdout).keys() - observed.keys())
    rng = np.random.default_rng(31214)
    rng.shuffle(novel)
    return ranked, novel[:unseen]


def verify_source(pack, shard, spec):
    require((spec.vocab, spec.nl, spec.ngram, spec.heads, spec.hd) == (129280, 2, 4, 8, DIM),
            "not a DeepSeek V4.1 Flash 1214 DSE1 map")
    require(spec.token_map.min() >= 0 and spec.token_map.max() == 99091 and (spec.primes > 0).all(),
            "invalid compressed addresses")
    manifest = (pack / "tensors.txt").read_text(encoding="utf8").splitlines()
    for i, layer in enumerate(LAYERS):
        name = f"layers.{layer}.engram.embed.weight"
        lines = [line.split() for line in manifest if line.startswith("t " + name + " ")]
        require(lines == [["t", name, "Q8_0", "2", str(OFFSETS[i]), str(ROWS[i] * Q8_BYTES),
                           str(ROWS[i]), str(DIM)]], f"unsupported layout at {name}")
    require(shard.stat().st_size == OFFSETS[-1] + ROWS[-1] * Q8_BYTES, "source shard length mismatch")
    with shard.open("rb", buffering=0) as f:
        require(f.read(8) == b"GGUF\x03\0\0\0", "not GGUF v3")


def gather(reader, locations, report_every=8192):
    """Read only sorted, unique rows. No memory map of the 194 GiB file."""
    require(locations.ndim == 3 and locations.shape[1:] == (2, HEADS), "bad location shape")
    blocks = np.empty((*locations.shape, DIM), dtype=np.float16)
    total = 0
    for i, layer in enumerate(LAYERS):
        row_ids, inverse = np.unique(locations[:, i].reshape(-1), return_inverse=True)
        require(len(row_ids) and row_ids.min() >= 0 and row_ids.max() < ROWS[i], "outside source table")
        values = np.empty((len(row_ids), DIM), dtype=np.float16)
        for j, rid in enumerate(row_ids):
            row = reader._read_q8_row(layer, int(rid))
            if not np.isfinite(row).all() or np.max(np.abs(row)) > 65504:
                raise ValueError(f"non-finite or unrepresentable row at {layer}/{rid}")
            values[j] = row
            if report_every and (j + 1) % report_every == 0:
                print("layer", layer, "read", j + 1, "of", len(row_ids), flush=True)
        require(np.any(values), "all source rows missing")
        blocks[:, i] = values[inverse].reshape(len(locations), HEADS, DIM)
        total += len(row_ids)
    return blocks, total


def extract(args):
    # Only actual metadata extraction requires tokenizer/DSV imports.
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    sys.path.insert(0, str(ROOT / "tools" / "ds4_to_qwen4_engram"))
    from ds4_engram_hash import Ds4EngramSpec, Ds4Q8EngramReader
    from strata_tokenizer import Tokenizer

    require(1 <= args.limit <= 16384 and 0 <= args.unseen <= 4096, "invalid feature budget")
    require(not args.output.exists(), "choose a new cache path")
    started = time.monotonic()
    train, holdout = split_corpus(args.corpus)
    groups = keys(train, holdout, args.limit, args.unseen)
    inputs = [args.pack / "engram.bin", args.pack / "tensors.txt"] + [
        args.pack / "tokenizer" / f for f in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json")]
    with model_io():
        ds = pack_tokenizer(args.pack / "tokenizer")
        spec = Ds4EngramSpec.from_engram_bin(args.pack / "engram.bin")
        verify_source(args.pack, args.shard, spec)
        before = args.shard.stat()
        ds_metadata = {path.name: small_digest(path) for path in inputs}
        muse = Tokenizer.from_gguf(args.muse)
        require(len(muse.tokens) == VOCAB, "not Muse")
        accepted, locations, lengths = [], [], []
        for group in groups:
            n = len(accepted)
            for pair in group:
                rows = address(pair, muse, ds, spec)
                if rows is not None:
                    accepted.append(pair)
                    locations.append(rows)
            lengths.append(len(accepted) - n)
        require(lengths[0] > 0, "no usable suffixes")
        loc = np.asarray(locations, dtype="<i8")
        print("keys train/novel", lengths, "rows requested", loc.size, flush=True)
        with Ds4Q8EngramReader(args.shard, cache_rows=0) as reader:
            blocks, total = gather(reader, loc)
        after = args.shard.stat()
        require((before.st_ino, before.st_size, before.st_mtime_ns)
                == (after.st_ino, after.st_size, after.st_mtime_ns), "shard changed")
    proof = dict(source_metadata=ds_metadata, source_bytes=before.st_size, source_mtime=before.st_mtime_ns,
                 source_sha256_checked=False, rows_read=total, payload_bytes=total * Q8_BYTES, layers=LAYERS,
                 address_sha256=hashlib.sha256(loc.tobytes()).hexdigest(),
                 feature_sha256=hashlib.sha256(memoryview(blocks).cast("B")).hexdigest(),
                 corpus_sha256=small_digest(args.corpus), accepted=lengths, skipped=sum(map(len, groups))-sum(lengths),
                 elapsed_s=round(time.monotonic()-started, 3))
    with args.output.open("xb") as stream:
        np.savez(stream, keys=np.asarray(accepted, dtype="<i4"), features=blocks, metadata=json.dumps(proof))
    print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "muse", "pack", "shard", "output"):
        ap.add_argument(field, type=Path)
    ap.add_argument("--limit", type=int, default=3072)
    ap.add_argument("--unseen", type=int, default=768)
    extract(ap.parse_args())
