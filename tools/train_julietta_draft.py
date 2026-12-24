"""Train a small next-token head with Julietta 0.2 and the Terminal GGUF tokenizer.

python tools/train_julietta_draft.py --gguf first.gguf --out draft.jtd --eval heldout.txt train.txt
The last class means abstain. The exported head only proposes IDs for verification.
"""
import argparse
from collections import Counter
from pathlib import Path
import struct
import sys

import julietta as jt
from julietta import nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
from gguf_reader import GGUFFile
from strata_tokenizer import Tokenizer


def examples(tokenizer, files):
    rows = []
    for path in files:
        ids = tokenizer.encode(path.read_text(encoding="utf-8"))
        if len(ids) >= 4:
            rows.append(np.lib.stride_tricks.sliding_window_view(np.asarray(ids, dtype=np.int64), 4))
    if not rows:
        raise ValueError("Need at least four consecutive tokens")
    return np.concatenate(rows)


def signature(path):
    # FNV-1a compatibility check on the entire first-shard header, including merges and specials.
    size = GGUFFile(path).data_start
    if not 24 <= size <= 64 << 20:
        raise ValueError("Unsupported GGUF header size")
    value = 14695981039346656037
    with path.open("rb") as stream:
        for byte in stream.read(size):
            value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=jt.device())
    parser.add_argument("train", nargs="+", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.eval.resolve() in {p.resolve() for p in args.train}:
        parser.error("Use positive epochs and separate validation data")
    tokenizer = Tokenizer.from_gguf(args.gguf)
    train = examples(tokenizer, args.train)
    valid = examples(tokenizer, [args.eval])
    vocab = len(tokenizer.tokens)
    ids = np.asarray([i for i, _ in Counter(train[:, 3]).most_common(1024)], dtype="<i4")
    classes = len(ids) + 1
    mapping = np.full(vocab, len(ids), dtype=np.int64)
    mapping[ids] = np.arange(len(ids))
    train = mapping[train]
    jt.manual_seed(141)
    rng = np.random.default_rng(141)
    embedding = nn.Embedding(classes, 16).to(args.device)
    hidden = nn.Linear(48, 32).to(args.device)
    head = nn.Linear(32, classes).to(args.device)
    params = embedding.parameters() + hidden.parameters() + head.parameters()
    optimizer = jt.AdamW(params, lr=0.004)

    def tensor(x):
        return jt.tensor(np.ascontiguousarray(x), dtype="int64", device=args.device)

    for epoch in range(args.epochs):
        rng.shuffle(train)
        for start in range(0, len(train), 256):
            batch = train[start:start + 256]
            optimizer.zero_grad()
            features = embedding(tensor(batch[:, :3])).reshape([len(batch), 48])
            loss = jt.cross_entropy(head(jt.relu(hidden(features))), tensor(batch[:, 3]))
            loss.backward()
            optimizer.step()
        print("epoch", epoch + 1, "last_batch_loss", loss.item(), flush=True)

    weights = [np.asarray(p.numpy(), dtype="<f4") for p in
               (embedding.weight, hidden.weight, hidden.bias, head.weight, head.bias)]
    if not all(np.isfinite(w).all() for w in weights):
        raise ValueError("Non-finite weights")
    emb, w1, b1, w2, b2 = weights
    offered = correct = 0
    for start in range(0, len(valid), 512):
        batch = valid[start:start + 512]
        inputs = mapping[batch[:, :3]]
        features = emb[inputs].reshape(len(batch), 48)
        logits = np.maximum(features @ w1.T + b1, 0) @ w2.T + b2
        best = logits.argmax(axis=1)
        margin = np.diff(np.partition(logits, -2, axis=1)[:, -2:], axis=1).ravel()
        mask = (best < len(ids)) & (margin >= 2) & (inputs < len(ids)).all(axis=1)
        offered += mask.sum()
        correct += (ids[best[mask]] == batch[mask, 3]).sum()
    print("pre", tokenizer.pre, "vocab", vocab, "train", len(train), "heldout", len(valid),
          "offered", offered, "correct", correct, "precision", correct / max(1, offered))
    fingerprint = signature(args.gguf)
    with args.out.open("xb") as out:
        out.write(struct.pack("<4sIIQ", b"JTD1", vocab, len(ids), fingerprint))
        ids.tofile(out)
        for weight in weights:
            weight.tofile(out)


if __name__ == "__main__":
    main()
