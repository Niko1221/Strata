"""Score a held-out UTF-8 passage on the exact same next-token prefixes."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from muse_weight_io import _mutex, model_io
from muse_kl import compare

V = 202048


def quality(path, tokens, vocab=V, reference=None):
    if len(tokens) < 2 or any(type(t) is not int or not 0 <= t < vocab for t in tokens):
        raise ValueError("need an input ID and at least one valid target")
    n = len(tokens)-1

    def read(file):
        if file.stat().st_size != n*vocab*4:
            raise ValueError("incomplete causal trace")
        return np.memmap(file, mode="r", dtype="<f4", shape=(n, vocab))

    values = read(path)
    ref = read(reference) if reference else None
    scores, cosine, hits = [], [], 0
    for i, label in enumerate(tokens[1:]):
        row = values[i].astype(np.float64)
        if not np.isfinite(row).all():
            raise ValueError("non-finite logits")
        hits += int(label == row.argmax())
        if ref is not None:
            base = ref[i].astype(np.float64)
            if not np.isfinite(base).all():
                raise ValueError("non-finite baseline")
            denom = math.sqrt(float(row @ row) * float(base @ base))
            if not denom:
                raise ValueError("undefined cosine for a zero vector")
            cosine.append(1. if np.array_equal(row, base) else max(-1., min(1., float(row @ base) / denom)))
        row -= row.max()
        scores.append(math.log(np.exp(row).sum()) - float(row[label]))
    nll = math.fsum(scores)/n
    report = dict(rows=n, vocab=vocab, nll_nats=nll, perplexity=math.exp(nll), top1_hits=hits)
    if reference is not None:
        report["kl_reference_to_model"] = compare(reference, path, vocab)
        report["logit_cosine"] = dict(minimum=min(cosine), mean=math.fsum(cosine)/n)
    return report


def measure(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal" / "tools"))
    from strata_tokenizer import Tokenizer
    from muse_practical import QSA_SHA
    from muse_digest import digest
    if args.output.exists() or not 2 <= args.count <= 2048:
        raise ValueError("use fresh output and 2 to 2048 predictions")
    engine, model, index = [p.resolve(strict=True) for p in (args.engine, args.model, args.qsa)]
    if digest(index) != QSA_SHA:
        raise ValueError("unexpected QSA index")
    text = args.text.read_bytes()
    with model_io():
        tk = Tokenizer.from_gguf(model)
    doc = tk.encode(text.decode("utf8"))
    if tk.decode(doc, errors="strict").encode("utf8") != text or len(doc) < args.count:
        raise ValueError("incomplete text or tokenizer round trip")
    tokens = [tk.special_tokens["<|begin_of_text|>"]] + doc[:args.count]
    args.output.mkdir()
    origin = None
    if args.reference:
        proof = json.loads((args.reference / "metrics.json").read_bytes())
        if proof["ids"] != tokens or proof["text_sha256"] != hashlib.sha256(text).hexdigest():
            raise ValueError("different teacher-forced inputs")
        origin = args.reference / "predictions.f32"
    trace = args.output / "predictions.f32"
    cmd = [str(engine), "--model", str(model), "--tokens", ",".join(map(str, tokens[:-1])),
           "--gpus", args.gpus, "--reserve-mib", "1536", "--ram-budget-mib", str(args.ram),
           "--qsa-index", str(index), "--trace-logits", "--dump-logits", str(trace), "--n", "0"]
    (args.output / "args.json").write_text(json.dumps(cmd))
    with _mutex(r"Global\Strata.Muse.Launch.v1"), (args.output / "engine.log").open("xb") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    proc.check_returncode()
    info = (args.output / "engine.log").read_text(encoding="utf8", errors="replace")
    if sum(map(int, re.findall(r"Muse QSA loaded (\d+) layers", info))) != 13:
        raise ValueError("QSA not active on all 13 layers")
    results = quality(trace, tokens, reference=origin)
    results.update(text_sha256=hashlib.sha256(text).hexdigest(), model=model.name, qsa=QSA_SHA,
                   engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),
                   gpu_layers=re.findall(r"NVIDIA [^,\n]+ layers \[\d+,\d+\)", info),
                   input="BOS plus passage prefixes, no predicted token reused as input")
    print(json.dumps(results, allow_nan=False), flush=True)
    results["ids"] = tokens
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "model", "qsa", "text", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gpus", default=os.getenv("STRATA_MUSE_GPUS") or "0,1",
                        help="CUDA indices or PCI IDs in layer order, from --list-devices")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--ram", type=int, default=512)
    parser.add_argument("--reference", type=Path)
    measure(parser.parse_args())
