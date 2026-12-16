"""Measure long retrieval and full-vocabulary KL(INT8 || KVarN) in nats.

  python kv_quality.py ENGINE PROFILE.json --prompt 131072 --candidate kvarn4
  python kv_quality.py ENGINE PROFILE.json --prepare

One fresh native process per format and depth. Default context capacity is 512K.
The deterministic logbook has one matching audit entry. The needle passes only
on an exact answer followed by end of turn (surrounding whitespace ignored).
Each KL row predicts the next known answer token, including end of turn.
Report the individual rows and their mean, not a threshold or a speed result.
Drafting and suffix lookup are disabled to isolate the target distribution.
Exit 1 for failed retrieval and 2 for invalid evidence. --prepare needs no GPU.
"""
import argparse
import json
import random
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kv_parity as kv


def tokenizer(pack):
    terminal = Path(__file__).resolve().parents[4] / "terminal"
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    import strata_tokenizer
    from serve.frontend import ChatTemplate

    root = pack / "tokenizer"

    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    cfg = read("tokenizer.json")
    kv.require(cfg["pre"] == "qwen4", "requires the Qwen4 GGUF tokenizer")
    vocab = read("vocab.json")
    words = [None] * len(vocab)
    for word, index in vocab.items():
        words[index] = word
    merges = (root / "merges.txt").read_text(encoding="utf-8").split("\n")
    tok = strata_tokenizer.Tokenizer(words, merges, read("token_type.json"), cfg["pre"],
                                     cfg["special_ids"], normalizer=cfg.get("normalizer"))
    template = ChatTemplate(root / "chat_template.jinja")
    kv.require(template._is_qwen4, "expected Qwen4 chat template")
    return tok, template


def workload(tok, template, size, depth, seed):
    rng = random.Random(seed)
    label = f"cobalt-{rng.randrange(100000, 1000000)}"
    needle = f"Audit record for Willow Observatory. Its shipping label is {label}.\n"
    head = "Read this collection of inventory records.\n"
    tail = "\nWhat is the shipping label for Willow Observatory? Reply with just the label."
    start = template.render([dict(role="user", content=head + needle + tail)], reasoning_effort="off")
    budget = size - len(tok.encode(start, parse_special=True))
    kv.require(budget >= 256, "prompt too short")
    fillers = []
    while len(fillers) < budget:
        line = (f"Depot {rng.randrange(1000, 10000)} received {rng.randrange(10, 1000)} "
                f"{rng.choice(['maps', 'lenses', 'timers', 'sensors'])} under "
                f"label slate-{rng.randrange(100000, 1000000)}.\n")
        fillers.extend(tok.encode(line))
    cut = int(depth * budget)
    # Re-encode the rendered chat, adjusting for token merges at the joins.
    length = budget
    for _ in range(8):
        text = head + tok.decode(fillers[:cut]) + "\n" + needle + tok.decode(fillers[cut:length]) + tail
        rendered = template.render([dict(role="user", content=text)], reasoning_effort="off")
        ids = tok.encode(rendered, parse_special=True)
        if len(ids) == size:
            break
        length += size - len(ids)
    kv.require(len(ids) == size and rendered.count(label) == 1, "could not fit exact needle prompt")
    target = tok.encode(label) + [tok.ids["<|im_end|>"]]
    return ids, label, target


def last_row(path, offset, position, vocab):
    # verify.cpp flushes little-endian LOGS records before DONE. Ignore the
    # earlier rows from prefix replay, but never reuse a previous request's dump.
    end = path.stat().st_size
    result = None
    with path.open("rb") as stream:
        stream.seek(offset)
        while stream.tell() < end:
            hdr = stream.read(24)
            kv.require(len(hdr) == 24, "truncated logit header")
            magic, width, count, _, start = struct.unpack("<iiiiq", hdr)
            kv.require(magic == 0x53474F4C and width > 0 and count == vocab, "invalid logit header")
            size = width * count * 4
            kv.require(stream.tell() + size <= end, "truncated logit row")
            if start + width == position:
                kv.require(result is None, "ambiguous logit position")
                stream.seek(size - count * 4, 1)
                result = np.frombuffer(stream.read(count * 4), dtype="<f4")
            else:
                stream.seek(size, 1)
    kv.require(result is not None and np.isfinite(result).all(), "missing or invalid logit position")
    return result


def compare(reference, candidate, target):
    kv.require(len(reference) == len(candidate) == len(target) > 0, "unmatched row counts")
    rows = []
    for left, right, token in zip(reference, candidate, target):
        kv.require(left.shape == right.shape and left.ndim == 1 and 0 <= token < len(left),
                   "unmatched vocabularies")
        logs = []
        for raw in (left, right):
            kv.require(np.isfinite(raw).all(), "nonfinite logit")
            shifted = raw.astype(np.float64) - raw.max()
            logs.append(shifted - np.log(np.exp(shifted).sum()))
        p, q = logs
        kl = float(np.sum(np.exp(p) * (p - q)))
        kv.require(np.isfinite(kl) and kl >= -1e-10, "invalid divergence")
        rows.append(dict(token=token, kl_nats=max(0., kl), int8_nll=float(-p[token]),
                         candidate_nll=float(-q[token]), same_top1=bool(p.argmax() == q.argmax())))
    return dict(rows=rows, mean_kl_nats=float(np.mean([r["kl_nats"] for r in rows])))


def generate(engine, ids, limit, pin):
    engine.begin()
    engine.send(f"GEN {limit} pin={pin} " + ",".join(map(str, ids)))
    reply = []
    while True:
        _, words = engine.read()
        if words[0] == "T":
            reply.append(int(words[1]))
        elif words[0] == "DONE":
            kv.require(0 < len(reply) == int(words[1]) <= limit and int(words[2]) == len(ids)
                       and words[5] in ("length", "stop") and int(words[7]) == 0
                       and int(words[8]) + int(words[14]) == len(ids), "invalid generation")
            return reply, words[5]


def measure(case, profile, fmt, tok, job, dump):
    ids, expected, answer = job
    args, env, _ = kv.command(profile, case, fmt)
    args.extend(["--spec", "2", "--greedy", "--suffix-draft", "0", "--lookup-max-t", "0",
                 "--eos-ids", str(answer[-1])])
    env.update(STRATA_LOGITS_DUMP=str(dump), STRATA_WINDOW_WARM="0")
    engine = kv.Engine(case.exe, args, env, case.timeout)
    ok = False
    try:
        info = engine.ready()
        pin = len(ids) - 128
        before = engine.stats()
        reply, finish = generate(engine, ids, case.decode, pin)
        owners = kv.check_stats(case, fmt, before, engine.stats())
        hit = finish == "stop" and reply[-1] == answer[-1] and tok.decode(reply[:-1]).strip() == expected
        rows = []
        for index in range(len(answer)):
            offset = dump.stat().st_size
            prefix = ids + answer[:index]
            prediction, _ = generate(engine, prefix, 1, pin)
            row = last_row(dump, offset, len(prefix), len(tok.tokens))
            kv.require(prediction == [int(row.argmax())], "dump disagrees with greedy prediction")
            rows.append(row)
        ok = True
    finally:
        engine.close(ok)
    kv.check_info(case, fmt, info, "".join(engine.logs))
    return dict(kv=fmt, exact=hit, generated=tok.decode(reply), finish=finish, owners=owners), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--candidate", default="kvarn4")
    parser.add_argument("--depth", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    parser.add_argument("--seed", type=int, default=739)
    parser.add_argument("--context", type=int, default=524288)
    parser.add_argument("--prompt", type=int, default=131072)
    parser.add_argument("--resident", type=int, default=196608)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--prepare", action="store_true")
    case = parser.parse_args()
    case.slots = case.groups = 1
    case.tail = case.iters = None
    case.mtp = case.legacy = False
    case.decode = 32
    if (not re.fullmatch(r"kvarn[2-8](/kvarn[2-8])?", case.candidate) or
            not all(0 < d < 1 for d in case.depth) or case.prompt + case.decode + 2 > case.context or
            not 0 <= case.resident <= case.context or case.timeout < 1):
        parser.error("invalid candidate, depths or bounds")
    profile = json.loads(case.profile.read_text(encoding="utf-8-sig"))
    case.gpus, case.split = profile["gpu"], str(profile["layer_split"])
    case.prefill = int(profile["args"][profile["args"].index("--prefill") + 1])
    tok, template = tokenizer(Path(profile["args"][profile["args"].index("--pack") + 1]))
    if not case.prepare:
        case.exe = case.exe.resolve(strict=True)
    passed = True
    for depth in case.depth:
        job = workload(tok, template, case.prompt, depth, case.seed)
        result = dict(prompt=len(job[0]), depth=depth, seed=case.seed, label=job[1], answer_ids=job[2],
                      context=case.context, resident=case.resident, split=case.split, prefill=case.prefill)
        if not case.prepare:
            with TemporaryDirectory() as tmp:
                result["control"], a = measure(case, profile, "int8", tok, job, Path(tmp) / "ref.bin")
                result["candidate"], b = measure(case, profile, case.candidate, tok, job, Path(tmp) / "kv.bin")
                result.update(compare(a, b, job[2]))
            passed &= result["control"]["exact"] and result["candidate"]["exact"]
        print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (kv.Invalid, OSError, KeyError, IndexError, ValueError, subprocess.TimeoutExpired) as exc:
        print(str(exc) if isinstance(exc, kv.Invalid) else type(exc).__name__, file=sys.stderr)
        sys.exit(2)
