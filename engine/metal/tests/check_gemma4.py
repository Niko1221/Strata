#!/usr/bin/env python3
"""Gemma4 Metal acceptance checks (plan task 6.1).

Modes:
  default : numeric parity + SSD parity + expert-profile checks.
  --bench : resident vs stream(4 GiB) prefill/decode benchmark.

Every check runs the real engine/oracle binaries. Nothing is mocked, nothing
is skipped-and-counted-as-pass: any missing binary, missing file, or failed
comparison fails the run with a non-zero exit.

Required engine CLI (single-shot):
  strata-gemma4-metal --native FILE --tokens CSV --n N --max-context N
      --dump-logits FILE [--stream --arena-gb G]
      [--save-expert-profile PATH] [--expert-profile PATH]
  * --n 0 must still write one row of prompt-last, pre-sampling FP32 logits
    (262144 little-endian f32) to --dump-logits. If the engine instead writes
    zero rows for --n 0, this script retries with --n 1 and compares row 0.
  * stdout must carry one line:  gen: <id> <id> ...   (greedy ids, --n > 0)

Required engine stderr stats lines (the engine agent must emit exactly these;
this script fails the SSD/bench checks if they are absent):

  timing: load=%.2fs prefill=%zu tok in %.2fs (%.1f tok/s) decode=%d tok in %.2fs (%.1f tok/s)
  stream: dense=%.2f MiB arena=%.2f MiB contig=yes|no hits=%llu misses=%llu (hit=%.1f%%) pre_hits=%llu pre_issued=%llu reads=%llu read_mb=%.2f

  * `stream:` is required on every --stream run and is parsed for arena bytes,
    hits/misses, reads, and bytes read. `using_contig` (contig=yes|no) must
    match STRATA_METAL_CONTIG (0 -> no, otherwise yes when the sidecar is hit).
  * `timing:` is preferred for bench tok/s; the script also measures its own
    wall clock and uses it if `timing:` is absent (marked "wall-fallback").

Oracle CLI:
  gemma4-oracle MODEL TOKEN_CSV OUTPUT_F32   (writes 262144 LE f32, 1 row)
"""

import argparse
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time

VOCAB = 262144
ROW_BYTES = VOCAB * 4
COS_MIN = 0.999
KL_MAX = 0.01
TOP1_GAP = 0.25
MAX_CTX = 8192
RUN_TIMEOUT = 3600

FIXED_NS = (32, 1023, 1024, 1025, 2057)

EN_PROMPT = (
    "Explain in one short paragraph why the sky appears blue during the day. "
    "Reply in plain English with no code blocks and no lists."
)
ZH_PROMPT = "請用正體中文以三句話簡短介紹臺北101，不要使用程式碼區塊或條列。"  # Traditional Chinese


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def die(msg, code=2):
    print("check_gemma4: error: %s" % msg, file=sys.stderr)
    sys.exit(code)


def run_proc(argv, env_extra=None, timeout=RUN_TIMEOUT):
    """Run argv, return (rc, stdout_text, stderr_text, wall_s)."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "", "timeout after %ds: %s" % (timeout, " ".join(argv)), time.monotonic() - t0
    wall = time.monotonic() - t0
    try:
        out = p.stdout.decode("utf-8", "replace")
    except Exception:
        out = ""
    try:
        err = p.stderr.decode("utf-8", "replace")
    except Exception:
        err = ""
    return p.returncode, out, err, wall


def fixed_seq(n):
    return [2] + [1000 + ((i * 17) % 503) for i in range(n)]


def read_rows(path):
    """Read LE-f32 dump; return list of rows (each a tuple of floats)."""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) == 0 or len(blob) % ROW_BYTES != 0:
        raise ValueError("%s: size %d is not a positive multiple of %d" % (path, len(blob), ROW_BYTES))
    nrows = len(blob) // ROW_BYTES
    rows = []
    for r in range(nrows):
        off = r * ROW_BYTES
        rows.append(struct.unpack("<%df" % VOCAB, blob[off:off + ROW_BYTES]))
    return rows


def vec_cosine(a, b):
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    return dot / (math.sqrt(na) * math.sqrt(nb))


def compare_trace(a, b):
    if len(a) != len(b):
        return {"ok": False, "reason": "length mismatch: %d != %d" % (len(a), len(b))}
    if not a:
        return {"ok": False, "reason": "empty trace"}
    if isinstance(a, bytes) and isinstance(b, bytes):
        if len(a) % 4:
            return {"ok": False, "reason": "trace byte count is not f32-aligned"}
        pairs = zip(struct.iter_unpack("<f", a), struct.iter_unpack("<f", b))
        values = ((x[0], y[0]) for x, y in pairs)
        count = len(a) // 4
    else:
        values = zip(a, b)
        count = len(a)
    max_abs = 0.0
    diff2 = 0.0
    ref2 = 0.0
    dot = 0.0
    test2 = 0.0
    for x, y in values:
        d = x - y
        max_abs = max(max_abs, abs(d))
        diff2 += d * d
        ref2 += x * x
        test2 += y * y
        dot += x * y
    cosine = dot / (math.sqrt(ref2) * math.sqrt(test2)) if ref2 > 0 and test2 > 0 else None
    return {"ok": True, "count": count, "max_abs": max_abs,
            "rel_l2": math.sqrt(diff2 / ref2) if ref2 > 0 else None, "cosine": cosine}

def softmax_and_log(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    inv = 1.0 / s
    ls = math.log(s)
    probs = [e * inv for e in exps]
    logps = [x - m - ls for x in logits]
    return probs, logps


def kl_ref_nat(ref, nat):
    """KL(ref || nat) from raw logits, via log-softmax (no probability flooring)."""
    p, logp = softmax_and_log(ref)
    _, logq = softmax_and_log(nat)
    kl = 0.0
    for pi, lpi, lqi in zip(p, logp, logq):
        kl += pi * (lpi - lqi)
    return kl


def argmax_top2(logits):
    best = -1
    bestv = float("-inf")
    second = float("-inf")
    for i, v in enumerate(logits):
        if v > bestv:
            second = bestv
            bestv = v
            best = i
        elif v > second:
            second = v
    return best, bestv, second


def compare_logits(ref, nat):
    """Full pass/fail comparison of two single-row logit vectors."""
    m = {}
    m["len_ref"] = len(ref)
    m["len_nat"] = len(nat)
    if len(ref) != VOCAB or len(nat) != VOCAB:
        m["ok"] = False
        m["reason"] = "length: ref=%d nat=%d want=%d" % (len(ref), len(nat), VOCAB)
        return m
    fin_ref = all(math.isfinite(x) for x in ref)
    fin_nat = all(math.isfinite(x) for x in nat)
    m["finite_ref"] = fin_ref
    m["finite_nat"] = fin_nat
    if not (fin_ref and fin_nat):
        m["ok"] = False
        m["reason"] = "non-finite logits"
        return m
    m["cosine"] = vec_cosine(ref, nat)
    m["kl"] = kl_ref_nat(ref, nat)
    a_ref, v_ref, s_ref = argmax_top2(ref)
    a_nat, v_nat, s_nat = argmax_top2(nat)
    m["argmax_ref"] = a_ref
    m["argmax_nat"] = a_nat
    m["top1_gap_ref"] = v_ref - s_ref
    top1_must = (v_ref - s_ref) >= TOP1_GAP
    m["top1_required"] = top1_must
    m["top1_equal"] = (a_ref == a_nat)
    ok = (m["cosine"] >= COS_MIN and m["kl"] <= KL_MAX
          and (a_ref == a_nat if top1_must else True))
    m["ok"] = bool(ok)
    if not ok:
        why = []
        if m["cosine"] < COS_MIN:
            why.append("cosine %.6f < %.3f" % (m["cosine"], COS_MIN))
        if m["kl"] > KL_MAX:
            why.append("kl %.6f > %.3f" % (m["kl"], KL_MAX))
        if top1_must and a_ref != a_nat:
            why.append("top1 %d != %d (gap %.4f >= %.2f)" % (a_ref, a_nat, v_ref - s_ref, TOP1_GAP))
        m["reason"] = "; ".join(why)
    return m


GEN_RE = re.compile(r"^gen:(?P<ids>(?:\s+-?\d+)*)\s*$", re.M)
TIMING_RE = re.compile(
    r"timing:\s+load=(?P<load>\S+)s\s+prefill=(?P<pn>\d+)\s+tok\s+in\s+(?P<ps>\S+)s\s+\((?P<ptps>\S+)\s+tok/s\)"
    r"\s+decode=(?P<dn>\d+)\s+tok\s+in\s+(?P<ds>\S+)s\s+\((?P<dtps>\S+)\s+tok/s\)")
STREAM_RE = re.compile(
    r"stream:\s+dense=(?P<dense>\S+)\s+MiB\s+arena=(?P<arena>\S+)\s+MiB\s+contig=(?P<contig>yes|no)\s+"
    r"hits=(?P<hits>\d+)\s+misses=(?P<misses>\d+)\s+\(hit=(?P<hitpct>\S+)%\)\s+"
    r"pre_hits=(?P<pre_hits>\d+)\s+pre_issued=(?P<pre_issued>\d+)\s+"
    r"reads=(?P<reads>\d+)\s+read_mb=(?P<readmb>\S+)")


def parse_gen(stdout):
    ids = None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("gen:"):
            ids = [int(x) for x in line[4:].split()]
    return ids


def parse_timing(stderr):
    mt = TIMING_RE.search(stderr)
    if not mt:
        return None
    try:
        return {
            "load_s": float(mt.group("load")),
            "prefill_n": int(mt.group("pn")),
            "prefill_s": float(mt.group("ps")),
            "prefill_tps": float(mt.group("ptps")),
            "decode_n": int(mt.group("dn")),
            "decode_s": float(mt.group("ds")),
            "decode_tps": float(mt.group("dtps")),
        }
    except ValueError:
        return None


def parse_stream(stderr):
    mt = STREAM_RE.search(stderr)
    if not mt:
        return None
    try:
        return {
            "dense_mib": float(mt.group("dense")),
            "arena_mib": float(mt.group("arena")),
            "using_contig": mt.group("contig") == "yes",
            "hits": int(mt.group("hits")),
            "misses": int(mt.group("misses")),
            "pre_hits": int(mt.group("pre_hits")),
            "pre_issued": int(mt.group("pre_issued")),
            "reads": int(mt.group("reads")),
            "read_mb": float(mt.group("readmb")),
        }
    except ValueError:
        return None


# --------------------------------------------------------------------------
# binary runners
# --------------------------------------------------------------------------

class Ctx:
    def __init__(self, args):
        self.model = args.model
        self.engine = args.engine
        self.oracle = args.oracle
        self.artifacts = args.artifacts
        self.tmp = os.path.join(args.artifacts, "tmp")
        os.makedirs(self.artifacts, exist_ok=True)
        os.makedirs(self.tmp, exist_ok=True)
        self.seq = 0

    def scratch(self, suffix):
        self.seq += 1
        return os.path.join(self.tmp, "run%04d%s" % (self.seq, suffix))


def check_files(ctx):
    for label, p in (("model", ctx.model), ("engine", ctx.engine), ("oracle", ctx.oracle)):
        if not os.path.isfile(p):
            die("missing %s file: %s" % (label, p))
        if label != "model" and not os.access(p, os.X_OK):
            die("%s is not executable: %s" % (label, p))


def run_oracle(ctx, ids, out_path, log_suffix=""):
    tokcsv = ",".join(str(int(x)) for x in ids)
    rc, out, err, wall = run_proc([ctx.oracle, ctx.model, tokcsv, out_path])
    if rc != 0:
        logp = ctx.scratch(log_suffix + "_oracle_stderr.log")
        with open(logp, "w") as f:
            f.write(err)
        return {"ok": False, "reason": "oracle exit=%s; stderr tail: %s (full: %s)"
                % (rc, err[-2000:], logp), "wall_s": wall}
    try:
        rows = read_rows(out_path)
    except (OSError, ValueError) as e:
        return {"ok": False, "reason": "oracle dump unreadable: %s" % e, "wall_s": wall}
    if len(rows) != 1:
        return {"ok": False, "reason": "oracle dump has %d rows, want 1" % len(rows), "wall_s": wall}
    return {"ok": True, "row": rows[0], "wall_s": wall}


def run_engine(ctx, ids, n, dump_path, extra=(), env_extra=None, max_ctx=MAX_CTX):
    """Single engine run. Returns dict with rc/stdout/stderr/wall/rows/gen/timing/stream."""
    tokcsv = ",".join(str(int(x)) for x in ids)
    argv = [ctx.engine, "--native", ctx.model, "--tokens", tokcsv,
            "--n", str(n), "--max-context", str(max_ctx),
            "--dump-logits", dump_path] + list(extra)
    rc, out, err, wall = run_proc(argv, env_extra=env_extra)
    r = {"rc": rc, "stdout": out, "stderr": err, "wall_s": wall, "argv": argv}
    if rc is None:
        r["ok"] = False
        r["reason"] = "engine timeout: %s" % err[-500:]
        return r
    if rc != 0:
        r["ok"] = False
        r["reason"] = "engine exit=%d; stderr tail: %s" % (rc, err[-2000:])
        return r
    if not os.path.isfile(dump_path):
        r["ok"] = False
        r["reason"] = "engine wrote no dump file: %s" % dump_path
        return r
    try:
        rows = read_rows(dump_path)
    except (OSError, ValueError) as e:
        r["ok"] = False
        r["reason"] = "engine dump unreadable: %s" % e
        return r
    r["rows"] = rows
    r["gen"] = parse_gen(out)
    r["timing"] = parse_timing(err)
    r["stream"] = parse_stream(err)
    r["ok"] = True
    return r


def engine_prefill_row(ctx, ids, tag, extra=(), env_extra=None):
    """Get one prompt-last-row vector, trying --n 0 then falling back to --n 1 row 0."""
    dump = ctx.scratch("_%s.f32" % tag)
    r = run_engine(ctx, ids, 0, dump, extra=extra, env_extra=env_extra)
    if r["ok"] and len(r["rows"]) == 1:
        r["n_used"] = 0
        r["row"] = r["rows"][0]
        return r
    dump1 = ctx.scratch("_%s_n1.f32" % tag)
    r1 = run_engine(ctx, ids, 1, dump1, extra=extra, env_extra=env_extra)
    if r1["ok"] and len(r1["rows"]) >= 1:
        r1["n_used"] = 1
        r1["row"] = r1["rows"][0]
        r1["fallback_n1"] = True
        return r1
    if r["ok"]:
        r["reason"] = "--n 0 dump has %d rows and --n 1 fallback failed: %s" % (
            len(r["rows"]), r1.get("reason", "?"))
    return r


def read_trace(path):
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) % 4:
        raise ValueError("%s: trace byte count is not f32-aligned" % path)
    return blob

def trace_tail(data, width, rows):
    stride = width * 4
    if width <= 0 or rows <= 0 or len(data) % stride:
        raise ValueError("invalid f32 trace width or row count")
    total_rows = len(data) // stride
    if rows > total_rows:
        raise ValueError("trace has %d rows; cannot select tail %d" % (total_rows, rows))
    return data[(total_rows - rows) * stride:]


def run_oracle_trace(ctx, ids, tensor_name, tag, width, tail_rows):
    trace_dir = ctx.scratch("_%s_oracle_trace" % tag)
    os.makedirs(trace_dir)
    out_path = ctx.scratch("_%s_oracle_logits.f32" % tag)
    tokcsv = ",".join(str(int(x)) for x in ids)
    env = {"STRATA_ORACLE_DUMP": trace_dir, "STRATA_ORACLE_DUMP_TENSOR": tensor_name}
    rc, _, err, wall = run_proc([ctx.oracle, ctx.model, tokcsv, out_path], env_extra=env)
    if rc != 0:
        raise RuntimeError("%s oracle trace failed (exit=%s): %s" % (tag, rc, err[-1000:]))
    data_path = os.path.join(trace_dir, tensor_name + ".f32")
    shape_path = os.path.join(trace_dir, tensor_name + ".shape")
    if not os.path.isfile(data_path) or not os.path.isfile(shape_path):
        raise RuntimeError("%s oracle did not dump %s" % (tag, tensor_name))
    with open(shape_path) as f:
        shape = tuple(int(x) for x in f.read().split())
    expected = width * tail_rows
    if math.prod(shape) != expected:
        raise RuntimeError("%s %s final oracle microbatch shape %s has %d elements; expected %d"
                           % (tag, tensor_name, shape, math.prod(shape), expected))
    return {"data": read_trace(data_path), "shape": shape, "rows": tail_rows,
            "wall_s": wall, "trace_path": data_path}

def run_q_trace_engine(ctx, ids, mode, tag, q_width):
    prefix = ctx.scratch("_%s_%s_qtrace" % (tag, mode))
    logits = ctx.scratch("_%s_%s_logits.f32" % (tag, mode))
    extra = ["--q-trace-layer", "0", "--q-trace-prefix", prefix]
    if mode == "qmm":
        extra.append("--q-mm")
    run = run_engine(ctx, ids, 0, logits, extra=extra)
    if not run.get("ok"):
        raise RuntimeError("%s %s engine trace failed: %s"
                           % (tag, mode, run.get("reason", "?")))
    with open(prefix + ".meta") as f:
        lines = f.read().splitlines()
    if not lines or lines[0] != "layer 0 head_dim 256 q_width %d" % q_width:
        raise RuntimeError("%s %s unexpected Q trace metadata: %s" % (tag, mode, lines[:1]))
    next_pos = 0
    for line in lines[1:]:
        cols = line.split()
        if len(cols) != 3 or cols[0] != "chunk" or int(cols[1]) != next_pos:
            raise RuntimeError("%s %s invalid Q trace chunk metadata: %s" % (tag, mode, line))
        next_pos += int(cols[2])
    if next_pos != len(ids):
        raise RuntimeError("%s %s traced %d/%d prompt rows" % (tag, mode, next_pos, len(ids)))
    traces = {}
    for key in ("attn_norm", "raw_q", "qcur"):
        path = prefix + "." + key + ".f32"
        data = read_trace(path)
        expected = len(ids) * (2816 if key == "attn_norm" else q_width) * 4
        if len(data) != expected:
            raise RuntimeError("%s %s %s has %d bytes; expected %d"
                               % (tag, mode, key, len(data), expected))
        traces[key] = {"data": data, "trace_path": path}
    return traces


def do_q_diagnose(ctx):
    cases = [("n32", fixed_seq(32)), ("n2057", fixed_seq(2057))]
    prefixes = render_prefixes(ctx)
    hist = list(prefixes["zh"]["ids"])
    for k in range(13):
        out = ctx.scratch("_zh_tf%d_oracle.f32" % k)
        oracle = run_oracle(ctx, hist, out, log_suffix="zh_tf%d" % k)
        if not oracle.get("ok"):
            raise RuntimeError("building zh-tf13 history failed: " + oracle.get("reason", "?"))
        hist.append(max(range(len(oracle["row"])), key=oracle["row"].__getitem__))
    cases.append(("zh-tf13@%d" % len(hist), hist))

    results = []
    for tag, ids in cases:
        tail_rows = len(ids) % 512 or 512
        oracle_attn = run_oracle_trace(ctx, ids, "attn_norm-0", tag, 2816, tail_rows)
        oracle_qcur = run_oracle_trace(ctx, ids, "Qcur_pos-0", tag, 4096, tail_rows)
        gemv = run_q_trace_engine(ctx, ids, "gemv", tag, 4096)
        qmm = run_q_trace_engine(ctx, ids, "qmm", tag, 4096)
        same_input = gemv["attn_norm"]["data"] == qmm["attn_norm"]["data"]
        gemv_attn_tail = trace_tail(gemv["attn_norm"]["data"], 2816, tail_rows)
        gemv_qcur_tail = trace_tail(gemv["qcur"]["data"], 4096, tail_rows)
        qmm_qcur_tail = trace_tail(qmm["qcur"]["data"], 4096, tail_rows)
        result = {
            "case": tag,
            "tokens": len(ids),
            "oracle_final_chunk_rows": tail_rows,
            "same_attn_norm_gemv_qmm": same_input,
            "raw_q_gemv_vs_qmm": compare_trace(gemv["raw_q"]["data"], qmm["raw_q"]["data"]),
            "attn_norm_gemv_vs_oracle": compare_trace(gemv_attn_tail, oracle_attn["data"]),
            "qcur_gemv_vs_oracle": compare_trace(gemv_qcur_tail, oracle_qcur["data"]),
            "qcur_qmm_vs_oracle": compare_trace(qmm_qcur_tail, oracle_qcur["data"]),
            "trace_paths": {
                "oracle_attn_norm": oracle_attn["trace_path"],
                "oracle_qcur": oracle_qcur["trace_path"],
                "gemv": {k: v["trace_path"] for k, v in gemv.items()},
                "qmm": {k: v["trace_path"] for k, v in qmm.items()},
            },
        }
        result["diagnostic_complete"] = (same_input and all(result[k]["ok"] for k in
                                                            ("raw_q_gemv_vs_qmm",
                                                             "attn_norm_gemv_vs_oracle",
                                                             "qcur_gemv_vs_oracle",
                                                             "qcur_qmm_vs_oracle")))
        results.append(result)
    return {"diagnostic_complete": all(r["diagnostic_complete"] for r in results),
            "results": results}


# --------------------------------------------------------------------------
# template prefixes (English + Traditional Chinese)
# --------------------------------------------------------------------------

def render_prefixes(ctx):
    """Render EN/ZH single-turn prompts through chat_template.jinja; tokenize.

    Returns dict lang -> {"text": str, "ids": [int]}. Raises RuntimeError.
    """
    try:
        import tokenizers  # noqa
        from tokenizers import Tokenizer
    except ImportError:
        raise RuntimeError("the 'tokenizers' package is required "
                           "(uv: see terminal/requirements-gemma4.txt; do not pip install)")
    try:
        import jinja2  # noqa
        from jinja2 import Environment
    except ImportError:
        raise RuntimeError("jinja2 is required for template rendering "
                           "(install it with `uv add jinja2` or `uv run --with jinja2`; do not pip)")
    tokdir = os.path.join(ctx.artifacts, "tokenizer")
    tj = os.path.join(tokdir, "tokenizer.json")
    ct = os.path.join(tokdir, "chat_template.jinja")
    if not os.path.isfile(tj):
        raise RuntimeError("tokenizer.json not found under artifacts: %s" % tj)
    if not os.path.isfile(ct):
        raise RuntimeError("chat_template.jinja not found under artifacts: %s" % ct)
    with open(ct, "r", encoding="utf-8") as f:
        tmpl_src = f.read()
    env = Environment()
    tmpl = env.from_string(tmpl_src)
    tok = Tokenizer.from_file(tj)
    out = {}
    convs = {
        "en": [{"role": "user", "content": EN_PROMPT}],
        "zh": [{"role": "user", "content": ZH_PROMPT}],
    }
    for lang, messages in convs.items():
        try:
            text = tmpl.render(messages=messages, bos_token="<bos>",
                               add_generation_prompt=True)
        except Exception as e:
            raise RuntimeError("chat template render failed (%s): %s" % (lang, e))
        ids = tok.encode(text, add_special_tokens=False).ids
        if not ids:
            raise RuntimeError("%s rendered prefix is empty" % lang)
        out[lang] = {"text": text, "ids": ids}
    return out


# --------------------------------------------------------------------------
# default mode: parity + SSD + profiles
# --------------------------------------------------------------------------

def result_row(case, kind, ok, detail, extra=None):
    row = {"case": case, "kind": kind, "ok": bool(ok), "detail": detail}
    if extra:
        row.update(extra)
    return row


def do_parity(ctx, results, artifacts_log):
    # fixed sequences: oracle vs native, both freshly spawned
    cases = [("s3", [2, 1000, 2000])]
    for n in FIXED_NS:
        cases.append(("n%d" % n, fixed_seq(n)))
    for name, ids in cases:
        opath = ctx.scratch("_%s_oracle.f32" % name)
        o = run_oracle(ctx, ids, opath, log_suffix=name)
        if not o["ok"]:
            results.append(result_row(name, "parity", False, o["reason"]))
            continue
        e = engine_prefill_row(ctx, ids, "nat_%s" % name)
        if not e.get("ok"):
            results.append(result_row(name, "parity", False, e.get("reason", "?")))
            continue
        m = compare_logits(o["row"], e["row"])
        extra = {"cosine": m.get("cosine"), "kl": m.get("kl"),
                 "argmax_ref": m.get("argmax_ref"), "argmax_nat": m.get("argmax_nat"),
                 "top1_gap_ref": m.get("top1_gap_ref"),
                 "oracle_wall_s": round(o["wall_s"], 2),
                 "native_wall_s": round(e["wall_s"], 2)}
        if not m["ok"]:
            results.append(result_row(name, "parity", False, m.get("reason", "?"), extra))
            continue
        results.append(result_row(name, "parity", True,
                                  "cos=%.6f kl=%.6f argmax=%d%s" % (
                                      m["cosine"], m["kl"], m["argmax_ref"],
                                      " (fallback --n 1 row0)" if e.get("fallback_n1") else ""),
                                  extra))

    # 16 teacher-forced next-token checks per template prefix (oracle history fixed)
    try:
        prefixes = render_prefixes(ctx)
    except RuntimeError as ex:
        results.append(result_row("prefixes", "teacher", False, str(ex)))
        return
    for lang in ("en", "zh"):
        with open(os.path.join(ctx.artifacts, "prefix_%s.txt" % lang), "w",
                  encoding="utf-8") as f:
            f.write(prefixes[lang]["text"])
        with open(os.path.join(ctx.artifacts, "prefix_%s_ids.csv" % lang), "w") as f:
            f.write(",".join(str(x) for x in prefixes[lang]["ids"]))
    for lang in ("en", "zh"):
        # Teacher-forced history: start from the full rendered prefix, and after each step append
        # the oracle's argmax, so step k is scored on the oracle's own 16-token continuation.
        hist = list(prefixes[lang]["ids"])
        for k in range(16):
            name = "%s-tf%02d@%d" % (lang, k, len(hist))
            opath = ctx.scratch("_%s_oracle.f32" % name)
            o = run_oracle(ctx, hist, opath, log_suffix=name)
            if not o["ok"]:
                results.append(result_row(name, "teacher", False, o["reason"]))
                break
            ref_row = o["row"]
            oracle_next = max(range(len(ref_row)), key=ref_row.__getitem__)
            e = engine_prefill_row(ctx, hist, "nat_%s" % name)
            if not e.get("ok"):
                results.append(result_row(name, "teacher", False, e.get("reason", "?")))
                break
            m = compare_logits(ref_row, e["row"])
            extra = {"hist_len": len(hist), "oracle_next": oracle_next,
                     "cosine": m.get("cosine"), "kl": m.get("kl"),
                     "argmax_ref": m.get("argmax_ref"), "argmax_nat": m.get("argmax_nat"),
                     "top1_gap_ref": m.get("top1_gap_ref")}
            if not m["ok"]:
                results.append(result_row(name, "teacher", False, m.get("reason", "?"), extra))
            else:
                results.append(result_row(name, "teacher", True,
                                          "cos=%.6f kl=%.6f argmax=%d" % (
                                              m["cosine"], m["kl"], m["argmax_ref"]), extra))
            hist.append(oracle_next)
        with open(os.path.join(ctx.artifacts, "teacher_%s_ids.csv" % lang), "w") as f:
            f.write(",".join(str(x) for x in hist))


def check_stream_stats_present(run, what):
    st = run.get("stream")
    if st is None:
        tail = run.get("stderr", "")[-800:]
        return "missing required `stream:` stats line on %s run (need: `stream: dense=.. MiB arena=.. MiB "
        "contig=yes|no hits=.. misses=.. (hit=..%%) pre_hits=.. pre_issued=.. reads=.. read_mb=..`); "
        "stderr tail: %s" % (what, tail)
    return None


def do_ssd(ctx, results):
    sidecar = ctx.model + ".experts"
    if not os.path.isfile(sidecar):
        results.append(result_row("ssd", "ssd", False,
                                  "sidecar not found beside model: %s" % sidecar))
        return
    toks = fixed_seq(255)  # 256 tokens incl. BOS
    n_gen = 16
    dumps = {}
    gens = {}
    runs = {}
    # 1. resident
    d_res = ctx.scratch("_ssd_resident.f32")
    r = run_engine(ctx, toks, n_gen, d_res)
    if not r.get("ok"):
        results.append(result_row("ssd-resident", "ssd", False, r.get("reason", "?")))
        return
    if r.get("gen") is None or len(r["gen"]) != n_gen:
        results.append(result_row("ssd-resident", "ssd", False,
                                  "want %d greedy ids on stdout `gen:` line, got %s" % (n_gen, r.get("gen"))))
        return
    with open(d_res, "rb") as f:
        dumps["resident"] = f.read()
    gens["resident"] = r["gen"]
    runs["resident"] = r
    # 2. stream, contiguous arena off
    d_nc = ctx.scratch("_ssd_nocontig.f32")
    r2 = run_engine(ctx, toks, n_gen, d_nc, extra=("--stream", "--arena-gb", "1"),
                    env_extra={"STRATA_METAL_CONTIG": "0"})
    if not r2.get("ok"):
        results.append(result_row("ssd-stream-nocontig", "ssd", False, r2.get("reason", "?")))
        return
    with open(d_nc, "rb") as f:
        dumps["nocontig"] = f.read()
    gens["nocontig"] = r2.get("gen")
    runs["nocontig"] = r2
    # 3. stream, sidecar path (contiguous arena on)
    d_sc = ctx.scratch("_ssd_sidecar.f32")
    r3 = run_engine(ctx, toks, n_gen, d_sc, extra=("--stream", "--arena-gb", "1"),
                    env_extra={"STRATA_METAL_CONTIG": "1"})
    if not r3.get("ok"):
        results.append(result_row("ssd-stream-sidecar", "ssd", False, r3.get("reason", "?")))
        return
    with open(d_sc, "rb") as f:
        dumps["sidecar"] = f.read()
    gens["sidecar"] = r3.get("gen")
    runs["sidecar"] = r3

    # bitwise identity of the three logit dumps
    if dumps["resident"] == dumps["nocontig"] == dumps["sidecar"]:
        results.append(result_row("ssd-bitwise", "ssd", True,
                                  "%d bytes identical across resident/nocontig/sidecar"
                                  % len(dumps["resident"])))
    else:
        import hashlib
        hs = {k: hashlib.sha256(v).hexdigest()[:16] for k, v in dumps.items()}
        results.append(result_row("ssd-bitwise", "ssd", False,
                                  "logit dumps differ: %s" % hs))
    # greedy ids identical
    if gens["resident"] == gens["nocontig"] == gens["sidecar"]:
        results.append(result_row("ssd-genids", "ssd", True,
                                  "greedy ids identical: %s" % gens["resident"][:8]))
    else:
        results.append(result_row("ssd-genids", "ssd", False,
                                  "greedy ids differ: %s vs %s vs %s" % (
                                      gens["resident"][:8], (gens["nocontig"] or [])[:8],
                                      (gens["sidecar"] or [])[:8])))
    # real I/O on both stream runs + contig flag matches setting
    for key, expect_contig in (("nocontig", False), ("sidecar", True)):
        rr = runs[key]
        bad = check_stream_stats_present(rr, key)
        if bad:
            results.append(result_row("ssd-stats-%s" % key, "ssd", False, bad))
            continue
        st = rr["stream"]
        probs = []
        if not (st["reads"] > 0):
            probs.append("reads=%d not > 0" % st["reads"])
        if not (st["read_mb"] * 1024 * 1024 > 0):
            probs.append("bytes_read=%f MiB not > 0" % st["read_mb"])
        if not (st["misses"] > 0):
            probs.append("misses=%d not > 0" % st["misses"])
        if st["using_contig"] != expect_contig:
            probs.append("using_contig=%s, expected %s for this setting"
                         % (st["using_contig"], expect_contig))
        # request-delta note: single-shot process == one request, so the parsed
        # counters are the request totals (arena-fill preload included).
        detail = ("reads=%d read_mb=%.2f misses=%d hits=%d contig=%s arena=%.1fMiB "
                  "(single-shot process: counters are the request totals)" % (
                      st["reads"], st["read_mb"], st["misses"], st["hits"],
                      st["using_contig"], st["arena_mib"]))
        results.append(result_row("ssd-stats-%s" % key, "ssd", not probs,
                                  detail if not probs else detail + " :: " + "; ".join(probs),
                                  {"stats": st}))


def write_strp(path, n_layers, n_expert, pairs):
    with open(path, "wb") as f:
        f.write(b"STRP")
        f.write(struct.pack("<5I", 1, n_layers, n_expert, 0, len(pairs)))
        for l, e in pairs:
            f.write(struct.pack("<2H", l, e))


def read_strp(path):
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 24 or blob[:4] != b"STRP":
        raise ValueError("not an STRP file")
    ver, nl, ne, _, count = struct.unpack("<5I", blob[4:24])
    if len(blob) != 24 + 4 * count:
        raise ValueError("STRP size mismatch: header count=%d size=%d" % (count, len(blob)))
    pairs = [struct.unpack("<2H", blob[24 + 4 * i:28 + 4 * i]) for i in range(count)]
    return ver, nl, ne, pairs


def do_profiles(ctx, results):
    toks = fixed_seq(255)
    prof = os.path.join(ctx.artifacts, "gemma4_expert_profile.strp")
    d0 = ctx.scratch("_prof_save.f32")
    r = run_engine(ctx, toks, 0, d0, extra=("--stream", "--arena-gb", "1",
                                            "--save-expert-profile", prof),
                   env_extra={"STRATA_METAL_CONTIG": "1"})
    if not r.get("ok"):
        results.append(result_row("profile-save", "profile", False, r.get("reason", "?")))
        return
    try:
        ver, nl, ne, pairs = read_strp(prof)
    except (OSError, ValueError) as e:
        results.append(result_row("profile-save", "profile", False,
                                  "saved profile unreadable: %s" % e))
        return
    if (ver, nl, ne) != (1, 30, 128):
        results.append(result_row("profile-save", "profile", False,
                                  "header is v%d %dx%d, want v1 30x128" % (ver, nl, ne)))
        return
    bad = [p for p in pairs if p[0] >= 30 or p[1] >= 128]
    if bad:
        results.append(result_row("profile-save", "profile", False,
                                  "%d pairs out of 30x128 range" % len(bad)))
        return
    results.append(result_row("profile-save", "profile", True,
                              "STRP v1 30x128, %d pairs" % len(pairs)))
    # reload must reproduce the stream answer bitwise
    d1 = ctx.scratch("_prof_reload.f32")
    r2 = run_engine(ctx, toks, 0, d1, extra=("--stream", "--arena-gb", "1",
                                             "--expert-profile", prof),
                    env_extra={"STRATA_METAL_CONTIG": "1"})
    if not r2.get("ok"):
        results.append(result_row("profile-reload", "profile", False, r2.get("reason", "?")))
    else:
        with open(d0, "rb") as f:
            b0 = f.read()
        with open(d1, "rb") as f:
            b1 = f.read()
        results.append(result_row("profile-reload", "profile", b0 == b1,
                                  "reload dump %s save dump (%d bytes)"
                                  % ("matches" if b0 == b1 else "DIFFERS", len(b1))))
    # a Qwen-shaped profile (40x256) must be refused
    qwen = os.path.join(ctx.tmp, "qwen_profile.strp")
    write_strp(qwen, 40, 256, [(l % 40, e % 256) for l in range(4) for e in range(8)])
    d2 = ctx.scratch("_prof_qwen.f32")
    r3 = run_engine(ctx, [2, 1000, 2000], 0, d2,
                    extra=("--stream", "--arena-gb", "1", "--expert-profile", qwen),
                    env_extra={"STRATA_METAL_CONTIG": "1"})
    if r3.get("rc") == 0:
        results.append(result_row("profile-qwen-reject", "profile", False,
                                  "Qwen 40x256 profile was accepted, must be refused"))
    elif re.search(r"profil|strp", r3.get("stderr", ""), re.I):
        results.append(result_row("profile-qwen-reject", "profile", True,
                                  "refused as required: %s" % r3["stderr"].strip().splitlines()[-1][:200]))
    else:
        results.append(result_row("profile-qwen-reject", "profile", False,
                                  "nonzero exit but no profile-related message: %s"
                                  % r3.get("stderr", "")[-500:]))


# --------------------------------------------------------------------------
# bench mode
# --------------------------------------------------------------------------

def bench_engine_timing_or_wall(run, wall, ntok):
    t = run.get("timing")
    if t and t.get("prefill_tps"):
        return t["prefill_tps"], "engine"
    if wall > 0:
        return ntok / wall, "wall-fallback"
    return 0.0, "unknown"


def do_bench(ctx, results):
    have_time = shutil.which("/usr/bin/time") is not None
    pre256 = fixed_seq(255)    # 256 tokens incl. BOS
    pre2048 = fixed_seq(2047)  # 2048 tokens incl. BOS
    try:
        prefixes = render_prefixes(ctx)
        gprompt = prefixes["en"]["ids"][:128]
    except RuntimeError:
        # fall back to a fixed numeric prompt if template/tokenizer unavailable
        gprompt = fixed_seq(127)
    with open(os.path.join(ctx.artifacts, "bench_prompt_ids.csv"), "w") as f:
        f.write(",".join(str(x) for x in gprompt))
    n_dec = 256
    rows = []  # raw TSV rows (dicts)

    def one(mode, kind, toks, n, tag, teacher=None):
        dump = ctx.scratch("_bench_%s.f32" % tag)
        extra = ()
        env_extra = None
        if mode == "stream":
            extra = ("--stream", "--arena-gb", "4")
            env_extra = {"STRATA_METAL_CONTIG": "1"}
        argv = [ctx.engine, "--native", ctx.model, "--tokens",
                ",".join(str(int(x)) for x in toks),
                *(["--teacher", ",".join(str(int(x)) for x in teacher)] if teacher is not None else ["--n", str(n)]),
                "--max-context", str(MAX_CTX),
                "--dump-logits", dump] + list(extra)
        wall_t0 = time.monotonic()
        maxrss = ""
        if have_time:
            rc, out, err, wall = run_proc(["/usr/bin/time", "-l"] + argv, env_extra=env_extra)
            mt = re.search(r"maximum resident set size\s*[:=]?\s*(\d+)", err)
            if mt:
                maxrss = mt.group(1)  # bytes on macOS
        else:
            rc, out, err, wall = run_proc(argv, env_extra=env_extra)
        _ = time.monotonic() - wall_t0
        rec = {"mode": mode, "kind": kind,
               "ntok": len(toks) if kind.startswith("prefill") else (len(teacher) if teacher is not None else n),
               "wall_s": wall, "rc": rc, "maxrss_bytes": maxrss, "tag": tag}
        if rc != 0:
            rec.update({"ok": False, "note": "exit=%s err=%s" % (rc, (err or "")[-300:])})
            rows.append(rec)
            return rec
        timing = parse_timing(err)
        stream = parse_stream(err)
        gen = parse_gen(out)
        if teacher is not None and gen != list(teacher):
            rec.update({"ok": False, "note": "teacher echo mismatch: gen_len=%s" % (len(gen) if gen else 0)})
            rows.append(rec)
            return rec
        if timing:
            rec["eng_prefill_tps"] = timing["prefill_tps"]
            rec["eng_decode_tps"] = timing["decode_tps"]
        else:
            rec["eng_prefill_tps"] = ""
            rec["eng_decode_tps"] = ""
        if kind.startswith("prefill"):
            tps, src = bench_engine_timing_or_wall({"timing": timing}, wall, len(toks))
            rec["tps"] = tps
            rec["tps_src"] = src
        else:
            if timing and timing.get("decode_tps"):
                rec["tps"] = timing["decode_tps"]
                rec["tps_src"] = "engine"
            else:
                rec["tps"] = (len(gen) / wall) if (gen and wall > 0) else 0.0
                rec["tps_src"] = "wall-fallback"
            rec["gen_len"] = len(gen) if gen else 0
            rec["eos_pos"] = next((i for i, t in enumerate(gen or []) if t in (1, 106)), -1)
        if stream:
            rec.update({"arena_mib": stream["arena_mib"], "hits": stream["hits"],
                        "misses": stream["misses"], "reads": stream["reads"],
                        "read_mb": stream["read_mb"], "contig": stream["using_contig"]})
        else:
            rec.update({"arena_mib": "", "hits": "", "misses": "", "reads": "",
                        "read_mb": "", "contig": ""})
            if mode == "stream":
                rec["note"] = "missing `stream:` stats line"
        rec["ok"] = True
        rows.append(rec)
        return rec

    # warmups (excluded from medians); measured runs are interleaved, 3 each.
    one("resident", "prefill256", pre256, 0, "warm-res256")
    one("stream", "prefill256", pre256, 0, "warm-str256")
    # measured, interleaved, 3 each; fresh process every run ("每次退场" by construction)
    for i in range(1, 4):
        one("resident", "prefill256", pre256, 0, "r%d-res256" % i)
        one("stream", "prefill256", pre256, 0, "r%d-str256" % i)
    for i in range(1, 4):
        one("resident", "prefill2048", pre2048, 0, "r%d-res2048" % i)
        one("stream", "prefill2048", pre2048, 0, "r%d-str2048" % i)
    teacher256 = [1000 + ((i * 31) % 503) for i in range(n_dec)]  # fixed, non-special ids
    for i in range(1, 4):
        one("resident", "decode256", gprompt, n_dec, "r%d-resdec" % i, teacher=teacher256)
        one("stream", "decode256", gprompt, n_dec, "r%d-strdec" % i, teacher=teacher256)

    # dedicated memory run: live-pid vmmap sample during a long stream run
    memrec = live_mem_sample(ctx, pre2048)
    sysrec = sys_snapshot()

    # write raw TSV
    cols = ["tag", "mode", "kind", "ntok", "wall_s", "tps", "tps_src",
            "eng_prefill_tps", "eng_decode_tps", "gen_len", "eos_pos",
            "arena_mib", "hits", "misses", "reads", "read_mb", "contig",
            "maxrss_bytes", "rc", "note"]
    rawp = os.path.join(ctx.artifacts, "bench_raw.tsv")
    with open(rawp, "w") as f:
        f.write("\t".join(cols) + "\n")
        for rec in rows:
            f.write("\t".join(str(rec.get(c, "")) for c in cols) + "\n")
    # medians over measured (non-warm) successful runs
    medp = os.path.join(ctx.artifacts, "bench_median.tsv")
    medians = {}
    with open(medp, "w") as f:
        f.write("mode\tkind\tn\ttps_med\twall_med\tarena_mib_med\thits_med\tmisses_med\t"
                "reads_med\tread_mb_med\tmaxrss_med\n")
        for mode in ("resident", "stream"):
            for kind in ("prefill256", "prefill2048", "decode256"):
                sel = [r for r in rows if r.get("mode") == mode and r.get("kind") == kind
                       and not str(r.get("tag", "")).startswith("warm") and r.get("ok")]
                if not sel:
                    f.write("%s\t%s\t0\t\n" % (mode, kind))
                    medians[(mode, kind)] = None
                    continue
                def med(key):
                    vs = [float(x[key]) for x in sel if x.get(key) not in ("", None)]
                    return statistics.median(vs) if vs else ""
                line = "%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s" % (
                    mode, kind, len(sel), med("tps"), med("wall_s"), med("arena_mib"),
                    med("hits"), med("misses"), med("reads"), med("read_mb"), med("maxrss_bytes"))
                f.write(line + "\n")
                medians[(mode, kind)] = line
    with open(os.path.join(ctx.artifacts, "bench_sysinfo.txt"), "w") as f:
        f.write(sysrec)
    if memrec:
        with open(os.path.join(ctx.artifacts, "bench_vmmap.txt"), "w") as f:
            f.write(memrec)

    fails = [r for r in rows if not r.get("ok")]
    bad_stream = [r for r in rows if r.get("mode") == "stream"
                  and "missing `stream:`" in str(r.get("note", ""))]
    detail = "bench runs=%d failed=%d missing_stream_stats=%d" % (len(rows), len(fails), len(bad_stream))
    ok = not fails and not bad_stream
    results.append(result_row("bench", "bench", ok, detail,
                              {"raw_tsv": rawp, "median_tsv": medp,
                               "medians": {"%s/%s" % k: v for k, v in medians.items()}}))


def sys_snapshot():
    out = ["# sysinfo %s" % time.strftime("%Y-%m-%dT%H:%M:%S%z")]
    for argv in (["sysctl", "vm.swapusage"], ["memory_pressure", "-Q"], ["vm_stat"],
                 ["sw_vers"], ["df", "-h", "/"]):
        if shutil.which(argv[0]) is None:
            out.append("$ %s\n(not found)" % " ".join(argv))
            continue
        try:
            p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            out.append("$ %s\n%s" % (" ".join(argv), p.stdout.decode("utf-8", "replace")))
        except Exception as e:
            out.append("$ %s\n(failed: %s)" % (" ".join(argv), e))
    return "\n".join(out) + "\n"


def live_mem_sample(ctx, toks):
    """Extra stream run during which we sample `vmmap -summary <pid>` once on the
    live engine pid. Best-effort: returns text (possibly noting vmmap failure)."""
    if shutil.which("vmmap") is None or shutil.which("pgrep") is None:
        return "# vmmap/pgrep not available; skipped live sample\n"
    dump = ctx.scratch("_bench_mem.f32")
    tokcsv = ",".join(str(int(x)) for x in toks)
    argv = [ctx.engine, "--native", ctx.model, "--tokens", tokcsv,
            "--n", "64", "--max-context", str(MAX_CTX),
            "--dump-logits", dump, "--stream", "--arena-gb", "4"]
    env = dict(os.environ)
    env["STRATA_METAL_CONTIG"] = "1"
    try:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    except OSError as e:
        return "# mem-sample spawn failed: %s\n" % e
    lines = ["# live-mem sample cmd: %s" % " ".join(argv), "# engine pid: %d" % p.pid]
    try:
        # give prefill time to ramp, then sample once
        time.sleep(20)
        if p.poll() is None:
            try:
                q = subprocess.run(["vmmap", "-summary", str(p.pid)],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
                lines.append(q.stdout.decode("utf-8", "replace"))
            except Exception as e:
                lines.append("(vmmap failed: %s)" % e)
        else:
            lines.append("(engine already exited before vmmap; no sample)")
    finally:
        try:
            p.wait(timeout=1500)
        except Exception:
            p.kill()
    lines.append(sys_snapshot())
    return "\n".join(lines)


# --------------------------------------------------------------------------
# self-test (pure python, no binaries)
# --------------------------------------------------------------------------

def selftest():
    n = 0

    def eq(a, b, msg):
        if a != b:
            raise AssertionError("%s: %r != %r" % (msg, a, b))

    def close(a, b, tol, msg):
        if abs(a - b) > tol:
            raise AssertionError("%s: %r vs %r" % (msg, a, b))

    # cosine
    close(vec_cosine((1.0, 0.0), (1.0, 0.0)), 1.0, 1e-12, "cos identical")
    close(vec_cosine((1.0, 2.0), (2.0, 1.0)), 0.8, 1e-12, "cos 0.8")
    n += 1
    # kl of identical == 0; kl of shifted > 0 and asymmetric
    close(kl_ref_nat([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 0.0, 1e-9, "kl identical")
    k1 = kl_ref_nat([3.0, 1.0, 0.0], [1.0, 1.0, 1.0])
    k2 = kl_ref_nat([1.0, 1.0, 1.0], [3.0, 1.0, 0.0])
    assert k1 > 0 and k2 > 0 and abs(k1 - k2) > 1e-6, "kl asymmetry"
    n += 1
    # argmax/top2
    eq(argmax_top2([1.0, 5.0, 3.0])[:2], (1, 5.0), "argmax")
    eq(argmax_top2([1.0, 5.0, 3.0])[2], 3.0, "second")
    n += 1
    # compare_logits pass + each failure mode
    base = [float(i % 7 - 3) for i in range(VOCAB)]
    m = compare_logits(base, list(base))
    eq(m["ok"], True, "compare identical")
    eq(m["argmax_ref"], m["argmax_nat"], "argmax equal")
    tilted = list(base)
    tilted[m["argmax_ref"] + 1 if m["argmax_ref"] + 1 < VOCAB else 0] += 50.0
    m2 = compare_logits(base, tilted)
    eq(m2["ok"], False, "compare tilted must fail")
    assert "cosine" in m and "kl" in m
    n += 1
    # top1 not required when gap < 0.25: swap two near-equal maxima, keep rest same
    c = [0.0] * VOCAB
    c[10] = 5.0
    c[20] = 4.99  # gap 0.01 < 0.25
    d = list(c)
    d[10], d[20] = d[20], d[10]
    m3 = compare_logits(c, d)
    eq(m3["top1_required"], False, "gap gate")
    eq(m3["ok"], True, "near-tie top1 swap still passes")
    # but gap >= 0.25 forces equality (ref has a clear winner, nat picks another)
    f = [0.0] * VOCAB
    f[10] = 5.0
    f[20] = 4.0  # ref gap 1.0 >= 0.25
    g = list(f)
    g[20] = 6.0
    m4 = compare_logits(f, g)
    eq(m4["top1_required"], True, "gap gate 2")
    eq(m4["ok"], False, "clear top1 swap must fail")
    n += 1
    # fixed sequences per spec
    eq([2, 1000, 2000], [2, 1000, 2000], "s3")
    for nn in FIXED_NS:
        s = fixed_seq(nn)
        eq(len(s), nn + 1, "fixed len")
        eq(s[0], 2, "fixed bos")
        assert all(1000 <= x <= 1502 for x in s[1:]), "fixed range"
    n += 1
    # gen/timing/stream parsing incl. the exact required formats
    g = parse_gen("noise\ngen: 12 345 6\n")
    eq(g, [12, 345, 6], "gen parse")
    t = parse_timing("timing: load=12.34s prefill=256 tok in 5.67s (45.1 tok/s) "
                     "decode=256 tok in 8.90s (28.8 tok/s)\n")
    eq(t["prefill_n"], 256, "timing n")
    close(t["decode_tps"], 28.8, 1e-9, "timing tps")
    sline = ("stream: dense=123.45 MiB arena=1024.00 MiB contig=yes hits=100 misses=20 "
             "(hit=83.3%) pre_hits=5 pre_issued=6 reads=42 read_mb=12.50\n")
    st = parse_stream(sline)
    eq(st["using_contig"], True, "contig yes")
    eq(st["reads"], 42, "reads")
    close(st["read_mb"], 12.5, 1e-9, "readmb")
    eq(parse_stream("expert stream 5 windows: foo\n"), None, "legacy line rejected")
    n += 1
    # STRP round-trip incl. Qwen shape
    import tempfile
    td = tempfile.mkdtemp()
    pg = os.path.join(td, "g.strp")
    write_strp(pg, 30, 128, [(0, 0), (29, 127)])
    eq(read_strp(pg)[:3], (1, 30, 128), "strp gemma hdr")
    pq = os.path.join(td, "q.strp")
    write_strp(pq, 40, 256, [(39, 255)])
    eq(read_strp(pq)[:3], (1, 40, 256), "strp qwen hdr")
    n += 1
    exact = compare_trace([1.0, -2.0, 3.0], [1.0, -2.0, 3.0])
    eq(exact["ok"], True, "q trace exact")
    close(exact["max_abs"], 0.0, 0.0, "q trace exact max abs")
    changed = compare_trace([1.0, -2.0], [1.0, 2.0])
    eq(changed["ok"], True, "q trace different values measurable")
    close(changed["max_abs"], 4.0, 0.0, "q trace max abs")
    mismatch = compare_trace([1.0], [1.0, 2.0])
    eq(mismatch["ok"], False, "q trace size mismatch rejected")
    n += 1
    tail = trace_tail(struct.pack("<6f", 0.0, 1.0, 2.0, 3.0, 4.0, 5.0), 2, 1)
    eq(tail, struct.pack("<2f", 4.0, 5.0), "oracle last microbatch slice")
    n += 1
    print("selftest: %d groups passed" % n)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Gemma4 Metal acceptance (parity / SSD / profiles, or --bench).",
        epilog="Engine must emit on stderr: `timing: ...` and (for --stream) `stream: ...` "
               "lines exactly as documented in this file's docstring.")
    ap.add_argument("--model", required=False, default=None)
    ap.add_argument("--engine", required=False, default=None)
    ap.add_argument("--oracle", required=False, default=None)
    ap.add_argument("--artifacts", required=False, default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--q-diagnose", action="store_true",
                    help="compare same-input layer-0 raw Q and Qcur for GEMV vs Q-MM")
    ap.add_argument("--self-test", action="store_true",
                    help="run pure-python metric/parser self-checks only (no binaries)")
    args = ap.parse_args()
    if args.q_diagnose and (args.bench or args.self_test):
        ap.error("--q-diagnose cannot be combined with --bench or --self-test")
    if args.self_test:
        selftest()
        return 0
    for k in ("model", "engine", "oracle", "artifacts"):
        if not getattr(args, k):
            ap.error("--%s is required" % k)
    ctx = Ctx(args)
    check_files(ctx)
    if args.q_diagnose:
        try:
            report = do_q_diagnose(ctx)
        except (OSError, RuntimeError, ValueError) as ex:
            report = {"diagnostic_complete": False, "error": str(ex), "results": []}
        path = os.path.join(ctx.artifacts, "qmm_diagnostic_summary.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=1, default=str)
        for r in report.get("results", []):
            print("[%s] %s same_attn_norm=%s raw_q_max_abs=%s qcur_gemv_rel_l2=%s qcur_qmm_rel_l2=%s" % (
                "TRACE" if r["diagnostic_complete"] else "FAIL", r["case"],
                r["same_attn_norm_gemv_qmm"], r["raw_q_gemv_vs_qmm"].get("max_abs"),
                r["qcur_gemv_vs_oracle"].get("rel_l2"),
                r["qcur_qmm_vs_oracle"].get("rel_l2")))
        print("q-diagnostic: %s; artifacts: %s" % (
            "COMPLETE" if report["diagnostic_complete"] else "FAILED", path))
        return 0 if report["diagnostic_complete"] else 1
    t0 = time.monotonic()
    results = []
    if args.bench:
        do_bench(ctx, results)
    else:
        do_parity(ctx, results, sys.stdout)
        do_ssd(ctx, results)
        do_profiles(ctx, results)
    # write artifacts
    res_tsv = os.path.join(ctx.artifacts,
                            "bench_results.tsv" if args.bench else "check_gemma4_results.tsv")
    with open(res_tsv, "w") as f:
        f.write("case\tkind\tok\tdetail\n")
        for r in results:
            d = str(r.get("detail", "")).replace("\t", " ").replace("\n", " | ")
            f.write("%s\t%s\t%s\t%s\n" % (r["case"], r["kind"], r["ok"], d))
    summary = {"mode": "bench" if args.bench else "parity",
               "model": ctx.model, "engine": ctx.engine, "oracle": ctx.oracle,
               "elapsed_s": round(time.monotonic() - t0, 1),
               "thresholds": {"vocab": VOCAB, "cosine_min": COS_MIN,
                              "kl_max": KL_MAX, "top1_gap": TOP1_GAP,
                              "max_context": MAX_CTX},
               "required_engine_stats": [
                   "timing: load=%.2fs prefill=%zu tok in %.2fs (%.1f tok/s) "
                   "decode=%d tok in %.2fs (%.1f tok/s)",
                   "stream: dense=%.2f MiB arena=%.2f MiB contig=yes|no hits=%llu "
                   "misses=%llu (hit=%.1f%%) pre_hits=%llu pre_issued=%llu "
                   "reads=%llu read_mb=%.2f"],
               "results": results}
    with open(os.path.join(ctx.artifacts,
                            "bench_summary.json" if args.bench else "check_gemma4_summary.json"),
              "w") as f:
        json.dump(summary, f, indent=1, default=str)
    npass = sum(1 for r in results if r["ok"])
    nfail = len(results) - npass
    print("== check_gemma4 %s: %d passed, %d failed, %d total (%.0fs) ==" % (
        summary["mode"], npass, nfail, len(results), time.monotonic() - t0))
    for r in results:
        print("[%s] %-22s %-8s %s" % ("PASS" if r["ok"] else "FAIL", r["case"], r["kind"],
                                      str(r.get("detail", ""))[:220]))
    print("artifacts: %s" % ctx.artifacts)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
