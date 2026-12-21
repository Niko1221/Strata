"""Matched Muse generation tasks. No model-generated HTML or JS is executed."""
import argparse
import os
import ast
import hashlib
import json
import operator
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

from muse_compare import DENSE_SHA, digest, draft_counts, execute
from muse_kl import compare
from muse_weight_io import model_io

COMPACT_SHA = "1b0eab75402a573023e402fba294f933d89f4032950377987d74ab2260816dd2"
QSA_SHA = "6a02b82f7358457c283e3f8273013644b3778cf10bc0aac7bcfe85774287abba"

SOURCE = "https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907"
PAGODA_SHA = "0221b0589379ba83a6c0b9d5ed9f1de2e129c78ba26b6d289414d6bcb4324dc1"
PELICAN = "Generate an SVG of a pelican riding a bicycle. Return only the complete standalone SVG."
PYTHON = """Implement a Python function parking_fee(minutes) returning an integer number of yen.
Negative minutes return -1. Each complete 24 hours costs 1500 yen. For the remaining
minutes, the first 15 minutes are free, then each started 30 minutes costs 200 yen,
capped at 1500 yen per day. Return just the Python function. Use integer arithmetic,
if statements and local variables. No imports, loops or calls."""
ARITHMETIC = "1+1は何ですか？答えは半角の数字1文字だけで返してください。"
LIMITS = {"arithmetic_ja": 8, "python": 512, "pelican": 3072, "pagoda": 8192}


def tasks(path):
    text = path.read_bytes()
    if hashlib.sha256(text).hexdigest() != PAGODA_SHA:
        raise ValueError("Pagoda prompt differs from the pinned public text")
    return {"arithmetic_ja": ARITHMETIC, "python": PYTHON, "pelican": PELICAN, "pagoda": text.decode()}


@model_io()
def prompts(model, cases):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal" / "tools"))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer
    meta = GGUFFile(model).metadata
    tk = Tokenizer.from_gguf(model)
    src = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", meta["tokenizer.chat_template"])
    bos = "<|begin_of_text|>"
    bos_id = meta["tokenizer.ggml.bos_token_id"]
    if tk.special_tokens.get(bos) != bos_id:
        raise ValueError("Unexpected Muse BOS mapping")
    template = ImmutableSandboxedEnvironment().from_string(src)
    result = {}
    for name, prompt in cases.items():
        text = template.render(bos_token=bos, messages=[dict(role="user", content=prompt)],
                               reasoning_effort="low", add_generation_prompt=True)
        if not text.endswith("<|start|>assistant"):
            raise ValueError("unexpected Muse chat template")
        text += " to=user<|message|>"
        ids = tk.encode(text, parse_special=True)
        if not ids or ids[0] != bos_id or ids.count(bos_id) != 1:
            raise ValueError("Invalid Muse beginning of text")
        if tk.decode(ids) != text:
            raise ValueError("prompt did not round trip")
        result[name] = (ids, LIMITS[name])
    return tk, result


def python_checks(source):
    # Accept only a straight-line integer function with branches. Disallow
    # attributes, calls, loops, subscripts, decorators and arbitrary constants.
    tree = ast.parse(source)
    allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Name,
               ast.Load, ast.Store, ast.Constant, ast.If, ast.IfExp, ast.Return,
               ast.Assign, ast.AugAssign, ast.Compare, ast.UnaryOp, ast.BinOp,
               ast.UAdd, ast.USub, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod,
               ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
    nodes = list(ast.walk(tree))
    if len(nodes) > 300 or any(type(n) not in allowed for n in nodes):
        raise ValueError("unsupported Python syntax")
    if len(tree.body) != 1 or sum(isinstance(n, ast.FunctionDef) for n in nodes) != 1:
        raise ValueError("expected a single function")
    f = tree.body[0]
    if (not isinstance(f, ast.FunctionDef) or f.name != "parking_fee" or f.decorator_list
            or f.returns or f.args.defaults or f.args.kwonlyargs or f.args.posonlyargs
            or f.args.vararg or f.args.kwarg or len(f.args.args) != 1 or f.args.args[0].annotation):
        raise ValueError("unsupported signature")
    if any(isinstance(n, ast.Constant) and (type(n.value) is not int or abs(n.value) > 10**9)
           for n in nodes):
        raise ValueError("only small integer constants are allowed")
    # Interpret the allowed AST directly. Never run generated source on the host.
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.UAdd: operator.pos,
           ast.USub: operator.neg, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}

    def apply(op, *args):
        result = ops[type(op)](*args)
        if result.bit_length() > 128:
            raise ValueError("numeric limit exceeded")
        return result

    def expr(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name) and n.id in scope:
            return scope[n.id]
        if isinstance(n, ast.UnaryOp):
            return apply(n.op, expr(n.operand))
        if isinstance(n, ast.BinOp):
            return apply(n.op, expr(n.left), expr(n.right))
        if isinstance(n, ast.IfExp):
            return expr(n.body if expr(n.test) else n.orelse)
        if isinstance(n, ast.Compare):
            x = expr(n.left)
            for op, item in zip(n.ops, n.comparators):
                y = expr(item)
                if not apply(op, x, y):
                    return False
                x = y
            return True
        raise ValueError("unsupported expression")

    def block(stmts):
        for stmt in stmts:
            if isinstance(stmt, ast.Return):
                return expr(stmt.value)
            if isinstance(stmt, ast.If):
                value = block(stmt.body if expr(stmt.test) else stmt.orelse)
                if value is not None:
                    return value
            elif isinstance(stmt, ast.Assign):
                value = expr(stmt.value)
                for target in stmt.targets:
                    if not isinstance(target, ast.Name):
                        raise ValueError("invalid target")
                    scope[target.id] = value
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                scope[stmt.target.id] = apply(stmt.op, expr(stmt.target), expr(stmt.value))
            else:
                raise ValueError("unsupported statement")
        return None

    values = [-5, -1, 0, 1, 14, 15, 16, 44, 45, 46, 225, 226, 255, 1439,
              1440, 1441, 1455, 1456, 2879, 2880, 4321, 100000]
    passed = 0
    for minutes in values:
        days, tail = divmod(minutes, 1440)
        fee = -1 if minutes < 0 else 1500*days + min(1500, 200*((max(0, tail-15)+29)//30))
        scope = {f.args.args[0].arg: minutes}
        got = block(f.body)
        passed += type(got) is int and got == fee
    return {"tests_passed": passed, "tests": len(values)}


def assess(name, text):
    if name == "arithmetic_ja":
        return {"correct": text.strip() == "2"}
    match = re.fullmatch(r"\s*`{3}\w*\s*\n(.*?)\n\s*`{3}\s*", text, re.S)
    source = match[1] if match else text.strip()
    try:
        if name == "python":
            return python_checks(source)
        if name == "pelican":
            # Comments are common in standalone SVG. Reject DTDs, entities
            # and other declarations before parsing. XML syntax still applies.
            if re.search(r"<!(?!--)", source):
                raise ValueError("SVG declaration rejected")
            root = ElementTree.fromstring(source)
            tags = [el.tag.split("}")[-1] for el in root.iter()]
            return {"svg_root": tags[0] == "svg", "elements": len(tags), "visual_review": "pending"}
        return {"closed_html": "</html>" in source.lower(), "script": "<script" in source.lower(),
                "visual_review": "pending"}
    except (SyntaxError, ValueError, ElementTree.ParseError, ArithmeticError, NameError,
            TypeError, RecursionError) as exc:
        return {"check_error": str(exc)[:200]}


def shared_index(dense, moe, option):
    if option == "off":
        return "off"
    if option and option != "auto":
        paths = [Path(option)]
    else:
        paths = list(dict.fromkeys(p.parent / "muse.qsa" for p in (dense, moe)))
        paths = [p for p in paths if p.is_file()]
        if not paths:
            return "off"
    if any(digest(p) != QSA_SHA for p in paths):
        raise ValueError("QSA digest differs from the pinned index")
    return str(paths[0].resolve(strict=True))


def identities(args):
    hashes = {}
    for name, path, expected in (("dense", args.dense, DENSE_SHA), ("moe", args.moe, COMPACT_SHA)):
        hashes[name] = digest(path)
        if hashes[name] != expected:
            raise ValueError(f"{name} digest mismatch, refusing inference")
    hashes["engine"] = digest(args.engine)
    if args.julietta:
        hashes["julietta"] = digest(args.julietta)
    if getattr(args, "draft", None):
        hashes["draft"] = digest(args.draft)
    return hashes


def prompt_parity(output, arm, cases, vocab):
    # Each row precedes the first generated token for a shared prompt.
    dense = output / "dense.f32"
    other = output / (arm + ".f32")
    if dense.stat().st_size != 4 * vocab * len(cases):
        raise ValueError("unexpected prompt count")
    return compare(dense, other, vocab, row_names=cases)


def practical_complete(result):
    """Machine checks only. Visual fidelity requires review of both outputs."""
    items = [result[name] for name in LIMITS]
    if not all(r["stopped"] and r["same_as_dense"] and r["output_count"] > 1 for r in items):
        return False
    arithmetic, code, svg, html = [r["checks"] for r in items]
    parity = result["prompt_logits"]
    return (parity["passed"] and parity["rows"] == parity["exact_rows"] == 4
            and parity["max_kl"] == 0 and arithmetic.get("correct") is True
            and code.get("tests_passed") == code.get("tests") == 22
            and svg.get("svg_root") is True and html.get("closed_html") is True
            and html.get("script") is True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "dense", "moe", "pagoda", "output"):
        ap.add_argument(name, type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--julietta", type=Path, help="experimental top-3 layer-zero router")
    group.add_argument("--draft", "--julietta-draft", type=Path, help="target-verified GPU proposals")
    ap.add_argument("--pagoda-tokens", type=int, default=LIMITS["pagoda"],
                    help="raise the output cap to finish a long response, never lower the reference limit")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--qsa-index", default=os.getenv("STRATA_MUSE_QSA_INDEX") or None,
                    help="shared packed index or off, default STRATA_MUSE_QSA_INDEX or adjacent muse.qsa")
    ap.add_argument("--prepare", action="store_true")
    args = ap.parse_args()
    if not LIMITS["pagoda"] <= args.pagoda_tokens <= 32768:
        ap.error("--pagoda-tokens must be in [8192, 32768]")
    cases = tasks(args.pagoda)
    if not args.prepare:
        hashes = identities(args)
    tk, requests = prompts(args.dense, cases)
    def set_limit(rows):
        rows["pagoda"] = (rows["pagoda"][0], args.pagoda_tokens)
        return rows

    set_limit(requests)
    ctx = max(12288, max(len(ids)+limit for ids, limit in requests.values()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"requests.json").write_text(json.dumps(requests))
    print({k: len(v[0]) for k, v in requests.items()}, flush=True)
    if args.prepare:
        return
    index = shared_index(args.dense, args.moe, args.qsa_index)
    hashes["qsa"] = QSA_SHA if index != "off" else None
    (args.output/"sha256.json").write_text(json.dumps(hashes, indent=2))
    if set_limit(prompts(args.moe, cases)[1]) != requests:
        raise ValueError("model prompt mismatch")
    arms = {"dense": args.dense, "moe": args.moe}
    if args.julietta:
        arms["julietta"] = args.moe
    if args.draft:
        arms["draft"] = args.moe
    scores = {}
    baseline = {}
    for arm, model in arms.items():
        flags = ["--gpus", args.gpus, "--ram-budget-mib", "12288"]
        flags.extend(["--qsa-index", index])
        if arm == "julietta":
            flags.extend(["--julietta-layer0", str(args.julietta)])
        if arm == "draft":
            flags.extend(["--julietta-draft", str(args.draft)])
        rows = execute(args.engine, model, flags, list(requests.values()), args.output/arm,
                       len(tk.tokens), dump=True, ctx=ctx)
        log = (args.output/f"{arm}.log").read_text(encoding="utf-8", errors="replace")
        if arm == "julietta" and "Julietta top-3 active on layer 0" not in log:
            raise ValueError("Julietta dispatch was not confirmed")
        if index != "off" and sum(map(int, re.findall(r"Muse QSA loaded (\d+) layers", log))) != 13:
            raise ValueError("QSA activation was not confirmed for 13 layers")
        scores[arm] = {"prompt_logits": prompt_parity(args.output, arm, requests, len(tk.tokens))}
        scores[arm]["draft_mode"] = "lookup" if os.environ.get("STRATA_MUSE_LOOKUP") == "1" else "off"
        if arm == "draft":
            scores[arm]["draft"] = draft_counts(log)
            scores[arm]["draft_mode"] = "julietta:" + hashes["draft"]
        for (name, (ids, limit)), row in zip(requests.items(), rows):
            tokens = row["tokens"]
            stop = tokens[-1] in (tk.special_ids["tokenizer.ggml.eos_token_id"],
                                  tk.special_ids["tokenizer.ggml.eot_token_id"])
            text = tk.decode(tokens[:-1] if stop else tokens)
            (args.output/f"{arm}-{name}.txt").write_text(text, encoding="utf-8")
            baseline.setdefault(name, tokens)
            scores[arm][name] = dict(input_count=len(ids), output_count=len(tokens), stopped=stop,
                same_as_dense=baseline[name] == tokens, prefill_tps=1000*len(ids)/row["pp_ms"],
                decode_tps=1000*(len(tokens)-1)/row["tg_ms"] if row["tg_ms"] else None,
                checks=assess(name, text))
        (args.output/f"{arm}.json").write_text(json.dumps(scores[arm], indent=2))
        print(arm, scores[arm], flush=True)
    return 0 if all(map(practical_complete, scores.values())) else 1


if __name__ == "__main__":
    raise SystemExit(main())
