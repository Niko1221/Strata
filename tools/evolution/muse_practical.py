"""Matched Muse generation tasks. No model-generated HTML or JS is executed."""
import argparse
import ast
import hashlib
import json
import operator
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

from muse_compare import execute

SOURCE = "https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907"
PAGODA_SHA = "0221b0589379ba83a6c0b9d5ed9f1de2e129c78ba26b6d289414d6bcb4324dc1"
PELICAN = "Generate an SVG of a pelican riding a bicycle. Return only the complete standalone SVG."
PYTHON = """Implement a Python function parking_fee(minutes) returning an integer number of yen.
Negative minutes return -1. Each complete 24 hours costs 1500 yen. For the remaining
minutes, the first 15 minutes are free, then each started 30 minutes costs 200 yen,
capped at 1500 yen per day. Return just the Python function. Use integer arithmetic,
if statements and local variables. No imports, loops or calls."""
LIMITS = {"python": 512, "pelican": 3072, "pagoda": 8192}


def tasks(path):
    text = path.read_bytes()
    if hashlib.sha256(text).hexdigest() != PAGODA_SHA:
        raise ValueError("Pagoda prompt differs from the pinned public text")
    return {"python": PYTHON, "pelican": PELICAN, "pagoda": text.decode()}


def prompts(model, cases):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal" / "tools"))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer
    meta = GGUFFile(model).metadata
    tk = Tokenizer.from_gguf(model)
    src = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", meta["tokenizer.chat_template"])
    template = ImmutableSandboxedEnvironment().from_string(src)
    result = {}
    for name, prompt in cases.items():
        text = template.render(messages=[dict(role="user", content=prompt)],
                               reasoning_effort="low", add_generation_prompt=True)
        if not text.endswith("<|start|>assistant"):
            raise ValueError("unexpected Muse chat template")
        text += " to=user<|message|>"
        ids = tk.encode(text, parse_special=True)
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
    match = re.fullmatch(r"\s*`{3}\w*\s*\n(.*?)\n\s*`{3}\s*", text, re.S)
    source = match[1] if match else text.strip()
    try:
        if name == "python":
            return python_checks(source)
        if name == "pelican":
            if "<!" in source.upper():
                raise ValueError("SVG declaration rejected")
            root = ElementTree.fromstring(source)
            tags = [el.tag.split("}")[-1] for el in root.iter()]
            return {"svg_root": tags[0] == "svg", "elements": len(tags), "visual_review": "pending"}
        return {"closed_html": "</html>" in source.lower(), "script": "<script" in source.lower(),
                "visual_review": "pending"}
    except (SyntaxError, ValueError, ElementTree.ParseError, ArithmeticError, NameError,
            TypeError, RecursionError) as exc:
        return {"check_error": str(exc)[:200]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "dense", "moe", "pagoda", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--julietta", type=Path)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--qsa-index", help="shared packed index or off, default adjacent muse.qsa")
    ap.add_argument("--prepare", action="store_true")
    args = ap.parse_args()
    cases = tasks(args.pagoda)
    tk, requests = prompts(args.dense, cases)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"requests.json").write_text(json.dumps(requests))
    print({k: len(v[0]) for k, v in requests.items()}, flush=True)
    if args.prepare:
        return
    if prompts(args.moe, cases)[1] != requests:
        raise ValueError("model prompt mismatch")
    arms = {"dense": args.dense, "moe": args.moe}
    if args.julietta:
        arms["julietta"] = args.moe
    scores = {}
    baseline = {}
    for arm, model in arms.items():
        flags = ["--gpus", args.gpus, "--ram-budget-mib", "12288"]
        if args.qsa_index:
            flags.extend(["--qsa-index", args.qsa_index])
        if arm == "julietta":
            flags.extend(["--julietta-layer0", str(args.julietta)])
        rows = execute(args.engine, model, flags, list(requests.values()), args.output/arm,
                       len(tk.tokens), ctx=12288)
        log = (args.output/f"{arm}.log").read_text(encoding="utf-8", errors="replace")
        if arm == "julietta" and "Julietta top-3 active on layer 0" not in log:
            raise ValueError("Julietta dispatch was not confirmed")
        scores[arm] = {}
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


if __name__ == "__main__":
    main()
