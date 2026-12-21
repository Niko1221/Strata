#!/usr/bin/env python3
"""ggml_similarity.py - how much of our code is token-for-token the same as a reference tree (llama.cpp / ggml at a pin).

usage: ggml_similarity.py --ref DIR [--ref DIR ...] [--root REPO] [--out report.tsv] [--k-exact 12] [--k-norm 20] [--df-max 12]
                          [--min-derived 1] [--files-from LIST]

Needs numpy.  The reference tree is a llama.cpp checkout (or any tree) given with --ref: it is not part of the repo any more (the vendored
copies are being removed), so a run needs one.  Nothing is written to the reference or to the repo.

Method (normalised token shingles, no text is compared):
  1. Both trees are tokenised (C / C++ / CUDA / Metal / Python): comments are dropped, whitespace is dropped, strings are kept.
  2. Two views of the token stream: EXACT (every token as it is) and NORM (every identifier that is not a keyword or a `__` intrinsic becomes
     one token, so a copy whose names were changed still matches).  Numbers stay as they are in both views.
  3. Every window of k tokens (k-exact 12, k-norm 20) is hashed.  A window of ours is MATCHED when its hash is in the reference.
     Windows that occur in more than --df-max of OUR files are boilerplate (the usual loop headers, includes) and never count.
  4. A token is COVERED when it lies in a matched window.  A line is DERIVED when at least 60 % of its tokens (and at least 4) are covered.
A covered run shorter than --min-run (60) tokens is idiom noise and is dropped before "cov" and the derived lines are computed.
Per file the report gives: tokens, covered share of both views, derived lines, the reference file that matches most, and whether the file
carries a provenance marker (adapted / transcribed / ... llama.cpp / ggml, "The ggml authors").  Files with derived lines and no marker are the
ones the grep inventory could not see.

A file of ours that is an exact or renamed copy of reference code scores near 1.0.  Our own code scores near 0 (a few lines of idiom).
Short copies (under about 12 tokens, a one-line expression) are below what the method can see; a reordered or rewritten body is not a match.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

CODE_EXT = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".inc", ".inl", ".metal", ".mm", ".m", ".py", ".hip", ".cl"}
SKIP_DIRS = {".git", "node_modules", "third_party", "build", "build-cpu", "dist", "__pycache__", "docs", "bench-results", ".venv", "venv"}
MARKER = re.compile(r"\b(adapted|transcribed|transcription|specialized|ported|derived|copied|verbatim|translated|lifted)\b[^.\n]{0,80}"
                    r"(llama\.cpp|ggml|vecdotq|ggml-common|ggml-quants)|(llama\.cpp|ggml)\b[^.\n]{0,60}\b(transcribed|verbatim|adapted|ported)\b"
                    r"|The ggml authors|Georgi Gerganov|Copyright[^\n]{0,20}ggml", re.I)

_C_TOK = re.compile(r"""
   (?P<lc>//[^\n]*)
 | (?P<bc>/\*.*?\*/)
 | (?P<str>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
 | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
 | (?P<num>0[xX][0-9a-fA-F]+[uUlL]*|\d+\.?\d*(?:[eE][-+]?\d+)?[fFuUlL]*|\.\d+(?:[eE][-+]?\d+)?[fF]?)
 | (?P<op>->|::|\+\+|--|<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^~!<>=?:;,.(){}\[\]\#@])
""", re.X | re.S)
_P_TOK = re.compile(r'''
   (?P<lc>\#[^\n]*)
 | (?P<str>"""(?:.|\n)*?"""|\'\'\'(?:.|\n)*?\'\'\'|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
 | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
 | (?P<num>0[xX][0-9a-fA-F]+|\d+\.?\d*(?:[eE][-+]?\d+)?)
 | (?P<op>\*\*|//|->|<<|>>|<=|>=|==|!=|[-+*/%&|^~!<>=:;,.(){}\[\]@])
''', re.X)

KEYWORDS = frozenset("""
alignas alignof asm auto bool break case catch char class const constexpr const_cast continue default delete do double else enum explicit
extern false float for friend goto if inline int long mutable namespace new noexcept nullptr operator private protected public register
reinterpret_cast return short signed sizeof static static_assert static_cast struct switch template this throw true try typedef typeid
typename union unsigned using virtual void volatile while
int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t size_t ssize_t ptrdiff_t intptr_t uintptr_t half half2 float2 float4 int2 int4
uint2 uint4 uchar4 char4 dim3 nullptr_t
define include ifdef ifndef endif else elif if undef pragma defined error warning
def lambda import from as in not and or is None True False pass yield with raise del global assert elif except finally self
""".split())


def tokenize(text, py=False):
    """-> (exact token strings, is-identifier flags, line numbers) with comments and white space dropped."""
    rx = _P_TOK if py else _C_TOK
    toks, isid, lines = [], [], []
    line, prev = 1, 0
    for m in rx.finditer(text):
        k = m.lastgroup
        line += text.count("\n", prev, m.start())
        prev = m.start()
        if k in ("lc", "bc"):
            continue
        t = m.group()
        toks.append(t)
        isid.append(k == "id")
        lines.append(line)
    return toks, isid, lines


class Vocab:
    def __init__(self):
        self.d = {}

    def ids(self, toks):
        d = self.d
        return np.fromiter((d.setdefault(t, len(d)) for t in toks), dtype=np.uint64, count=len(toks))


def views(vocab, toks, isid):
    """(exact ids, norm ids): in NORM every identifier that is not a keyword and does not start with __ is one token."""
    ex = vocab.ids(toks)
    nm_toks = [("\0I" if i and t not in KEYWORDS and not t.startswith("__") else t) for t, i in zip(toks, isid)]
    nm_toks = [("\0S" if t[:1] in "\"'" and len(t) > 1 else t) for t in nm_toks]
    return ex, vocab.ids(nm_toks)


_P = np.uint64(0x9E3779B97F4A7C15)


def kgram_hashes(a, k):
    n = len(a) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            h = h * _P + (a[j:j + n] + np.uint64(1))
    return h


def walk(root, exts=CODE_EXT, skip=SKIP_DIRS, top=None):
    out = []
    for base in (top or [""]):
        for dp, dn, fn in os.walk(os.path.join(root, base)):
            dn[:] = [d for d in dn if d not in skip]
            for f in fn:
                if os.path.splitext(f)[1].lower() in exts:
                    out.append(os.path.join(dp, f))
    return sorted(out)


def read(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8", "replace")


class Ref:
    """Hashes of every window of the reference trees, both views, with the file each came from."""

    def __init__(self, dirs, k_exact, k_norm, vocab):
        self.k = {"exact": k_exact, "norm": k_norm}
        self.files = []
        hs = {"exact": [], "norm": []}
        fs = {"exact": [], "norm": []}
        for d in dirs:
            for p in walk(d, skip={".git", "node_modules", "__pycache__"}):
                toks, isid, _ = tokenize(read(p), py=p.endswith(".py"))
                if len(toks) < 16:
                    continue
                fi = len(self.files)
                self.files.append(os.path.relpath(p, d).replace("\\", "/"))
                ex, nm = views(vocab, toks, isid)
                for name, a in (("exact", ex), ("norm", nm)):
                    h = kgram_hashes(a, self.k[name])
                    hs[name].append(h)
                    fs[name].append(np.full(len(h), fi, dtype=np.int32))
        self.h, self.f = {}, {}
        for name in hs:
            h = np.concatenate(hs[name]) if hs[name] else np.zeros(0, dtype=np.uint64)
            f = np.concatenate(fs[name]) if fs[name] else np.zeros(0, dtype=np.int32)
            order = np.argsort(h, kind="stable")
            h, f = h[order], f[order]
            keep = np.ones(len(h), dtype=bool)
            keep[1:] = h[1:] != h[:-1]
            self.h[name], self.f[name] = h[keep], f[keep]

    def lookup(self, name, h):
        r = self.h[name]
        if len(r) == 0 or len(h) == 0:
            return np.zeros(len(h), dtype=bool), np.zeros(len(h), dtype=np.int32)
        i = np.searchsorted(r, h)
        i[i >= len(r)] = len(r) - 1
        hit = r[i] == h
        return hit, self.f[name][i]


def scan(ref_dirs, files, k_exact=12, k_norm=20, df_max=12, progress=None, min_run=60):
    """-> {path: stats} for our files.  stats: tokens, lines, cov_exact, cov_norm, cov (union), derived_lines, best (ref file), marker."""
    vocab = Vocab()
    ref = Ref(ref_dirs, k_exact, k_norm, vocab)
    if progress:
        progress("reference: %d files, %d exact + %d norm windows" % (len(ref.files), len(ref.h["exact"]), len(ref.h["norm"])))
    ours = {}
    df = {"exact": {}, "norm": {}}
    for p in files:
        text = read(p)
        toks, isid, lines = tokenize(text, py=p.endswith(".py"))
        ex, nm = views(vocab, toks, isid)
        rec = {"text_marker": bool(MARKER.search(text)), "nlines": text.count("\n") + 1, "tokens": len(toks),
               "lines_of_tok": np.asarray(lines, dtype=np.int32)}
        for name, a in (("exact", ex), ("norm", nm)):
            k = ref.k[name]
            h = kgram_hashes(a, k)
            rec["h_" + name] = h
            df[name].setdefault("parts", []).append(np.unique(h))
        ours[p] = rec
    dfa = {}
    for name in ("exact", "norm"):
        parts = df[name].get("parts", [])
        allh = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
        uh, cnt = np.unique(allh, return_counts=True)
        dfa[name] = (uh, cnt)
    out = {}
    for p, rec in ours.items():
        n = rec["tokens"]
        cov = np.zeros(n, dtype=bool)
        covs = {}
        best = {}
        for name in ("exact", "norm"):
            k = ref.k[name]
            h = rec["h_" + name]
            if len(h) == 0:
                covs[name] = 0.0
                continue
            hit, fidx = ref.lookup(name, h)
            if df_max:
                uh, cnt = dfa[name]
                dfv = cnt[np.searchsorted(uh, h)]
                hit &= dfv <= df_max
            c = np.zeros(n + 1, dtype=np.int32)
            starts = np.nonzero(hit)[0]
            np.add.at(c, starts, 1)
            np.add.at(c, starts + k, -1)
            cv = np.cumsum(c[:n]) > 0
            cov |= cv
            covs[name] = float(cv.mean()) if n else 0.0
            for fi in fidx[hit]:
                best[fi] = best.get(fi, 0) + 1
        if min_run and n:
            # idiom noise is short: keep only covered runs of at least min_run tokens (a copied function is hundreds)
            d = np.diff(np.concatenate(([0], cov.astype(np.int8), [0])))
            s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            cov = np.zeros(n, dtype=bool)
            for a0, b0 in zip(s, e):
                if b0 - a0 >= min_run:
                    cov[a0:b0] = True
        lt = rec["lines_of_tok"]
        derived = 0
        dl = []
        if n:
            tot = np.bincount(lt)
            cvl = np.bincount(lt, weights=cov.astype(np.float64), minlength=len(tot))
            mask = (tot >= 4) & (cvl >= 0.6 * tot)
            derived = int(mask.sum())
            dl = [int(i) for i in np.nonzero(mask)[0]]
        top = max(best.items(), key=lambda kv: kv[1])[0] if best else None
        out[p] = {"tokens": n, "lines": rec["nlines"], "cov_exact": covs.get("exact", 0.0), "cov_norm": covs.get("norm", 0.0),
                  "cov": float(cov.mean()) if n else 0.0, "derived_lines": derived, "derived_line_numbers": dl,
                  "best": ref.files[top] if top is not None else "", "marker": rec["text_marker"]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", action="append", required=True, help="a reference tree (llama.cpp checkout, or a vendored copy); repeatable")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--top", action="append", default=None, help="folders of --root to scan (default: engine terminal tools app)")
    ap.add_argument("--files-from", default=None, help="a file with one path (relative to --root) per line instead of walking")
    ap.add_argument("--out", default=None)
    ap.add_argument("--k-exact", type=int, default=12)
    ap.add_argument("--k-norm", type=int, default=20)
    ap.add_argument("--df-max", type=int, default=12)
    ap.add_argument("--min-run", type=int, default=60, help="a covered run shorter than this many tokens is idiom noise and does not count")
    ap.add_argument("--min-derived", type=int, default=1, help="list only files with at least this many derived lines")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    if a.files_from:
        files = [os.path.join(root, ln.strip()) for ln in open(a.files_from) if ln.strip()]
    else:
        files = walk(root, top=a.top or ["engine", "terminal", "tools", "app"])
    res = scan(a.ref, files, a.k_exact, a.k_norm, a.df_max, progress=lambda s: print(s, file=sys.stderr), min_run=a.min_run)
    rows = sorted(res.items(), key=lambda kv: -kv[1]["derived_lines"])
    lines = ["path\ttokens\tlines\tcov_exact\tcov_norm\tcov\tderived_lines\tmarker\tbest_ref"]
    for p, r in rows:
        if r["derived_lines"] < a.min_derived:
            continue
        lines.append("%s\t%d\t%d\t%.3f\t%.3f\t%.3f\t%d\t%s\t%s" % (os.path.relpath(p, root).replace("\\", "/"), r["tokens"], r["lines"], r["cov_exact"],
                                                                    r["cov_norm"], r["cov"], r["derived_lines"], "Y" if r["marker"] else "-", r["best"]))
    text = "\n".join(lines) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    print("%d files scanned, %d with derived lines, %d of those without a provenance marker"
          % (len(res), sum(1 for r in res.values() if r["derived_lines"] >= a.min_derived),
             sum(1 for r in res.values() if r["derived_lines"] >= a.min_derived and not r["marker"])), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
