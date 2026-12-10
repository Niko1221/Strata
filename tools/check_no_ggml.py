#!/usr/bin/env python3
"""check_no_ggml.py: the release check that Strata holds no ggml / llama.cpp code it has not declared.  Two looks, next to tools/check_no_mmq.py.

  binaries   check_no_ggml.py [--dense-mmq-allowed] [--nm NM] [--allow FILE] <binary or library> ...
  sources    check_no_ggml.py --sources [--root DIR] [--allowlist FILE] [--write-allowlist] [--similar-ref DIR ...]

BINARIES.  For every file: the raw bytes (a Windows .exe keeps its strings without a symbol table) and, where nm exists, the symbol table.
Every token that holds `ggml`, `GGML`, `llama_`, `llama.cpp`, `LLAMA_` or `mtmd` is looked at:
  - a FORBIDDEN token is ggml's runtime or llama.cpp's API (ggml_vec_dot, GGML_ASSERT, mul_mat_q, ggml_backend*, ggml_graph*, ggml_cuda_*,
    llama_*, mtmd_*, ...): it is a hit whatever the allow file says, because it can only come from linked ggml / llama.cpp code;
  - the bare words `llama.cpp`, `ggml`, `GGML`, `ggml-cpu` ... are MENTIONS: a message that names the reference ("llama.cpp's MMQ kernels"). They are
    listed, and are hits only with --strict-mentions (the messages are to be reworded in a later phase);
  - any other token is a hit unless it matches a pattern of the allowed names: the GGUF key names of the file format (`tokenizer.ggml.tokens`),
    the few identifiers of our own code that still carry the name (`ggml_hsum8`, `row_dot_ggml_one`, `ggml_type_name`, ...), and the lines of --allow FILE
    (one regular expression per line, `#` starts a comment).
Exit 0 clean, 1 with hits, 2 usage error, 3 clean but a look named on the command line (--nm) did not run.
OWNER RE-DECISION OF T-1942, 2026-12-07: a -DSTRATA_MMQ=ON build (dense MMQ, HIP) holds llama.cpp's MMQ kernels and links ggml-base for the type table, on purpose.
--dense-mmq-allowed accepts the ggml_* / GGML_* / mul_mat_q names of those two (DENSE_OK); llama.cpp's API (llama_*, mtmd_*, gguf_init_from_file) is still a hit.
A default build is checked without the flag, as before.

SOURCES.  Every tracked code file outside engine/third_party and docs is read for provenance wording (adapted / transcribed / ported / ...
from llama.cpp or ggml, "The ggml authors", ...).  A file that carries it must be named in the allowlist (tools/no_ggml_allowlist.txt: one path per
line; `derived: path` for a file known to hold ggml-derived code that has no wording of its own).  So a new derived file cannot arrive without an
entry, and the entries are the list of files still to be rewritten: a rewritten file is deleted from the list (an entry whose file no longer
carries the wording is printed as stale, and --strict-stale makes it a failure).  Also a failure: a llama.cpp tree inside the repo
(engine/third_party/strata-llama, third_party/llama.cpp).  With --similar-ref DIR (a llama.cpp checkout at the pin; needs numpy and tools/ggml_similarity.py)
files that have no wording are compared token for token with it (renamed identifiers do not hide a copy), and a file with at least --max-derived derived lines and 15 % coverage that is
not listed is a hit too.  --write-allowlist writes the current set (marker files, plus the existing `derived:` entries) instead of checking."""
import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, ".."))
DEFAULT_ALLOWLIST = os.path.join(HERE, "no_ggml_allowlist.txt")

TOKEN = re.compile(rb"[A-Za-z0-9_.:\-$]*(?:ggml|GGML|llama_|llama\.cpp|LLAMA_|mtmd)[A-Za-z0-9_.:\-$]*")
FORBIDDEN = re.compile(r"ggml_(vec_dot|backend|cuda_|graph|init|free|compute|abort|alloc|quantize|get_type_traits|cpu_|new_|mul_mat|opt_|gallocr)"
                       r"|GGML_(ASSERT|ABORT|TYPE_|OP_|CUDA|BACKEND)|mul_mat_q|llama_(model|context|batch|sampler|vocab|token|init|free|load|decode|n_)"
                       r"|mtmd_|gguf_init_from_file")
# a MENTION is a message that names the reference ("llama.cpp's MMQ kernels", "ggml-cpu (older-CPU build)"): the bare word, not a symbol.  It is listed
# but is no hit, unless --strict-mentions asks for the messages to go too.
MENTION = re.compile(r"^(llama\.cpp|llama-\w+|ggml|GGML|ggml-\w+)[.:\-]*$")
# allowed: the file format's key names, and our own identifiers that still carry the name (one regular expression each, searched in the token)
ALLOWED_DEFAULT = [r"^tokenizer\.ggml\.", r"ggml_type_name", r"ggml_hsum8", r"row_dot_ggml_one", r"ggml_one", r"^ggml_mods$", r"gu_ggml_one",
                   r"^GGML_COMMON_(DECL|IMPL)"]

CODE_EXT = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".inc", ".inl", ".metal", ".mm", ".py", ".hip", ".cl", ".sh", ".cmake",
            ".bat", ".mjs", ".js", ".ts", ".tsx", ".yml", ".yaml", ".rs"}
TOP = ("engine", "terminal", "tools", "app", ".github")
SKIP = ("engine/third_party/", "docs/", "node_modules/", "tools/check_no_ggml.py", "tools/test_check_no_ggml.py", "tools/ggml_similarity.py",
        "tools/no_ggml_allowlist.txt")
FORBIDDEN_TREES = ("engine/third_party/strata-llama", "engine/third_party/llama.cpp", "terminal/third_party/llama.cpp")
# provenance wording: a verb of copying, then llama.cpp / ggml; or the licence line of the ggml authors
MARKER = re.compile(r"\b(adapted|transcribed|transcription|specialized|ported|derived|copied|verbatim|translated|lifted)\b[^.\n]{0,80}"
                    r"(llama\.cpp|ggml|vecdotq|ggml-common|ggml-quants)|(llama\.cpp|ggml)\b[^.\n]{0,60}\b(transcribed|verbatim|adapted|ported)\b"
                    r"|The ggml authors|Georgi Gerganov", re.I)


def load_allowed(path):
    pats = [re.compile(p) for p in ALLOWED_DEFAULT]
    if path:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.split("#", 1)[0].strip()
                if ln:
                    pats.append(re.compile(ln))
    return pats


# the llama.cpp API proper: never accepted, with or without --dense-mmq-allowed
LLAMA_API = re.compile(r"llama_(model|context|batch|sampler|vocab|token|init|free|load|decode|n_)|mtmd_|gguf_init_from_file")
# owner re-decision of  (2026-12-07): what the dense-MMQ build carries by design (ggml-base's runtime and type table, the vendored MMQ kernels and their host glue)
DENSE_OK = re.compile(r"ggml_|GGML_|mul_mat_q")


def classify(tokens, allowed, strict_mentions=False, dense_ok=False):
    """-> (hits, mentions): hits are forbidden tokens and tokens no allowed pattern covers; mentions are bare names in messages (hits only when strict)."""
    hits, mentions = [], []
    for t in sorted(tokens):
        if dense_ok and DENSE_OK.search(t) and not LLAMA_API.search(t):
            continue
        if FORBIDDEN.search(t):
            hits.append(t)
        elif MENTION.match(t):
            (hits if strict_mentions else mentions).append(t)
        elif not any(p.search(t) for p in allowed):
            hits.append(t)
    return hits, mentions


def byte_tokens(data):
    return {m.group().decode("ascii", "replace") for m in TOKEN.finditer(data)}


def tool_lines(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timed out after %g s" % timeout
    except OSError as e:
        return None, "could not start %s (%s)" % (cmd[0], e.strerror or e)
    if r.returncode != 0 and not r.stdout.strip():
        first = next((ln.strip() for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip()), "")
        return None, "exit %d%s" % (r.returncode, ": " + first[:200] if first else "")
    return r.stdout.splitlines(), None


def check_binaries(files, nm, nm_named, allowed, timeout, strict_mentions=False, dense_ok=False):
    bad = unchecked = 0
    for f in files:
        if not os.path.isfile(f):
            print("%s: missing" % f)
            return 2
        with open(f, "rb") as fh:
            data = fh.read()
        looks, skipped, mentions = [], [], set()
        hits, ment = classify(byte_tokens(data), allowed, strict_mentions, dense_ok)
        looks.append(("bytes", hits))
        mentions |= set(ment)
        if nm:
            lines, err = tool_lines([nm, "-C", f], timeout)
            if lines is not None:
                toks = set()
                for ln in lines:
                    toks |= byte_tokens(ln.encode("utf-8", "replace"))
                hits, ment = classify(toks, allowed, strict_mentions, dense_ok)
                looks.append(("nm", hits))
                mentions |= set(ment)
            else:
                skipped.append(("nm", err))
        parts = ["%s %s" % (k, "CLEAN" if not v else "%d HITS" % len(v)) for k, v in looks]
        parts += ["%s NOT RUN (%s)" % (k, why) for k, why in skipped]
        print("%s: %s" % (f, "; ".join(parts)))
        for k, v in looks:
            for x in v[:20]:
                print("    %s: %s" % (k, x[:200]))
        if mentions:
            print("    mentions in messages (no symbol; --strict-mentions makes them hits): " + ", ".join(sorted(mentions)))
        bad += any(v for _, v in looks)
        unchecked += bool(skipped) and nm_named
    print("no ggml / llama.cpp symbol in %d of %d files" % (len(files) - bad, len(files)))
    if unchecked and not bad:
        print("%d of %d files not fully checked: a look named on the command line did not run" % (unchecked, len(files)))
    return 1 if bad else 3 if unchecked else 0


def tracked(root):
    """Paths (forward slashes, relative to root) of the files under TOP: git's list where root is a checkout, else a walk."""
    out = []
    try:
        r = subprocess.run(["git", "-C", root, "ls-files", "-z", "--"] + list(TOP), capture_output=True, timeout=120)
        if r.returncode == 0 and r.stdout:
            out = [p.decode("utf-8", "replace") for p in r.stdout.split(b"\0") if p]
    except (OSError, subprocess.TimeoutExpired):
        out = []
    if not out:
        for top in TOP:
            for dp, dn, fn in os.walk(os.path.join(root, top)):
                dn[:] = [d for d in dn if d not in (".git", "node_modules")]
                out += [os.path.relpath(os.path.join(dp, f), root).replace("\\", "/") for f in fn]
    return sorted(p for p in out if os.path.splitext(p)[1].lower() in CODE_EXT and not p.startswith(SKIP) and not any(s in p for s in ("/node_modules/",)))


def marked_files(root):
    found = []
    for p in tracked(root):
        full = os.path.join(root, p)
        try:
            with open(full, "rb") as fh:
                text = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        if MARKER.search(text):
            found.append(p)
    return found


def read_allowlist(path):
    marked, derived = set(), set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.split("#", 1)[0].strip()
                if not ln:
                    continue
                if ln.startswith("derived:"):
                    derived.add(ln[len("derived:"):].strip())
                else:
                    marked.add(ln)
    return marked, derived


def write_allowlist(path, marked, derived):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# tools/no_ggml_allowlist.txt - the files that may carry ggml / llama.cpp provenance wording, or are known to hold ggml-derived code without it.\n"
                "# checked by tools/check_no_ggml.py --sources.  A new file with such wording must be added here (with the owner's word), a rewritten file is\n"
                "# deleted from here in the commit that rewrites it.  Written by `check_no_ggml.py --write-allowlist`; `derived:` lines are kept by hand.\n\n"
                "# files whose own text says where the code came from (adapted / transcribed / ported ... from llama.cpp or ggml, the ggml authors' licence)\n")
        for p in sorted(marked):
            f.write(p + "\n")
        f.write("\n# derived code with no wording of its own (found by tools/ggml_similarity.py; phaseA-tests/clean/CLEAN-INVENTORY.md)\n")
        for p in sorted(derived):
            f.write("derived: " + p + "\n")


def check_sources(root, allowlist, similar_ref, max_derived, strict_stale):
    problems, notes = [], []
    for t in FORBIDDEN_TREES:
        if os.path.exists(os.path.join(root, t)):
            problems.append("%s: a llama.cpp tree inside the repository (it is not shipped, linked or vendored any more)" % t)
    allowed_marked, allowed_derived = read_allowlist(allowlist)
    marked = set(marked_files(root))
    for p in sorted(marked - allowed_marked - allowed_derived):
        problems.append("%s: carries ggml / llama.cpp provenance wording and is not in %s" % (p, os.path.basename(allowlist)))
    stale = sorted(p for p in allowed_marked if p not in marked)
    stale += sorted(p for p in allowed_derived if not os.path.isfile(os.path.join(root, p)))
    for p in stale:
        (problems if strict_stale else notes).append("%s: listed but gone, or no longer carries the wording (delete the entry)" % p)
    if similar_ref:
        sys.path.insert(0, HERE)
        import ggml_similarity as S
        files = [os.path.join(root, p) for p in tracked(root) if p not in marked and p not in allowed_derived and p not in allowed_marked
                 and os.path.splitext(p)[1].lower() in S.CODE_EXT]
        res = S.scan(similar_ref, files)
        for p, r in sorted(res.items()):
            if r["derived_lines"] >= max_derived and max(r["cov_exact"], r["cov"]) >= 0.15:
                problems.append("%s: %d lines match the llama.cpp reference token for token (%.0f %% of its tokens) and it is not in the allowlist"
                                % (os.path.relpath(p, root).replace("\\", "/"), r["derived_lines"], 100 * r["cov_exact"]))
    return problems, notes, len(marked)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nm", default=None)
    ap.add_argument("--allow", default=None, help="a file of regular expressions for further allowed names in binaries")
    ap.add_argument("--tool-timeout", type=float, default=900)
    ap.add_argument("--strict-mentions", action="store_true", help="a message that names llama.cpp or ggml is a hit too (default: listed only)")
    ap.add_argument("--dense-mmq-allowed", action="store_true", help="owner re-decision of T-1942 (2026-12-07): the dense-MMQ build's ggml / MMQ names are accepted in a binary")
    ap.add_argument("--sources", action="store_true")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--allowlist", default=DEFAULT_ALLOWLIST)
    ap.add_argument("--write-allowlist", action="store_true")
    ap.add_argument("--strict-stale", action="store_true")
    ap.add_argument("--similar-ref", action="append", default=[])
    ap.add_argument("--max-derived", type=int, default=20)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if not a.sources and not a.files:
        ap.error("name binaries, or --sources")
    rc = 0
    if a.sources:
        root = os.path.abspath(a.root)
        if a.write_allowlist:
            _, derived = read_allowlist(a.allowlist)
            marked = marked_files(root)
            write_allowlist(a.allowlist, marked, derived)
            print("wrote %s: %d marked files, %d derived entries" % (a.allowlist, len(marked), len(derived)))
        else:
            problems, notes, n = check_sources(root, a.allowlist, a.similar_ref, a.max_derived, a.strict_stale)
            for x in notes:
                print("note: " + x)
            for x in problems:
                print("HIT: " + x)
            print("check_no_ggml sources: %d files carry provenance wording, %d problem(s)" % (n, len(problems)))
            rc = 1 if problems else 0
    if a.files:
        nm = a.nm if a.nm is not None else shutil.which("nm")
        rc = max(rc, check_binaries(a.files, nm, a.nm is not None and a.nm != "", load_allowed(a.allow), a.tool_timeout, a.strict_mentions, a.dense_mmq_allowed))
    return rc


if __name__ == "__main__":
    sys.exit(main())
