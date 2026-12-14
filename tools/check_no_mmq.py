#!/usr/bin/env python3
"""P4-SPLIT: check that binaries built without llama.cpp's MMQ prompt kernels (-DSTRATA_MMQ=OFF) hold none of them.

usage: check_no_mmq.py [--dense-mmq-allowed] [--nm NM] [--cuobjdump CUOBJDUMP] [--tool-timeout S] <binary or library> ...
       check_no_mmq.py --sources [--root DIR]            (the tracked files: no MMQ / ggml-cuda file outside the dense-MMQ allow-list)
       check_no_mmq.py --ninja BUILD.NINJA [--dense-mmq-allowed]   (the build graph names no MMQ source outside the allow-list)

OWNER RE-DECISION OF T-1942, 2026-12-07: dense MMQ is restored into dev, default off (cmake -DSTRATA_MMQ=ON, HIP).  A default build is still checked as
strictly as before.  --dense-mmq-allowed is for the -DSTRATA_MMQ=ON build only: the markers of the DENSE-MMQ files (DENSE_MMQ_FILES below) are accepted in
a binary; the markers of everything else (the K-quant library libstrata_kq, the expert-path names) still fail.  --sources and --ninja list every other MMQ
file / source as a hit.

For every file, three looks, each one where the tool for it exists:
  - the raw bytes: the names and messages only MMQ code carries (kernel names stay readable in an uncompressed fatbin or code object, and
    a Windows .exe keeps the strings even without a symbol table);
  - the symbol table (nm -C; on Linux and the Mac): host functions and the device stubs of launched kernels;
  - the device functions of a CUDA binary (cuobjdump -sass, which also opens a compressed fatbin).
A look whose tool is there but does not run to the end (missing file, a crash, the time limit, a cuobjdump too old for the binary, which
reads no device function) is printed as NOT RUN with the reason; it is never left out of the line in silence.
Exit 0 when nothing is found, 1 with the hits listed (at most 20 per look), 2 on a usage error, 3 when nothing is found but a look whose tool
was named on the command line (--nm, --cuobjdump) did not run: that file was not fully checked.
Strata's own prompt helpers keep the namespace strata::prefill::mmq (gather_native, swiglu, iota, ...): that name is not a marker."""
import argparse
import os
import re
import shutil
import subprocess
import sys

# llama.cpp's MMQ: the kernels and their templates (mul_mat_q, mul_mat_q_stream_k_fixup, load_tiles_*, vec_dot_*_mma / _dp4a), the q8_1
# quantizers (quantize_mmq_q8_1, quantize_scatter_mmq_q8_1), ggml-cuda's host side (ggml_cuda_*, ggml_backend_cuda_context) and Strata's MMQ
# glue (ggml_cuda_host.cu's error text, the K-quant library's file name)
RAW = [b"mul_mat_q", b"quantize_mmq_q8_1", b"quantize_scatter_mmq", b"ggml_cuda_", b"ggml_backend_cuda", b"ggml-cuda (strata mmq)",
       b"libstrata_kq", b"strata_kq.dll", b"load_tiles_", b"mmq_get_"]
# opt-in HIP build option: dense MMQ restored default-off.  The files (paths relative to the repository root) that are an allowed, listed exception
# to "no MMQ in the tree": Strata's glue (moe_mmq.cu answers the MMQ half of moe_mmq.hpp for the dense path, ggml_cuda_host.cu is the host side of the vendored
# ggml-cuda) and the vendored llama.cpp MMQ kernels (MIT, third_party/strata-ggml) for the dense GGUF projections: the instances of the K-quants and of the
# types mul_mat_q's switch names.  Any other MMQ / ggml-cuda file (pointer-table MMQ, the K-quant library, NVFP4, the trellis overlay, the weight-stationary
# experts ...) is not on this list and fails --sources and --ninja.
_GG = "engine/third_party/strata-ggml/ggml/src/ggml-cuda/"
DENSE_MMQ_FILES = (
    "engine/src/prefill/moe_mmq.cu",
    "engine/src/prefill/ggml_cuda_host.cu",
    _GG + "common.cuh", _GG + "mma.cuh", _GG + "mmq.cuh", _GG + "mmq-load-tiles.cuh", _GG + "mmq-vec-dot.cuh", _GG + "quantize.cu",
    _GG + "quantize.cuh", _GG + "vecdotq.cuh", _GG + "vendors/cuda.h", _GG + "vendors/hip.h",
) + tuple(_GG + "mmq-config-%s.cuh" % c for c in ("ampere", "blackwell", "cdna", "gcn", "pascal-dp4a", "pascal-older", "rdna2", "rdna3-5", "rdna3", "rdna4")) \
  + tuple(_GG + "template-instances/mmq-instance-%s.cu" % t for t in ("q2_0", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "q8_0",
                                                                    "q4_k", "q5_k", "q5_1", "q6_k"))
# in a binary of a -DSTRATA_MMQ=ON build these markers are the dense kernels and their host glue; the others in RAW (libstrata_kq, strata_kq.dll) stay hits
DENSE_RAW = [b"mul_mat_q", b"quantize_mmq_q8_1", b"quantize_scatter_mmq", b"ggml_cuda_", b"ggml_backend_cuda", b"ggml-cuda (strata mmq)", b"load_tiles_", b"mmq_get_"]
# a path that is MMQ / ggml-cuda code: anything in a ggml-cuda directory, or one of the MMQ family's file names
MMQ_PATH = re.compile(r"(^|/)ggml-cuda(-tq)?/|(^|/)(mmq[-_]|moe_mmq|moe_ws\w*\.cuh?$|moe_iq4_w4a8|ggml_cuda_host|mmq_tab_instance)")
# sources that are Strata's own and merely mention MMQ in their name (stubs, headers of the interface, the notice, the resident-sort helper) are not MMQ code
MMQ_PATH_OK = re.compile(r"(^|/)(mmq_absent\.cpp|moe_mmq_stub\.cpp|moe_mmq\.hpp|mmq_ids_margin\.hpp|dense_mmq_notice\.hpp|mmq_resident_sort\.hpp|"
                         r"mmq_ids_margin_test\.cpp|dense_mmq_notice_test\.cpp|mmq_resident_sort_test\.cpp)$|^(docs|bench|tools|terminal|app)/|^tools/")
SYM = re.compile(r"mul_mat_q|quantize_mmq_q8_1|quantize_scatter_mmq|ggml_cuda_|ggml_backend_cuda|load_tiles_|mmq_get_|vec_dot_\w+_(mma|dp4a)")
# the symbols of the dense kernels (accepted with --dense-mmq-allowed): all of SYM today; kept as its own name so a later expert-path symbol can be told apart
SYM_DENSE = SYM
NO_DEVICE_CODE = "does not contain device code"     # cuobjdump on a file without CUDA code: nothing to look at, not a failure


def raw_hits(path, dense_allowed=False):
    data = open(path, "rb").read()
    hits = []
    for m in RAW:
        if dense_allowed and m in DENSE_RAW:
            continue
        n = data.count(m)
        if n:
            hits.append("%s x%d" % (m.decode(), n))
    return hits


def tool_lines(cmd, timeout=900):
    """(stdout lines, None), or (None, why the tool did not run to the end)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timed out after %g s" % timeout
    except OSError as e:
        return None, "could not start %s (%s)" % (cmd[0], e.strerror or e)
    if r.returncode != 0 and not r.stdout.strip() and NO_DEVICE_CODE not in r.stderr:
        first = next((ln.strip() for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip()), "")
        return None, "exit %d%s" % (r.returncode, ": " + first[:200] if first else "")
    return r.stdout.splitlines() + ([NO_DEVICE_CODE] if NO_DEVICE_CODE in r.stderr else []), None


def device_look(cuobjdump, path, timeout=900):
    """("cuobjdump ...", hits) for a look that ran, or (None, why) for one that did not."""
    lines, err = tool_lines([cuobjdump, "-sass", path], timeout)
    if lines is None:
        return None, err
    names = [m.group(1) for ln in lines for m in [re.match(r"\s*Function : (\S+)", ln)] if m]
    if not names:
        if any(NO_DEVICE_CODE in ln for ln in lines):
            return "cuobjdump (no device code)", []
        return None, "it read no device function (a cuobjdump older than the binary's CUDA?)"
    return "cuobjdump (%d device functions)" % len(names), sorted({n for n in names if SYM.search(n)})


def source_hits(paths, allowed=DENSE_MMQ_FILES):
    """The MMQ / ggml-cuda files among `paths` (repository-relative, forward slashes) that are not on the dense-MMQ allow-list."""
    ok = set(allowed)
    return sorted(p for p in paths if MMQ_PATH.search(p) and not MMQ_PATH_OK.search(p) and p not in ok)


def tracked_paths(root):
    r = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True, timeout=300)
    if r.returncode != 0:
        raise OSError("git ls-files failed in %s" % root)
    return [p.decode("utf-8", "replace") for p in r.stdout.split(b"\0") if p]


def ninja_hits(path, root=None, allowed=DENSE_MMQ_FILES):
    """Source files named by the MMQ patterns in a build.ninja (its build edges), outside the allow-list; paths are made relative to `root` when given."""
    ok = {os.path.normcase(os.path.normpath(a)) for a in allowed}
    found = set()
    for ln in open(path, encoding="utf-8", errors="replace"):
        if not ln.startswith("build "):
            continue
        for tok in re.findall(r"[^\s:|]*[A-Za-z0-9_.-]+\.(?:cu|cuh|cpp|c|in)(?![\w.])", ln):
            t = tok.replace("\\", "/").replace("$:", ":")
            r0 = re.sub(r"^[A-Za-z]:", "", (root or "").replace("\\", "/")).rstrip("/") + "/"   # (the drive of a Windows path is cut at its ':' by the token pattern)
            rel = t[len(r0):] if root and t.startswith(r0) else os.path.relpath(t, root).replace("\\", "/") if root and os.path.isabs(t) else t
            if MMQ_PATH.search(rel) and not MMQ_PATH_OK.search(rel) and os.path.normcase(os.path.normpath(rel)) not in ok:
                found.add(rel)
    return sorted(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-mmq-allowed", action="store_true", help="owner re-decision of T-1942 (2026-12-07): accept the dense-MMQ markers (a -DSTRATA_MMQ=ON build)")
    ap.add_argument("--sources", action="store_true", help="check the tracked files against the dense-MMQ allow-list instead of binaries")
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
    ap.add_argument("--ninja", default=None, help="check the sources a build.ninja names")
    ap.add_argument("--nm", default=None)
    ap.add_argument("--cuobjdump", default=None)
    ap.add_argument("--tool-timeout", type=float, default=900)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if a.sources:
        bad = source_hits(tracked_paths(a.root))
        for p in bad:
            print("    source: %s (an MMQ / ggml-cuda file that is not on the dense-MMQ allow-list)" % p)
        print("no MMQ source outside the dense-MMQ allow-list (%d files)" % len(DENSE_MMQ_FILES) if not bad else "%d MMQ source(s) outside the allow-list" % len(bad))
        return 1 if bad else 0
    if a.ninja:
        if not os.path.isfile(a.ninja):
            print("%s: missing" % a.ninja)
            return 2
        hits = ninja_hits(a.ninja, a.root) if a.dense_mmq_allowed else sorted(set(ninja_hits(a.ninja, a.root, ())))
        for p in hits:
            print("    build graph: %s" % p)
        print("build graph: %d MMQ source(s)%s" % (len(hits), "" if a.dense_mmq_allowed else " (none allowed: a default build)"))
        return 1 if hits else 0
    if not a.files:
        ap.error("a binary or library to check (or --sources / --ninja)")
    named = {"nm": bool(a.nm), "cuobjdump": bool(a.cuobjdump)}         # named on the command line: a look that must run
    nm = a.nm if a.nm is not None else shutil.which("nm")
    cuobjdump = a.cuobjdump if a.cuobjdump is not None else shutil.which("cuobjdump")
    bad = unchecked = 0
    for f in a.files:
        if not os.path.isfile(f):
            print("%s: missing" % f)
            return 2
        looks, skipped = [], []
        h = raw_hits(f, a.dense_mmq_allowed)
        looks.append(("bytes", h))
        if nm:
            lines, err = tool_lines([nm, "-C", f], a.tool_timeout)
            if lines is not None:
                looks.append(("nm", sorted({ln.split(None, 2)[-1] for ln in lines if SYM.search(ln) and not (a.dense_mmq_allowed and SYM_DENSE.search(ln))})))
            else:
                skipped.append(("nm", err))
        if cuobjdump:
            name, result = device_look(cuobjdump, f, a.tool_timeout)
            if name is not None:
                looks.append((name, result))
            else:
                skipped.append(("cuobjdump", result))
        found = [(k, v) for k, v in looks if v]
        parts = ["%s %s" % (k, "CLEAN" if not v else "%d HITS" % len(v)) for k, v in looks]
        parts += ["%s NOT RUN (%s)" % (k, why) for k, why in skipped]
        print("%s: %s" % (f, "; ".join(parts)))
        for k, v in found:
            for x in v[:20]:
                print("    %s: %s" % (k, x[:200]))
        bad += bool(found)
        unchecked += any(named[k] for k, _ in skipped)
    print("no MMQ symbol in %d of %d files" % (len(a.files) - bad, len(a.files)))
    if unchecked and not bad:
        print("%d of %d files not fully checked: a look named on the command line did not run" % (unchecked, len(a.files)))
    return 1 if bad else 3 if unchecked else 0


if __name__ == "__main__":
    sys.exit(main())
