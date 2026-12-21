"""Compile against local Basalt and Strata checkouts. No model or CUDA device is opened."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def fragment(text, pattern, origin):
    matches = list(re.finditer(pattern, text, flags=re.M | re.S))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one definition in {origin} for {pattern}")
    match = matches[0]
    line = text.count("\n", 0, match.start()) + 1
    return f'#line {line} "{origin.as_posix()}"\n{match[0]}\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("strata", type=Path, help="Strata checkout root")
    ap.add_argument("basalt", type=Path, help="Basalt checkout root")
    ap.add_argument("out", type=Path, help="new executable path")
    ap.add_argument("--nvcc", default="nvcc")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists() or out.suffix.lower() != ".exe":
        ap.error("supply a new .exe path")
    src = args.strata.resolve(strict=True) / "engine/src/muse_glimmer"
    basalt = args.basalt.resolve(strict=True)
    gpu = src / "muse_glimmer_gpu.cu"
    glue = basalt / "src/models/museglimmer/kernels/glue.cu"
    bench = Path(__file__).resolve().with_name("mix_bench.cu")
    for path in [gpu, src / "muse_qk.cuh", glue, bench, Path(__file__).resolve(),
                 *(basalt / "include/basalt/kernels" / (name + ".hpp")
                   for name in ("bf16_bits", "nvfp4_planes", "pdl", "window_segs")),
                 basalt / "include/basalt/models/museglimmer/kernels.hpp",
                 basalt / "include/basalt/model/batch_rows.hpp"]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path, flush=True)
    text = gpu.read_text(encoding="utf-8")
    # Only these three definitions are private to the .cu. Keep source line numbers.
    patterns = [r"^constexpr int kThreads\s*=\s*\d+\s*;",
                r"^int blocks_of\(int64_t n\)\s*\{[^{}\n]*\}",
                r"^__global__ void k_head_finalize\([^\n]*\)\s*\{.*?^\}"]
    body = "".join(fragment(text, pat, gpu) for pat in patterns)
    if "k_rms_norm<<<rows, kThreads, kThreads * sizeof(float), stream>>>" not in text or \
            "k_head_finalize<<<blocks_of(rows*V), kThreads, 0, stream>>>" not in text:
        raise ValueError("production launch changed, review the benchmark adapter")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="mix-build-") as tmp:
        header = Path(tmp) / "strata_head.cuh"
        header.write_text("namespace strata::muse_glimmer { namespace {\n" + body + "} }\n",
                          encoding="utf-8")
        cmd = [args.nvcc, "-std=c++20", "-O3", "-DNOMINMAX", "-Xcompiler=/MD",
               "-Xcompiler=/utf-8", "-Xcompiler=/EHsc",
               "-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_120,code=sm_120",
               "-I" + tmp, "-I" + str(src), "-I" + str(basalt / "include"),
               str(bench), str(glue), "-o", str(out)]
        print(subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, cwd=tmp, check=True)


if __name__ == "__main__":
    main()
