"""RoPE rotation kernel optimisation for Hakua's mixed GPU build.

Target: `engine/src/kernels/cuda/native_rope.cu`'s default-path rotation
(`apply<false>`, no rope table), which the engine launches for every Q/K pair
on every layer:

    native_rope_apply(data, data, rows, head_dim, /*n_rot=*/64, rope_scaling(), pos, stream)

Real constraints, taken from that call site (the kernel throws otherwise):
  * head_dim is 128 or 256, n_rot is always 64, x and out are the same buffer (in place)
  * rows 1..65535, theta_scale = powf(freq_base, -2/n_rot) = base**(-1/32)
  * for pair < n_rot/2:   out[p]         = x[p]  *c - x[p+32]*s
                          out[p + 32]    = x[p]  *s + x[p+32]*c
                          theta = pos[row] * powf(theta_scale, pair);  c = cosf(theta); s = sinf(theta)
  * for pair >= n_rot/2 the buffer is left untouched (the engine runs in place, so the
    copy-through branch of the shipped kernel never writes)

The task: make this faster on BOTH GPUs of this PC while producing BIT-IDENTICAL
output (the same float values, not merely close): RTX 5060 Ti (sm_120) and
RTX 3080 (sm_86). The obvious inefficiency is that powf/cosf/sinf are recomputed
for every (row, pair) although only `positions[row]` varies, and one warp per row
leaves the row's 128 floats (head_dim 128) to be read twice for the two halves.

What the harness measures: the median kernel time over 200 launches on each card,
against the reference implementation below (which is the shipped kernel, verbatim,
kept outside the candidate so a candidate cannot move the goalposts).

    combined_score = sqrt(speedup_on_RTX_5060_Ti * speedup_on_RTX_3080)

A candidate that compiles, runs and matches the reference bit for bit is correct;
one that does not is scored 0.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# The candidate kernel. This is the only region the evolution may change.
# `harness()` appends the fixed driver, so anything outside EVOLVE-BLOCK-START/END
# in this file is contract, not search space.
# ---------------------------------------------------------------------------
KERNEL = r"""
// EVOLVE-BLOCK-START
// The shipped rotation: one warp per row, 2 pairs per thread, angles recomputed per row.
__global__ void rope_apply(const float* __restrict__ x, float* __restrict__ out,
                           int rows, int head_dim, float theta_scale,
                           const int* __restrict__ positions) {
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || pair >= 32) return;              // n_rot is always 64: 32 pairs
    const size_t start = size_t(row) * head_dim;
    const float theta = positions[row] * powf(theta_scale, (float)pair);
    const float c = cosf(theta), s = sinf(theta);
    const float a = x[start + pair];
    const float b = x[start + pair + 32];
    out[start + pair]        = a * c - b * s;
    out[start + pair + 32]   = a * s + b * c;
}
// EVOLVE-BLOCK-END
"""

# The fixed benchmark driver: it is appended to the candidate source, so the kernel
# name and signature above are the contract a candidate must keep.
HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"cuda: %s\n", cudaGetErrorString(e)); exit(2);} } while(0)

// The shipped kernel, verbatim: the reference every candidate must match bit for bit.
__global__ void rope_reference(const float* __restrict__ x, float* __restrict__ out,
                               int rows, int head_dim, float theta_scale,
                               const int* __restrict__ positions) {
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || pair >= 32) return;
    const size_t start = size_t(row) * head_dim;
    const float theta = positions[row] * powf(theta_scale, (float)pair);
    const float c = cosf(theta), s = sinf(theta);
    const float a = x[start + pair];
    const float b = x[start + pair + 32];
    out[start + pair]        = a * c - b * s;
    out[start + pair + 32]   = a * s + b * c;
}

static float timeit(void (*launch)(void*), void* arg, int iters, float* sink) {
    cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    for (int i = 0; i < 20; ++i) launch(arg);                 // warm up
    CHECK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) launch(arg);
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms = 0.f; CHECK(cudaEventElapsedTime(&ms, a, b));
        if (ms < best) best = ms;
    }
    *sink += best;
    cudaEventDestroy(a); cudaEventDestroy(b);
    return best;                                             // milliseconds for iters launches
}

struct Ctx { const float* x; float* out; int rows; int head_dim; float theta_scale; const int* pos; };

static void launch_candidate(void* p) {
    Ctx* c = (Ctx*)p;
    dim3 grid(1u, (unsigned)c->rows);                        // one warp per row, like the shipped launch
    rope_apply<<<grid, 32, 0, 0>>>(c->x, c->out, c->rows, c->head_dim, c->theta_scale, c->pos);
}
static void launch_reference(void* p) {
    Ctx* c = (Ctx*)p;
    dim3 grid(1u, (unsigned)c->rows);
    rope_reference<<<grid, 32, 0, 0>>>(c->x, c->out, c->rows, c->head_dim, c->theta_scale, c->pos);
}

int main(int argc, char** argv) {
    const int rows      = argc > 1 ? atoi(argv[1]) : 4096;
    const int head_dim  = argc > 2 ? atoi(argv[2]) : 128;
    const int iters     = argc > 3 ? atoi(argv[3]) : 200;
    const float base    = argc > 4 ? (float)atof(argv[4]) : 10000.0f;
    const float theta_scale = powf(base, -2.0f / 64.0f);

    std::vector<float> h((size_t)rows * head_dim), reference((size_t)rows * head_dim);
    std::vector<int> pos(rows);
    srand(1234);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
    for (int r = 0; r < rows; ++r) pos[r] = rand() % 8192;

    float *dx, *dy, *dr;
    int *dp;
    CHECK(cudaMalloc(&dx, h.size() * sizeof(float)));
    CHECK(cudaMalloc(&dy, h.size() * sizeof(float)));
    CHECK(cudaMalloc(&dr, h.size() * sizeof(float)));
    CHECK(cudaMalloc(&dp, pos.size() * sizeof(int)));
    CHECK(cudaMemcpy(dx, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dp, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice));

    Ctx c{dx, dy, rows, head_dim, theta_scale, dp};
    Ctx cref{dx, dr, rows, head_dim, theta_scale, dp};

    // reference first, into dr
    launch_reference(&cref); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(reference.data(), dr, reference.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float sink = 0.f, t_cand = timeit(launch_candidate, &c, iters, &sink);
    float t_ref  = timeit(launch_reference,  &cref, iters, &sink);

    std::vector<float> got((size_t)rows * head_dim);
    CHECK(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    size_t mismatch = 0; double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != reference[i]) {
            ++mismatch;
            double d = got[i] > reference[i] ? got[i] - reference[i] : reference[i] - got[i];
            if (d > max_abs) max_abs = d;
        }
    }
    const bool ok = (mismatch == 0);
    printf("{\"bit_exact\": %s, \"mismatches\": %zu, \"max_abs_diff\": %.9g, "
           "\"cand_ms_per_%d\": %.6f, \"ref_ms_per_%d\": %.6f, \"speedup\": %.6f, \"rows\": %d, \"head_dim\": %d}\n",
           ok ? "true" : "false", mismatch, max_abs, iters, t_cand, iters, t_ref, t_ref / t_cand, rows, head_dim);
    cudaFree(dx); cudaFree(dy); cudaFree(dr); cudaFree(dp);
    return ok ? 0 : 1;
}
"""

REFERENCE_KERNEL = r"""
__global__ void rope_apply(const float* __restrict__ x, float* __restrict__ out,
                           int rows, int head_dim, float theta_scale,
                           const int* __restrict__ positions) {
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || pair >= 32) return;
    const size_t start = size_t(row) * head_dim;
    const float theta = positions[row] * powf(theta_scale, (float)pair);
    const float c = cosf(theta), s = sinf(theta);
    const float a = x[start + pair];
    const float b = x[start + pair + 32];
    out[start + pair]        = a * c - b * s;
    out[start + pair + 32]   = a * s + b * c;
}
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

CUDA = os.environ.get("CUDA_BIN", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe")
WORK = Path(os.environ.get("ROPE_WORK", "H:/Strata/shinka/rope-mixed-work"))
# one fat binary, exactly the mixed build this PC ships: sm_86 (Ampere) + sm_120 (Blackwell)
ARCHES = ["--generate-code=arch=compute_86,code=sm_86",
          "--generate-code=arch=compute_120,code=sm_120"]
SHAPES = [(4096, 128), (8192, 128), (4096, 256)]     # decode-sized, prefill-sized, wide head
ITERATIONS = 200


VCVARS = os.environ.get(
    "VCVARS",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
)


def _nvcc(args: list[str], work: Path) -> subprocess.CompletedProcess:
    """Run nvcc with the MSVC host compiler available (a plain shell has no cl.exe).

    vcvars64.bat is a batch file: it must run inside cmd and its environment must reach the
    nvcc call, so the whole thing is written as a .cmd and run, rather than assembled as a
    one-line `call ... && nvcc ...` string (that form silently short-circuits when the
    `call` line is mis-quoted).
    """
    if shutil.which("cl"):
        return subprocess.run([CUDA, *args], capture_output=True, text=True, timeout=1800)
    script = work / "_nvcc.cmd"
    quoted = " ".join(f'"{a}"' if (" " in a or a.startswith("--")) else a for a in args)
    script.write_text(
        "@echo off\r\n"
        f'call "{VCVARS}" >nul 2>&1\r\n'
        f'if errorlevel 1 exit /b 1\r\n'
        f'"{CUDA}" {quoted}\r\n'
        "exit /b %ERRORLEVEL%\r\n",
        encoding="utf-8",
    )
    return subprocess.run(["cmd", "/c", str(script)], capture_output=True, text=True, timeout=2400)


def _compile(source: str, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    cu = work / "bench.cu"
    cu.write_text(source, encoding="utf-8")
    exe = work / ("bench_" + __import__("hashlib").sha256(source.encode()).hexdigest()[:12] + ".exe")
    if not exe.exists():
        done = _nvcc(["-o", str(exe), "-std=c++20", "-O3", *ARCHES, str(cu)], work)
        if done.returncode != 0:
            raise RuntimeError("nvcc failed (rc=%s): %s" % (done.returncode, (done.stderr or done.stdout)[-2000:]))
    return exe


def _run(exe: Path, device: int, rows: int, head_dim: int) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
    out = subprocess.run([str(exe), str(rows), str(head_dim), str(ITERATIONS)],
                         capture_output=True, text=True, timeout=600, env=env)
    if out.returncode != 0:
        raise RuntimeError("benchmark failed: " + (out.stderr or out.stdout)[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def run_experiment(seed: int = 42, **_):
    """Compile the candidate for both architectures, run it on both cards, check parity."""
    work = WORK / f"cand-{abs(hash(KERNEL)) % 10**12}"
    exe = _compile(KERNEL + HARNESS, work)
    result = {"speedups": {}, "bit_exact": {}, "ms": {}}
    for rows, head_dim in SHAPES:
        # device 0 is the RTX 5060 Ti (sm_120), device 1 the RTX 3080 (sm_86)
        for name, device in (("rtx5060ti", 0), ("rtx3080", 1)):
            r = _run(exe, device, rows, head_dim)
            tag = f"{name}_r{rows}_h{head_dim}"
            result["speedups"][tag] = round(float(r["speedup"]), 6)
            result["bit_exact"][tag] = bool(r["bit_exact"])
            result["ms"][tag] = round(float(r["cand_ms_per_200"]), 5)
    import math
    geo = math.exp(sum(math.log(max(v, 1e-9)) for v in result["speedups"].values()) / len(result["speedups"]))
    result["geomean_speedup"] = round(geo, 6)
    result["all_bit_exact"] = all(result["bit_exact"].values())
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=1))