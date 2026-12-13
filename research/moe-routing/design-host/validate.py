"""Check the three patches against a pinned Git tree. Never compile or run CUDA."""
import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import random
import re
import subprocess
import tarfile
import tempfile

BASE = "68d642db54d4e41054f74ff09d9d173dbcaa446d"
HOST = Path(__file__).resolve().parent
DEVICE = HOST.parent / "design-device"
CFG = "engine/cmake/strata_geometry.cmake"
GEOM = "engine/include/strata/core/geometries/q4_lite.hpp"
GEN = "engine/src/program/generate.cpp"
PREFILL = "engine/src/prefill/kernels.cu"
ROUTER = "engine/src/kernels/cuda/router_top10.cu"
COMBINE = "engine/src/kernels/cuda/native_moe.cu"
PATCHES = {
    HOST / "host.patch": "ac5863895d0b788fe2d679bfe3bf644f7608370397e0277f15e41fea4ad32f8b",
    DEVICE / "device.patch": "61256715e8388e2ed389acf5152fa768836919995d16688fcb5794b1f192fbcc",
    DEVICE / "combine.patch": "c263fb3395fc45901fe52237773bc4c9bd40f9e6a26bc230a46e7a760c0be06d",
}
# LF text hashes of the original synthetic router check inputs.
INPUTS = {
    "route_check.cpp": "54c21f0ad5e8eb20e80a9d552c269d6806c5d2ccb1bde8d99306a620caf27a32",
    "route_unit.cu": "4de48e502694c784ddac59afc99bdb180b57962fb5fc0dc5bbbcbcb031c5705d",
    "include/strata/core/geometry_selected.hpp": "f182eda50cd4fc0128c625ae44d701e0893ad09bd8ce1111fbea5132bbc1db7f",
    "src/" + ROUTER: "b536d7901cb36702aa86782b6872172a5148569dd3d4e52d3f88a4fe43b7713f",
    "src/" + PREFILL: "03d121b22a433e1855d45f5c62d7c5e78709ef0ad117f6e9363bca3e4fdf365c",
}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def checked(data, digest, name):
    data = data.replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == digest, f"unexpected SHA-256 for {name}")
    return data


def cmake_cases(temp, partial=False):
    # Test the added option block in CMake script mode without building any target.
    text = (temp / CFG).read_text(encoding="utf-8")
    block = text[text.index("option(STRATA_Q4_K16 "):text.index('set(_strata_geo_header "")')]
    fixture = temp / "fixture.cmake"
    fixture.write_text('''cmake_minimum_required(VERSION 3.18)
set(_strata_geo_root "${CMAKE_CURRENT_LIST_DIR}/engine")
function(add_compile_definitions)
  message(STATUS "trial-define ${ARGV0}")
endfunction()
''' + block, encoding="utf-8")

    def case(expected=None, **opts):
        flags = dict(STRATA_ENABLE_CUDA="ON", STRATA_GEOMETRY="q4_lite",
                     STRATA_Q4_K16="ON", STRATA_Q4_TOKEN_ALPHA="OFF")
        flags.update(opts)
        cmd = ["cmake", *(f"-D{k}={v}" for k, v in flags.items()), "-P", fixture.name]
        r = subprocess.run(cmd, cwd=temp, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if expected is None:
            error = "Matching K16 prefill" if partial else "K16 trial needs"
            require(r.returncode != 0 and error in r.stdout, f"expected rejection for {flags}\n{r.stdout}")
        else:
            found = re.findall(r"trial-define (\S+)", r.stdout)
            require(r.returncode == 0 and found == expected, f"unexpected flags for {flags}\n{r.stdout}")

    if partial:
        case()
        return
    case([], STRATA_Q4_K16="OFF")
    case(["STRATA_Q4_K16=1"])
    case(["STRATA_Q4_K16=1", "STRATA_Q4_TOKEN_ALPHA=1"], STRATA_Q4_TOKEN_ALPHA="ON")
    case(STRATA_Q4_K16="OFF", STRATA_Q4_TOKEN_ALPHA="ON")
    case(STRATA_GEOMETRY="flash_next")
    case(STRATA_ENABLE_CUDA="OFF")
    for name in ("STRATA_ENABLE_SYCL", "STRATA_ENABLE_HIP", "STRATA_HIP_GFX906",
                 "STRATA_BW_Q4_BUILD", "STRATA_GEOMETRY_FILE"):
        case(**{name: "ON"})


def source_checks(original, changed):
    gen = changed[GEN].decode()
    steps = ["geometry_from_gguf(model_gguf, g, K, gerr)", "compiled_geometry_mismatch(g)",
             "g.n_expert != 256 || g.n_expert_used != 8 || K != 8",
             "K = g.n_expert_used = strata::core::kCompiledGeometry.n_expert_used;",
             "session_bytes(g, o.max_context, K,", "session_init(g, o.max_context, K,"]
    offsets = [gen.index(s) for s in steps]
    require(offsets == sorted(offsets), "unexpected checkpoint or session initialization order")
    guards = gen[gen.index("int devices = 0;", gen.index("STRATA_Q4_K16")):offsets[0]]
    for guard in ("devices != 1", "o.layer_split", "o.peer_device", "remote_caches",
                  "o.expert_cache_remote_auto", "o.mtp", "o.draft", "o.batch", "o.loop_adapter",
                  "o.expert_profile_save", "o.spec", "STRATA_ROUTE_TAIL_SKIP", "STRATA_DBG_ROUTE_OVERRIDE"):
        require(guard in guards, f"missing guard {guard}")

    # Select only the new non-nested conditional blocks in the pinned files.
    def trial(path, macro="STRATA_Q4_K16", count=1):
        pattern = rf"#if defined\({macro}\) && {macro}\n(.*?)#else\n(.*?)#endif\n"
        text = changed[path].decode()
        off, n = re.subn(pattern, r"\2", text, flags=re.S)
        require(n == count and off.encode() == original[path], f"unexpected stock branch in {path}")
        return re.sub(pattern, r"\1", text, flags=re.S)

    require("g.n_expert_used = 16;" in trial(GEOM), "wrong trial K")
    route = trial(PREFILL).split("void route(const float*", 1)[1].split("\n}", 1)[0]
    require("router_top10(logits, (int) T, (int) n_expert, KU" in route and "route_kernel<8>" not in route,
            "unexpected K16 prefill dispatch")
    router = trial(ROUTER, "STRATA_Q4_TOKEN_ALPHA")
    require("(n_expert == 256 && k == 16) ? 8 : k" in router and "i < norm_k; ++i) s +=" in router,
            "unexpected alpha divisor")
    combine = trial(COMBINE, count=4)
    require(combine.count("k < 1 || k > 16") == 4, "unexpected combine limits")
    restored = combine.replace("k > 16", "k > 15").replace("1..16 experts", "1..15 experts")
    require(restored.encode() == original[COMBINE], "unexpected changes to combine code")


def algebra():
    rng = random.Random(9554)
    cases = [[0.] * 256, [1000.] + [-1000.] * 255, [0.] * 8 + [-.5] * 248, [1.] * 16 + [-2.] * 240]
    cases.extend([rng.uniform(-30, 30) for _ in range(256)] for _ in range(100))
    for i, row in enumerate(cases):
        peak = max(row)
        terms = [math.exp(x - peak) for x in row]
        total = math.fsum(terms)
        top = sorted((x / total for x in terms), reverse=True)[:16]
        s8, s16 = math.fsum(top[:8]), math.fsum(top)
        require(s8 > 2 ** -14 and 1 <= s16 / s8 <= 2, f"mass bound failed on row {i}")
        for p in top:
            require(math.isclose(p / s8, (p / s16) * (s16 / s8), rel_tol=1e-14, abs_tol=1e-300),
                    f"mass identity failed on row {i}")


def router_inputs(changed):
    prefill = changed[PREFILL].decode()

    def take(start):
        require(prefill.count(start) == 1, f"ambiguous fragment {start}")
        first = prefill.index(start)
        return prefill[first:prefill.index("\n}", first) + 2]

    ku = next(s for s in prefill.splitlines() if s.startswith("constexpr int KU = "))
    parts = [take(start) for start in (
        "__device__ __forceinline__ float warp_sum(float v)",
        "__device__ __forceinline__ float warp_max(float v)",
        "void check(const char* what)",
        "template <int REG>\n__global__ void route_kernel(",
        "void route(const float* logits,")]
    unit = """
#include <cfloat>
#include "strata/core/device_error_exit.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"
#include "src/engine/src/kernels/cuda/router_top10.cu"
namespace strata::prefill {
namespace {
""" + ku + "\n" + "\n".join(parts[:-1]) + "\n}\n" + parts[-1] + """
}
#include "route_check.cpp"
"""
    data = {"route_check.cpp": (DEVICE / "route_check.cpp").read_bytes(), "route_unit.cu": unit.encode(),
            "include/strata/core/geometry_selected.hpp": changed[GEOM],
            "src/" + PREFILL: changed[PREFILL], "src/" + ROUTER: changed[ROUTER]}
    return {name: checked(data[name], digest, name) for name, digest in INPUTS.items()}


def write(folder, name, data):
    dest = folder / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="local Git repository containing the upstream commit")
    parser.add_argument("--prepare", type=Path, help="write isolated router inputs into a new directory")
    args = parser.parse_args()
    git = ["git", "--no-optional-locks", "-c", "core.autocrlf=false"]
    read = git + ["-C", str(args.repo.resolve())]
    files = (GEN, CFG, GEOM, PREFILL, ROUTER, COMBINE)
    original = {name: subprocess.check_output(read + ["show", BASE + ":" + name]) for name in files}
    patches = [checked(p.read_bytes(), h, p.name) for p, h in PATCHES.items()]
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder).resolve()
        for name, data in original.items():
            write(temp, name, data)
        # Keep Git discovery inside the temporary directory even when TMP is in a worktree.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(temp.parent)

        def apply(patch, *flags):
            subprocess.run(git + ["apply", "--whitespace=error", *flags, "-"],
                           env=env, input=patch, cwd=temp, check=True)

        for i, patch in enumerate(patches, 1):
            apply(patch, "--check")
            apply(patch)
            cmake_cases(temp, partial=i != len(patches))
        changed = {name: (temp / name).read_bytes() for name in files}
        source_checks(original, changed)
        for patch in reversed(patches):
            apply(patch, "-R")
        require(all((temp / name).read_bytes() == data for name, data in original.items()),
                "source mismatch after reverse application")
    algebra()
    inputs = router_inputs(changed)
    print(BASE, "passed 13 CMake cases, source checks, 104 algebra rows and 5 router input hashes")
    if args.prepare:
        args.prepare.mkdir(parents=False, exist_ok=False)
        for name, data in inputs.items():
            write(args.prepare, name, data)
        archive = subprocess.check_output(read + ["archive", "--format=tar", BASE, "engine/include"])
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for entry in tar:
                if entry.isfile():
                    require(re.fullmatch(r"engine/include/[\w./-]+", entry.name)
                            and ".." not in Path(entry.name).parts, "unexpected header path")
                    write(args.prepare / "src", entry.name, tar.extractfile(entry).read())
        print("Prepared the router sources. No CUDA compilation or execution performed.")


if __name__ == "__main__":
    main()
