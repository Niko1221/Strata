"""tools/loop_mechanics_check.py - the standing regression for loop_convert.py's core claim (issue
#7295 / PR #7308 "loop-transformer-v2"): a model converted by loop_convert.py, with its zero-
initialized gain/forget, MUST decode IDENTICALLY to the SAME model with the loop off.

Builds a tiny synthetic qwen4exp model (tools/q4geo_synth.py), packs it twice - once as is, once
after tools/loop_convert.py adds a 3-pass loop over its one QSA layer - and compares
`--dump-layers`'s raw per-position residual between the two runs on a real strata.exe. `--dump-
layers` rather than `--dump-logits`: the engine HARD-REFUSES a run with any non-finite logit
(src/program/generate.cpp), and this generator's weights are random, not trained, so that refusal
is expected on either run and would stop the comparison before it starts; the per-layer residual has
no such check and is where the loop mechanism actually operates, which also makes it the more direct
test of the two.

Needs a real strata.exe built from a tree that has PR #7308's loop support (this repo's own
`generic-pack-shape`-style branches do not; `loop-transformer-v2` and anything built on top of it
do) - pass its path with --strata-exe. Needs STRATA_GEOMETRY_FILE to have been baked into that
build matching N_LAYERS/the shape below (q4geo_synth.py's own default "flash_next" shape with
--layers N_LAYERS is exactly what tools/loop-mechanics-test's own geometry.hpp used - regenerate it
with q4geo_synth.py --emit-geometry if a build is configured for a different one).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q4geo_synth as q  # noqa: E402

N_LAYERS = 4
QSA_LAYER = 3          # qsa_interval=4's only full-attention layer in a 4-layer model (layer % 4 == 3)
NUM_PASSES = 3
GATE_RANK = 8
VOCAB = 64
PROMPT = "1,2,3,4,5"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+ " + " ".join(str(c) for c in cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        sys.stderr.write(p.stdout)
        sys.stderr.write(p.stderr)
        raise SystemExit(f"command failed ({p.returncode}): {cmd[0]}")
    return p


def build_pack(work: pathlib.Path, gguf: pathlib.Path, pack_dir: pathlib.Path) -> None:
    run([sys.executable, str(HERE / "strata_pack.py"), "build", "--gguf", str(gguf),
         "--out", str(pack_dir), "--layers", str(N_LAYERS), "--force", "--skip-hash"])
    run([sys.executable, str(HERE / "strata_pack.py"), "verify", "--gguf", str(gguf), "--out", str(pack_dir)])
    run([sys.executable, str(HERE / "pack_index.py"), "--pack", str(pack_dir)])


def decode_layers(strata_exe: str, pack_dir: pathlib.Path, dump_path: pathlib.Path) -> None:
    env = dict(os.environ)
    env["STRATA_UNSAFE_SCALAR_EXPERTS"] = "1"   # issue #7295: correctness check, not a speed one -
                                                 # runs correctly (just slower) on AVX-512 hardware too
    cmd = [strata_exe, "--pack", str(pack_dir), "--tokens", PROMPT, "--no-ple",
           "--max-new", "3", "--dump-layers", str(dump_path)]
    print("+ " + " ".join(str(c) for c in cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    # generate.cpp HARD-REFUSES (exit 1) the moment any logit is non-finite, which this generator's
    # random (not trained) weights hit routinely - but `--dump-layers` writes EVERY position's
    # residual before that check runs (it dumps per layer, the logits check is per TOKEN, after the
    # head), so the file this run cares about is already complete by the time it exits. Only a
    # missing/empty dump is treated as this script's own failure, not the engine's exit code.
    if not dump_path.exists() or dump_path.stat().st_size == 0:
        sys.stderr.write(p.stdout)
        sys.stderr.write(p.stderr)
        raise SystemExit(f"{dump_path} was not written (exit {p.returncode}) - a real failure, "
                          "not the expected non-finite-logits refusal")
    if p.returncode != 0:
        print(f"  (exit {p.returncode}, expected: this generator's random weights routinely produce "
              f"non-finite logits - {dump_path} was written before that check runs)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata-exe", required=True)
    ap.add_argument("--work-dir", required=True, help="scratch directory for the generated GGUFs/packs")
    args = ap.parse_args()
    work = pathlib.Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    s = q.shape("flash_next", N_LAYERS, n_expert=32, n_expert_used=2)

    # write_gguf()'s PLE table defaults to the real checkpoint's own size (320,001,536 rows) - shrink
    # it to 16 small primes' worth, the same way tools/make_loop_gguf.py's own --small-ple-style
    # override does, or `base.gguf` alone is tens of GB.
    primes, n = [], 100003
    while len(primes) < 16:
        if all(n % d for d in range(2, int(n ** 0.5) + 1)):
            primes.append(n)
        n += 2
    q.PLE_VOCAB[:] = primes
    q.PLE_ROWS = sum(primes)

    base_gguf = work / "base.gguf"
    q.write_gguf(base_gguf, s, VOCAB, "q2_0", seed=7295, name="loop_mechanics_check base")
    print(f"base GGUF: {base_gguf}")

    loop_gguf = work / "loop.gguf"
    run([sys.executable, str(HERE / "loop_convert.py"), "--in", str(base_gguf), "--out", str(loop_gguf),
         "--core-start", str(QSA_LAYER), "--core-end", str(QSA_LAYER + 1),
         "--num-passes", str(NUM_PASSES), "--gate-rank", str(GATE_RANK), "--seed", "1"])

    base_pack, loop_pack = work / "pack_base", work / "pack_loop"
    build_pack(work, base_gguf, base_pack)
    build_pack(work, loop_gguf, loop_pack)

    base_dump, loop_dump = work / "base_layers.bin", work / "loop_layers.bin"
    decode_layers(args.strata_exe, base_pack, base_dump)
    decode_layers(args.strata_exe, loop_pack, loop_dump)

    base_bytes, loop_bytes = base_dump.read_bytes(), loop_dump.read_bytes()
    if len(base_bytes) != len(loop_bytes):
        print(f"FAIL: dump sizes differ ({len(base_bytes)} vs {len(loop_bytes)} B) - "
              f"--num-passes must not change --dump-layers' shape at all", file=sys.stderr)
        return 1
    if base_bytes == loop_bytes:
        print(f"PASS: {len(base_bytes)} B of --dump-layers output are BYTE-IDENTICAL between "
              f"--num-passes 1 (base) and --num-passes {NUM_PASSES} with zero-initialized gain/forget "
              f"(loop_convert.py) over layer {QSA_LAYER}.")
        return 0
    base_f = np.frombuffer(base_bytes, dtype="<f4")
    loop_f = np.frombuffer(loop_bytes, dtype="<f4")
    diff = np.abs(base_f - loop_f)
    n_bad = int(np.count_nonzero(diff > 0))
    first = int(np.argmax(diff > 0)) if n_bad else -1
    print(f"FAIL: {n_bad} of {base_f.size} floats differ (first at index {first}: "
          f"base={base_f[first] if first >= 0 else None} loop={loop_f[first] if first >= 0 else None}, "
          f"max abs diff {diff.max():.6g}) - the loop with zero gain/forget should be an exact no-op",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
