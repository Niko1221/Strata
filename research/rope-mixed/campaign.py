"""Drive one ShinkaEvolve batch for the RoPE kernel task.

The installed copy's own CLI (`shinka/cli/run.py`) has a stale import
(`ShinkaEvolveRunner`, the package exports `EvolutionRunner`), so this drives the
runner directly with the same inputs the CLI would pass: the task's initial program and
evaluator, written into the results directory.

    py -3 research/rope-mixed/campaign.py --results-dir H:/Strata/shinka/rope-mixed-run \
        --num-generations 12 --islands 2
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SHINKA = Path(r"C:\Users\downl\Desktop\ShinkaEvolve-OSINT-main\ShinkaEvolve-OSINT-main")

TASK_SYS_MSG = """You are optimising one CUDA kernel of the Hakua engine: the rotary position
embedding (RoPE) rotation, in the hot path of every Q/K pair on every layer.

CONTRACT (fixed; the harness enforces it, only the kernel body between
EVOLVE-BLOCK-START and EVOLVE-BLOCK-END may change):
  * in-place rotation of a (rows, head_dim) float buffer, head_dim 128 or 256, n_rot 64
  * for pair in 0..31:  out[p] = x[p]*cos(t) - x[p+32]*sin(t)
                        out[p+32] = x[p]*sin(t) + x[p+32]*cos(t)
                        t = positions[row] * powf(theta_scale, pair), theta_scale = powf(base,-2/64)
  * indices >= 64 must be left untouched; the kernel name and signature are fixed
  * one JSON line is printed by the harness; it must report bit_exact true

SCORE: combined_score = sqrt(speedup_on_RTX_5060_Ti * speedup_on_RTX_3080), measured on both
cards. A candidate that is not BIT-IDENTICAL (same float bits, not merely close) to the
shipped kernel scores 0. Do not change the arithmetic - change the work: the shipped kernel
recomputes powf/cosf/sinf for every (row, pair) although only positions[row] varies, and uses
one warp per row. Precompute once per unique position, hoist the angles, widen the block,
vectorise the loads, or batch several rows per block - all bit-exact.

Avoid: reductions over warp shuffles that change the order of float operations, fast-math
intrinsics, or reading past the row (positions are dense but the buffer is exactly rows*head_dim).
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--num-generations", type=int, default=12)
    ap.add_argument("--islands", type=int, default=2)
    ap.add_argument("--models", default="gpt-5.4-mini,gpt-5.5")
    ap.add_argument("--max-evaluation-jobs", type=int, default=1)
    ap.add_argument("--max-proposal-jobs", type=int, default=2)
    args = ap.parse_args()

    sys.path.insert(0, str(SHINKA))
    if not (SHINKA / "shinka" / "core" / "async_runner.py").exists():
        raise SystemExit(f"ShinkaEvolve not found at {SHINKA}")

    from shinka.core import EvolutionConfig, EvolutionRunner
    from shinka.database.dbase import DatabaseConfig
    from shinka.launch.scheduler import LocalJobConfig

    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    # the framework reads the task's initial program and evaluator from the results directory
    shutil.copyfile(HERE / "initial.py", results / "initial.py")

    os.environ.setdefault("PYTHONPATH", str(SHINKA) + os.pathsep + str(REPO))
    os.environ["PYTHONPATH"] = str(SHINKA) + os.pathsep + str(REPO) + os.pathsep + os.environ["PYTHONPATH"]
    os.environ.setdefault("ROPE_WORK", str(results.parent / "rope-mixed-work"))

    evo = EvolutionConfig(
        num_generations=args.num_generations,
        max_parallel_jobs=1,                      # serial GPU: one card pair, one compile at a time
        language="python",
        llm_models=args.models.split(","),
        init_program_path=str(results / "initial.py"),
        results_dir=str(results),
        task_sys_msg=TASK_SYS_MSG,
        use_text_feedback=True,
    )
    job = LocalJobConfig(eval_program_path=str(HERE / "evaluate.py"), time="04:00:00")
    db = DatabaseConfig(db_path=str(results / "evolution_db.sqlite"),
                        num_islands=args.islands, archive_size=40)
    runner = EvolutionRunner(evo_config=evo, job_config=job, db_config=db, verbose=True)
    runner.run(
        evaluate_str=(HERE / "evaluate.py").read_text(encoding="utf-8"),
        max_evaluation_jobs=args.max_evaluation_jobs,
        max_proposal_jobs=args.max_proposal_jobs,
        max_db_workers=1,
    )
    print(f"campaign finished: {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())